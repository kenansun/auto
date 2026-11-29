"""GCP Tokyo Unified CEX Market Data Hub (`md-hub`) — Hot `/dev/shm` + Warm SQLite WAL.

Architecture (STD-32 / STD-34 / STD-40 / STD-47):
- Hot layer: thread-safe `HotFrameBus` atomically flushed to `/dev/shm/md_hub/latest.json`
  every 100ms via incremental dirty-tick JSON fragments (<0.15ms write, zero disk I/O, <0.5ms read).
- Warm layer: single dedicated writer thread drains throttled BBO batches every 500ms (500ms fast
  symbols, 5s altcoins) to SQLite WAL (`PRAGMA journal_size_limit=64MB`) + hourly indexed async 7-day pruning.
- Strict STD-47 entrance gate: rejects NaN/Inf, non-positive prices, crossed books (`bid > ask`),
  tracks 1-minute rolling DQ reject counters, and pre-converts OKX SWAP `ctVal` to base/USD depth.
"""

from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import queue
import socket
import sqlite3
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import websockets

from alphaloop.core.models import BBOTick
from alphaloop.core.provenance import PROVENANCE_REAL, utc_now_ms
from alphaloop.data.bbo_collector import _http_json
from alphaloop.data.md_client import (
    DEFAULT_OKX_SWAP_CT_VAL,
    DEFAULT_SHM_PATH,
    CanonicalTick,
    MarketType,
    make_tick_key,
)
from alphaloop.data.store import MarketDataStore

LOGGER = logging.getLogger("md-hub")

OKX_WS_PUBLIC_URL = "wss://ws.okx.com/ws/v5/public"
BINANCE_UM_WS_BASE = "wss://fstream.binance.com/stream?streams="
BINANCE_SPOT_WS_BASE = "wss://stream.binance.com:9443/stream?streams="
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

OKX_CT_VAL_FALLBACKS: dict[str, float] = dict(DEFAULT_OKX_SWAP_CT_VAL)

DEFAULT_FAST_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH", "SOL", "USDCUSDT"})
DEFAULT_BINANCE_PERP_SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "DOGE", "LINK", "AVAX", "PAXG")
DEFAULT_SPOT_SYMBOLS: tuple[str, ...] = ("USDCUSDT", "BTCUSDT")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, f"REDIRECT_BLOCKED:{newurl}", headers, fp)


def validate_loopback_url(url: str) -> str:
    """Allow strictly loopback `http://(127.0.0.1|localhost|::1):<port>/...` for P16 Watchdog."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("INVALID_WATCHDOG_URL:empty")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "http":
        raise ValueError(f"NON_HTTP_WATCHDOG_URL:{parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"NON_LOOPBACK_WATCHDOG_URL:{host!r}")
    if parsed.port is None or parsed.port < 1 or parsed.port > 65535:
        raise ValueError(f"INVALID_WATCHDOG_PORT:{parsed.port!r}")
    return url.strip()


def discover_okx_swap_meta(symbols: list[str]) -> tuple[dict[str, str], dict[str, float]]:
    """Return `(inst_to_sym, sym_to_ct_val)` for active OKX USDT-SWAP instruments (L-033 compliant)."""
    want = {f"{s.upper()}-USDT-SWAP": s.upper() for s in symbols}
    inst_map: dict[str, str] = {}
    ct_vals: dict[str, float] = {s.upper(): OKX_CT_VAL_FALLBACKS.get(s.upper(), 1.0) for s in symbols}
    try:
        data, _ = _http_json("https://www.okx.com/api/v5/public/instruments?instType=SWAP", timeout=10.0)
        for row in data.get("data", []):
            inst_id = str(row.get("instId") or "")
            state = str(row.get("state") or "").lower()
            if inst_id in want and (not state or state == "live"):
                sym = want[inst_id]
                inst_map[inst_id] = sym
                try:
                    cv = float(row.get("ctVal") or 0.0)
                    if math.isfinite(cv) and cv > 0.0:
                        ct_vals[sym] = cv
                except (TypeError, ValueError):
                    LOGGER.debug("OKX invalid ctVal for %s; using fallback", inst_id)
        if inst_map:
            return inst_map, ct_vals
    except Exception as exc:
        LOGGER.warning("OKX SWAP instruments discovery failed (%s); falling back to tickers/defaults", exc)
    if "BTC" in {s.upper() for s in symbols}:
        return {"BTC-USDT-SWAP": "BTC"}, ct_vals
    return want, ct_vals


def discover_binance_um_symbols(symbols: list[str]) -> dict[str, str]:
    """Return `{stream_sym_lower: SYMBOL}` for live Binance UM USDT Perpetuals (L-033 compliant)."""
    want = {f"{s.upper()}USDT": s.upper() for s in symbols}
    found: dict[str, str] = {}
    try:
        data, _ = _http_json("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=10.0)
        for row in data.get("symbols", []):
            sym_full = str(row.get("symbol") or "").upper()
            status = str(row.get("status") or "").upper()
            contract = str(row.get("contractType") or "").upper()
            if sym_full in want and status == "TRADING" and contract == "PERPETUAL":
                found[sym_full.lower()] = want[sym_full]
        if found:
            return found
    except Exception as exc:
        LOGGER.warning("Binance UM exchangeInfo discovery failed (%s); falling back to BTC/ETH/SOL", exc)
    fallback: dict[str, str] = {}
    for s in ("BTC", "ETH", "SOL", "XRP"):
        if s in {x.upper() for x in symbols}:
            fallback[f"{s.lower()}usdt"] = s
    return fallback


class HotFrameBus:
    """Thread-safe in-memory canonical tick bus with STD-47 DQ gating and atomic `/dev/shm` snapshots."""

    def __init__(self, fast_symbols: frozenset[str] = DEFAULT_FAST_SYMBOLS) -> None:
        self._lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._ticks: dict[str, CanonicalTick] = {}
        self._dirty_keys: set[str] = set()
        self._tick_json_fragments: dict[str, str] = {}
        self._last_published_by_path: dict[str, float] = {}
        self._health_dirty: bool = True
        self._venues_online: dict[str, bool] = {}
        self._rejects: deque[tuple[float, str]] = deque(maxlen=10_000)
        self._warm_queue: queue.Queue[BBOTick] = queue.Queue(maxsize=4096)
        self._last_warm_mono: dict[str, float] = {}
        self.total_shm_writes: int = 0
        self.fast_symbols = fast_symbols

    def set_venue_online(self, venue_key: str, online: bool) -> None:
        with self._lock:
            self._venues_online[venue_key] = bool(online)
            self._health_dirty = True

    def _record_reject_unlocked(self, reason: str, now_mono: float) -> None:
        self._rejects.append((now_mono, reason))
        self._health_dirty = True

    def _prune_rejects_unlocked(self, now_mono: float) -> dict[str, int]:
        cutoff = now_mono - 60.0
        while self._rejects and self._rejects[0][0] < cutoff:
            self._rejects.popleft()
        counts: dict[str, int] = {}
        for _t, code in self._rejects:
            counts[code] = counts.get(code, 0) + 1
        return counts

    def update(
        self,
        *,
        venue: str,
        market_type: MarketType,
        symbol: str,
        bid: float,
        ask: float,
        bid_qty_raw: float,
        ask_qty_raw: float,
        ts_event_ms: int,
        ts_recv_ms: int | None = None,
        ct_val: float = 1.0,
        enqueue_warm: bool = True,
        warm_fast_sec: float = 0.5,
        warm_alt_sec: float = 5.0,
        provenance: str = PROVENANCE_REAL,
    ) -> bool:
        """Validate via STD-47 gate, update hot in-memory frame, and optionally throttle-enqueue warm DB write."""
        now_mono = time.monotonic()
        recv_ms = ts_recv_ms if ts_recv_ms is not None else utc_now_ms()

        if not (
            math.isfinite(bid)
            and math.isfinite(ask)
            and math.isfinite(bid_qty_raw)
            and math.isfinite(ask_qty_raw)
            and math.isfinite(ct_val)
        ):
            with self._lock:
                self._record_reject_unlocked("NAN", now_mono)
            return False
        if bid <= 0.0 or ask <= 0.0 or bid_qty_raw < 0.0 or ask_qty_raw < 0.0 or ct_val <= 0.0:
            with self._lock:
                self._record_reject_unlocked("NON_POSITIVE", now_mono)
            return False
        if bid > ask:
            with self._lock:
                self._record_reject_unlocked("CROSSED", now_mono)
            return False
        if ts_event_ms <= 0 or recv_ms <= 0:
            with self._lock:
                self._record_reject_unlocked("INVALID_TS", now_mono)
            return False
        avail_ms = utc_now_ms()
        if (
            ts_event_ms < 1_577_836_800_000
            or ts_event_ms > 4_102_444_800_000
            or ts_event_ms > avail_ms + 5000
            or recv_ms < 1_577_836_800_000
            or recv_ms > 4_102_444_800_000
        ):
            with self._lock:
                self._record_reject_unlocked("INVALID_TS", now_mono)
            return False

        v_norm = venue.strip().lower()
        sym_norm = symbol.strip().upper()
        bq_base = bid_qty_raw * ct_val
        aq_base = ask_qty_raw * ct_val
        bid_usd = bid * bq_base
        ask_usd = ask * aq_base
        if not (
            math.isfinite(bq_base)
            and math.isfinite(aq_base)
            and math.isfinite(bid_usd)
            and math.isfinite(ask_usd)
        ):
            with self._lock:
                self._record_reject_unlocked("OVERFLOW", now_mono)
            return False
        tick = CanonicalTick(
            venue=v_norm,
            market_type=market_type,
            symbol=sym_norm,
            bid=bid,
            ask=ask,
            bid_qty_raw=bid_qty_raw,
            ask_qty_raw=ask_qty_raw,
            bid_qty_base=bq_base,
            ask_qty_base=aq_base,
            bid_usd=bid_usd,
            ask_usd=ask_usd,
            ts_event_ms=int(ts_event_ms),
            ts_recv_ms=int(recv_ms),
            ts_avail_ms=int(avail_ms),
            dq_status="OK",
            provenance=provenance,
        )
        key = make_tick_key(v_norm, market_type, sym_norm)

        should_enqueue = False
        with self._lock:
            self._ticks[key] = tick
            self._dirty_keys.add(key)
            if enqueue_warm:
                min_gap = warm_fast_sec if sym_norm in self.fast_symbols else warm_alt_sec
                if (now_mono - self._last_warm_mono.get(key, 0.0)) >= min_gap:
                    self._last_warm_mono[key] = now_mono
                    should_enqueue = True

        if should_enqueue:
            db_venue = f"{v_norm}_spot" if (market_type == "spot" and not v_norm.endswith("_spot")) else v_norm
            lat_ms = max(0.0, float(recv_ms - ts_event_ms))
            bbo = BBOTick(
                venue=db_venue,
                symbol=sym_norm,
                ts_ms=int(ts_event_ms),
                bid=bid,
                ask=ask,
                bid_qty=bid_qty_raw,
                ask_qty=ask_qty_raw,
                latency_ms=lat_ms,
                provenance=provenance,
            )
            try:
                self._warm_queue.put_nowait(bbo)
            except queue.Full:
                LOGGER.warning("md-hub warm DB queue full; dropping oldest-overflow warm tick for %s", key)
        return True

    def drain_warm_batch(self, max_items: int = 500) -> list[BBOTick]:
        batch: list[BBOTick] = []
        while len(batch) < max_items:
            try:
                batch.append(self._warm_queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def snapshot_dict(self, now_ms: int | None = None) -> dict[str, Any]:
        ts_now = now_ms if now_ms is not None else utc_now_ms()
        now_mono = time.monotonic()
        with self._lock:
            ticks_out = {k: t.to_dict() for k, t in self._ticks.items()}
            venues_out = dict(self._venues_online)
            rejects_out = self._prune_rejects_unlocked(now_mono)
        return {
            "schema_version": 1,
            "service": "gcp_md_hub_shm",
            "ts_ms": ts_now,
            "health": {
                "venues_online": venues_out,
                "reject_counts_1m": rejects_out,
                "tick_count": len(ticks_out),
            },
            "ticks": ticks_out,
        }

    def publish_atomic_shm(
        self,
        shm_path: str | Path = DEFAULT_SHM_PATH,
        now_ms: int | None = None,
        force: bool = False,
    ) -> int:
        """Atomically write `/dev/shm/md_hub/latest.json` using incremental dirty-tick JSON fragments.

        Thread-safe and exception-atomic:
        - `_publish_lock` serializes concurrent flushes and protects `_tick_json_fragments`.
        - Only ticks modified since the previous flush are re-serialized (outside `self._lock`).
        - If serialization or disk write fails, dirty keys and health flag are restored so the
          very next flush retries immediately without losing updates or stalling 500ms.
        """
        target = Path(shm_path)
        target_key = str(target)
        ts_now = now_ms if now_ms is not None else utc_now_ms()
        now_mono = time.monotonic()

        with self._publish_lock:
            with self._lock:
                dirty_batch = {k: self._ticks[k] for k in self._dirty_keys if k in self._ticks}
                self._dirty_keys.clear()
                venues_out = dict(self._venues_online)
                rejects_out = self._prune_rejects_unlocked(now_mono)
                total_ticks = len(self._ticks)
                health_dirty = self._health_dirty
                self._health_dirty = False

            last_pub = self._last_published_by_path.get(target_key, 0.0)
            if (
                not force
                and now_ms is None
                and not dirty_batch
                and not health_dirty
                and last_pub > 0.0
                and (now_mono - last_pub) < 0.5
            ):
                return total_ticks

            tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                new_fragments: dict[str, str] = {}
                for k, tick in dirty_batch.items():
                    k_json = json.dumps(k, allow_nan=False)
                    v_json = json.dumps(tick.to_dict(), separators=(",", ":"), allow_nan=False)
                    new_fragments[k] = f"{k_json}:{v_json}"

                merged_fragments = dict(self._tick_json_fragments)
                merged_fragments.update(new_fragments)
                header_json = json.dumps(
                    {
                        "schema_version": 1,
                        "service": "gcp_md_hub_shm",
                        "ts_ms": ts_now,
                        "health": {
                            "venues_online": venues_out,
                            "reject_counts_1m": rejects_out,
                            "tick_count": len(merged_fragments),
                        },
                    },
                    separators=(",", ":"),
                    allow_nan=False,
                )
                ticks_body = ",".join(merged_fragments.values())
                encoded = f'{header_json[:-1]},"ticks":{{{ticks_body}}}}}'.encode("utf-8")

                target.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(encoded)
                os.chmod(tmp, 0o644)
                os.replace(tmp, target)
            except Exception:
                # Exception-atomic rollback: restore dirty state so next call retries immediately
                with self._lock:
                    self._dirty_keys.update(dirty_batch.keys())
                    self._health_dirty = True
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError as cleanup_exc:
                    LOGGER.debug("md-hub tmp cleanup skipped (%s): %s", tmp, cleanup_exc)
                raise

            self._tick_json_fragments = merged_fragments
            self._last_published_by_path[target_key] = now_mono
            self.total_shm_writes += 1
            return len(self._tick_json_fragments)


def prune_old_bbo_ticks(
    db_path: str | Path,
    keep_days: float = 7.0,
    batch_size: int = 15_000,
    max_batches: int = 40,
    now_ms: int | None = None,
) -> int:
    """Safe offline/background PK-range batched pruning for `bbo_ticks` (STD-33 / 64MB WAL cap)."""
    path = Path(db_path)
    if not path.is_file():
        return 0
    cur_ms = now_ms if now_ms is not None else utc_now_ms()
    cutoff_ms = int(cur_ms - max(1.0, float(keep_days)) * 86_400_000.0)
    conn = sqlite3.connect(path, timeout=30.0)
    total_deleted = 0
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA journal_size_limit=67108864;")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_bbo_ts ON bbo_ticks (ts_ms, id);")
        for _ in range(max_batches):
            cur = conn.execute(
                """
                DELETE FROM bbo_ticks
                WHERE id IN (
                    SELECT id FROM bbo_ticks
                    WHERE ts_ms < ?
                    ORDER BY ts_ms ASC, id ASC
                    LIMIT ?
                )
                """,
                (cutoff_ms, int(batch_size)),
            )
            deleted = cur.rowcount if cur.rowcount is not None else 0
            conn.commit()
            total_deleted += deleted
            if deleted < batch_size:
                break
        if total_deleted > 0:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()
    return total_deleted


def build_okx_sub_args(inst_map: dict[str, str]) -> list[dict[str, str]]:
    """Build OKX SWAP WS subscriptions: `bbo-tbt` (10ms) for BTC, `books5` (100ms conflated) for alts."""
    return [
        {
            "channel": "bbo-tbt" if inst_map.get(inst) == "BTC" else "books5",
            "instId": inst,
        }
        for inst in sorted(inst_map)
    ]


def build_binance_stream_names(market_type: MarketType, stream_map: dict[str, str]) -> list[str]:
    """Build Binance WS stream names using server-side 100ms conflation (`@depth5@100ms`) except Spot `usdcusdt`."""
    return [
        f"{s}@bookTicker" if (market_type == "spot" and s == "usdcusdt") else f"{s}@depth5@100ms"
        for s in sorted(stream_map)
    ]


def parse_binance_ws_payload(
    wrapper: Any,
    stream_map: dict[str, str],
    recv_ms: int,
) -> tuple[str, float, float, float, float, int] | None:
    """Parse Binance Futures/Spot `@depth5@100ms` or `@bookTicker` frame into `(sym, bid, bq, ask, aq, ts_ev)`."""
    if not isinstance(wrapper, dict):
        return None
    data = wrapper.get("data") if isinstance(wrapper.get("data"), dict) else wrapper
    stream_tag = str(wrapper.get("stream") or "")
    sym_raw = str(data.get("s") or stream_tag.split("@", 1)[0]).lower()
    sym = stream_map.get(sym_raw)
    if not sym:
        return None
    try:
        if isinstance(data.get("b"), list) and isinstance(data.get("a"), list):
            if not data["b"] or not data["a"]:
                return None
            bid = float(data["b"][0][0])
            bq = float(data["b"][0][1])
            ask = float(data["a"][0][0])
            aq = float(data["a"][0][1])
        elif isinstance(data.get("bids"), list) and isinstance(data.get("asks"), list):
            if not data["bids"] or not data["asks"]:
                return None
            bid = float(data["bids"][0][0])
            bq = float(data["bids"][0][1])
            ask = float(data["asks"][0][0])
            aq = float(data["asks"][0][1])
        else:
            bid = float(data["b"])
            bq = float(data["B"])
            ask = float(data["a"])
            aq = float(data["A"])
        ev_raw = data.get("E")
        if ev_raw is None:
            ev_raw = data.get("T")
        ts_ev = int(ev_raw) if ev_raw is not None else recv_ms
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return sym, bid, bq, ask, aq, ts_ev


class OkxBboWsWorker(threading.Thread):
    """Background asyncio worker streaming OKX SWAP (`bbo-tbt` BTC + `books5` 100ms alts) into `HotFrameBus`."""

    def __init__(
        self,
        bus: HotFrameBus,
        symbols: list[str],
        stop_event: threading.Event,
        warm_fast_sec: float = 0.5,
        warm_alt_sec: float = 5.0,
    ) -> None:
        super().__init__(name="md-hub-okx-ws", daemon=True)
        self.bus = bus
        self.symbols = symbols
        self.stop_event = stop_event
        self.warm_fast_sec = warm_fast_sec
        self.warm_alt_sec = warm_alt_sec
        self.total_frames = 0

    def run(self) -> None:
        try:
            asyncio.run(self._run_loop())
        except Exception as exc:
            LOGGER.error("OKX BBO WS worker exited unexpectedly: %s", exc)
            self.bus.set_venue_online("okx_perp", False)

    async def _run_loop(self) -> None:
        backoff = 1.0
        inst_map, ct_vals = discover_okx_swap_meta(self.symbols)
        LOGGER.info("OKX WS starting for %d SWAP insts (BTC ctVal=%.4f)", len(inst_map), ct_vals.get("BTC", 0.01))
        while not self.stop_event.is_set():
            try:
                async with websockets.connect(
                    OKX_WS_PUBLIC_URL,
                    ping_interval=20,
                    ping_timeout=15,
                    open_timeout=10,
                    close_timeout=5,
                    max_queue=512,
                ) as ws:
                    sub_args = build_okx_sub_args(inst_map)
                    await ws.send(json.dumps({"op": "subscribe", "args": sub_args}, allow_nan=False))
                    backoff = 1.0
                    self.bus.set_venue_online("okx_perp", True)
                    last_rx = time.monotonic()
                    LOGGER.info("OKX WS subscribed (%d instruments)", len(sub_args))
                    while not self.stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            if time.monotonic() - last_rx >= 18.0:
                                await ws.send("ping")
                                last_rx = time.monotonic()
                            continue
                        last_rx = time.monotonic()
                        if raw == "pong":
                            continue
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            continue
                        if not isinstance(msg, dict) or msg.get("event"):
                            continue
                        inst = str((msg.get("arg") or {}).get("instId") or "")
                        sym = inst_map.get(inst)
                        if not sym:
                            continue
                        rows = msg.get("data") or []
                        if not rows:
                            continue
                        row = rows[-1]
                        bids = row.get("bids") or []
                        asks = row.get("asks") or []
                        if not bids or not asks:
                            continue
                        try:
                            bid = float(bids[0][0])
                            bq = float(bids[0][1])
                            ask = float(asks[0][0])
                            aq = float(asks[0][1])
                            ts_ms = int(row.get("ts") or utc_now_ms())
                        except (TypeError, ValueError, IndexError):
                            continue
                        if self.bus.update(
                            venue="okx",
                            market_type="perp",
                            symbol=sym,
                            bid=bid,
                            ask=ask,
                            bid_qty_raw=bq,
                            ask_qty_raw=aq,
                            ts_event_ms=ts_ms,
                            ct_val=ct_vals.get(sym, 1.0),
                            warm_fast_sec=self.warm_fast_sec,
                            warm_alt_sec=self.warm_alt_sec,
                        ):
                            self.total_frames += 1
            except Exception as exc:
                self.bus.set_venue_online("okx_perp", False)
                if self.stop_event.is_set():
                    break
                LOGGER.warning("OKX WS disconnected (%s); reconnecting in %.1fs", exc, backoff)
                slept = 0.0
                while slept < backoff and not self.stop_event.is_set():
                    await asyncio.sleep(min(0.5, backoff - slept))
                    slept += 0.5
                backoff = min(30.0, backoff * 2.0)


class BinanceBboWsWorker(threading.Thread):
    """Background asyncio worker streaming Binance UM Perp (`@depth5@100ms`) + Spot (`USDCUSDT`/`BTCUSDT`) WS."""

    def __init__(
        self,
        bus: HotFrameBus,
        perp_symbols: list[str],
        spot_symbols: tuple[str, ...] = DEFAULT_SPOT_SYMBOLS,
        stop_event: threading.Event | None = None,
        warm_fast_sec: float = 0.5,
        warm_alt_sec: float = 5.0,
    ) -> None:
        super().__init__(name="md-hub-binance-ws", daemon=True)
        self.bus = bus
        self.perp_symbols = perp_symbols
        self.spot_symbols = spot_symbols
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.warm_fast_sec = warm_fast_sec
        self.warm_alt_sec = warm_alt_sec
        self.total_perp_frames = 0
        self.total_spot_frames = 0

    def run(self) -> None:
        try:
            asyncio.run(self._run_all())
        except Exception as exc:
            LOGGER.error("Binance BBO WS worker exited unexpectedly: %s", exc)
            self.bus.set_venue_online("binance_perp", False)
            self.bus.set_venue_online("binance_spot", False)

    async def _run_all(self) -> None:
        core_set = set(DEFAULT_BINANCE_PERP_SYMBOLS)
        selected_perp = [s for s in self.perp_symbols if s.upper() in core_set] or list(DEFAULT_BINANCE_PERP_SYMBOLS)
        perp_map = discover_binance_um_symbols(selected_perp)
        spot_map = {s.lower(): ("BTC" if s.upper() == "BTCUSDT" else s.upper()) for s in self.spot_symbols}
        tasks = [
            asyncio.create_task(self._stream_loop("perp", BINANCE_UM_WS_BASE, perp_map, "binance_perp")),
            asyncio.create_task(self._stream_loop("spot", BINANCE_SPOT_WS_BASE, spot_map, "binance_spot")),
        ]
        await asyncio.gather(*tasks)

    async def _stream_loop(
        self,
        market_type: MarketType,
        base_url: str,
        stream_map: dict[str, str],
        venue_key: str,
    ) -> None:
        if not stream_map:
            return
        stream_names = build_binance_stream_names(market_type, stream_map)
        url = base_url + "/".join(stream_names)
        backoff = 1.0
        LOGGER.info("Binance %s WS starting (%d streams)", market_type, len(stream_map))
        while not self.stop_event.is_set():
            try:
                async with websockets.connect(
                    url,
                    ping_interval=None,
                    open_timeout=10,
                    close_timeout=5,
                    max_queue=4096,
                ) as ws:
                    backoff = 1.0
                    self.bus.set_venue_online(venue_key, True)
                    LOGGER.info("Binance %s WS connected (%d streams)", market_type, len(stream_map))
                    while not self.stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except asyncio.TimeoutError:
                            # Liveness probe when quiet; reconnect on broken socket
                            pong_waiter = await ws.ping()
                            await asyncio.wait_for(pong_waiter, timeout=5.0)
                            continue
                        try:
                            wrapper = json.loads(raw)
                        except ValueError:
                            continue
                        recv_ms = utc_now_ms()
                        parsed = parse_binance_ws_payload(wrapper, stream_map, recv_ms)
                        if parsed is None:
                            continue
                        sym, bid, bq, ask, aq, ts_ev = parsed
                        if self.bus.update(
                            venue="binance",
                            market_type=market_type,
                            symbol=sym,
                            bid=bid,
                            ask=ask,
                            bid_qty_raw=bq,
                            ask_qty_raw=aq,
                            ts_event_ms=ts_ev,
                            ts_recv_ms=recv_ms,
                            ct_val=1.0,
                            warm_fast_sec=self.warm_fast_sec,
                            warm_alt_sec=self.warm_alt_sec,
                        ):
                            if market_type == "perp":
                                self.total_perp_frames += 1
                            else:
                                self.total_spot_frames += 1
            except Exception as exc:
                self.bus.set_venue_online(venue_key, False)
                if self.stop_event.is_set():
                    break
                LOGGER.warning("Binance %s WS disconnected (%s); reconnecting in %.1fs", market_type, exc, backoff)
                slept = 0.0
                while slept < backoff and not self.stop_event.is_set():
                    await asyncio.sleep(min(0.5, backoff - slept))
                    slept += 0.5
                backoff = min(30.0, backoff * 2.0)


class HotShmPublisher(threading.Thread):
    """Flushes `/dev/shm` every 100ms, drains warm SQLite batches every 500ms, prunes hourly async, and heartbeats P16."""

    def __init__(
        self,
        bus: HotFrameBus,
        db_path: str | Path,
        shm_path: str | Path = DEFAULT_SHM_PATH,
        stop_event: threading.Event | None = None,
        shm_interval_sec: float = 0.10,
        warm_interval_sec: float = 0.50,
        prune_keep_days: float = 7.0,
        prune_interval_sec: float = 3600.0,
        watchdog_url: str | None = "http://127.0.0.1:8794/api/v1/heartbeat",
        watchdog_feed_id: str = "gcp_md_hub_shm",
    ) -> None:
        super().__init__(name="md-hub-publisher", daemon=True)
        self.bus = bus
        self.db_path = Path(db_path)
        self.shm_path = Path(shm_path)
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.shm_interval_sec = max(0.02, float(shm_interval_sec))
        self.warm_interval_sec = max(0.1, float(warm_interval_sec))
        self.prune_keep_days = float(prune_keep_days)
        self.prune_interval_sec = max(60.0, float(prune_interval_sec))
        self.watchdog_url = validate_loopback_url(watchdog_url) if watchdog_url else None
        self.watchdog_feed_id = watchdog_feed_id
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler)
        self._hostname = socket.gethostname()
        self._prune_lock = threading.Lock()
        self.total_shm_flushes = 0
        self.total_warm_saved = 0
        self.total_pruned = 0

    def _run_prune_async(self) -> None:
        if not self._prune_lock.acquire(blocking=False):
            return
        try:
            deleted = prune_old_bbo_ticks(self.db_path, keep_days=self.prune_keep_days)
            if deleted > 0:
                self.total_pruned += deleted
                LOGGER.info("md-hub pruned %d old bbo_ticks rows (>%.1fd)", deleted, self.prune_keep_days)
        except Exception as exc:
            LOGGER.warning("md-hub periodic prune failed: %s", exc)
        finally:
            self._prune_lock.release()

    def _send_heartbeat(self, snap: dict[str, Any]) -> None:
        if not self.watchdog_url:
            return
        ticks = snap.get("ticks") if isinstance(snap.get("ticks"), dict) else {}
        if not ticks:
            return
        ws_events = [
            int(t.get("ts_event_ms") or 0)
            for k, t in ticks.items()
            if isinstance(t, dict) and (k.startswith("binance:") or k.startswith("okx:"))
        ]
        all_events = [int(t.get("ts_event_ms") or 0) for t in ticks.values() if isinstance(t, dict)]
        newest_ev = max(ws_events) if ws_events else (max(all_events) if all_events else 0)
        now_ms = utc_now_ms()
        if newest_ev <= 0 or (now_ms - newest_ev) > 30_000:
            return
        payload = json.dumps(
            {
                "feed_id": self.watchdog_feed_id,
                "node": self._hostname,
                "ts_event_ms": newest_ev,
                "client_time_ms": now_ms,
                "seq": self.total_shm_flushes,
                "status": "HEALTHY",
                "metrics": {
                    "status": "HEALTHY",
                    "tick_count": len(ticks),
                },
            },
            allow_nan=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            self.watchdog_url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener.open(req, timeout=0.5) as resp:
                if resp.status >= 300:
                    LOGGER.debug("md-hub P16 heartbeat HTTP %d", resp.status)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            LOGGER.debug("md-hub P16 heartbeat skipped: %s", exc)

    def run(self) -> None:
        store = MarketDataStore(self.db_path)
        try:
            store.conn.execute("PRAGMA journal_size_limit=67108864;")
        except sqlite3.Error as exc:
            LOGGER.warning("Could not set journal_size_limit on warm store: %s", exc)

        last_warm = time.monotonic()
        last_hb = 0.0
        last_prune = time.monotonic()
        try:
            while not self.stop_event.is_set():
                t0 = time.monotonic()
                try:
                    prev_writes = self.bus.total_shm_writes
                    self.bus.publish_atomic_shm(self.shm_path)
                    if self.bus.total_shm_writes > prev_writes:
                        self.total_shm_flushes += 1
                except Exception as exc:
                    LOGGER.warning("md-hub shm flush failed: %s", exc, exc_info=True)

                if (t0 - last_warm) >= self.warm_interval_sec:
                    last_warm = t0
                    batch = self.bus.drain_warm_batch(max_items=500)
                    if batch:
                        try:
                            self.total_warm_saved += store.upsert_bbo_ticks(batch)
                        except Exception as exc:
                            LOGGER.warning("md-hub warm SQLite upsert failed: %s", exc)

                if (t0 - last_hb) >= 15.0:
                    last_hb = t0
                    self._send_heartbeat(self.bus.snapshot_dict())

                if self.prune_keep_days > 0 and (t0 - last_prune) >= self.prune_interval_sec:
                    last_prune = t0
                    threading.Thread(target=self._run_prune_async, name="md-hub-pruner", daemon=True).start()

                sleep_s = max(0.005, self.shm_interval_sec - (time.monotonic() - t0))
                self.stop_event.wait(timeout=sleep_s)
        finally:
            batch = self.bus.drain_warm_batch(max_items=2000)
            if batch:
                try:
                    self.total_warm_saved += store.upsert_bbo_ticks(batch)
                except Exception as exc:
                    LOGGER.warning("md-hub final flush failed: %s", exc)
            store.close()
