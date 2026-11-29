"""Zero-dependency pure-stdlib read-only client for GCP Tokyo `md-hub` (Hot /dev/shm + Warm SQLite).

STD-32 / STD-34 / STD-47 compliant:
- Hot path (`get_latest`): reads atomic `/dev/shm/md_hub/latest.json` (<0.5ms, zero disk I/O).
- Warm path (`query_window`): reads SQLite WAL strictly via `file:...?mode=ro` (`uri=True`).
- Fail-Closed: stale, missing, NaN/Inf, non-positive, or crossed quotes are explicitly flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Literal

LOGGER = logging.getLogger("md_hub.client")

MarketType = Literal["spot", "perp"]
FreshStatus = Literal["OK", "STALE", "CROSSED", "MISSING"]

DEFAULT_SHM_PATH = "/dev/shm/md_hub/latest.json"
DEFAULT_DB_PATH = "/mnt/backup_disk/alphaloop_data/market_data.sqlite"


def make_tick_key(venue: str, market_type: str, symbol: str) -> str:
    """Canonical composite key: `<venue>:<market_type>:<SYMBOL>`."""
    return f"{venue.strip().lower()}:{market_type.strip().lower()}:{symbol.strip().upper()}"


@dataclass(frozen=True)
class CanonicalTick:
    venue: str
    market_type: MarketType
    symbol: str
    bid: float
    ask: float
    bid_qty_raw: float
    ask_qty_raw: float
    bid_qty_base: float
    ask_qty_base: float
    bid_usd: float
    ask_usd: float
    ts_event_ms: int
    ts_recv_ms: int
    ts_avail_ms: int
    dq_status: FreshStatus
    provenance: str = "L1_RAW_LIVE"

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_bps(self) -> float:
        m = self.mid
        if not (math.isfinite(m) and m > 0.0):
            return math.inf
        return ((self.ask - self.bid) / m) * 10_000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue": self.venue,
            "market_type": self.market_type,
            "symbol": self.symbol,
            "bid": self.bid,
            "ask": self.ask,
            "bid_qty_raw": self.bid_qty_raw,
            "ask_qty_raw": self.ask_qty_raw,
            "bid_qty_base": self.bid_qty_base,
            "ask_qty_base": self.ask_qty_base,
            "bid_usd": self.bid_usd,
            "ask_usd": self.ask_usd,
            "ts_event_ms": self.ts_event_ms,
            "ts_recv_ms": self.ts_recv_ms,
            "ts_avail_ms": self.ts_avail_ms,
            "dq_status": self.dq_status,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class HubHealth:
    ts_ms: int
    age_ms: int
    venues_online: dict[str, bool]
    reject_counts_1m: dict[str, int]
    tick_count: int
    shm_readable: bool


def _missing_tick(venue: str, market_type: MarketType, symbol: str) -> CanonicalTick:
    return CanonicalTick(
        venue=venue.strip().lower(),
        market_type=market_type,
        symbol=symbol.strip().upper(),
        bid=0.0,
        ask=0.0,
        bid_qty_raw=0.0,
        ask_qty_raw=0.0,
        bid_qty_base=0.0,
        ask_qty_base=0.0,
        bid_usd=0.0,
        ask_usd=0.0,
        ts_event_ms=0,
        ts_recv_ms=0,
        ts_avail_ms=0,
        dq_status="MISSING",
        provenance="L1_RAW_LIVE",
    )


def _is_valid_finite_quote(bid: float, ask: float, bq: float, aq: float) -> bool:
    return (
        math.isfinite(bid)
        and math.isfinite(ask)
        and math.isfinite(bq)
        and math.isfinite(aq)
        and bid > 0.0
        and ask > 0.0
        and bid <= ask
        and bq >= 0.0
        and aq >= 0.0
    )


class MdHubClient:
    """Standard read-only client for `md-hub` hot `/dev/shm` snapshots and warm SQLite WAL."""

    def __init__(
        self,
        shm_path: str | Path = DEFAULT_SHM_PATH,
        db_path: str | Path = DEFAULT_DB_PATH,
    ) -> None:
        self.shm_path = Path(shm_path)
        self.db_path = Path(db_path)

    def _read_shm_payload(self) -> dict[str, Any] | None:
        if not self.shm_path.is_file():
            return None
        try:
            raw = self.shm_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError) as exc:
            LOGGER.warning("md-hub shm read failed (%s): %s", self.shm_path, exc)
            return None
        return data if isinstance(data, dict) else None

    def get_latest(
        self,
        venue: str,
        market_type: MarketType,
        symbol: str,
        max_age_ms: int = 1000,
        now_ms: int | None = None,
    ) -> CanonicalTick:
        """Hot path (<0.5ms): read atomic `/dev/shm` snapshot with strict fail-closed staleness check."""
        payload = self._read_shm_payload()
        if payload is None:
            return _missing_tick(venue, market_type, symbol)
        ticks_map = payload.get("ticks")
        if not isinstance(ticks_map, dict):
            return _missing_tick(venue, market_type, symbol)
        key = make_tick_key(venue, market_type, symbol)
        row = ticks_map.get(key)
        if not isinstance(row, dict):
            return _missing_tick(venue, market_type, symbol)
        try:
            bid = float(row["bid"])
            ask = float(row["ask"])
            bq_raw = float(row.get("bid_qty_raw", row.get("bid_qty_base", 0.0)))
            aq_raw = float(row.get("ask_qty_raw", row.get("ask_qty_base", 0.0)))
            bq_base = float(row.get("bid_qty_base", bq_raw))
            aq_base = float(row.get("ask_qty_base", aq_raw))
            b_usd = float(row.get("bid_usd", bid * bq_base))
            a_usd = float(row.get("ask_usd", ask * aq_base))
            ts_ev = int(row["ts_event_ms"])
            ts_recv = int(row["ts_recv_ms"])
            ts_avail = int(row.get("ts_avail_ms", ts_recv))
        except (KeyError, TypeError, ValueError, OverflowError):
            return _missing_tick(venue, market_type, symbol)

        if not _is_valid_finite_quote(bid, ask, bq_base, aq_base):
            return CanonicalTick(
                venue=venue.strip().lower(),
                market_type=market_type,
                symbol=symbol.strip().upper(),
                bid=bid if math.isfinite(bid) else 0.0,
                ask=ask if math.isfinite(ask) else 0.0,
                bid_qty_raw=0.0,
                ask_qty_raw=0.0,
                bid_qty_base=0.0,
                ask_qty_base=0.0,
                bid_usd=0.0,
                ask_usd=0.0,
                ts_event_ms=ts_ev,
                ts_recv_ms=ts_recv,
                ts_avail_ms=ts_avail,
                dq_status="CROSSED",
                provenance=str(row.get("provenance") or "L1_RAW_LIVE"),
            )

        cur_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        recv_age = cur_ms - ts_recv
        ev_age = cur_ms - ts_ev
        status: FreshStatus = "OK"
        if recv_age > max_age_ms or ev_age > max_age_ms or recv_age < -5000 or ev_age < -5000:
            status = "STALE"

        return CanonicalTick(
            venue=venue.strip().lower(),
            market_type=market_type,
            symbol=symbol.strip().upper(),
            bid=bid,
            ask=ask,
            bid_qty_raw=bq_raw,
            ask_qty_raw=aq_raw,
            bid_qty_base=bq_base,
            ask_qty_base=aq_base,
            bid_usd=b_usd,
            ask_usd=a_usd,
            ts_event_ms=ts_ev,
            ts_recv_ms=ts_recv,
            ts_avail_ms=ts_avail,
            dq_status=status,
            provenance=str(row.get("provenance") or "L1_RAW_LIVE"),
        )

    def get_all_latest(self, max_age_ms: int = 5000, now_ms: int | None = None) -> dict[str, CanonicalTick]:
        """Return all ticks from the hot `/dev/shm` snapshot."""
        payload = self._read_shm_payload()
        if payload is None or not isinstance(payload.get("ticks"), dict):
            return {}
        out: dict[str, CanonicalTick] = {}
        cur_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        for key, row in payload["ticks"].items():
            if not isinstance(row, dict):
                continue
            v = str(row.get("venue") or "").strip().lower()
            mt_raw = str(row.get("market_type") or "perp").strip().lower()
            mt: MarketType = "spot" if mt_raw == "spot" else "perp"
            sym = str(row.get("symbol") or "").strip().upper()
            if v and sym:
                out[key] = self.get_latest(v, mt, sym, max_age_ms=max_age_ms, now_ms=cur_ms)
        return out

    def query_window(
        self,
        venue: str,
        market_type: MarketType,
        symbol: str,
        since_ms: int,
        until_ms: int | None = None,
        limit: int = 50_000,
    ) -> list[CanonicalTick]:
        """Warm path: query SQLite WAL strictly read-only (`mode=ro`) for historical/analysis windows."""
        if not self.db_path.is_file():
            return []
        v_norm = venue.strip().lower()
        sym_norm = symbol.strip().upper()
        db_venue = f"{v_norm}_spot" if (market_type == "spot" and not v_norm.endswith("_spot")) else v_norm
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        conn: sqlite3.Connection | None = None
        rows: list[tuple[Any, ...]] = []
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            if until_ms is not None:
                rows = conn.execute(
                    """
                    SELECT venue, symbol, ts_ms, bid, ask, bid_qty, ask_qty, latency_ms, provenance
                    FROM bbo_ticks
                    WHERE venue IN (?, ?) AND symbol = ? AND ts_ms >= ? AND ts_ms <= ?
                    ORDER BY ts_ms ASC, id ASC
                    LIMIT ?
                    """,
                    (db_venue, v_norm, sym_norm, int(since_ms), int(until_ms), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT venue, symbol, ts_ms, bid, ask, bid_qty, ask_qty, latency_ms, provenance
                    FROM bbo_ticks
                    WHERE venue IN (?, ?) AND symbol = ? AND ts_ms >= ?
                    ORDER BY ts_ms ASC, id ASC
                    LIMIT ?
                    """,
                    (db_venue, v_norm, sym_norm, int(since_ms), int(limit)),
                ).fetchall()
        except (sqlite3.Error, OSError) as exc:
            LOGGER.warning("md-hub warm query failed (%s): %s", self.db_path, exc)
            return []
        finally:
            if conn is not None:
                conn.close()

        out: list[CanonicalTick] = []
        for _v, s, ts_ms, bid, ask, bq, aq, _lat, prov in rows:
            try:
                bf = float(bid)
                af = float(ask)
                bqf = float(bq)
                aqf = float(aq)
                tsi = int(ts_ms)
            except (TypeError, ValueError, OverflowError):
                continue
            if not _is_valid_finite_quote(bf, af, bqf, aqf):
                continue
            out.append(
                CanonicalTick(
                    venue=v_norm,
                    market_type=market_type,
                    symbol=str(s).upper(),
                    bid=bf,
                    ask=af,
                    bid_qty_raw=bqf,
                    ask_qty_raw=aqf,
                    bid_qty_base=bqf,
                    ask_qty_base=aqf,
                    bid_usd=bf * bqf,
                    ask_usd=af * aqf,
                    ts_event_ms=tsi,
                    ts_recv_ms=tsi,
                    ts_avail_ms=tsi,
                    dq_status="OK",
                    provenance=str(prov or "L1_RAW_LIVE"),
                )
            )
        return out

    def get_health(self, now_ms: int | None = None) -> HubHealth:
        """Return hub health, venue connectivity, and 1-minute DQ reject counters."""
        cur_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        payload = self._read_shm_payload()
        if payload is None:
            return HubHealth(
                ts_ms=0,
                age_ms=cur_ms,
                venues_online={},
                reject_counts_1m={},
                tick_count=0,
                shm_readable=False,
            )
        ts_ms = int(payload.get("ts_ms") or 0)
        health = payload.get("health") if isinstance(payload.get("health"), dict) else {}
        venues_raw = health.get("venues_online") if isinstance(health.get("venues_online"), dict) else {}
        rejects_raw = health.get("reject_counts_1m") if isinstance(health.get("reject_counts_1m"), dict) else {}
        ticks_map = payload.get("ticks") if isinstance(payload.get("ticks"), dict) else {}
        return HubHealth(
            ts_ms=ts_ms,
            age_ms=max(0, cur_ms - ts_ms) if ts_ms > 0 else cur_ms,
            venues_online={str(k): bool(v) for k, v in venues_raw.items()},
            reject_counts_1m={str(k): int(v) for k, v in rejects_raw.items()},
            tick_count=len(ticks_map),
            shm_readable=True,
        )
