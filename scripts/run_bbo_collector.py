#!/usr/bin/env python3
"""Unified GCP Tokyo CEX Market Data Hub (`alphaloop-bbo` -> `md-hub`, STD-32/34/40/47).

Streams real-time public WebSocket BBO from Binance (UM Perp `@depth5@100ms` + Spot `USDCUSDT`/`BTCUSDT`)
and OKX (SWAP `bbo-tbt` BTC + `books5` 100ms alts with live `ctVal` conversion) plus 20s REST BBO/Funding/1h Candles
from Gate/Hyperliquid/Lighter into:
1. Hot layer: atomic `/dev/shm/md_hub/latest.json` (100ms incremental dirty-fragment refresh, <0.5ms read, zero disk I/O).
2. Warm layer: backward-compatible SQLite WAL (`bbo_ticks`, `funding_rates`, `candles_1h`, 500ms batch drain)
   with 7-day indexed async rolling pruning (`idx_bbo_ts`) and 64MB WAL cap.

Use `--duration-minutes 0` for always-on systemd execution with graceful SIGINT/SIGTERM stop.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphaloop.core.models import FundingRateBar, PriceBar
from alphaloop.data.bbo_collector import DEFAULT_BBO_SYMBOLS, MultiVenueBBOCollector
from alphaloop.data.collectors import GateCollector, HyperliquidCollector, LighterCollector
from alphaloop.data.md_client import DEFAULT_SHM_PATH
from alphaloop.data.md_hub import (
    BinanceBboWsWorker,
    HotFrameBus,
    HotShmPublisher,
    OkxBboWsWorker,
)
from alphaloop.data.store import MarketDataStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bbo-collector")


def _sync_recent_realized_funding(
    symbols: list[str],
    hl: HyperliquidCollector,
    lt: LighterCollector,
    gate: GateCollector,
) -> list[FundingRateBar]:
    """Sync strictly realized funding settlements (last 2 days) across HL, Lighter, and Gate."""
    bars: list[FundingRateBar] = []
    for sym in symbols:
        try:
            bars.extend(hl.fetch_funding_history(sym, days=2))
        except Exception as exc:
            logger.warning("Recent funding HL skip %s: %s", sym, exc)
        try:
            bars.extend(lt.fetch_funding_history(sym, days=2))
        except Exception as exc:
            logger.warning("Recent funding Lighter skip %s: %s", sym, exc)
        try:
            bars.extend(gate.fetch_funding_history(sym, days=2))
        except Exception as exc:
            logger.warning("Recent funding Gate skip %s: %s", sym, exc)
    return bars


def _sync_recent_candles_1h(
    symbols: list[str],
    hl: HyperliquidCollector,
    gate: GateCollector,
    days: int = 2,
) -> list[PriceBar]:
    """Sync recent 1h OHLCV candles across HL & Gate so ShadowParityAuditor has continuous bars."""
    candles: list[PriceBar] = []
    for sym in symbols:
        try:
            candles.extend(hl.fetch_candles_1h(sym, days=days))
        except Exception as exc:
            logger.warning("Recent 1h candle HL skip %s: %s", sym, exc)
        try:
            candles.extend(gate.fetch_candles_1h(sym, days=days))
        except Exception as exc:
            logger.warning("Recent 1h candle Gate skip %s: %s", sym, exc)
    return candles


class PeriodicSyncWorker(threading.Thread):
    """Runs slow funding/1h-candle REST syncs off the BBO capture loop on its own DB connection."""

    def __init__(
        self,
        db_path: str | Path,
        symbols: list[str],
        with_funding: bool,
        with_candles: bool,
        interval_sec: float,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="periodic-sync", daemon=True)
        self.db_path = Path(db_path)
        self.symbols = symbols
        self.with_funding = with_funding
        self.with_candles = with_candles
        self.interval_sec = interval_sec
        self.stop_event = stop_event
        self.total_funding_saved = 0
        self.total_candles_saved = 0

    def run(self) -> None:
        store = MarketDataStore(self.db_path)
        hl = HyperliquidCollector()
        lt = LighterCollector() if self.with_funding else None
        gate = GateCollector()
        rounds = 0
        try:
            while not self.stop_event.is_set():
                rounds += 1
                if self.with_funding and lt is not None and (rounds == 1 or rounds % 30 == 0):
                    try:
                        fbars = _sync_recent_realized_funding(self.symbols, hl, lt, gate)
                        if fbars:
                            self.total_funding_saved += store.upsert_funding(fbars)
                    except Exception as exc:
                        logger.warning("Periodic funding sync failed: %s", exc)
                if self.with_candles and (rounds == 1 or rounds % 60 == 0):
                    try:
                        cbars = _sync_recent_candles_1h(self.symbols, hl, gate, days=25 if rounds == 1 else 2)
                        if cbars:
                            self.total_candles_saved += store.upsert_candles(cbars)
                    except Exception as exc:
                        logger.warning("Periodic 1h candles sync failed: %s", exc)
                slept = 0.0
                while slept < self.interval_sec and not self.stop_event.is_set():
                    step = min(1.0, self.interval_sec - slept)
                    time.sleep(step)
                    slept += step
        finally:
            store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="AlphaLoop Unified CEX Market Data Hub (`md-hub`)")
    parser.add_argument("--db", default=str(ROOT / "data" / "market_data.sqlite"))
    parser.add_argument("--shm-path", default=DEFAULT_SHM_PATH, help="Atomic /dev/shm hot snapshot JSON path")
    parser.add_argument("--symbols", default=",".join(DEFAULT_BBO_SYMBOLS))
    parser.add_argument("--interval-sec", type=float, default=20.0)
    parser.add_argument("--duration-minutes", type=float, default=45.0, help="0 = run forever until SIGINT/SIGTERM")
    parser.add_argument("--with-live-funding", action="store_true", help="Sync realized HL/Lighter/Gate funding")
    parser.add_argument("--with-live-candles", action="store_true", help="Sync recent 1h HL/Gate candles")
    parser.add_argument("--no-binance-ws", action="store_true", help="Disable Binance UM Perp + Spot WS worker")
    parser.add_argument("--prune-keep-days", type=float, default=7.0, help="Rolling retention days for bbo_ticks")
    parser.add_argument("--watchdog-url", default="http://127.0.0.1:8794/api/v1/heartbeat")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    store = MarketDataStore(args.db)
    collector = MultiVenueBBOCollector(symbols=symbols)
    bus = HotFrameBus()

    stop_event = threading.Event()

    def _on_sig(signum: int, _frame: Any) -> None:
        logger.info("md-hub received signal %s; shutting down cleanly...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    publisher = HotShmPublisher(
        bus=bus,
        db_path=args.db,
        shm_path=args.shm_path,
        stop_event=stop_event,
        prune_keep_days=float(args.prune_keep_days),
        watchdog_url=args.watchdog_url if args.watchdog_url else None,
    )
    publisher.start()

    okx_ws_worker = OkxBboWsWorker(bus=bus, symbols=symbols, stop_event=stop_event)
    okx_ws_worker.start()

    bn_ws_worker: BinanceBboWsWorker | None = None
    if not args.no_binance_ws:
        bn_ws_worker = BinanceBboWsWorker(bus=bus, perp_symbols=symbols, stop_event=stop_event)
        bn_ws_worker.start()

    sync_worker: PeriodicSyncWorker | None = None
    if args.with_live_funding or args.with_live_candles:
        sync_worker = PeriodicSyncWorker(
            db_path=args.db,
            symbols=symbols,
            with_funding=args.with_live_funding,
            with_candles=args.with_live_candles,
            interval_sec=args.interval_sec,
            stop_event=stop_event,
        )
        sync_worker.start()

    infinite = float(args.duration_minutes) <= 0.0
    deadline = None if infinite else (time.monotonic() + max(0.2, args.duration_minutes) * 60.0)
    rounds = 0
    total_saved = 0
    try:
        while not stop_event.is_set():
            t0 = time.monotonic()
            ticks, errs = collector.capture_round()
            # Push REST venues (gate/hyperliquid/lighter) into hot bus too; keep OKX sourced by WS
            for t in ticks:
                v_low = t.venue.strip().lower()
                if v_low != "okx":
                    bus.set_venue_online(f"{v_low}_perp", True)
                    bus.update(
                        venue=v_low,
                        market_type="perp",
                        symbol=t.symbol,
                        bid=t.bid,
                        ask=t.ask,
                        bid_qty_raw=t.bid_qty,
                        ask_qty_raw=t.ask_qty,
                        ts_event_ms=t.ts_ms,
                        enqueue_warm=False,  # written directly below
                    )
            non_okx_ticks = [t for t in ticks if t.venue.strip().lower() != "okx"]
            saved = store.upsert_bbo_ticks(non_okx_ticks)
            rounds += 1
            total_saved += saved

            if rounds == 1 or rounds % 5 == 0:
                f_saved = sync_worker.total_funding_saved if sync_worker else 0
                c_saved = sync_worker.total_candles_saved if sync_worker else 0
                bn_p = bn_ws_worker.total_perp_frames if bn_ws_worker else 0
                bn_s = bn_ws_worker.total_spot_frames if bn_ws_worker else 0
                logger.info(
                    "Round #%d rest_saved=%d okx_ws=%d bn_perp_ws=%d bn_spot_ws=%d warm_ws=%d shm_flushes=%d funding=%d candles=%d errors=%s",
                    rounds,
                    saved,
                    okx_ws_worker.total_frames,
                    bn_p,
                    bn_s,
                    publisher.total_warm_saved,
                    publisher.total_shm_flushes,
                    f_saved,
                    c_saved,
                    errs or "none",
                )
            if deadline is not None and time.monotonic() >= deadline:
                break
            sleep_s = max(1.0, args.interval_sec - (time.monotonic() - t0))
            if deadline is not None and time.monotonic() + sleep_s > deadline:
                break
            slept = 0.0
            while slept < sleep_s and not stop_event.is_set():
                step = min(1.0, sleep_s - slept)
                time.sleep(step)
                slept += step
    finally:
        stop_event.set()
        okx_ws_worker.join(timeout=5.0)
        if bn_ws_worker is not None:
            bn_ws_worker.join(timeout=5.0)
        publisher.join(timeout=5.0)
        if sync_worker is not None:
            sync_worker.join(timeout=5.0)
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
