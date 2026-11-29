"""Unit and adversarial tests for `md_hub` and `md_client` (STD-34 / STD-47)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

from alphaloop.core.models import BBOTick
from alphaloop.data.md_client import MdHubClient
from alphaloop.data.md_hub import (
    HotFrameBus,
    build_binance_stream_names,
    build_okx_sub_args,
    parse_binance_ws_payload,
    prune_old_bbo_ticks,
    validate_loopback_url,
)
from alphaloop.data.store import MarketDataStore


class TestMdHubAndClient(unittest.TestCase):
    def test_dq_gate_rejects_nan_crossed_non_positive_and_overflow(self) -> None:
        bus = HotFrameBus()
        now_ms = int(time.time() * 1000)

        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=math.nan, ask=90000.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=now_ms))
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=90010.0, ask=90000.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=now_ms))
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=-1.0, ask=90000.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=now_ms))
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=90000.0, ask=90001.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=0))
        # RB-02: finite inputs whose derived product overflows to inf must be rejected fail-closed
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=1e200, ask=1e200, bid_qty_raw=1e200, ask_qty_raw=1e200, ts_event_ms=now_ms))

        snap = bus.snapshot_dict(now_ms=now_ms)
        self.assertEqual(snap["health"]["tick_count"], 0)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("NAN"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("CROSSED"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("NON_POSITIVE"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("INVALID_TS"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("OVERFLOW"), 1)

    def test_okx_ct_val_conversion_and_incremental_dirty_shm_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shm_path = Path(tmpdir) / "latest.json"
            shm_path_2 = Path(tmpdir) / "latest_2.json"
            db_path = Path(tmpdir) / "market_data.sqlite"
            bus = HotFrameBus()
            bus.set_venue_online("okx_perp", True)
            bus.set_venue_online("binance_perp", True)
            now_ms = int(time.time() * 1000)

            ok = bus.update(
                venue="okx",
                market_type="perp",
                symbol="BTC",
                bid=100_000.0,
                ask=100_001.0,
                bid_qty_raw=50.0,   # 50 contracts * 0.01 = 0.5 BTC = $50,000
                ask_qty_raw=100.0,  # 100 contracts * 0.01 = 1.0 BTC = $100,001
                ts_event_ms=now_ms - 10,
                ts_recv_ms=now_ms - 5,
                ct_val=0.01,
            )
            self.assertTrue(ok)
            self.assertEqual(bus.publish_atomic_shm(shm_path, now_ms=now_ms), 1)
            writes_after_first = bus.total_shm_writes

            # Quiet skip within <0.5s (no dirty ticks, no health change, now_ms=None)
            self.assertEqual(bus.publish_atomic_shm(shm_path), 1)
            self.assertEqual(bus.total_shm_writes, writes_after_first)

            # Force=True bypasses quiet skip
            self.assertEqual(bus.publish_atomic_shm(shm_path, force=True), 1)
            self.assertEqual(bus.total_shm_writes, writes_after_first + 1)

            # Second distinct shm_path must be created even within 0.5s
            self.assertEqual(bus.publish_atomic_shm(shm_path_2), 1)
            self.assertTrue(shm_path_2.is_file())

            client = MdHubClient(shm_path=shm_path, db_path=db_path)
            t = client.get_latest("okx", "perp", "BTC", max_age_ms=1000, now_ms=now_ms)
            self.assertEqual(t.dq_status, "OK")
            self.assertAlmostEqual(t.bid_qty_raw, 50.0)
            self.assertAlmostEqual(t.bid_qty_base, 0.5)
            self.assertAlmostEqual(t.bid_usd, 50_000.0)
            self.assertAlmostEqual(t.ask_usd, 100_001.0)

            # Fail-closed STALE when age exceeds max_age_ms
            stale = client.get_latest("okx", "perp", "BTC", max_age_ms=1000, now_ms=now_ms + 5000)
            self.assertEqual(stale.dq_status, "STALE")

            # Missing symbol returns MISSING
            miss = client.get_latest("binance", "perp", "DOGE", max_age_ms=1000, now_ms=now_ms)
            self.assertEqual(miss.dq_status, "MISSING")

            # Incremental dirty-fragment: add second symbol + overwrite existing first symbol cleanly
            self.assertTrue(
                bus.update(
                    venue="binance",
                    market_type="spot",
                    symbol="USDCUSDT",
                    bid=1.0001,
                    ask=1.0002,
                    bid_qty_raw=1000.0,
                    ask_qty_raw=1000.0,
                    ts_event_ms=now_ms,
                    ts_recv_ms=now_ms,
                )
            )
            self.assertTrue(
                bus.update(
                    venue="okx",
                    market_type="perp",
                    symbol="BTC",
                    bid=100_500.0,
                    ask=100_501.0,
                    bid_qty_raw=60.0,
                    ask_qty_raw=60.0,
                    ts_event_ms=now_ms + 20,
                    ts_recv_ms=now_ms + 20,
                    ct_val=0.01,
                )
            )
            self.assertEqual(bus.publish_atomic_shm(shm_path, now_ms=now_ms + 100), 2)
            all_ticks = client.get_all_latest(max_age_ms=5000, now_ms=now_ms + 100)
            self.assertEqual(set(all_ticks.keys()), {"okx:perp:BTC", "binance:spot:USDCUSDT"})
            self.assertAlmostEqual(all_ticks["okx:perp:BTC"].bid, 100_500.0)
            self.assertAlmostEqual(all_ticks["binance:spot:USDCUSDT"].bid, 1.0001)

    def test_rb01_concurrent_publish_and_rb02_exception_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shm_path = Path(tmpdir) / "latest.json"
            bus = HotFrameBus()
            now_ms = int(time.time() * 1000)
            bus.update(
                venue="binance",
                market_type="perp",
                symbol="BTC",
                bid=90_000.0,
                ask=90_001.0,
                bid_qty_raw=2.0,
                ask_qty_raw=2.0,
                ts_event_ms=now_ms,
                ts_recv_ms=now_ms,
            )
            bus.publish_atomic_shm(shm_path, force=True)

            # RB-01: concurrent publish stress must produce 0 errors and valid JSON
            errors: list[Exception] = []

            def _worker(offset: float) -> None:
                try:
                    for i in range(40):
                        bus.update(
                            venue="binance",
                            market_type="perp",
                            symbol="BTC",
                            bid=90_000.0 + offset + i,
                            ask=90_001.0 + offset + i,
                            bid_qty_raw=1.0,
                            ask_qty_raw=1.0,
                            ts_event_ms=now_ms + i,
                            ts_recv_ms=now_ms + i,
                        )
                        bus.publish_atomic_shm(shm_path, force=True)
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            t1 = threading.Thread(target=_worker, args=(0.0,))
            t2 = threading.Thread(target=_worker, args=(500.0,))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(errors, [])

            # RB-02: simulated write failure must restore dirty keys and retry immediately (no 500ms skip)
            bus.update(
                venue="binance",
                market_type="perp",
                symbol="BTC",
                bid=99_999.0,
                ask=100_000.0,
                bid_qty_raw=1.0,
                ask_qty_raw=1.0,
                ts_event_ms=now_ms + 100,
                ts_recv_ms=now_ms + 100,
            )
            with mock.patch.object(Path, "write_bytes", side_effect=OSError("ENOSPC")):
                with self.assertRaises(OSError):
                    bus.publish_atomic_shm(shm_path)

            # Recovery flush without force=True must NOT skip and must persist 99_999.0
            bus.publish_atomic_shm(shm_path)
            reloaded = json.loads(shm_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(reloaded["ticks"]["binance:perp:BTC"]["bid"], 99_999.0)

    def test_rb03_ws_stream_routing_and_malformed_depth_parsers(self) -> None:
        # OKX routing: BTC -> bbo-tbt, alts -> books5
        okx_args = build_okx_sub_args({"BTC-USDT-SWAP": "BTC", "ETH-USDT-SWAP": "ETH"})
        self.assertEqual(
            okx_args,
            [
                {"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"},
                {"channel": "books5", "instId": "ETH-USDT-SWAP"},
            ],
        )

        # Binance routing: perp & spot BTC -> @depth5@100ms, spot usdcusdt -> @bookTicker
        self.assertEqual(
            build_binance_stream_names("perp", {"btcusdt": "BTC", "ethusdt": "ETH"}),
            ["btcusdt@depth5@100ms", "ethusdt@depth5@100ms"],
        )
        self.assertEqual(
            build_binance_stream_names("spot", {"btcusdt": "BTC", "usdcusdt": "USDCUSDT"}),
            ["btcusdt@depth5@100ms", "usdcusdt@bookTicker"],
        )

        smap = {"btcusdt": "BTC", "usdcusdt": "USDCUSDT"}
        recv_ms = 1_795_970_000_000

        # 1. Futures @depth5@100ms (`b`/`a` lists + `E`)
        p_fut = parse_binance_ws_payload(
            {"stream": "btcusdt@depth5@100ms", "data": {"s": "BTCUSDT", "E": recv_ms - 10, "b": [["60000.1", "2.5"]], "a": [["60000.2", "1.5"]]}},
            smap,
            recv_ms,
        )
        self.assertEqual(p_fut, ("BTC", 60000.1, 2.5, 60000.2, 1.5, recv_ms - 10))

        # 2. Spot @depth5@100ms (`bids`/`asks` lists, NO `s`, NO `E`/`T` -> stream tag + recv_ms fallback)
        p_spot = parse_binance_ws_payload(
            {"stream": "btcusdt@depth5@100ms", "data": {"lastUpdateId": 123, "bids": [["60010.0", "1.1"]], "asks": [["60010.5", "0.9"]]}},
            smap,
            recv_ms,
        )
        self.assertEqual(p_spot, ("BTC", 60010.0, 1.1, 60010.5, 0.9, recv_ms))

        # 3. Spot @bookTicker (`b`/`B`/`a`/`A`)
        p_bt = parse_binance_ws_payload(
            {"stream": "usdcusdt@bookTicker", "data": {"s": "USDCUSDT", "b": "1.0001", "B": "5000", "a": "1.0002", "A": "4000"}},
            smap,
            recv_ms,
        )
        self.assertEqual(p_bt, ("USDCUSDT", 1.0001, 5000.0, 1.0002, 4000.0, recv_ms))

        # 4. Literal E=0 must NOT be masked as recv_ms (must stay 0 so HotFrameBus rejects INVALID_TS)
        p_zero_ts = parse_binance_ws_payload(
            {"stream": "btcusdt@depth5@100ms", "data": {"s": "BTCUSDT", "E": 0, "b": [["60000", "1"]], "a": [["60001", "1"]]}},
            smap,
            recv_ms,
        )
        self.assertIsNotNone(p_zero_ts)
        self.assertEqual(p_zero_ts[5], 0)

        # 5. Malformed truncated depth tuples & empty sides must return None (NEVER raise IndexError)
        self.assertIsNone(parse_binance_ws_payload({"stream": "btcusdt@depth5@100ms", "data": {"bids": [["60000.0"]], "asks": [["60001.0", "1"]]}}, smap, recv_ms))
        self.assertIsNone(parse_binance_ws_payload({"stream": "btcusdt@depth5@100ms", "data": {"s": "BTCUSDT", "b": [[]], "a": [["60001.0", "1"]]}}, smap, recv_ms))
        self.assertIsNone(parse_binance_ws_payload({"stream": "btcusdt@depth5@100ms", "data": {"s": "BTCUSDT", "b": [], "a": [["60001.0", "1"]]}}, smap, recv_ms))

    def test_warm_query_and_batched_7d_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "market_data.sqlite"
            store = MarketDataStore(db_path)
            now_ms = int(time.time() * 1000)
            old_ms = now_ms - 10 * 86_400_000
            recent_ms = now_ms - 60_000

            store.upsert_bbo_ticks([
                BBOTick("okx", "BTC", old_ms, 95000.0, 95001.0, 10.0, 10.0, 5.0, "REAL_HISTORY"),
                BBOTick("okx", "BTC", old_ms + 1000, 95002.0, 95003.0, 10.0, 10.0, 5.0, "REAL_HISTORY"),
                BBOTick("okx", "BTC", recent_ms, 100000.0, 100001.0, 20.0, 20.0, 4.0, "REAL_HISTORY"),
            ])
            store.close()

            deleted = prune_old_bbo_ticks(db_path, keep_days=7.0, batch_size=1, now_ms=now_ms)
            self.assertEqual(deleted, 2)

            # DEF-05: verify prune query uses idx_bbo_ts covering index (no full-table SCAN bbo_ticks)
            con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)
            try:
                plan = " ".join(
                    str(r) for r in con.execute(
                        "EXPLAIN QUERY PLAN SELECT id FROM bbo_ticks WHERE ts_ms < ? ORDER BY ts_ms ASC, id ASC LIMIT ?",
                        (now_ms, 100),
                    ).fetchall()
                )
            finally:
                con.close()
            self.assertIn("idx_bbo_ts", plan)
            self.assertNotIn("SCAN bbo_ticks", plan)

            # DEF-04: verify warm SQLite path applies OKX BTC ctVal=0.01 matching hot path
            client = MdHubClient(shm_path=Path(tmpdir) / "missing.json", db_path=db_path)
            rows = client.query_window("okx", "perp", "BTC", since_ms=old_ms - 1000)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].ts_event_ms, recent_ms)
            self.assertAlmostEqual(rows[0].bid_qty_raw, 20.0)
            self.assertAlmostEqual(rows[0].bid_qty_base, 0.2)
            self.assertAlmostEqual(rows[0].bid_usd, 20_000.0)

    def test_watchdog_loopback_guard(self) -> None:
        self.assertEqual(validate_loopback_url("http://127.0.0.1:8794/api/v1/heartbeat"), "http://127.0.0.1:8794/api/v1/heartbeat")
        with self.assertRaises(ValueError):
            validate_loopback_url("http://10.100.0.4:8793/api/v1/heartbeat")
        with self.assertRaises(ValueError):
            validate_loopback_url("https://127.0.0.1:8794/api/v1/heartbeat")


if __name__ == "__main__":
    unittest.main()
