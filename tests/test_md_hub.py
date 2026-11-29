"""Unit and adversarial tests for `md_hub` and `md_client` (STD-34 / STD-47)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time
import unittest

from alphaloop.core.models import BBOTick
from alphaloop.data.md_client import MdHubClient
from alphaloop.data.md_hub import HotFrameBus, prune_old_bbo_ticks, validate_loopback_url
from alphaloop.data.store import MarketDataStore


class TestMdHubAndClient(unittest.TestCase):
    def test_dq_gate_rejects_nan_crossed_and_non_positive(self) -> None:
        bus = HotFrameBus()
        now_ms = int(time.time() * 1000)

        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=math.nan, ask=90000.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=now_ms))
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=90010.0, ask=90000.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=now_ms))
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=-1.0, ask=90000.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=now_ms))
        self.assertFalse(bus.update(venue="binance", market_type="perp", symbol="BTC", bid=90000.0, ask=90001.0, bid_qty_raw=1.0, ask_qty_raw=1.0, ts_event_ms=0))

        snap = bus.snapshot_dict(now_ms=now_ms)
        self.assertEqual(snap["health"]["tick_count"], 0)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("NAN"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("CROSSED"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("NON_POSITIVE"), 1)
        self.assertEqual(snap["health"]["reject_counts_1m"].get("INVALID_TS"), 1)

    def test_okx_ct_val_conversion_and_atomic_shm_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            shm_path = Path(tmpdir) / "latest.json"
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

            health = client.get_health(now_ms=now_ms)
            self.assertTrue(health.shm_readable)
            self.assertTrue(health.venues_online.get("okx_perp"))
            self.assertEqual(health.tick_count, 1)

            # Incremental dirty-fragment update: second symbol added + first symbol preserved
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
            self.assertEqual(bus.publish_atomic_shm(shm_path, now_ms=now_ms + 100), 2)
            all_ticks = client.get_all_latest(max_age_ms=5000, now_ms=now_ms + 100)
            self.assertEqual(set(all_ticks.keys()), {"okx:perp:BTC", "binance:spot:USDCUSDT"})
            self.assertAlmostEqual(all_ticks["binance:spot:USDCUSDT"].bid, 1.0001)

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
            import sqlite3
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
