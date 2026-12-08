from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.coordinator import load_default_policy
from granary_spoil_stat.granary_version_wal import GranaryVersionWal
from granary_spoil_stat.storage_drift_monitor import (
    DriftLevel,
    DriftObservation,
    StorageDriftMonitor,
)


class TestStorageDriftMonitor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wal = GranaryVersionWal(Path(self._tmp.name) / "drift.sqlite3")
        self.base_params = load_default_policy()
        self.wal.bootstrap_policy(self.base_params)
        self.monitor = StorageDriftMonitor(self.wal)

    def tearDown(self) -> None:
        self.wal.close()
        self._tmp.cleanup()

    def test_empty_and_sparse_buckets_avoid_log_zero_errors(self) -> None:
        base_ts = 1_760_000_000.0
        # Empty window returns INSUFFICIENT_DATA cleanly
        empty = self.monitor.evaluate_drift("wheat", as_of_ts=base_ts)
        self.assertEqual(empty.level, DriftLevel.INSUFFICIENT_DATA)
        self.assertEqual(empty.histogram_divergence, 0.0)

        # Reference concentrated tightly near 0.0, current split far apart leaving many empty histogram buckets
        for i in range(15):
            self.monitor.record_observation(
                DriftObservation("BIN-W", "wheat", base_ts - 5000 + i * 10, 0.05 * (i % 3), 0.1, 0.1, 0.1),
                as_reference=True,
            )
            self.monitor.record_observation(
                DriftObservation("BIN-W", "wheat", base_ts + i * 10, 3.8 + 0.05 * (i % 3), 3.5, 3.5, 3.5),
                as_reference=False,
            )
        rep = self.monitor.evaluate_drift("wheat", as_of_ts=base_ts + 1000)
        self.assertEqual(rep.level, DriftLevel.CRITICAL)
        self.assertGreater(rep.empty_bucket_count, 0)
        self.assertTrue(math.isfinite(rep.histogram_divergence))
        self.assertGreater(rep.histogram_divergence, 0.28)

    def test_degenerate_all_negative_and_all_positive_windows(self) -> None:
        base_ts = 1_760_050_000.0
        for i in range(16):
            score = -0.3 + (i % 4) * 0.2
            self.monitor.record_observation(
                DriftObservation("BIN-C", "corn", base_ts - 4000 + i * 10, score, score, score, score, spoilage_label=(i % 4 == 0)),
                as_reference=True,
            )
            # All-negative current window with identical feature distribution
            self.monitor.record_observation(
                DriftObservation("BIN-C", "corn", base_ts + i * 10, score, score, score, score, spoilage_label=False),
                as_reference=False,
            )
        neg_rep = self.monitor.evaluate_drift("corn", as_of_ts=base_ts + 500)
        self.assertEqual(neg_rep.level, DriftLevel.DEGENERATE_SINGLE_CLASS)
        self.assertEqual(neg_rep.positive_rate_cur, 0.0)
        self.assertTrue(any("all_negative" in r for r in neg_rep.reasons))

        # Now replace with all-positive window
        self.monitor.invalidate_and_reset_window("corn")
        for i in range(16):
            score = -0.3 + (i % 4) * 0.2
            self.monitor.record_observation(
                DriftObservation("BIN-C", "corn", base_ts + i * 10, score, score, score, score, spoilage_label=True),
                as_reference=False,
            )
        pos_rep = self.monitor.evaluate_drift("corn", as_of_ts=base_ts + 500)
        self.assertEqual(pos_rep.level, DriftLevel.DEGENERATE_SINGLE_CLASS)
        self.assertEqual(pos_rep.positive_rate_cur, 1.0)
        self.assertTrue(any("all_positive" in r for r in pos_rep.reasons))

    def test_stable_seasonal_window_and_causal_cutoff(self) -> None:
        base_ts = 1_760_100_000.0
        for i in range(20):
            score = -0.4 + (i % 5) * 0.2
            self.monitor.record_observation(
                DriftObservation("BIN-R", "paddy_rice", base_ts - 86400 + i * 60, score, score, score, score),
                as_reference=True,
            )
            self.monitor.record_observation(
                DriftObservation("BIN-R", "paddy_rice", base_ts + i * 60, score + 0.02, score, score, score),
                as_reference=False,
            )
        # Future severe spike beyond as_of_ts must NOT affect report at base_ts + 2000
        for i in range(20):
            self.monitor.record_observation(
                DriftObservation("BIN-R", "paddy_rice", base_ts + 50000 + i * 60, 8.0, 8.0, 8.0, 8.0),
                as_reference=False,
            )
        rep = self.monitor.evaluate_drift("paddy_rice", as_of_ts=base_ts + 2000)
        self.assertEqual(rep.level, DriftLevel.STABLE)
        self.assertEqual(rep.cur_count, 20)

    def test_constant_reference_spread_guard(self) -> None:
        base_ts = 1_760_200_000.0
        for i in range(14):
            self.monitor.record_observation(
                DriftObservation("BIN-Z", "soybean", base_ts - 1000 + i, 1.0, 1.0, 1.0, 1.0),
                as_reference=True,
            )
            self.monitor.record_observation(
                DriftObservation("BIN-Z", "soybean", base_ts + i, 1.0, 1.0, 1.0, 1.0),
                as_reference=False,
            )
        rep = self.monitor.evaluate_drift("soybean", as_of_ts=base_ts + 100)
        self.assertEqual(rep.level, DriftLevel.STABLE)
        self.assertEqual(rep.mean_shift, 0.0)
        self.assertEqual(rep.variance_ratio, 1.0)

    def test_batch_vs_streaming_ingestion_produces_identical_drift_report(self) -> None:
        base_ts = 1_760_300_000.0
        refs = [
            DriftObservation("BIN-B", "wheat", base_ts - 5000 + i * 30, (i % 7) * 0.25 - 0.5, 0.0, 0.0, 0.0)
            for i in range(18)
        ]
        curs = [
            DriftObservation("BIN-B", "wheat", base_ts + i * 30, (i % 7) * 0.25 + 0.65, 0.0, 0.0, 0.0)
            for i in range(18)
        ]
        m_stream = StorageDriftMonitor(self.wal)
        for r in refs:
            m_stream.record_observation(r, as_reference=True)
        for c in curs:
            m_stream.record_observation(c, as_reference=False)

        m_batch = StorageDriftMonitor(self.wal)
        m_batch.record_batch(reversed(refs), as_reference=True)
        m_batch.record_batch(reversed(curs), as_reference=False)

        rs = m_stream.evaluate_drift("wheat", as_of_ts=base_ts + 2000)
        rb = m_batch.evaluate_drift("wheat", as_of_ts=base_ts + 2000)
        self.assertAlmostEqual(rs.mean_shift, rb.mean_shift, places=9)
        self.assertAlmostEqual(rs.variance_ratio, rb.variance_ratio, places=9)
        self.assertAlmostEqual(rs.histogram_divergence, rb.histogram_divergence, places=9)
        self.assertEqual(rs.level, rb.level)

    def test_policy_epoch_bump_invalidates_cached_drift_reports(self) -> None:
        base_ts = 1_760_400_000.0
        for i in range(15):
            self.monitor.record_observation(
                DriftObservation("BIN-P", "wheat", base_ts - 2000 + i, 0.1 * (i % 3), 0.0, 0.0, 0.0),
                as_reference=True,
            )
            self.monitor.record_observation(
                DriftObservation("BIN-P", "wheat", base_ts + i, 0.1 * (i % 3) + 0.35, 0.0, 0.0, 0.0),
                as_reference=False,
            )
        rep1 = self.monitor.evaluate_drift("wheat", as_of_ts=base_ts + 100)
        inv1 = self.monitor.cache_invalidations
        self.monitor.evaluate_drift("wheat", as_of_ts=base_ts + 100)
        self.assertEqual(self.monitor.cache_invalidations, inv1)

        v2 = copy.deepcopy(self.base_params)
        v2["drift"]["warn_mean_shift"] = 0.25
        v2["drift"]["critical_mean_shift"] = 0.50
        self.wal.publish_policy(v2, "v2-strict-drift", expected_version=1)

        rep2 = self.monitor.evaluate_drift("wheat", as_of_ts=base_ts + 100)
        self.assertEqual(self.monitor.cache_invalidations, inv1 + 1)
        self.assertEqual(rep2.policy_version, 2)
        self.assertNotEqual(rep1.state_epoch, rep2.state_epoch)


if __name__ == "__main__":
    unittest.main()
