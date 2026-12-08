from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.replay_harness import generate_replay_log, run_replay_check


class TestReplayHarness(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_generated_log_is_deterministic_and_arrival_ordered(self) -> None:
        first = generate_replay_log(120)
        second = generate_replay_log(120)
        self.assertEqual(first, second)
        visibility = [ev.visibility_ts for ev in first]
        self.assertEqual(visibility, sorted(visibility))
        kinds = {ev.kind for ev in first}
        self.assertEqual(kinds, {"telemetry", "assay"})

    def test_shuffled_replay_matches_per_record_recompute_within_budget(self) -> None:
        report = run_replay_check(self.data_dir, items=120, seed=7)
        self.assertEqual(report["errors"], [])
        self.assertTrue(report["ok"])
        self.assertTrue(report["within_time_budget"])
        self.assertTrue(report["within_memory_budget"])
        self.assertEqual(report["items"], 120)
        self.assertGreater(report["event_count"], 120)
        # The replay must be strictly cheaper than the naive per-record recompute.
        self.assertLess(
            report["replay"]["evaluations"], report["recompute"]["evaluations"]
        )
        self.assertLessEqual(
            report["replay"]["peak_memory_kb"], report["recompute"]["peak_memory_kb"]
        )
        self.assertLessEqual(
            report["replay"]["wall_seconds"], report["recompute"]["wall_seconds"]
        )

    def test_replay_check_is_seed_robust(self) -> None:
        for seed in (1, 99):
            report = run_replay_check(self.data_dir / f"seed{seed}", items=90, seed=seed)
            self.assertTrue(report["ok"], msg=f"seed {seed}: {report['errors']}")


if __name__ == "__main__":
    unittest.main()
