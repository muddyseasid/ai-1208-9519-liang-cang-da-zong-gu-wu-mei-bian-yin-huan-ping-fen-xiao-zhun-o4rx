from __future__ import annotations

import math
import random
import unittest

from granary_spoil_stat.granary_moment_tracker import (
    GranaryMomentTracker,
    MomentTrackerError,
    RunningBivariateMoments,
    RunningScalarMoments,
)


class TestGranaryMomentTracker(unittest.TestCase):
    def test_large_offset_variance_avoids_cancellation(self) -> None:
        base = 1e9
        offsets = [1.0, 2.0, 3.0, 4.0, 5.0]
        values = [base + d for d in offsets]
        acc = RunningScalarMoments()
        acc.update_many(values)
        self.assertAlmostEqual(acc.mean, base + 3.0, places=6)
        self.assertAlmostEqual(acc.variance(ddof=0), 2.0, places=9)
        self.assertAlmostEqual(acc.variance(ddof=1), 2.5, places=9)

    def test_constant_channel_zero_variance_safe_z_and_correlation(self) -> None:
        acc = RunningScalarMoments()
        acc.update_many([18.5] * 20)
        self.assertTrue(acc.is_constant)
        self.assertEqual(acc.variance(), 0.0)
        self.assertEqual(acc.std(), 0.0)
        z_same, is_const = acc.safe_z_score(18.5)
        self.assertTrue(is_const)
        self.assertEqual(z_same, 0.0)
        z_jump, is_const_jump = acc.safe_z_score(25.0)
        self.assertTrue(is_const_jump)
        self.assertTrue(math.isfinite(z_jump) and z_jump > 0.0)

        biv = RunningBivariateMoments()
        for idx in range(10):
            biv.update(18.5, 12.0 + idx * 0.2)
        snap = biv.snapshot()
        self.assertTrue(snap.degenerate)
        self.assertEqual(snap.correlation, 0.0)

    def test_permutation_invariance_under_large_offset(self) -> None:
        rng = random.Random(101)
        base = 1e9
        data = [base + rng.gauss(0.0, 3.5) for _ in range(60)]
        ref = RunningScalarMoments()
        ref.update_many(data)

        for _ in range(5):
            perm = list(data)
            rng.shuffle(perm)
            cand = RunningScalarMoments()
            cand.update_many(perm)
            self.assertAlmostEqual(ref.mean, cand.mean, places=6)
            self.assertAlmostEqual(ref.variance(ddof=1), cand.variance(ddof=1), places=6)

    def test_arbitrary_chunk_merge_equals_streaming_single_pass(self) -> None:
        rng = random.Random(202)
        rows = [
            (18.0 + rng.gauss(0.0, 2.5), 12.8 + rng.gauss(0.0, 0.8), 650.0 + rng.gauss(0.0, 110.0))
            for _ in range(55)
        ]
        stream = GranaryMomentTracker()
        for t, m, c in rows:
            stream.update_reading("BIN-M1", t, m, c)

        chunks: list[GranaryMomentTracker] = []
        idx = 0
        sizes = [1, 3, 7, 2, 11, 5, 13, 4, 9]
        for sz in sizes:
            if idx >= len(rows):
                break
            part = GranaryMomentTracker()
            for t, m, c in rows[idx : idx + sz]:
                part.update_reading("BIN-M1", t, m, c)
            chunks.append(part)
            idx += sz

        merged = GranaryMomentTracker.merge_partitions(chunks)
        s_snap = stream.snapshot_bin("BIN-M1", ddof=1)
        m_snap = merged.snapshot_bin("BIN-M1", ddof=1)
        self.assertEqual(s_snap.temp.count, m_snap.temp.count)
        self.assertAlmostEqual(s_snap.temp.mean, m_snap.temp.mean, places=9)
        self.assertAlmostEqual(s_snap.temp.variance, m_snap.temp.variance, places=9)
        self.assertAlmostEqual(s_snap.moisture.variance, m_snap.moisture.variance, places=9)
        self.assertAlmostEqual(s_snap.co2.variance, m_snap.co2.variance, places=7)
        self.assertAlmostEqual(s_snap.temp_moisture.covariance, m_snap.temp_moisture.covariance, places=9)
        self.assertAlmostEqual(s_snap.temp_co2.correlation, m_snap.temp_co2.correlation, places=9)

    def test_bivariate_parallel_combine_preserves_covariance(self) -> None:
        xs = [1e8 + i * 1.5 for i in range(24)]
        ys = [2e8 + i * 0.75 + (i % 3) * 0.2 for i in range(24)]
        full = RunningBivariateMoments()
        for x, y in zip(xs, ys):
            full.update(x, y)

        left = RunningBivariateMoments()
        right = RunningBivariateMoments()
        for x, y in zip(xs[:9], ys[:9]):
            left.update(x, y)
        for x, y in zip(xs[9:], ys[9:]):
            right.update(x, y)
        combined = left.combine(right)
        fs = full.snapshot(ddof=1)
        cs = combined.snapshot(ddof=1)
        self.assertAlmostEqual(fs.covariance, cs.covariance, places=7)
        self.assertAlmostEqual(fs.correlation, cs.correlation, places=9)
        self.assertFalse(cs.degenerate)

    def test_rejects_non_finite_observations(self) -> None:
        acc = RunningScalarMoments()
        with self.assertRaises(MomentTrackerError):
            acc.update(float("nan"))
        with self.assertRaises(MomentTrackerError):
            acc.update(float("inf"))


if __name__ == "__main__":
    unittest.main()
