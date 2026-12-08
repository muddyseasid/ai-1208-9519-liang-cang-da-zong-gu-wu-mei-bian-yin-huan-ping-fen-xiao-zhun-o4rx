from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.bin_sensor_ingestor import BinSensorIngestor, RawTelemetryInput
from granary_spoil_stat.coordinator import load_default_policy
from granary_spoil_stat.grain_norm_transform import GrainNormTransform
from granary_spoil_stat.granary_version_wal import GranaryVersionWal
from granary_spoil_stat.spoilage_prob_calib import (
    CalibrationError,
    SpoilageProbCalibrator,
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
    stable_softplus,
)


class TestSpoilageProbCalibrator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wal = GranaryVersionWal(Path(self._tmp.name) / "calib.sqlite3")
        self.base_params = load_default_policy()
        self.wal.bootstrap_policy(self.base_params)
        self.ingestor = BinSensorIngestor()
        self.norm = GrainNormTransform(self.wal)
        self.calibrator = SpoilageProbCalibrator(self.wal)

    def tearDown(self) -> None:
        self.wal.close()
        self._tmp.cleanup()

    def test_extreme_logits_no_overflow_or_underflow(self) -> None:
        for logit in (-1e6, -1000.0, -750.0, 0.0, 750.0, 1000.0, 1e6):
            p = stable_sigmoid(logit)
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
            cal_p = self.calibrator.calibrate_extreme_logit(logit)
            self.assertTrue(math.isfinite(cal_p))
            self.assertGreaterEqual(cal_p, 0.0)
            self.assertLessEqual(cal_p, 1.0)
        self.assertAlmostEqual(stable_softplus(-1000.0), 0.0, places=9)
        self.assertAlmostEqual(stable_softplus(1000.0), 1000.0, places=6)

    def test_softmax_and_log_sum_exp_shift_invariance(self) -> None:
        base_logits = [1.2, -0.5, 2.8, 0.1]
        shifted_hi = [x + 1e6 for x in base_logits]
        shifted_lo = [x - 1e6 for x in base_logits]
        sm_base = stable_softmax(base_logits)
        sm_hi = stable_softmax(shifted_hi)
        sm_lo = stable_softmax(shifted_lo)
        self.assertAlmostEqual(sum(sm_base), 1.0, places=12)
        for a, b, c in zip(sm_base, sm_hi, sm_lo):
            self.assertAlmostEqual(a, b, places=10)
            self.assertAlmostEqual(a, c, places=10)
        lse_base = stable_log_sum_exp(base_logits)
        lse_hi = stable_log_sum_exp(shifted_hi)
        self.assertAlmostEqual(lse_hi - lse_base, 1e6, places=6)

    def test_ood_anaerobic_fermentation_rejects_overconfident_safe_score(self) -> None:
        # Cold bin (-2 z temp) but massive anaerobic CO2 spike (18000 ppm) + stuck moisture probe
        rec = self.ingestor.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-OOD",
                grain_type="corn",
                event_ts=2000.0,
                temp_raw=8.0,
                moisture_raw=-999.0,
                co2_raw=18000.0,
            )
        )
        feat = self.norm.transform_reading(rec)
        assessment = self.calibrator.assess(feat)
        self.assertTrue(assessment.ood.ood_detected)
        self.assertGreaterEqual(assessment.calibrated_prob, 0.35)
        self.assertTrue(len(assessment.ood.reasons) >= 1)

    def test_ood_multi_sensor_fault_prevents_false_safe_certainty(self) -> None:
        rec = self.ingestor.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-FAULT",
                grain_type="wheat",
                event_ts=2100.0,
                temp_raw=-999.0,
                moisture_raw=9999.0,
                co2_raw=600.0,
            )
        )
        feat = self.norm.transform_reading(rec)
        assessment = self.calibrator.assess(feat)
        self.assertTrue(assessment.ood.ood_detected)
        self.assertEqual(assessment.ood.fault_channel_count, 2)
        self.assertGreaterEqual(assessment.calibrated_prob, 0.35)
        self.assertLessEqual(assessment.calibrated_prob, 0.65)

    def test_stale_feature_version_rejected_and_policy_change_reloads_config(self) -> None:
        rec = self.ingestor.ingest_telemetry(
            RawTelemetryInput("BIN-S1", "wheat", 2200.0, temp_raw=23.0, moisture_raw=14.0, co2_raw=950.0)
        )
        feat_v1 = self.norm.transform_reading(rec)
        ass_v1 = self.calibrator.assess(feat_v1)
        self.assertEqual(self.calibrator.cache_reloads, 1)

        v2 = copy.deepcopy(self.base_params)
        v2["calibration"]["temperature"] = 2.5
        self.wal.publish_policy(v2, "v2-cooler", expected_version=1)
        with self.assertRaises(CalibrationError):
            self.calibrator.assess(feat_v1)

        feat_v2 = self.norm.transform_reading(rec)
        ass_v2 = self.calibrator.assess(feat_v2)
        self.assertEqual(self.calibrator.cache_reloads, 2)
        self.assertNotAlmostEqual(ass_v1.calibrated_prob, ass_v2.calibrated_prob, places=3)

    def test_reliability_metrics_handle_empty_and_populated_bins(self) -> None:
        empty = SpoilageProbCalibrator.evaluate_reliability([], [])
        self.assertTrue(empty.degenerate)
        self.assertEqual(empty.brier_score, 0.0)

        metrics = SpoilageProbCalibrator.evaluate_reliability(
            [0.05, 0.12, 0.85, 0.92],
            [False, False, True, True],
            num_bins=10,
        )
        self.assertFalse(metrics.degenerate)
        self.assertLess(metrics.brier_score, 0.05)
        self.assertLess(metrics.expected_calibration_error, 0.15)
        self.assertEqual(metrics.non_empty_bins, 4)


if __name__ == "__main__":
    unittest.main()
