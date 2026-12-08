from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.bin_sensor_ingestor import BinSensorIngestor, RawTelemetryInput
from granary_spoil_stat.coordinator import load_default_policy
from granary_spoil_stat.grain_norm_transform import GrainNormTransform
from granary_spoil_stat.granary_version_wal import GranaryVersionWal
from granary_spoil_stat.spoilage_prob_calib import SpoilageProbCalibrator
from granary_spoil_stat.storage_drift_monitor import DriftLevel, DriftReport
from granary_spoil_stat.ventilation_arbiter import (
    ArbiterError,
    InterventionAction,
    VentilationArbiter,
)


class TestVentilationArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wal = GranaryVersionWal(Path(self._tmp.name) / "arbiter.sqlite3")
        self.base_params = load_default_policy()
        self.wal.bootstrap_policy(self.base_params)
        self.ingestor = BinSensorIngestor()
        self.norm = GrainNormTransform(self.wal)
        self.calibrator = SpoilageProbCalibrator(self.wal)
        self.arbiter = VentilationArbiter(self.wal)

    def tearDown(self) -> None:
        self.wal.close()
        self._tmp.cleanup()

    def _assess_reading(self, raw: RawTelemetryInput):
        rec = self.ingestor.ingest_telemetry(raw)
        feat = self.norm.transform_reading(rec)
        return self.calibrator.assess(feat)

    def test_cold_low_risk_bin_avoids_over_ventilation(self) -> None:
        ass = self._assess_reading(
            RawTelemetryInput("BIN-COLD", "wheat", 1000.0, temp_raw=10.0, moisture_raw=10.5, co2_raw=420.0)
        )
        decision = self.arbiter.adjudicate(ass, grain_tons=500.0)
        self.assertEqual(decision.action, InterventionAction.HOLD_MONITOR)
        self.assertEqual(decision.selected_operating_cost_cny, 0.0)
        self.assertFalse(decision.replayed)

    def test_severe_hotspot_triggers_emergency_fumigation(self) -> None:
        ass = self._assess_reading(
            RawTelemetryInput("BIN-HOT", "corn", 1100.0, temp_raw=34.0, moisture_raw=18.0, co2_raw=2200.0)
        )
        decision = self.arbiter.adjudicate(ass, grain_tons=800.0)
        self.assertEqual(decision.action, InterventionAction.FUMIGATE_EMERGENCY)
        self.assertGreater(decision.expected_unmitigated_loss_cny, decision.selected_operating_cost_cny)

    def test_ood_escalation_blocks_passive_hold(self) -> None:
        # Multi-sensor fault + mild reading -> OOD flagged -> must escalate to MANUAL_SAMPLING_HOLD (never HOLD_MONITOR)
        ass = self._assess_reading(
            RawTelemetryInput("BIN-OOD", "wheat", 1200.0, temp_raw=-999.0, moisture_raw=9999.0, co2_raw=500.0)
        )
        self.assertTrue(ass.ood.ood_detected)
        decision = self.arbiter.adjudicate(ass, grain_tons=300.0)
        self.assertNotEqual(decision.action, InterventionAction.HOLD_MONITOR)
        self.assertTrue(decision.ood_flagged)
        self.assertIn(
            decision.action,
            (InterventionAction.MANUAL_SAMPLING_HOLD, InterventionAction.AERATE_INTENSIVE),
        )

    def test_critical_drift_tightens_margin_and_increases_effective_prob(self) -> None:
        ass = self._assess_reading(
            RawTelemetryInput("BIN-DRIFT", "soybean", 1300.0, temp_raw=16.0, moisture_raw=12.1, co2_raw=640.0)
        )
        token = self.wal.current_epoch_token()
        stable_drift = DriftReport(
            "soybean", token.policy_version, token.state_epoch, 1300.0, 20, 20, 0.1, 1.0, 0.02, 0.1, 0.1, 0, DriftLevel.STABLE, (), ()
        )
        crit_drift = DriftReport(
            "soybean", token.policy_version, token.state_epoch, 1300.0, 20, 20, 2.5, 1.9, 0.45, 0.1, 0.3, 2, DriftLevel.CRITICAL, ("shift",), ()
        )
        dec_stable = self.arbiter.adjudicate(ass, grain_tons=400.0, drift_report=stable_drift, persist=False)
        dec_crit = self.arbiter.adjudicate(ass, grain_tons=400.0, drift_report=crit_drift, persist=False)
        self.assertGreater(dec_crit.calibrated_prob, dec_stable.calibrated_prob)
        self.assertTrue(any("critical_drift_margin" in r for r in dec_crit.rationale))

    def test_stale_assessment_rejected_and_idempotent_replay_preserved(self) -> None:
        raw = RawTelemetryInput("BIN-IDEM", "wheat", 1400.0, temp_raw=24.0, moisture_raw=14.5, co2_raw=1100.0)
        ass_v1 = self._assess_reading(raw)
        first = self.arbiter.adjudicate(ass_v1, grain_tons=500.0)
        replay = self.arbiter.adjudicate(ass_v1, grain_tons=500.0)
        self.assertFalse(first.replayed)
        self.assertTrue(replay.replayed)
        self.assertEqual(first.ticket_id, replay.ticket_id)

        # Bump policy version -> adjudicating with stale v1 assessment MUST fail
        v2 = copy.deepcopy(self.base_params)
        v2["arbitration"]["aerate_low_cost_cny_per_ton"] = 5.0
        self.wal.publish_policy(v2, "v2-tariff", expected_version=1)
        with self.assertRaises(ArbiterError):
            self.arbiter.adjudicate(ass_v1, grain_tons=500.0)

        # Re-assess under v2 and link superseded ticket
        ass_v2 = self._assess_reading(raw)
        revised = self.arbiter.adjudicate(ass_v2, grain_tons=500.0, supersedes_ticket_id=first.ticket_id)
        self.assertFalse(revised.replayed)
        self.assertNotEqual(revised.ticket_id, first.ticket_id)
        ledger = {row.ticket_id: row for row in self.wal.list_interventions(bin_id="BIN-IDEM")}
        self.assertEqual(ledger[first.ticket_id].superseded_by, revised.ticket_id)

    def test_non_positive_tonnage_raises_error(self) -> None:
        ass = self._assess_reading(
            RawTelemetryInput("BIN-BAD", "wheat", 1500.0, temp_raw=20.0, moisture_raw=13.0, co2_raw=700.0)
        )
        with self.assertRaises(ArbiterError):
            self.arbiter.adjudicate(ass, grain_tons=0.0)


if __name__ == "__main__":
    unittest.main()
