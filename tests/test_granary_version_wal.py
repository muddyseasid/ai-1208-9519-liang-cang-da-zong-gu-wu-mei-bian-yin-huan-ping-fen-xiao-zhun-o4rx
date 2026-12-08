from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.coordinator import load_default_policy
from granary_spoil_stat.granary_version_wal import (
    AssayNotFoundError,
    AssayRevisionStatus,
    GranaryVersionWal,
    IdempotencyMismatchError,
    VersionConflictError,
    VersionNotFoundError,
)


class TestGranaryVersionWal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "wal_test.sqlite3"
        self.wal = GranaryVersionWal(self.db_path)
        self.base_params = load_default_policy()
        self.wal.bootstrap_policy(self.base_params, version_tag="v1-base")

    def tearDown(self) -> None:
        self.wal.close()
        self._tmp.cleanup()

    def test_wal_journal_mode_and_bootstrap_idempotence(self) -> None:
        self.assertEqual(self.wal.journal_mode(), "wal")
        again = self.wal.bootstrap_policy({"ignored": True}, version_tag="dup")
        self.assertEqual(again.version, 1)
        self.assertEqual(again.version_tag, "v1-base")
        self.assertEqual(len(self.wal.list_policies()), 1)

    def test_optimistic_lock_conflict_and_rollback_advances_epoch(self) -> None:
        tok1 = self.wal.current_epoch_token()
        v2_params = copy.deepcopy(self.base_params)
        v2_params["calibration"]["temperature"] = 0.9
        rec2, tok2 = self.wal.publish_policy(v2_params, "v2-summer", expected_version=1, note="tighten")
        self.assertEqual(rec2.version, 2)
        self.assertGreater(tok2.state_epoch, tok1.state_epoch)

        with self.assertRaises(VersionConflictError):
            self.wal.publish_policy(v2_params, "stale-write", expected_version=1)

        rb_rec, tok3 = self.wal.rollback_policy(target_version=1, expected_version=2, note="revert")
        self.assertEqual(rb_rec.version, 1)
        self.assertTrue(rb_rec.is_active)
        self.assertGreater(tok3.state_epoch, tok2.state_epoch)
        self.assertTrue(self.wal.get_policy(2).is_rolled_back)

    def test_rollback_missing_version_raises_not_found(self) -> None:
        with self.assertRaises(VersionNotFoundError):
            self.wal.rollback_policy(target_version=99, expected_version=1)

    def test_assay_revision_superseding_and_watermark_tracking(self) -> None:
        e1, tok1 = self.wal.record_assay_revision(
            assay_id="LAB-001",
            bin_id="BIN-A1",
            grain_type="wheat",
            sample_event_ts=1000.0,
            lab_arrival_ts=2000.0,
            mold_cfu_g=12000.0,
            aflatoxin_ppb=3.0,
            spoilage_confirmed=False,
            stratum_propensity=0.3,
        )
        self.assertEqual(e1.revision_no, 1)
        wm1 = self.wal.get_causal_watermark("BIN-A1")
        self.assertIsNotNone(wm1)
        self.assertEqual(wm1["confirmed_event_watermark"], 1000.0)

        e2, tok2 = self.wal.record_assay_revision(
            assay_id="LAB-001",
            bin_id="BIN-A1",
            grain_type="wheat",
            sample_event_ts=1000.0,
            lab_arrival_ts=2500.0,
            mold_cfu_g=280000.0,
            aflatoxin_ppb=19.0,
            spoilage_confirmed=True,
            stratum_propensity=0.3,
            reason="retest_confirmed",
        )
        self.assertEqual(e2.revision_no, 2)
        self.assertGreater(tok2.state_epoch, tok1.state_epoch)
        active = self.wal.list_assay_revisions(bin_id="BIN-A1", active_only=True)
        self.assertEqual(len(active), 1)
        self.assertTrue(active[0].spoilage_confirmed)

    def test_assay_retraction_updates_watermark_and_missing_raises(self) -> None:
        self.wal.record_assay_revision(
            assay_id="LAB-R1",
            bin_id="BIN-R1",
            grain_type="corn",
            sample_event_ts=500.0,
            lab_arrival_ts=900.0,
            mold_cfu_g=95000.0,
            aflatoxin_ppb=12.0,
            spoilage_confirmed=True,
            stratum_propensity=0.2,
        )
        tok_before = self.wal.current_epoch_token()
        retracted, tok_after = self.wal.retract_assay("LAB-R1", reason="bad_plate")
        self.assertEqual(retracted.status, AssayRevisionStatus.RETRACTED)
        self.assertGreater(tok_after.state_epoch, tok_before.state_epoch)
        self.assertIsNone(self.wal.get_causal_watermark("BIN-R1"))

        with self.assertRaises(AssayNotFoundError):
            self.wal.retract_assay("LAB-R1")

    def test_intervention_ledger_idempotent_replay_and_mismatch_guard(self) -> None:
        first = self.wal.record_intervention(
            ticket_id="VO-1",
            idempotency_key="idem-key-alpha",
            bin_id="BIN-X",
            event_ts=3000.0,
            policy_version=1,
            state_epoch=1,
            action_code="aerate_low",
            risk_prob=0.28,
            expected_loss_cny=120000.0,
            energy_cost_cny=1750.0,
            ood_flagged=False,
            drift_level="stable",
            payload={"note": "first"},
        )
        self.assertFalse(first.replayed)

        replay = self.wal.record_intervention(
            ticket_id="VO-IGNORED",
            idempotency_key="idem-key-alpha",
            bin_id="BIN-X",
            event_ts=3000.0,
            policy_version=1,
            state_epoch=1,
            action_code="aerate_low",
            risk_prob=0.28,
            expected_loss_cny=120000.0,
            energy_cost_cny=1750.0,
            ood_flagged=False,
            drift_level="stable",
            payload={"note": "first"},
        )
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.ticket_id, "VO-1")

        with self.assertRaises(IdempotencyMismatchError):
            self.wal.record_intervention(
                ticket_id="VO-CONFLICT",
                idempotency_key="idem-key-alpha",
                bin_id="BIN-X",
                event_ts=3000.0,
                policy_version=1,
                state_epoch=1,
                action_code="fumigate_emergency",
                risk_prob=0.85,
                expected_loss_cny=360000.0,
                energy_cost_cny=14000.0,
                ood_flagged=False,
                drift_level="stable",
                payload={"note": "conflict"},
            )


if __name__ == "__main__":
    unittest.main()
