from __future__ import annotations

import copy
import tempfile
import threading
import unittest
from pathlib import Path

from granary_spoil_stat.bin_sensor_ingestor import AssayReceiptInput, RawTelemetryInput
from granary_spoil_stat.coordinator import GranarySpoilCoordinator


def _feed_bin(
    coord: GranarySpoilCoordinator,
    bin_id: str,
    grain: str,
    base_ts: float,
    count: int = 16,
    temp: float = 20.0,
    moisture: float = 13.0,
    co2: float = 700.0,
) -> None:
    # Every channel jitters on a distinct short cycle so no frozen-probe run
    # (>=6 identical consecutive readings) is ever triggered.
    for i in range(count):
        coord.ingest_telemetry(
            RawTelemetryInput(
                bin_id=bin_id,
                grain_type=grain,
                event_ts=base_ts + i * 3600,
                arrival_ts=base_ts + i * 3600 + 10,
                temp_raw=temp + (i % 3) * 0.05,
                moisture_raw=moisture + (i % 4) * 0.04,
                co2_raw=co2 + (i % 5) * 3.0,
                grain_tons=500.0,
            )
        )


class _CoordinatorCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.base_ts = 1_760_000_000.0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _coordinator(self) -> GranarySpoilCoordinator:
        return GranarySpoilCoordinator(data_dir=self.data_dir)


class TestLateCorrectionBitemporal(_CoordinatorCase):
    """Late correction slips must not rewrite already-issued historical probabilities."""

    def _submit_negative_then_corrected_positive(self, coord: GranarySpoilCoordinator) -> float:
        _feed_bin(coord, "BIN-X", "wheat", self.base_ts, count=20)
        coord.submit_assay(
            AssayReceiptInput(
                assay_id="A1",
                bin_id="BIN-X",
                grain_type="wheat",
                sample_event_ts=self.base_ts + 3600 * 2,
                lab_arrival_ts=self.base_ts + 3600 * 5,
                mold_cfu_g=1e3,
                aflatoxin_ppb=1.0,
                spoilage_confirmed=False,
                stratum_propensity=0.5,
            )
        )
        t1 = self.base_ts + 3600 * 10
        before = coord.evaluate_bin("BIN-X", as_of_ts=t1, persist=False)
        prob_before = before["assessment"]["calibrated_prob"]
        self.assertEqual(before["prior"]["causal_assay_ids"], ["A1"])

        # Correction slip arrives 45h late and flips the lab verdict.
        coord.submit_assay(
            AssayReceiptInput(
                assay_id="A1",
                bin_id="BIN-X",
                grain_type="wheat",
                sample_event_ts=self.base_ts + 3600 * 2,
                lab_arrival_ts=self.base_ts + 3600 * 50,
                mold_cfu_g=9e5,
                aflatoxin_ppb=40.0,
                spoilage_confirmed=True,
                stratum_propensity=0.5,
            )
        )
        return prob_before

    def test_pre_correction_query_is_reproducible(self) -> None:
        coord = self._coordinator()
        try:
            t1 = self.base_ts + 3600 * 10
            prob_before = self._submit_negative_then_corrected_positive(coord)

            requery = coord.evaluate_bin("BIN-X", as_of_ts=t1, persist=False)
            self.assertAlmostEqual(
                requery["assessment"]["calibrated_prob"], prob_before, places=12
            )
            self.assertEqual(requery["prior"]["causal_assay_ids"], ["A1"])

            # At a moment after the correction's arrival the new verdict governs.
            after = coord.evaluate_bin("BIN-X", as_of_ts=self.base_ts + 3600 * 55, persist=False)
            self.assertGreater(after["assessment"]["calibrated_prob"], prob_before)
        finally:
            coord.close()

    def test_retraction_voids_only_from_void_instant_on(self) -> None:
        coord = self._coordinator()
        try:
            t1 = self.base_ts + 3600 * 10
            prob_before = self._submit_negative_then_corrected_positive(coord)
            coord.retract_assay("A1", as_of_ts=self.base_ts + 3600 * 60, reason="reagent_drift")

            # Before the void instant: original revision still governs, exactly as then.
            requery = coord.evaluate_bin("BIN-X", as_of_ts=t1, persist=False)
            self.assertAlmostEqual(
                requery["assessment"]["calibrated_prob"], prob_before, places=12
            )
            # Between correction arrival and void: the corrected verdict governs.
            mid = coord.evaluate_bin("BIN-X", as_of_ts=self.base_ts + 3600 * 55, persist=False)
            self.assertEqual(mid["prior"]["causal_assay_ids"], ["A1"])
            self.assertGreater(mid["assessment"]["calibrated_prob"], prob_before)
            # After the void instant: the assay is gone from the causal set.
            post = coord.evaluate_bin("BIN-X", as_of_ts=self.base_ts + 3600 * 70, persist=False)
            self.assertEqual(post["prior"]["causal_assay_ids"], [])
        finally:
            coord.close()

    def test_out_of_order_revision_replay_ranks_by_business_time(self) -> None:
        coord = self._coordinator()
        try:
            _feed_bin(coord, "BIN-X", "wheat", self.base_ts, count=20)
            # The correction (later lab arrival) is replayed BEFORE the original slip.
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="A9",
                    bin_id="BIN-X",
                    grain_type="wheat",
                    sample_event_ts=self.base_ts + 3600 * 2,
                    lab_arrival_ts=self.base_ts + 3600 * 50,
                    mold_cfu_g=9e5,
                    aflatoxin_ppb=40.0,
                    spoilage_confirmed=True,
                    stratum_propensity=0.5,
                    reason="lab_correction_slip",
                )
            )
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="A9",
                    bin_id="BIN-X",
                    grain_type="wheat",
                    sample_event_ts=self.base_ts + 3600 * 2,
                    lab_arrival_ts=self.base_ts + 3600 * 5,
                    mold_cfu_g=1e3,
                    aflatoxin_ppb=1.0,
                    spoilage_confirmed=False,
                    stratum_propensity=0.5,
                )
            )
            # Between the two arrivals the original (negative) verdict was in effect.
            mid = coord.evaluate_bin("BIN-X", as_of_ts=self.base_ts + 3600 * 10, persist=False)
            self.assertEqual(mid["prior"]["raw_positive_count"], 0)
            # After the correction's arrival the positive verdict governs.
            late = coord.evaluate_bin("BIN-X", as_of_ts=self.base_ts + 3600 * 55, persist=False)
            self.assertEqual(late["prior"]["raw_positive_count"], 1)
            self.assertGreater(
                late["assessment"]["calibrated_prob"], mid["assessment"]["calibrated_prob"]
            )
        finally:
            coord.close()


class TestRestartDurability(_CoordinatorCase):
    """New commands after a restart must still reflect assays received before it."""

    def test_new_command_after_restart_reflects_persisted_correction(self) -> None:
        coord = self._coordinator()
        try:
            _feed_bin(coord, "BIN-X", "wheat", self.base_ts, count=20)
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="A1",
                    bin_id="BIN-X",
                    grain_type="wheat",
                    sample_event_ts=self.base_ts + 3600 * 2,
                    lab_arrival_ts=self.base_ts + 3600 * 5,
                    mold_cfu_g=1e3,
                    aflatoxin_ppb=1.0,
                    spoilage_confirmed=False,
                    stratum_propensity=0.5,
                )
            )
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="A1",
                    bin_id="BIN-X",
                    grain_type="wheat",
                    sample_event_ts=self.base_ts + 3600 * 2,
                    lab_arrival_ts=self.base_ts + 3600 * 50,
                    mold_cfu_g=9e5,
                    aflatoxin_ppb=40.0,
                    spoilage_confirmed=True,
                    stratum_propensity=0.5,
                )
            )
        finally:
            coord.close()

        reopened = self._coordinator()
        try:
            _feed_bin(
                coord=reopened,
                bin_id="BIN-X",
                grain="wheat",
                base_ts=self.base_ts + 3600 * 40,
                count=16,
            )
            res = reopened.evaluate_bin(
                "BIN-X", as_of_ts=self.base_ts + 3600 * 55, persist=True
            )
            self.assertEqual(res["prior"]["causal_assay_ids"], ["A1"])
            self.assertEqual(res["prior"]["raw_positive_count"], 1)
            self.assertGreater(res["assessment"]["calibrated_prob"], 0.5)
            self.assertEqual(res["decision"]["action"], "fumigate_emergency")
        finally:
            reopened.close()


class TestConcurrentVersionSwitch(_CoordinatorCase):
    """During a version switch every score and its order share one version, and
    scoring requests keep returning instead of failing on stale-version errors."""

    def test_evaluate_never_fails_and_stays_version_consistent(self) -> None:
        coord = self._coordinator()
        try:
            _feed_bin(coord, "BIN-X", "wheat", self.base_ts, count=30, temp=21.0, co2=800.0)
            as_of = self.base_ts + 3600 * 29
            errors: list[str] = []
            pairs: list[tuple[int, int, int, int]] = []
            stop = threading.Event()

            def evaluator() -> None:
                while not stop.is_set():
                    try:
                        res = coord.evaluate_bin("BIN-X", as_of_ts=as_of, persist=False)
                        assess, dec = res["assessment"], res["decision"]
                        pairs.append(
                            (
                                assess["policy_version"],
                                assess["state_epoch"],
                                dec["policy_version"],
                                dec["state_epoch"],
                            )
                        )
                    except Exception as exc:  # pragma: no cover - failure recorded for assertion
                        errors.append(f"{type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=evaluator) for _ in range(4)]
            for th in threads:
                th.start()

            params = copy.deepcopy(coord.wal.get_active_policy().params)
            published = 0
            for step in range(1, 6):
                params["calibration"]["temperature"] = 1.15 - step * 0.02
                try:
                    coord.publish_policy(
                        params,
                        f"switch-{step}",
                        expected_version=coord.wal.get_active_policy().version,
                    )
                    published += 1
                except Exception as exc:  # pragma: no cover
                    errors.append(f"publish:{type(exc).__name__}: {exc}")
            stop.set()
            for th in threads:
                th.join()

            self.assertEqual(errors, [])
            self.assertEqual(published, 5)
            self.assertGreater(len(pairs), 0)
            for a_ver, a_epoch, d_ver, d_epoch in pairs:
                self.assertEqual((a_ver, a_epoch), (d_ver, d_epoch))
            # Every persisted evaluation carried the version active at its own instant.
            self.assertTrue(all(ver >= 1 and epoch >= 1 for ver, epoch, _, _ in pairs))
        finally:
            coord.close()


class TestTriageIssuance(_CoordinatorCase):
    """Shift-handover triage: sign bins whose action cannot be flipped by pending assays."""

    def test_sign_only_bins_whose_action_is_pending_proof(self) -> None:
        coord = self._coordinator()
        try:
            _feed_bin(coord, "BIN-CALM", "wheat", self.base_ts, temp=17.0, moisture=12.0, co2=560.0)
            _feed_bin(coord, "BIN-LIMBO", "corn", self.base_ts, temp=15.0, moisture=13.0, co2=600.0)
            _feed_bin(coord, "BIN-BLAZE", "paddy_rice", self.base_ts, temp=30.0, moisture=17.5, co2=4000.0)
            now = self.base_ts + 3600 * 16

            # Pending receipts (sampled, not yet arrived) for LIMBO and BLAZE only.
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="PEND-LIMBO",
                    bin_id="BIN-LIMBO",
                    grain_type="corn",
                    sample_event_ts=self.base_ts + 3600 * 10,
                    lab_arrival_ts=now + 3600 * 40,
                    mold_cfu_g=4e5,
                    aflatoxin_ppb=20.0,
                    spoilage_confirmed=True,
                    stratum_propensity=0.5,
                )
            )
            coord.submit_assay(
                AssayReceiptInput(
                    assay_id="PEND-BLAZE",
                    bin_id="BIN-BLAZE",
                    grain_type="paddy_rice",
                    sample_event_ts=self.base_ts + 3600 * 10,
                    lab_arrival_ts=now + 3600 * 40,
                    mold_cfu_g=1e3,
                    aflatoxin_ppb=2.0,
                    spoilage_confirmed=False,
                    stratum_propensity=0.5,
                )
            )

            res = coord.triage_issuance(
                ["BIN-CALM", "BIN-LIMBO", "BIN-BLAZE"], as_of_ts=now, persist_signed=True
            )
            signed = {e["bin_id"]: e for e in res["sign_now"]}
            waiting = {e["bin_id"]: e for e in res["await_assays"]}

            # No pending receipt can touch BIN-CALM: signed immediately.
            self.assertIn("BIN-CALM", signed)
            self.assertEqual(signed["BIN-CALM"]["pending_assay_ids"], [])
            self.assertIsNotNone(signed["BIN-CALM"]["signed_decision"])

            # BIN-BLAZE stays fumigate_emergency under both envelopes: safe to sign now.
            self.assertIn("BIN-BLAZE", signed)
            self.assertEqual(
                signed["BIN-BLAZE"]["action_if_all_pending_negative"],
                signed["BIN-BLAZE"]["action_if_all_pending_positive"],
            )

            # BIN-LIMBO flips with the pending verdict: held back with guidance.
            self.assertIn("BIN-LIMBO", waiting)
            self.assertNotEqual(
                waiting["BIN-LIMBO"]["action_if_all_pending_negative"],
                waiting["BIN-LIMBO"]["action_if_all_pending_positive"],
            )
            self.assertEqual(waiting["BIN-LIMBO"]["pending_assay_ids"], ["PEND-LIMBO"])
            self.assertEqual(waiting["BIN-LIMBO"]["earliest_pending_arrival_ts"], now + 3600 * 40)
            self.assertIsNone(waiting["BIN-LIMBO"].get("signed_decision"))

            # Only sign-now bins were persisted to the intervention ledger.
            ledger_bins = {item["bin_id"] for item in coord.list_interventions(limit=20)}
            self.assertEqual(ledger_bins, {"BIN-CALM", "BIN-BLAZE"})
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
