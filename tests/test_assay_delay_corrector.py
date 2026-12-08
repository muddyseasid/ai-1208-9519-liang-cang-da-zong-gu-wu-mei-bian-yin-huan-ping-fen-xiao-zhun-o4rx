from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.assay_delay_corrector import (
    AssayCorrectorError,
    AssayDelayCorrector,
)
from granary_spoil_stat.coordinator import load_default_policy
from granary_spoil_stat.granary_version_wal import GranaryVersionWal


class TestAssayDelayCorrector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wal = GranaryVersionWal(Path(self._tmp.name) / "assay.sqlite3")
        self.wal.bootstrap_policy(load_default_policy())
        self.corrector = AssayDelayCorrector(self.wal)

    def tearDown(self) -> None:
        self.wal.close()
        self._tmp.cleanup()

    def test_late_lab_assay_does_not_leak_before_arrival_time(self) -> None:
        # Sample taken at t=1000, lab report arrives 72h later at t=260200
        self.wal.record_assay_revision(
            assay_id="LAB-LATE-1",
            bin_id="BIN-W1",
            grain_type="wheat",
            sample_event_ts=1000.0,
            lab_arrival_ts=260200.0,
            mold_cfu_g=4.0e5,
            aflatoxin_ppb=25.0,
            spoilage_confirmed=True,
            stratum_propensity=0.25,
        )
        early_prior = self.corrector.estimate_bin_prior("BIN-W1", "wheat", as_of_ts=50000.0)
        self.assertEqual(early_prior.raw_assay_count, 0)
        self.assertEqual(early_prior.causal_assay_ids, ())

        after_prior = self.corrector.estimate_bin_prior("BIN-W1", "wheat", as_of_ts=270000.0)
        self.assertEqual(after_prior.raw_assay_count, 1)
        self.assertEqual(after_prior.causal_assay_ids, ("LAB-LATE-1",))
        self.assertGreater(after_prior.shrunk_rate, early_prior.shrunk_rate)

    def test_propensity_reweighting_and_small_bin_shrinkage(self) -> None:
        # Oversampled hot bins (propensity 0.80, mostly positive) vs rarely sampled cold bins (propensity 0.08, negative)
        for i in range(8):
            self.wal.record_assay_revision(
                assay_id=f"HOT-{i}",
                bin_id="BIN-HOT",
                grain_type="corn",
                sample_event_ts=1000.0 + i * 100,
                lab_arrival_ts=1500.0 + i * 100,
                mold_cfu_g=3e5,
                aflatoxin_ppb=18.0,
                spoilage_confirmed=True,
                stratum_propensity=0.80,
            )
        for i in range(4):
            self.wal.record_assay_revision(
                assay_id=f"COLD-{i}",
                bin_id="BIN-COLD",
                grain_type="corn",
                sample_event_ts=1000.0 + i * 100,
                lab_arrival_ts=1500.0 + i * 100,
                mold_cfu_g=5e3,
                aflatoxin_ppb=1.0,
                spoilage_confirmed=False,
                stratum_propensity=0.08,
            )
        # Rare silo with a single positive sample (1/1 = 100% raw rate)
        self.wal.record_assay_revision(
            assay_id="RARE-1",
            bin_id="BIN-RARE",
            grain_type="corn",
            sample_event_ts=1200.0,
            lab_arrival_ts=1600.0,
            mold_cfu_g=2e5,
            aflatoxin_ppb=15.0,
            spoilage_confirmed=True,
            stratum_propensity=0.20,
        )

        bias = self.corrector.summarize_species_bias("corn", as_of_ts=5000.0)
        self.assertGreater(bias["naive_positive_rate"], bias["weighted_positive_rate"])
        self.assertGreater(bias["selection_bias_gap"], 0.20)

        rare_prior = self.corrector.estimate_bin_prior("BIN-RARE", "corn", as_of_ts=5000.0)
        self.assertEqual(rare_prior.raw_rate, 1.0)
        # Small-group shrinkage keeps rare 1/1 bin strictly bounded below 0.55
        self.assertLess(rare_prior.shrunk_rate, 0.55)
        self.assertGreater(rare_prior.shrunk_rate, rare_prior.weighted_depot_rate)

    def test_assay_retraction_triggers_retroactive_realignment(self) -> None:
        self.wal.record_assay_revision(
            assay_id="LAB-RET-1",
            bin_id="BIN-RET",
            grain_type="paddy_rice",
            sample_event_ts=1000.0,
            lab_arrival_ts=2000.0,
            mold_cfu_g=3e5,
            aflatoxin_ppb=20.0,
            spoilage_confirmed=True,
            stratum_propensity=0.25,
        )
        before = self.corrector.estimate_bin_prior("BIN-RET", "paddy_rice", as_of_ts=3000.0)
        self.assertEqual(before.raw_positive_count, 1)

        self.wal.retract_assay("LAB-RET-1", reason="reagent_error", voided_at_ts=2500.0)
        realign = self.corrector.realign_after_revision("BIN-RET", "paddy_rice", as_of_ts=3000.0)
        self.assertTrue(realign.baseline_refresh_required)
        self.assertEqual(realign.active_causal_count, 0)
        self.assertEqual(realign.retracted_count, 1)
        self.assertLess(realign.updated_rate, before.shrunk_rate)

    def test_retraction_is_void_only_after_voided_at_ts(self) -> None:
        self.wal.record_assay_revision(
            assay_id="LAB-BT-1",
            bin_id="BIN-BT",
            grain_type="paddy_rice",
            sample_event_ts=1000.0,
            lab_arrival_ts=2000.0,
            mold_cfu_g=3e5,
            aflatoxin_ppb=20.0,
            spoilage_confirmed=True,
            stratum_propensity=0.25,
        )
        pre_void = self.corrector.estimate_bin_prior("BIN-BT", "paddy_rice", as_of_ts=2200.0)
        self.wal.retract_assay("LAB-BT-1", reason="reagent_error", voided_at_ts=2500.0)

        # Re-querying a moment before the void must reproduce the original estimate.
        replayed_pre_void = self.corrector.estimate_bin_prior("BIN-BT", "paddy_rice", as_of_ts=2200.0)
        self.assertEqual(replayed_pre_void.raw_assay_count, 1)
        self.assertAlmostEqual(replayed_pre_void.shrunk_rate, pre_void.shrunk_rate, places=12)

        # At and after the void instant the assay disappears from the causal set.
        post_void = self.corrector.estimate_bin_prior("BIN-BT", "paddy_rice", as_of_ts=2600.0)
        self.assertEqual(post_void.raw_assay_count, 0)
        self.assertLess(post_void.shrunk_rate, pre_void.shrunk_rate)

    def test_empty_species_falls_back_to_default_prior_without_zero_division(self) -> None:
        prior = self.corrector.estimate_bin_prior("BIN-NEW", "soybean", as_of_ts=10000.0)
        self.assertEqual(prior.raw_assay_count, 0)
        self.assertAlmostEqual(prior.shrunk_rate, 0.08, places=6)
        self.assertAlmostEqual(prior.prior_logit_offset, 0.0, places=6)

    def test_cache_invalidation_on_epoch_change(self) -> None:
        self.corrector.estimate_bin_prior("BIN-K", "wheat", as_of_ts=5000.0)
        inv_before = self.corrector.cache_invalidations
        # Repeat hit uses cache
        self.corrector.estimate_bin_prior("BIN-K", "wheat", as_of_ts=5000.0)
        self.assertEqual(self.corrector.cache_invalidations, inv_before)

        self.wal.record_assay_revision(
            assay_id="LAB-K1",
            bin_id="BIN-K",
            grain_type="wheat",
            sample_event_ts=1000.0,
            lab_arrival_ts=2000.0,
            mold_cfu_g=5e5,
            aflatoxin_ppb=30.0,
            spoilage_confirmed=True,
            stratum_propensity=0.3,
        )
        self.corrector.estimate_bin_prior("BIN-K", "wheat", as_of_ts=5000.0)
        self.assertEqual(self.corrector.cache_invalidations, inv_before + 1)

    def test_invalid_empty_bin_id_raises(self) -> None:
        with self.assertRaises(AssayCorrectorError):
            self.corrector.estimate_bin_prior("", "wheat", as_of_ts=1000.0)


if __name__ == "__main__":
    unittest.main()
