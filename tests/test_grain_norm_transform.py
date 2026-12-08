from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from granary_spoil_stat.bin_sensor_ingestor import (
    BinSensorIngestor,
    ChannelQuality,
    RawTelemetryInput,
)
from granary_spoil_stat.coordinator import load_default_policy
from granary_spoil_stat.grain_norm_transform import (
    AffineScaleSpec,
    GrainNormTransform,
    UnitConversionError,
)
from granary_spoil_stat.granary_moment_tracker import GranaryMomentTracker
from granary_spoil_stat.granary_version_wal import GranaryVersionWal


class TestGrainNormTransform(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wal = GranaryVersionWal(Path(self._tmp.name) / "norm.sqlite3")
        self.base_params = load_default_policy()
        self.wal.bootstrap_policy(self.base_params)
        self.ingestor = BinSensorIngestor()
        self.norm = GrainNormTransform(self.wal)

    def tearDown(self) -> None:
        self.wal.close()
        self._tmp.cleanup()

    def test_unit_and_affine_scale_shift_invariance(self) -> None:
        temp_c, moisture_pct, co2_ppm = 24.5, 14.2, 1150.0
        rec_metric = self.ingestor.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-U1",
                grain_type="wheat",
                event_ts=1000.0,
                temp_raw=temp_c,
                temp_unit="C",
                moisture_raw=moisture_pct,
                moisture_unit="pct",
                co2_raw=co2_ppm,
                co2_unit="ppm",
            )
        )
        rec_alt = self.ingestor.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-U2",
                grain_type="wheat",
                event_ts=1000.0,
                temp_raw=temp_c * 9.0 / 5.0 + 32.0,
                temp_unit="F",
                moisture_raw=moisture_pct * 10.0,
                moisture_unit="g_per_kg",
                co2_raw=co2_ppm / 10000.0,
                co2_unit="vol_pct",
            )
        )
        rec_kelvin = self.ingestor.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-U3",
                grain_type="wheat",
                event_ts=1000.0,
                temp_raw=temp_c + 273.15,
                temp_unit="K",
                moisture_raw=moisture_pct / 100.0,
                moisture_unit="ratio",
                co2_raw=co2_ppm,
                co2_unit="ppm",
            )
        )

        f1 = self.norm.transform_reading(rec_metric)
        f2 = self.norm.transform_reading(rec_alt)
        f3 = self.norm.transform_reading(
            rec_kelvin,
            channel_affine={
                "temp": AffineScaleSpec(slope=3.2, offset=-50.0),
                "moisture": AffineScaleSpec(slope=10.0, offset=25.0),
                "co2": AffineScaleSpec(slope=0.05, offset=120.0),
            },
        )
        for cand in (f2, f3):
            self.assertAlmostEqual(f1.temp_z, cand.temp_z, places=9)
            self.assertAlmostEqual(f1.moisture_z, cand.moisture_z, places=9)
            self.assertAlmostEqual(f1.co2_z, cand.co2_z, places=9)

    def test_missing_and_stuck_channels_never_imputed_as_zero_raw(self) -> None:
        rec = self.ingestor.ingest_telemetry(
            RawTelemetryInput(
                bin_id="BIN-M0",
                grain_type="corn",
                event_ts=1100.0,
                temp_raw=None,
                moisture_raw=-999.0,
                co2_raw=720.0,
            )
        )
        feat = self.norm.transform_reading(rec)
        # Missing temp must stay neutral z=0.0, NOT (0 - 16.5)/4.2 = -3.93!
        self.assertEqual(feat.temp_z, 0.0)
        self.assertEqual(feat.moisture_z, 0.0)
        self.assertEqual(feat.canonical.temp_quality, ChannelQuality.MISSING_NOT_MEASURED)
        self.assertEqual(feat.canonical.moisture_quality, ChannelQuality.SENSOR_STUCK_SENTINEL)
        self.assertEqual(feat.missing_channels, ("temp",))
        self.assertEqual(feat.fault_channels, ("moisture",))
        self.assertAlmostEqual(feat.effective_weight_ratio, 1.0 / 3.0, places=6)
        self.assertGreater(feat.uncertainty_penalty, 0.5)

    def test_policy_update_and_rollback_invalidate_cached_profiles(self) -> None:
        rec = self.ingestor.ingest_telemetry(
            RawTelemetryInput("BIN-V", "wheat", 1200.0, temp_raw=22.5, moisture_raw=13.6, co2_raw=870.0)
        )
        f_v1 = self.norm.transform_reading(rec)
        self.assertEqual(self.norm.cache_reloads, 1)
        # Repeated call reuses cache
        self.norm.transform_reading(rec)
        self.assertEqual(self.norm.cache_reloads, 1)

        v2 = copy.deepcopy(self.base_params)
        v2["grain_baselines"]["wheat"]["temp_mean_c"] = 22.5
        self.wal.publish_policy(v2, "v2-shifted", expected_version=1)
        f_v2 = self.norm.transform_reading(rec)
        self.assertEqual(self.norm.cache_reloads, 2)
        self.assertAlmostEqual(f_v2.temp_z, 0.0, places=9)
        self.assertNotAlmostEqual(f_v1.temp_z, f_v2.temp_z, places=3)

        self.wal.rollback_policy(target_version=1, expected_version=2)
        f_rb = self.norm.transform_reading(rec)
        self.assertEqual(self.norm.cache_reloads, 3)
        self.assertAlmostEqual(f_rb.temp_z, f_v1.temp_z, places=9)

    def test_cov_feature_amplifies_joint_hotspot_and_ignores_degenerate_moments(self) -> None:
        tracker = GranaryMomentTracker()
        for i in range(6):
            tracker.update_reading("BIN-H", 20.0 + i * 1.5, 13.0 + i * 0.6, 700.0 + i * 50.0)
        rec = self.ingestor.ingest_telemetry(
            RawTelemetryInput("BIN-H", "wheat", 1500.0, temp_raw=27.5, moisture_raw=16.0, co2_raw=950.0)
        )
        feat = self.norm.transform_reading(rec, moment_bundle=tracker.snapshot_bin("BIN-H"))
        self.assertGreater(feat.temp_moisture_cov_z, 0.5)

        const_tracker = GranaryMomentTracker()
        for _ in range(5):
            const_tracker.update_reading("BIN-C", 27.5, 16.0, 950.0)
        feat_deg = self.norm.transform_reading(rec, moment_bundle=const_tracker.snapshot_bin("BIN-C"))
        self.assertEqual(feat_deg.temp_moisture_cov_z, 0.0)

    def test_heterogeneous_species_baselines_differentiate_same_moisture(self) -> None:
        rec_soy = self.ingestor.ingest_telemetry(
            RawTelemetryInput("BIN-S", "soybean", 1600.0, temp_raw=18.0, moisture_raw=13.8, co2_raw=650.0)
        )
        rec_corn = self.ingestor.ingest_telemetry(
            RawTelemetryInput("BIN-K", "corn", 1600.0, temp_raw=18.0, moisture_raw=13.8, co2_raw=650.0)
        )
        f_soy = self.norm.transform_reading(rec_soy)
        f_corn = self.norm.transform_reading(rec_corn)
        # 13.8% moisture is baseline for corn (z=0), but high-risk for soybean (z>2)
        self.assertAlmostEqual(f_corn.moisture_z, 0.0, places=6)
        self.assertGreater(f_soy.moisture_z, 2.0)

    def test_invalid_affine_slope_and_series_invariance(self) -> None:
        with self.assertRaises(UnitConversionError):
            AffineScaleSpec(slope=0.0, offset=1.0)
        with self.assertRaises(UnitConversionError):
            AffineScaleSpec(slope=-2.0, offset=0.0)
        series = [12.0, 13.5, 15.0]
        base = self.norm.transform_affine_series(series, 13.0, 1.2, AffineScaleSpec(1.0, 0.0))
        scaled = self.norm.transform_affine_series(series, 13.0, 1.2, AffineScaleSpec(4.5, -17.3))
        for a, b in zip(base, scaled):
            self.assertAlmostEqual(a, b, places=9)


if __name__ == "__main__":
    unittest.main()
