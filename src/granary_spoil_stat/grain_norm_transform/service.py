from __future__ import annotations

import math
from typing import Mapping

from granary_spoil_stat.bin_sensor_ingestor.contracts import (
    ChannelQuality,
    GrainType,
    IngestedTelemetry,
    SensorChannelReading,
)
from granary_spoil_stat.grain_norm_transform.contracts import (
    AffineScaleSpec,
    CanonicalChannels,
    GrainBaselineProfile,
    NormalizedFeatureVector,
    UnitConversionError,
)
from granary_spoil_stat.granary_moment_tracker.contracts import BinMomentBundle
from granary_spoil_stat.granary_version_wal.contracts import StateEpochToken
from granary_spoil_stat.granary_version_wal.service import GranaryVersionWal

_MIN_SCALE_FLOOR = 1e-6


class GrainNormTransform:
    """Normalizes heterogeneous grain sensor units with affine invariance and version-bound caching."""

    def __init__(self, wal: GranaryVersionWal) -> None:
        self._wal = wal
        self._cached_token: StateEpochToken | None = None
        self._profiles: dict[GrainType, GrainBaselineProfile] = {}
        self._cache_reloads: int = 0

    @property
    def cache_reloads(self) -> int:
        return self._cache_reloads

    @property
    def cached_token(self) -> StateEpochToken | None:
        return self._cached_token

    def _ensure_fresh_profiles(self) -> tuple[StateEpochToken, dict[GrainType, GrainBaselineProfile]]:
        live_token = self._wal.current_epoch_token()
        if self._cached_token is not None and live_token.matches(self._cached_token):
            return live_token, self._profiles
        policy = self._wal.get_active_policy()
        raw_baselines = policy.section("grain_baselines")
        rebuilt: dict[GrainType, GrainBaselineProfile] = {}
        for grain_key, cfg in raw_baselines.items():
            grain = GrainType.parse(grain_key)
            temp_scale = float(cfg.get("temp_scale_c", 4.0))
            moist_scale = float(cfg.get("moisture_scale_pct", 1.0))
            co2_scale = float(cfg.get("co2_scale_ppm", 200.0))
            if temp_scale <= 0.0 or moist_scale <= 0.0 or co2_scale <= 0.0:
                raise UnitConversionError(f"Non-positive baseline scale for grain {grain.value}")
            rebuilt[grain] = GrainBaselineProfile(
                grain_type=grain,
                temp_mean_c=float(cfg.get("temp_mean_c", 18.0)),
                temp_scale_c=temp_scale,
                moisture_mean_pct=float(cfg.get("moisture_mean_pct", 13.0)),
                moisture_scale_pct=moist_scale,
                co2_mean_ppm=float(cfg.get("co2_mean_ppm", 650.0)),
                co2_scale_ppm=co2_scale,
                unit_price_cny_per_ton=float(cfg.get("unit_price_cny_per_ton", 2800.0)),
                safe_moisture_cap_pct=float(cfg.get("safe_moisture_cap_pct", 14.0)),
            )
        self._profiles = rebuilt
        self._cached_token = live_token
        self._cache_reloads += 1
        return live_token, self._profiles

    def get_profile(self, grain_type: GrainType | str) -> GrainBaselineProfile:
        _, profiles = self._ensure_fresh_profiles()
        grain = GrainType.parse(grain_type)
        profile = profiles.get(grain)
        if profile is None:
            raise UnitConversionError(f"No baseline profile registered for grain {grain.value}")
        return profile

    @staticmethod
    def convert_temp_to_c(reading: SensorChannelReading) -> float | None:
        if not reading.is_observed or reading.raw_value is None:
            return None
        val = float(reading.raw_value)
        unit = reading.unit.strip().upper()
        if unit == "C":
            return val
        if unit == "F":
            return (val - 32.0) * (5.0 / 9.0)
        if unit == "K":
            return val - 273.15
        raise UnitConversionError(f"Unsupported temperature unit: {reading.unit!r}")

    @staticmethod
    def convert_moisture_to_pct(reading: SensorChannelReading) -> float | None:
        if not reading.is_observed or reading.raw_value is None:
            return None
        val = float(reading.raw_value)
        unit = reading.unit.strip().lower()
        if unit == "pct":
            return val
        if unit == "g_per_kg":
            return val / 10.0
        if unit == "ratio":
            return val * 100.0
        raise UnitConversionError(f"Unsupported moisture unit: {reading.unit!r}")

    @staticmethod
    def convert_co2_to_ppm(reading: SensorChannelReading) -> float | None:
        if not reading.is_observed or reading.raw_value is None:
            return None
        val = float(reading.raw_value)
        unit = reading.unit.strip().lower()
        if unit == "ppm":
            return val
        if unit == "vol_pct":
            return val * 10000.0
        raise UnitConversionError(f"Unsupported CO2 unit: {reading.unit!r}")

    def to_canonical(self, telemetry: IngestedTelemetry) -> CanonicalChannels:
        return CanonicalChannels(
            temp_c=self.convert_temp_to_c(telemetry.temp),
            moisture_pct=self.convert_moisture_to_pct(telemetry.moisture),
            co2_ppm=self.convert_co2_to_ppm(telemetry.co2),
            temp_quality=telemetry.temp.quality,
            moisture_quality=telemetry.moisture.quality,
            co2_quality=telemetry.co2.quality,
        )

    @staticmethod
    def standardize_scalar(
        value: float | None,
        location: float,
        scale: float,
        affine: AffineScaleSpec | None = None,
    ) -> float:
        if value is None:
            return 0.0
        eff_val = value
        eff_loc = location
        eff_scale = scale
        if affine is not None:
            eff_val = affine.forward(value)
            eff_loc, eff_scale = affine.scale_location(location, scale)
        safe_scale = max(_MIN_SCALE_FLOOR, abs(eff_scale))
        return (eff_val - eff_loc) / safe_scale

    def transform_reading(
        self,
        telemetry: IngestedTelemetry,
        moment_bundle: BinMomentBundle | None = None,
        channel_affine: Mapping[str, AffineScaleSpec] | None = None,
    ) -> NormalizedFeatureVector:
        token, profiles = self._ensure_fresh_profiles()
        profile = profiles.get(telemetry.grain_type)
        if profile is None:
            raise UnitConversionError(f"Missing baseline for grain {telemetry.grain_type.value}")
        canonical = self.to_canonical(telemetry)
        aff = channel_affine or {}

        temp_z = self.standardize_scalar(
            canonical.temp_c,
            profile.temp_mean_c,
            profile.temp_scale_c,
            aff.get("temp"),
        )
        moisture_z = self.standardize_scalar(
            canonical.moisture_pct,
            profile.moisture_mean_pct,
            profile.moisture_scale_pct,
            aff.get("moisture"),
        )
        co2_z = self.standardize_scalar(
            canonical.co2_ppm,
            profile.co2_mean_ppm,
            profile.co2_scale_ppm,
            aff.get("co2"),
        )

        # Blend joint thermal-moisture trend correlation if non-degenerate
        cov_z = 0.0
        if (
            moment_bundle is not None
            and not moment_bundle.temp_moisture.degenerate
            and moment_bundle.temp_moisture.count >= 3
        ):
            corr = moment_bundle.temp_moisture.correlation
            if math.isfinite(corr) and temp_z > 0.0 and moisture_z > 0.0:
                cov_z = max(0.0, corr) * min(4.0, math.sqrt(temp_z * moisture_z))

        quality_map = {
            "temp": canonical.temp_quality,
            "moisture": canonical.moisture_quality,
            "co2": canonical.co2_quality,
        }
        observed_mask = {ch: q == ChannelQuality.OBSERVED for ch, q in quality_map.items()}
        missing_channels = tuple(
            ch for ch, q in quality_map.items() if q == ChannelQuality.MISSING_NOT_MEASURED
        )
        fault_channels = tuple(
            ch for ch, q in quality_map.items() if q == ChannelQuality.SENSOR_STUCK_SENTINEL
        )

        observed_cnt = sum(1 for ok in observed_mask.values() if ok)
        effective_weight_ratio = observed_cnt / 3.0
        uncertainty_penalty = 0.12 * len(missing_channels) + 0.40 * len(fault_channels)

        return NormalizedFeatureVector(
            bin_id=telemetry.bin_id,
            grain_type=telemetry.grain_type,
            event_ts=telemetry.event_ts,
            policy_version=token.policy_version,
            state_epoch=token.state_epoch,
            temp_z=temp_z,
            moisture_z=moisture_z,
            co2_z=co2_z,
            temp_moisture_cov_z=cov_z,
            observed_mask=observed_mask,
            missing_channels=missing_channels,
            fault_channels=fault_channels,
            effective_weight_ratio=effective_weight_ratio,
            uncertainty_penalty=uncertainty_penalty,
            canonical=canonical,
        )

    def transform_affine_series(
        self,
        values: list[float],
        location: float,
        scale: float,
        affine: AffineScaleSpec,
    ) -> list[float]:
        loc_t, scale_t = affine.scale_location(location, scale)
        safe_scale = max(_MIN_SCALE_FLOOR, abs(scale_t))
        return [(affine.forward(v) - loc_t) / safe_scale for v in values]
