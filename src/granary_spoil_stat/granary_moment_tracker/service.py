from __future__ import annotations

import math
from typing import Iterable, Sequence

from granary_spoil_stat.granary_moment_tracker.contracts import (
    BinMomentBundle,
    BivariateSnapshot,
    ChannelName,
    MomentSnapshot,
    MomentTrackerError,
)


class RunningScalarMoments:
    """Single-pass shifted centered scalar moment accumulator with exact parallel combine."""

    def __init__(self, constant_tol: float = 1e-12) -> None:
        self._constant_tol = float(constant_tol)
        self._count: int = 0
        self._anchor: float = 0.0
        self._mean_u: float = 0.0
        self._m2: float = 0.0
        self._min_val: float | None = None
        self._max_val: float | None = None

    @property
    def count(self) -> int:
        return self._count

    @property
    def mean(self) -> float:
        if self._count == 0:
            return 0.0
        return self._anchor + self._mean_u

    def variance(self, ddof: int = 0) -> float:
        denom = self._count - ddof
        if denom <= 0:
            return 0.0
        return max(0.0, self._m2 / denom)

    def std(self, ddof: int = 0) -> float:
        return math.sqrt(self.variance(ddof=ddof))

    @property
    def is_constant(self) -> bool:
        if self._count < 2:
            return True
        return self.variance(ddof=0) <= self._constant_tol

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise MomentTrackerError(f"Non-finite observation rejected: {value!r}")
        x = float(value)
        if self._count == 0:
            self._count = 1
            self._anchor = x
            self._mean_u = 0.0
            self._m2 = 0.0
            self._min_val = x
            self._max_val = x
            return
        u = x - self._anchor
        self._count += 1
        delta = u - self._mean_u
        self._mean_u += delta / self._count
        delta2 = u - self._mean_u
        self._m2 += delta * delta2
        if self._m2 < 0.0 and self._m2 > -1e-15:
            self._m2 = 0.0
        if self._min_val is None or x < self._min_val:
            self._min_val = x
        if self._max_val is None or x > self._max_val:
            self._max_val = x

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def combine(self, other: RunningScalarMoments) -> RunningScalarMoments:
        merged = RunningScalarMoments(constant_tol=max(self._constant_tol, other._constant_tol))
        if self._count == 0:
            merged._copy_from(other)
            return merged
        if other._count == 0:
            merged._copy_from(self)
            return merged
        na = self._count
        nb = other._count
        total = na + nb
        delta = (other._anchor - self._anchor) + (other._mean_u - self._mean_u)
        merged._count = total
        merged._anchor = self._anchor
        merged._mean_u = self._mean_u + delta * (nb / total)
        merged._m2 = self._m2 + other._m2 + (delta * delta) * (na * nb / total)
        merged._min_val = (
            self._min_val
            if other._min_val is None
            else (other._min_val if self._min_val is None else min(self._min_val, other._min_val))
        )
        merged._max_val = (
            self._max_val
            if other._max_val is None
            else (other._max_val if self._max_val is None else max(self._max_val, other._max_val))
        )
        return merged

    def _copy_from(self, src: RunningScalarMoments) -> None:
        self._count = src._count
        self._anchor = src._anchor
        self._mean_u = src._mean_u
        self._m2 = src._m2
        self._min_val = src._min_val
        self._max_val = src._max_val

    def safe_z_score(self, value: float, ddof: int = 0, deviation_cap: float = 6.0) -> tuple[float, bool]:
        if not math.isfinite(value):
            raise MomentTrackerError(f"Non-finite value for standardization: {value!r}")
        if self._count == 0:
            return 0.0, True
        diff = float(value) - self.mean
        sigma = self.std(ddof=ddof)
        if self._count < 2 or sigma <= math.sqrt(self._constant_tol):
            if abs(diff) <= math.sqrt(self._constant_tol):
                return 0.0, True
            bounded = math.copysign(min(deviation_cap, abs(diff)), diff)
            return bounded, True
        return diff / sigma, False

    def snapshot(self, ddof: int = 0) -> MomentSnapshot:
        var = self.variance(ddof=ddof)
        return MomentSnapshot(
            count=self._count,
            mean=self.mean,
            m2=max(0.0, self._m2),
            variance=var,
            std=math.sqrt(var),
            min_val=self._min_val,
            max_val=self._max_val,
            is_constant=self.is_constant,
            anchor=self._anchor,
        )


class RunningBivariateMoments:
    """Single-pass shifted centered covariance tracker supporting parallel chunk merging."""

    def __init__(self, constant_tol: float = 1e-12) -> None:
        self._constant_tol = float(constant_tol)
        self._count: int = 0
        self._anchor_x: float = 0.0
        self._anchor_y: float = 0.0
        self._mean_ux: float = 0.0
        self._mean_uy: float = 0.0
        self._m2_x: float = 0.0
        self._m2_y: float = 0.0
        self._c_xy: float = 0.0

    @property
    def count(self) -> int:
        return self._count

    def update(self, x_val: float, y_val: float) -> None:
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            raise MomentTrackerError("Non-finite bivariate pair rejected")
        x = float(x_val)
        y = float(y_val)
        if self._count == 0:
            self._count = 1
            self._anchor_x = x
            self._anchor_y = y
            self._mean_ux = 0.0
            self._mean_uy = 0.0
            self._m2_x = 0.0
            self._m2_y = 0.0
            self._c_xy = 0.0
            return
        ux = x - self._anchor_x
        uy = y - self._anchor_y
        self._count += 1
        dx = ux - self._mean_ux
        dy = uy - self._mean_uy
        self._mean_ux += dx / self._count
        self._mean_uy += dy / self._count
        dx2 = ux - self._mean_ux
        dy2 = uy - self._mean_uy
        self._m2_x += dx * dx2
        self._m2_y += dy * dy2
        self._c_xy += dx * dy2

    def combine(self, other: RunningBivariateMoments) -> RunningBivariateMoments:
        merged = RunningBivariateMoments(constant_tol=max(self._constant_tol, other._constant_tol))
        if self._count == 0:
            merged._copy_from(other)
            return merged
        if other._count == 0:
            merged._copy_from(self)
            return merged
        na = self._count
        nb = other._count
        total = na + nb
        dx = (other._anchor_x - self._anchor_x) + (other._mean_ux - self._mean_ux)
        dy = (other._anchor_y - self._anchor_y) + (other._mean_uy - self._mean_uy)
        factor = na * nb / total
        merged._count = total
        merged._anchor_x = self._anchor_x
        merged._anchor_y = self._anchor_y
        merged._mean_ux = self._mean_ux + dx * (nb / total)
        merged._mean_uy = self._mean_uy + dy * (nb / total)
        merged._m2_x = self._m2_x + other._m2_x + dx * dx * factor
        merged._m2_y = self._m2_y + other._m2_y + dy * dy * factor
        merged._c_xy = self._c_xy + other._c_xy + dx * dy * factor
        return merged

    def _copy_from(self, src: RunningBivariateMoments) -> None:
        self._count = src._count
        self._anchor_x = src._anchor_x
        self._anchor_y = src._anchor_y
        self._mean_ux = src._mean_ux
        self._mean_uy = src._mean_uy
        self._m2_x = src._m2_x
        self._m2_y = src._m2_y
        self._c_xy = src._c_xy

    def snapshot(self, ddof: int = 0) -> BivariateSnapshot:
        if self._count == 0:
            return BivariateSnapshot(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        denom = self._count - ddof
        if denom <= 0:
            return BivariateSnapshot(
                count=self._count,
                mean_x=self._anchor_x + self._mean_ux,
                mean_y=self._anchor_y + self._mean_uy,
                var_x=0.0,
                var_y=0.0,
                covariance=0.0,
                correlation=0.0,
                degenerate=True,
            )
        vx = max(0.0, self._m2_x / denom)
        vy = max(0.0, self._m2_y / denom)
        cov = self._c_xy / denom
        if vx <= self._constant_tol or vy <= self._constant_tol:
            return BivariateSnapshot(
                count=self._count,
                mean_x=self._anchor_x + self._mean_ux,
                mean_y=self._anchor_y + self._mean_uy,
                var_x=vx,
                var_y=vy,
                covariance=cov,
                correlation=0.0,
                degenerate=True,
            )
        corr = max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))
        return BivariateSnapshot(
            count=self._count,
            mean_x=self._anchor_x + self._mean_ux,
            mean_y=self._anchor_y + self._mean_uy,
            var_x=vx,
            var_y=vy,
            covariance=cov,
            correlation=corr,
            degenerate=False,
        )


class _BinChannelState:
    def __init__(self) -> None:
        self.channels: dict[ChannelName, RunningScalarMoments] = {
            ChannelName.TEMP_C: RunningScalarMoments(),
            ChannelName.MOISTURE_PCT: RunningScalarMoments(),
            ChannelName.CO2_PPM: RunningScalarMoments(),
        }
        self.temp_moisture = RunningBivariateMoments()
        self.temp_co2 = RunningBivariateMoments()
        self.skipped_missing = 0
        self.skipped_fault = 0


class GranaryMomentTracker:
    """Tracks per-silo streaming moments and supports exact associative batch merging."""

    def __init__(self) -> None:
        self._bins: dict[str, _BinChannelState] = {}

    def _state_for(self, bin_id: str) -> _BinChannelState:
        state = self._bins.get(bin_id)
        if state is None:
            state = _BinChannelState()
            self._bins[bin_id] = state
        return state

    def update_reading(
        self,
        bin_id: str,
        temp_c: float | None,
        moisture_pct: float | None,
        co2_ppm: float | None,
        missing_channels: int = 0,
        fault_channels: int = 0,
    ) -> None:
        state = self._state_for(bin_id)
        state.skipped_missing += int(missing_channels)
        state.skipped_fault += int(fault_channels)
        if temp_c is not None:
            state.channels[ChannelName.TEMP_C].update(temp_c)
        if moisture_pct is not None:
            state.channels[ChannelName.MOISTURE_PCT].update(moisture_pct)
        if co2_ppm is not None:
            state.channels[ChannelName.CO2_PPM].update(co2_ppm)
        if temp_c is not None and moisture_pct is not None:
            state.temp_moisture.update(temp_c, moisture_pct)
        if temp_c is not None and co2_ppm is not None:
            state.temp_co2.update(temp_c, co2_ppm)

    def combine(self, other: GranaryMomentTracker) -> GranaryMomentTracker:
        merged = GranaryMomentTracker()
        all_bins = sorted(set(self._bins) | set(other._bins))
        for bin_id in all_bins:
            left = self._bins.get(bin_id)
            right = other._bins.get(bin_id)
            target = merged._state_for(bin_id)
            if left is None and right is not None:
                for ch in ChannelName:
                    target.channels[ch] = target.channels[ch].combine(right.channels[ch])
                target.temp_moisture = target.temp_moisture.combine(right.temp_moisture)
                target.temp_co2 = target.temp_co2.combine(right.temp_co2)
                target.skipped_missing = right.skipped_missing
                target.skipped_fault = right.skipped_fault
            elif right is None and left is not None:
                for ch in ChannelName:
                    target.channels[ch] = target.channels[ch].combine(left.channels[ch])
                target.temp_moisture = target.temp_moisture.combine(left.temp_moisture)
                target.temp_co2 = target.temp_co2.combine(left.temp_co2)
                target.skipped_missing = left.skipped_missing
                target.skipped_fault = left.skipped_fault
            elif left is not None and right is not None:
                for ch in ChannelName:
                    target.channels[ch] = left.channels[ch].combine(right.channels[ch])
                target.temp_moisture = left.temp_moisture.combine(right.temp_moisture)
                target.temp_co2 = left.temp_co2.combine(right.temp_co2)
                target.skipped_missing = left.skipped_missing + right.skipped_missing
                target.skipped_fault = left.skipped_fault + right.skipped_fault
        return merged

    @classmethod
    def merge_partitions(cls, partitions: Sequence[GranaryMomentTracker]) -> GranaryMomentTracker:
        acc = cls()
        for part in partitions:
            acc = acc.combine(part)
        return acc

    def channel_accumulator(self, bin_id: str, channel: ChannelName) -> RunningScalarMoments:
        return self._state_for(bin_id).channels[channel]

    def snapshot_bin(self, bin_id: str, ddof: int = 0) -> BinMomentBundle:
        state = self._state_for(bin_id)
        return BinMomentBundle(
            bin_id=bin_id,
            temp=state.channels[ChannelName.TEMP_C].snapshot(ddof=ddof),
            moisture=state.channels[ChannelName.MOISTURE_PCT].snapshot(ddof=ddof),
            co2=state.channels[ChannelName.CO2_PPM].snapshot(ddof=ddof),
            temp_moisture=state.temp_moisture.snapshot(ddof=ddof),
            temp_co2=state.temp_co2.snapshot(ddof=ddof),
            skipped_missing=state.skipped_missing,
            skipped_fault=state.skipped_fault,
        )

    def reset_bin(self, bin_id: str) -> None:
        self._bins.pop(bin_id, None)

    def list_bins(self) -> list[str]:
        return sorted(self._bins)
