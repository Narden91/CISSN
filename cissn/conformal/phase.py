"""Calendar-phase Mondrian intervals with a fixed, recorded fallback policy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cissn.conformal.state_conditional import split_conformal_q_level


_SUBDAILY_PERIODS: tuple[int, ...] = (24, 48, 96, 144)


def has_real_calendar_timestamps(dataset_name: str, period: int) -> bool:
    """Return True when a dataset carries real wall-clock sub-daily timestamps.

    Solar uses a synthetic 10-minute index without observed weekdays, and daily
    or weekly datasets (`period` 7 or 52) do not have a sub-daily x weekday
    multi-period hierarchy.
    """
    return str(dataset_name).lower() != "solar" and int(period) in _SUBDAILY_PERIODS


def _parse_timestamps(timestamps) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(timestamps)
    if dates.hasnans:
        raise ValueError("Phase timestamps must not contain missing values.")
    return dates


def phase_from_timestamps(timestamps, period: int) -> np.ndarray:
    """Map first-target timestamps to daily slots, weekdays, or ISO weeks.

    Solar's loader supplies a deterministic date index, not observed timestamps.
    ISO week 53 shares bin zero with week 1 for the 52-bin annual partition.
    """
    dates = _parse_timestamps(timestamps)
    if period in _SUBDAILY_PERIODS:
        minutes = dates.hour * 60 + dates.minute
        return np.asarray(minutes // (1440 // period), dtype=np.int64)
    if period == 7:
        return np.asarray(dates.dayofweek, dtype=np.int64)
    if period == 52:
        return (np.asarray(dates.isocalendar().week, dtype=np.int64) - 1) % 52
    raise ValueError(f"Unsupported phase period: {period}.")


def is_weekend_from_timestamps(timestamps) -> np.ndarray:
    """Return causal binary weekday (0 = Mon-Fri) vs weekend (1 = Sat-Sun) indicator."""
    dates = _parse_timestamps(timestamps)
    return np.asarray(dates.dayofweek >= 5, dtype=np.int64)


def dayofweek_from_timestamps(timestamps) -> np.ndarray:
    """Return causal day-of-week index in 0..6 (0 = Monday, 6 = Sunday)."""
    dates = _parse_timestamps(timestamps)
    return np.asarray(dates.dayofweek, dtype=np.int64)


def weekday_phase_from_timestamps(timestamps, period: int) -> np.ndarray:
    """Map sub-daily timestamps to 2T weekday/weekend x slot bins (`is_weekend * T + slot`)."""
    if period not in _SUBDAILY_PERIODS:
        raise ValueError(f"Multi-period weekday x slot requires sub-daily period in {_SUBDAILY_PERIODS}; got {period}.")
    dates = _parse_timestamps(timestamps)
    slots = phase_from_timestamps(dates, period)
    weekend = is_weekend_from_timestamps(dates)
    return weekend * int(period) + slots


def weekly_phase_from_timestamps(timestamps, period: int) -> np.ndarray:
    """Map sub-daily timestamps to 7T day-of-week x slot bins (`dayofweek * T + slot`)."""
    if period not in _SUBDAILY_PERIODS:
        raise ValueError(f"Weekly day-of-week x slot requires sub-daily period in {_SUBDAILY_PERIODS}; got {period}.")
    dates = _parse_timestamps(timestamps)
    slots = phase_from_timestamps(dates, period)
    dow = dayofweek_from_timestamps(dates)
    return dow * int(period) + slots


class PhaseConformal:
    """Calibrate each phase, optionally crossed with a frozen state cluster.

    Groups below max(5, ceil(1/alpha)) use the phase quantile when available,
    otherwise the paired global quantile. No test labels enter fitting.
    """

    def __init__(self, alpha: float, period: int):
        if not 0 < alpha < 1 or period < 1:
            raise ValueError("alpha must be in (0, 1) and period must be positive.")
        self.alpha, self.period = alpha, period

    def _phases(self, values, n):
        phases = np.asarray(values)
        if phases.shape != (n,) or not np.issubdtype(phases.dtype, np.integer):
            raise ValueError("Provide one integer phase per origin.")
        if np.any((phases < 0) | (phases >= self.period)):
            raise ValueError("Phase is outside the configured period.")
        return phases

    def fit(
        self,
        residuals,
        phases,
        clusters=None,
        n_clusters=None,
        *,
        global_quantile=None,
        precomputed_phase_quantiles=None,
        grouped_indices=None,
        _skip_score_validation: bool = False,
    ):
        scores = np.asarray(residuals)
        if scores.ndim < 1 or scores.shape[0] == 0:
            raise ValueError("Residuals must be finite, non-negative, and non-empty.")
        if not _skip_score_validation and (not np.all(np.isfinite(scores)) or np.any(scores < 0)):
            raise ValueError("Residuals must be finite, non-negative, and non-empty.")
        phases = self._phases(phases, len(scores))
        minimum = max(5, int(np.ceil(1 / self.alpha)))

        def quantile_copy(values):
            n = len(values)
            q_level = split_conformal_q_level(n, self.alpha)
            k = min(int(np.ceil((n - 1) * q_level)), n - 1)
            buf = np.array(values, copy=True)
            buf.partition(k, axis=0)
            return buf[k]

        def quantile_indices(idx):
            count = int(idx.size)
            sub = scores[idx]
            q_level = split_conformal_q_level(count, self.alpha)
            k = min(int(np.ceil((count - 1) * q_level)), count - 1)
            sub.partition(k, axis=0)
            return sub[k]

        if grouped_indices is None:
            phase_counts = np.bincount(phases, minlength=self.period)
            phase_order = np.argsort(phases, kind="stable")
            phase_groups = np.split(phase_order, np.cumsum(phase_counts[:-1])) if self.period > 1 else [phase_order]
            cross_groups = None
        elif isinstance(grouped_indices, tuple) and len(grouped_indices) == 2:
            phase_groups, cross_groups = grouped_indices
        else:
            phase_groups = grouped_indices
            cross_groups = None

        self.global_quantile_ = quantile_copy(scores) if global_quantile is None else global_quantile
        self.phase_quantiles_, self.group_counts_, self.fallbacks_ = {}, {}, {}
        for phase in range(self.period):
            count = int(phase_groups[phase].size)
            if precomputed_phase_quantiles is not None:
                self.phase_quantiles_[phase] = precomputed_phase_quantiles[phase]
            elif count >= minimum:
                self.phase_quantiles_[phase] = quantile_indices(phase_groups[phase])
            else:
                self.phase_quantiles_[phase] = self.global_quantile_
            self.group_counts_[str(phase)] = count
            self.fallbacks_[str(phase)] = None if count >= minimum else "paired_global"
        self.cross_quantiles_ = None
        self._n_clusters = None
        self._cross_table = None
        if clusters is not None:
            clusters = np.asarray(clusters)
            if (clusters.shape != phases.shape or not np.issubdtype(clusters.dtype, np.integer)
                    or n_clusters is None or n_clusters < 1 or np.any((clusters < 0) | (clusters >= n_clusters))):
                raise ValueError("Provide valid frozen cluster labels and n_clusters.")
            n_clusters_int = int(n_clusters)
            if cross_groups is None:
                flat_key = phases.astype(np.int64, copy=False) * n_clusters_int + clusters.astype(np.int64, copy=False)
                total_groups = self.period * n_clusters_int
                cross_counts = np.bincount(flat_key, minlength=total_groups)
                cross_order = np.argsort(flat_key, kind="stable")
                cross_groups = (
                    np.split(cross_order, np.cumsum(cross_counts[:-1])) if total_groups > 1 else [cross_order]
                )
            self.cross_quantiles_ = {}
            for phase in range(self.period):
                phase_q = self.phase_quantiles_[phase]
                phase_fb = "phase" if self.fallbacks_[str(phase)] is None else "paired_global"
                base_idx = phase * n_clusters_int
                for cluster in range(n_clusters_int):
                    key = (phase, cluster)
                    idx = cross_groups[base_idx + cluster]
                    count = int(idx.size)
                    self.cross_quantiles_[key] = quantile_indices(idx) if count >= minimum else phase_q
                    name = f"{phase}:{cluster}"
                    self.group_counts_[name] = count
                    self.fallbacks_[name] = None if count >= minimum else phase_fb
            self._n_clusters = n_clusters_int
            self._cross_table = np.stack(
                [self.cross_quantiles_[(p, c)] for p in range(self.period) for c in range(n_clusters_int)],
                axis=0,
            ).reshape(self.period, n_clusters_int, *np.asarray(self.global_quantile_).shape)
        self._phase_table = np.stack([self.phase_quantiles_[p] for p in range(self.period)], axis=0)
        self.calibration_samples_ = len(scores)
        return self

    def half_widths(self, phases, clusters=None):
        if not hasattr(self, "phase_quantiles_"):
            raise RuntimeError("Fit phase calibration before prediction.")
        phases = self._phases(phases, len(phases))
        if self.cross_quantiles_ is None:
            if clusters is not None:
                raise ValueError("This calibrator has no state partition.")
            return self._phase_table[phases]
        clusters = np.asarray(clusters)
        if clusters.shape != phases.shape or not np.issubdtype(clusters.dtype, np.integer):
            raise ValueError("Provide one integer cluster per phase.")
        if np.any((clusters < 0) | (clusters >= self._n_clusters)):
            raise ValueError("Cluster label is outside the fitted cluster count.")
        return self._cross_table[phases, clusters]

    def stats(self):
        return {"n_calibration": self.calibration_samples_, "minimum_group_count": max(5, int(np.ceil(1 / self.alpha))),
                "counts": self.group_counts_, "fallbacks": self.fallbacks_}


class WeekdayPhaseConformal:
    """Multi-period 2T weekday/weekend x sub-daily slot Mondrian calibrator.

    Respects the nested calendar hierarchy P_0 <= P_1 <= P_2: any (slot, is_weekend)
    bin below ``m = max(5, ceil(1/alpha))`` falls back to its diurnal ``slot``
    quantile, and if that is below ``m``, to the global quantile. When all 2T bins
    meet ``m``, half-widths are identical to a flat 2T-bin ``PhaseConformal``.
    """

    def __init__(self, alpha: float, period: int):
        if not 0 < alpha < 1 or period < 1:
            raise ValueError("alpha must be in (0, 1) and period must be positive.")
        self.alpha = float(alpha)
        self.period = int(period)
        self.calibrator_: PhaseConformal | None = None
        self.min_bin_count_: int = 0
        self.all_bins_supported_: bool = False

    def _split_wkday(self, wkday_phases, n: int) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(wkday_phases)
        if arr.shape != (n,) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("Provide one integer weekday-phase per origin.")
        if np.any((arr < 0) | (arr >= 2 * self.period)):
            raise ValueError(f"Weekday phases must lie in [0, {2 * self.period - 1}].")
        return arr % self.period, arr // self.period

    def fit(self, residuals, wkday_phases, *, global_quantile=None, _skip_score_validation: bool = False):
        scores = np.asarray(residuals)
        slots, is_weekend = self._split_wkday(wkday_phases, len(scores))
        cal = PhaseConformal(self.alpha, self.period).fit(
            scores,
            slots,
            clusters=is_weekend,
            n_clusters=2,
            global_quantile=global_quantile,
            _skip_score_validation=_skip_score_validation,
        )
        self.calibrator_ = cal
        counts = np.bincount(np.asarray(wkday_phases, dtype=np.int64), minlength=2 * self.period)
        minimum = max(5, int(np.ceil(1.0 / self.alpha)))
        self.min_bin_count_ = int(counts.min())
        self.all_bins_supported_ = bool(self.min_bin_count_ >= minimum)
        return self

    def half_widths(self, wkday_phases) -> np.ndarray:
        if self.calibrator_ is None:
            raise RuntimeError("Fit weekday-phase calibration before prediction.")
        slots, is_weekend = self._split_wkday(wkday_phases, len(wkday_phases))
        return self.calibrator_.half_widths(slots, clusters=is_weekend)

    def stats(self) -> dict:
        if self.calibrator_ is None:
            raise RuntimeError("Fit weekday-phase calibration before reading stats().")
        out = dict(self.calibrator_.stats())
        out["min_bin_count"] = self.min_bin_count_
        out["all_bins_supported"] = self.all_bins_supported_
        return out


class WeeklyPhaseConformal:
    """Full 7T day-of-week x sub-daily slot calibrator with nested fallback.

    Nested fallback hierarchy: ``(slot, dow) -> (slot, is_weekend) -> slot -> global``.
    """

    def __init__(self, alpha: float, period: int):
        if not 0 < alpha < 1 or period < 1:
            raise ValueError("alpha must be in (0, 1) and period must be positive.")
        self.alpha = float(alpha)
        self.period = int(period)
        self._table: np.ndarray | None = None
        self.min_bin_count_: int = 0
        self.all_bins_supported_: bool = False
        self.fallbacks_: dict[str, str | None] = {}
        self.group_counts_: dict[str, int] = {}
        self.calibration_samples_: int = 0

    def _split_weekly(self, weekly_phases, n: int) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(weekly_phases)
        if arr.shape != (n,) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("Provide one integer weekly-phase per origin.")
        if np.any((arr < 0) | (arr >= 7 * self.period)):
            raise ValueError(f"Weekly phases must lie in [0, {7 * self.period - 1}].")
        return arr % self.period, arr // self.period

    def fit(self, residuals, weekly_phases, *, global_quantile=None, _skip_score_validation: bool = False):
        scores = np.asarray(residuals)
        if scores.ndim < 1 or scores.shape[0] == 0:
            raise ValueError("Residuals must be finite, non-negative, and non-empty.")
        if not _skip_score_validation and (not np.all(np.isfinite(scores)) or np.any(scores < 0)):
            raise ValueError("Residuals must be finite, non-negative, and non-empty.")
        slots, dow = self._split_weekly(weekly_phases, len(scores))
        wkday_phases = (dow >= 5).astype(np.int64) * self.period + slots
        wkday_cal = WeekdayPhaseConformal(self.alpha, self.period).fit(
            scores, wkday_phases, global_quantile=global_quantile, _skip_score_validation=True
        )
        assert wkday_cal.calibrator_ is not None
        wkday_table = wkday_cal.calibrator_._cross_table
        assert wkday_table is not None

        minimum = max(5, int(np.ceil(1.0 / self.alpha)))
        arr = np.asarray(weekly_phases, dtype=np.int64)
        total_bins = 7 * self.period
        counts = np.bincount(arr, minlength=total_bins)
        order = np.argsort(arr, kind="stable")
        groups = np.split(order, np.cumsum(counts[:-1]))

        q_shape = np.asarray(wkday_cal.calibrator_.global_quantile_).shape
        table = np.empty((total_bins, *q_shape), dtype=np.asarray(wkday_cal.calibrator_.global_quantile_).dtype)
        self.fallbacks_, self.group_counts_ = {}, {}
        for bin_id in range(total_bins):
            slot = bin_id % self.period
            day = bin_id // self.period
            wknd = 1 if day >= 5 else 0
            idx = groups[bin_id]
            cnt = int(idx.size)
            self.group_counts_[str(bin_id)] = cnt
            if cnt >= minimum:
                sub = scores[idx]
                q_level = split_conformal_q_level(cnt, self.alpha)
                k = min(int(np.ceil((cnt - 1) * q_level)), cnt - 1)
                sub.partition(k, axis=0)
                table[bin_id] = sub[k]
                self.fallbacks_[str(bin_id)] = None
            else:
                table[bin_id] = wkday_table[slot, wknd]
                wk_fb = wkday_cal.calibrator_.fallbacks_[f"{slot}:{wknd}"]
                self.fallbacks_[str(bin_id)] = "wkday" if wk_fb is None else wk_fb

        self._table = table
        self.min_bin_count_ = int(counts.min())
        self.all_bins_supported_ = bool(self.min_bin_count_ >= minimum)
        self.calibration_samples_ = len(scores)
        return self

    def half_widths(self, weekly_phases) -> np.ndarray:
        if self._table is None:
            raise RuntimeError("Fit weekly-phase calibration before prediction.")
        arr = np.asarray(weekly_phases)
        self._split_weekly(arr, len(arr))
        return self._table[arr]

    def stats(self) -> dict:
        return {
            "n_calibration": self.calibration_samples_,
            "minimum_group_count": max(5, int(np.ceil(1.0 / self.alpha))),
            "min_bin_count": self.min_bin_count_,
            "all_bins_supported": self.all_bins_supported_,
            "counts": self.group_counts_,
            "fallbacks": self.fallbacks_,
        }
