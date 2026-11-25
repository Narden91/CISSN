"""Calendar-phase Mondrian intervals with a fixed, recorded fallback policy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cissn.conformal.state_conditional import split_conformal_q_level


def phase_from_timestamps(timestamps, period: int) -> np.ndarray:
    """Map first-target timestamps to daily slots, weekdays, or ISO weeks.

    Solar's loader supplies a deterministic date index, not observed timestamps.
    ISO week 53 shares bin zero with week 1 for the 52-bin annual partition.
    """
    dates = pd.DatetimeIndex(timestamps)
    if dates.hasnans:
        raise ValueError("Phase timestamps must not contain missing values.")
    if period in (24, 96, 144):
        minutes = dates.hour * 60 + dates.minute
        return np.asarray(minutes // (1440 // period), dtype=np.int64)
    if period == 7:
        return np.asarray(dates.dayofweek, dtype=np.int64)
    if period == 52:
        return (np.asarray(dates.isocalendar().week, dtype=np.int64) - 1) % 52
    raise ValueError(f"Unsupported phase period: {period}.")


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
