"""Adaptive conformal inference (Gibbs and Candes, 2021) with delayed feedback.

ACI moves the miscoverage level of each cell after every scored forecast:
``alpha_t+1 = alpha_t + gamma * (alpha - miss_t)`` (clipped to ``[0, 1]`` by
default to prevent integral wind-up under sustained distribution shift). The
half-width at origin ``t`` is the exact split-conformal order statistic of the
calibration scores at level ``alpha_t``: rank ``k = ceil((n + 1) * (1 - alpha_t))``
returns ``ordered[k - 1]`` for ``1 <= k <= n``, caps at ``ordered[n - 1]``
when ``k > n`` (including ``alpha_t <= 0``), and returns ``0.0`` when ``k <= 0``
(``alpha_t >= 1``). With ``gamma = 0``, this reproduces ``FlatConformal`` for
all ``alpha in (0, 0.5]`` and uses the exact ``k - 1`` order statistic for all
``alpha in (0, 1)``.

A multi-step forecast is fully observed only ``horizon`` steps after its origin. Origin
``i`` therefore updates the levels only for origins ``j`` with ``origins[i] + horizon <=
origins[j]``; using it earlier would read targets that lie after the forecast origin.

Unlike split conformal prediction, ACI uses the realised test errors as they arrive. A
comparison with flat CP must say that ACI uses more information.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def adaptive_conformal_quantiles(
    calibration_scores: np.ndarray,
    test_scores: np.ndarray,
    origins: np.ndarray,
    horizon: int,
    alpha: float,
    gamma: float,
    *,
    ordered_calibration_scores: np.ndarray | None = None,
    clip_alpha: bool = True,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, int | dict[str, int | float]]:
    """Per-origin, per-cell ACI half-widths.

    Args:
        calibration_scores: absolute calibration residuals, shape (n, H, C).
        test_scores: absolute test residuals in origin order, shape (T, H, C).
        origins: window start index of each test origin, increasing, shape (T,).
        horizon: forecast horizon H in time steps.
        alpha: target miscoverage level.
        gamma: ACI step size.
        ordered_calibration_scores: optional pre-sorted calibration scores of shape (n, H, C).
        clip_alpha: when True (default), project ``alpha_t`` onto ``[0.0, 1.0]``
            after each delayed feedback update to prevent integral wind-up.
        return_diagnostics: when True, return ``(half_widths, diagnostics_dict)``
            instead of ``(half_widths, n_capped)``.

    Returns:
        Half-widths of shape (T, H, C), and either ``n_capped`` (int) or a
        diagnostics dictionary containing ``n_capped``, ``n_clipped_low``,
        ``n_clipped_high``, ``n_zero_width``, ``level_min``, and ``level_max``.
    """
    if calibration_scores.ndim != 3 or test_scores.ndim != 3:
        raise ValueError("calibration_scores and test_scores must have shape (n, H, C).")
    if calibration_scores.shape[1:] != test_scores.shape[1:]:
        raise ValueError("calibration and test scores must share the (H, C) cell shape.")
    if origins.shape != (test_scores.shape[0],) or np.any(np.diff(origins) <= 0):
        raise ValueError("origins must be increasing, one per test origin.")
    if not 0 < alpha < 1 or gamma < 0:
        raise ValueError("alpha must lie in (0, 1) and gamma must be non-negative.")

    n = calibration_scores.shape[0]
    if ordered_calibration_scores is not None:
        if ordered_calibration_scores.ndim != 3 or ordered_calibration_scores.shape != calibration_scores.shape:
            raise ValueError("ordered_calibration_scores must match calibration_scores shape.")
        ordered = ordered_calibration_scores
    else:
        ordered = np.sort(calibration_scores, axis=0)
    level = np.full(test_scores.shape[1:], alpha, dtype=np.float64)
    half_widths = np.empty_like(test_scores, dtype=np.float64)
    pending: deque[int] = deque()
    n_capped = 0
    n_clipped_low = 0
    n_clipped_high = 0
    n_zero_width = 0
    level_min = float(alpha)
    level_max = float(alpha)
    h_len, c_len = test_scores.shape[1], test_scores.shape[2]
    h_idx = np.arange(h_len, dtype=np.intp)[:, None]
    c_idx = np.arange(c_len, dtype=np.intp)[None, :]
    prev_capped_step = 0
    prev_zero_step = 0
    current_hw = None
    for j in range(test_scores.shape[0]):
        updated = False
        while pending and origins[pending[0]] + horizon <= origins[j]:
            i = pending.popleft()
            level += gamma * (alpha - (test_scores[i] > half_widths[i]))
            if clip_alpha:
                n_clipped_low += int((level < 0.0).sum())
                n_clipped_high += int((level > 1.0).sum())
                np.clip(level, 0.0, 1.0, out=level)
            updated = True
        if j == 0 or updated:
            step_min = float(level.min())
            step_max = float(level.max())
            if step_min < level_min:
                level_min = step_min
            if step_max > level_max:
                level_max = step_max
            # Direct order statistic k = ceil((n + 1) * (1 - alpha_t)): exact for all alpha_t in (0, 1),
            # avoiding the +1 off-by-one introduced by ceil((k/(n+1))*(n-1)) whenever alpha_t > 0.5.
            rank = np.ceil((n + 1) * (1.0 - level)).astype(np.intp)
            prev_capped_step = int((rank > n).sum())
            prev_zero_step = int((rank <= 0).sum())
            index = np.clip(rank - 1, 0, n - 1)
            current_hw = ordered[index, h_idx, c_idx]
            if prev_zero_step:
                current_hw = np.where(rank <= 0, 0.0, current_hw)
        n_capped += prev_capped_step
        n_zero_width += prev_zero_step
        half_widths[j] = current_hw
        pending.append(j)
    if return_diagnostics:
        return half_widths, {
            "n_capped": n_capped,
            "n_clipped_low": n_clipped_low,
            "n_clipped_high": n_clipped_high,
            "n_zero_width": n_zero_width,
            "level_min": level_min,
            "level_max": level_max,
            "clip_alpha": bool(clip_alpha),
        }
    return half_widths, n_capped


def quantile_space_aci_quantiles(
    initial_quantile: np.ndarray,
    test_scores: np.ndarray,
    origins: np.ndarray,
    horizon: int,
    alpha: float,
    eta_q: float,
    *,
    gamma_floor: float = 1e-3,
    normalize_by_delay: bool = True,
    return_diagnostics: bool = True,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Unclipped delayed-feedback quantile-space ACI (Conformal P-controller).

    Maintains an unconstrained per-cell tracker ``q_trk`` in ``R`` initialized at
    the split-conformal normalized quantile ``q0 >= 0``. When ``normalize_by_delay``
    is True (default), ``eta_q`` is the delay-block gain ``eta_blk`` and the
    per-origin step is ``gamma = (eta_q / K) * max(q0, gamma_floor)`` where
    ``K = max(1, ceil(horizon / min_step))`` is the worst-case in-flight overlap
    count; this makes both burst overshoot and the finite-sample coverage bound
    ``O(1 / N_eff)`` strictly invariant to forecast horizon ``H`` and origin stride.
    Each newly resolved origin ``i`` with ``origins[i] + horizon <= origins[j]``
    updates:
        ``q_trk <- q_trk + gamma * (1{test_scores[i] > q_trk[i]} - alpha)``
    where the miss indicator strictly compares against the unclipped tracker
    ``q_trk[i]`` (preventing negative wind-up on zero-atom streams), and outputs
    non-negative normalized half-widths ``max(0.0, q_trk[j])``.
    """
    q0 = np.asarray(initial_quantile, dtype=np.float64)
    scores = np.asarray(test_scores, dtype=np.float64)
    orig = np.asarray(origins, dtype=np.int64)
    if scores.ndim < 1 or scores.shape[0] == 0:
        raise ValueError("test_scores must be non-empty.")
    if q0.shape != scores.shape[1:]:
        raise ValueError(
            f"initial_quantile shape {q0.shape} must match test_scores cell shape {scores.shape[1:]}."
        )
    if not np.all(np.isfinite(q0)) or np.any(q0 < 0.0):
        raise ValueError("initial_quantile must be finite and non-negative.")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0.0):
        raise ValueError("test_scores must be finite and non-negative.")
    if orig.shape != (scores.shape[0],) or np.any(np.diff(orig) <= 0):
        raise ValueError("origins must be strictly increasing, one per test origin.")
    if not 0.0 < alpha < 1.0 or eta_q < 0.0 or horizon < 1 or gamma_floor <= 0.0:
        raise ValueError("Require alpha in (0, 1), eta_q >= 0, horizon >= 1, gamma_floor > 0.")

    n_test = scores.shape[0]
    min_step = int(np.min(np.diff(orig))) if n_test > 1 else 1
    delay_count = max(1, int(np.ceil(horizon / min_step))) if normalize_by_delay else 1
    eff_eta = float(eta_q) / float(delay_count)
    gamma = eff_eta * np.maximum(q0, float(gamma_floor))
    q_trk = q0.copy()
    half_widths = np.empty_like(scores, dtype=np.float64)
    pending: deque[tuple[int, np.ndarray]] = deque()

    q_min = float(q0.min())
    q_max = float(q0.max())
    n_neg_tracker = 0
    n_zero_neg_atoms = 0
    tracker_misses = 0
    interval_misses = 0
    total_cells = int(scores.size)

    for j in range(n_test):
        while pending and orig[pending[0][0]] + horizon <= orig[j]:
            _, err_i = pending.popleft()
            q_trk = q_trk + gamma * (err_i - alpha)
        step_min = float(q_trk.min())
        step_max = float(q_trk.max())
        if step_min < q_min:
            q_min = step_min
        if step_max > q_max:
            q_max = step_max
        neg_mask = q_trk < 0.0
        if np.any(neg_mask):
            n_neg_tracker += int(neg_mask.sum())
            n_zero_neg_atoms += int((neg_mask & (scores[j] == 0.0)).sum())
        hw_j = np.maximum(0.0, q_trk)
        half_widths[j] = hw_j
        err_trk_j = scores[j] > q_trk
        err_int_j = scores[j] > hw_j
        tracker_misses += int(err_trk_j.sum())
        interval_misses += int(err_int_j.sum())
        pending.append((j, err_trk_j.astype(np.float64)))

    diag: dict[str, int | float] = {
        "eta_q": float(eta_q),
        "delay_count": int(delay_count),
        "eff_eta": float(eff_eta),
        "normalize_by_delay": bool(normalize_by_delay),
        "q_min": q_min,
        "q_max": q_max,
        "n_neg_tracker": int(n_neg_tracker),
        "n_zero_neg_atoms": int(n_zero_neg_atoms),
        "tracker_cov": float(1.0 - tracker_misses / total_cells),
        "interval_cov": float(1.0 - interval_misses / total_cells),
    }
    if return_diagnostics:
        return half_widths, diag
    return half_widths, diag
