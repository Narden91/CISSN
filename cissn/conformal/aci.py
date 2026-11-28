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
