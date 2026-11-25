"""Paired inference on per-origin interval scores."""
from __future__ import annotations

import numpy as np


def _prefix_block_means(
    data_2d: np.ndarray,
    block_len: int,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Compute moving-block bootstrap means for all columns simultaneously.

    Preserves the exact chunk-64 ``np.random.default_rng(seed)`` draw sequence
    of the scalar bootstrap functions while running in ``O(n_boot * n_blocks)``
    via a ``float64`` prefix-sum table.
    """
    data_2d = np.asarray(data_2d, dtype=np.float64)
    if data_2d.ndim != 2 or data_2d.shape[0] == 0 or data_2d.shape[1] == 0 or not np.all(np.isfinite(data_2d)):
        raise ValueError("data_2d must be a non-empty, finite, two-dimensional array.")
    n = data_2d.shape[0]
    if not 1 <= block_len <= n:
        raise ValueError(f"block_len must be in [1, {n}]; got {block_len}.")
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")

    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block_len)
    rem = n - (n_blocks - 1) * block_len
    means = np.empty((n_boot, data_2d.shape[1]), dtype=np.float64)

    if block_len == 1:
        for start in range(0, n_boot, 64):
            size = min(64, n_boot - start)
            starts = rng.integers(0, n, size=(size, n_blocks))
            means[start:start + size] = data_2d[starts].mean(axis=1)
        return means

    cs = np.zeros((n + 1, data_2d.shape[1]), dtype=np.float64)
    np.cumsum(data_2d, axis=0, out=cs[1:])
    # Chunk draws so RNG order matches the scalar version and memory stays bounded.
    for start in range(0, n_boot, 64):
        size = min(64, n_boot - start)
        starts = rng.integers(0, n - block_len + 1, size=(size, n_blocks))
        if rem == block_len:
            tot = (cs[starts + block_len] - cs[starts]).sum(axis=1)
        else:
            tot = cs[starts[:, -1] + rem] - cs[starts[:, -1]]
            if n_blocks > 1:
                tot = tot + (cs[starts[:, :-1] + block_len] - cs[starts[:, :-1]]).sum(axis=1)
        means[start:start + size] = tot / n
    return means


def moving_block_bootstrap_ratio_ci(
    state: np.ndarray,
    flat: np.ndarray,
    block: int,
    n_boot: int,
    seed: int,
    confidence: float = 0.95,
) -> dict:
    """Paired ratio-of-means interval; resample the denominator with the numerator."""
    state, flat = np.asarray(state, dtype=np.float64), np.asarray(flat, dtype=np.float64)
    if (state.ndim != 1 or state.size == 0 or flat.shape != state.shape
            or not np.all(np.isfinite(state)) or not np.all(np.isfinite(flat))
            or np.any(flat <= 0)):
        raise ValueError("Provide aligned finite one-dimensional scores with positive flat scores.")
    n = state.size
    if not 1 <= block <= n or n_boot < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid block length, resample count, or confidence.")
    means = _prefix_block_means(np.column_stack((state, flat)), block, n_boot, seed)
    ratios = means[:, 0] / means[:, 1] - 1
    tail = (1 - confidence) / 2
    low, high = np.quantile(ratios, [tail, 1 - tail])
    return {"mean": float(state.mean() / flat.mean() - 1), "ci_low": float(low), "ci_high": float(high),
            "n_origins": n, "block_len": int(block), "n_boot": int(n_boot), "seed": int(seed),
            "confidence": float(confidence)}


def moving_block_bootstrap_ci(
    delta: np.ndarray,
    block_len: int,
    n_boot: int,
    seed: int,
    confidence: float = 0.95,
) -> dict:
    """Percentile CI for the mean of a chronologically ordered paired difference.

    Forecast origins at stride 1 share targets whenever they are closer than the
    horizon, so an i.i.d. resample understates the variance. Resampling blocks
    of consecutive origins keeps that dependence inside each block. Choose
    ``block_len >= pred_len``; a shorter block still cuts the dependence at its
    edges and gives an interval that is too narrow.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 1 or delta.size == 0 or not np.all(np.isfinite(delta)):
        raise ValueError("delta must be a non-empty, finite, one-dimensional array.")
    n = delta.size
    if not 1 <= block_len <= n:
        raise ValueError(f"block_len must be in [1, {n}]; got {block_len}.")
    if n_boot < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("n_boot must be positive and confidence must be in (0, 1).")

    means = _prefix_block_means(delta[:, None], block_len, n_boot, seed)[:, 0]
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return {
        "mean": float(delta.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_origins": int(n),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "confidence": float(confidence),
    }


def moving_block_bootstrap_ci_batch(
    deltas: np.ndarray,
    block_len: int,
    n_boot: int,
    seed: int,
    confidence: float = 0.95,
) -> list[dict]:
    """Batched percentile CIs for multiple columns sharing the same origin grid."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim != 2 or deltas.shape[0] == 0 or deltas.shape[1] == 0 or not np.all(np.isfinite(deltas)):
        raise ValueError("deltas must be a non-empty, finite, two-dimensional array.")
    n = deltas.shape[0]
    if not 1 <= block_len <= n:
        raise ValueError(f"block_len must be in [1, {n}]; got {block_len}.")
    if n_boot < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("n_boot must be positive and confidence must be in (0, 1).")

    means = _prefix_block_means(deltas, block_len, n_boot, seed)
    tail = (1.0 - confidence) / 2.0
    bounds = np.quantile(means, [tail, 1.0 - tail], axis=0)
    col_means = deltas.mean(axis=0)
    return [
        {
            "mean": float(col_means[j]),
            "ci_low": float(bounds[0, j]),
            "ci_high": float(bounds[1, j]),
            "n_origins": int(n),
            "block_len": int(block_len),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "confidence": float(confidence),
        }
        for j in range(deltas.shape[1])
    ]


def moving_block_bootstrap_paired_batch(
    deltas: np.ndarray,
    state: np.ndarray,
    flat: np.ndarray,
    block_len: int,
    n_boot: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[list[dict], dict]:
    """Compute batched difference CIs and a paired ratio-of-means CI in one pass."""
    deltas_2d = np.asarray(deltas, dtype=np.float64)
    if deltas_2d.ndim == 1:
        deltas_2d = deltas_2d[:, None]
    state_1d = np.asarray(state, dtype=np.float64)
    flat_1d = np.asarray(flat, dtype=np.float64)
    if (deltas_2d.ndim != 2 or deltas_2d.shape[0] == 0 or deltas_2d.shape[1] == 0
            or not np.all(np.isfinite(deltas_2d))
            or state_1d.ndim != 1 or state_1d.shape != (deltas_2d.shape[0],)
            or flat_1d.shape != state_1d.shape
            or not np.all(np.isfinite(state_1d)) or not np.all(np.isfinite(flat_1d))
            or np.any(flat_1d <= 0)):
        raise ValueError("Provide aligned finite scores with positive flat scores.")
    n = deltas_2d.shape[0]
    if not 1 <= block_len <= n or n_boot < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Invalid block length, resample count, or confidence.")

    k = deltas_2d.shape[1]
    stacked = np.column_stack((deltas_2d, state_1d, flat_1d))
    means = _prefix_block_means(stacked, block_len, n_boot, seed)
    tail = (1.0 - confidence) / 2.0
    delta_bounds = np.quantile(means[:, :k], [tail, 1.0 - tail], axis=0)
    col_means = deltas_2d.mean(axis=0)
    ci_list = [
        {
            "mean": float(col_means[j]),
            "ci_low": float(delta_bounds[0, j]),
            "ci_high": float(delta_bounds[1, j]),
            "n_origins": int(n),
            "block_len": int(block_len),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "confidence": float(confidence),
        }
        for j in range(k)
    ]
    ratios = means[:, k] / means[:, k + 1] - 1.0
    r_lo, r_hi = np.quantile(ratios, [tail, 1.0 - tail])
    ratio_ci = {
        "mean": float(state_1d.mean() / flat_1d.mean() - 1.0),
        "ci_low": float(r_lo),
        "ci_high": float(r_hi),
        "n_origins": int(n),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "confidence": float(confidence),
    }
    return ci_list, ratio_ci
