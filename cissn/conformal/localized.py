"""Localized, embedding-based, RevIN-stat, and phase-normalized conformal predictors.

Every method enforces strict calibration separation: any learned parameter
(K-Means centroids, PCA projection, softmax temperature beta, ridge scales, or
CalSelect choice) is fitted strictly on the conditioning half D_fit, and split
conformal quantiles are calibrated on the disjoint paired half D_q. The only
exceptions are explicit deterministic full-calibration calendar methods
(`phase_full`, `phase_coarse_full`) and the final refit of `CalSelectConformal`
over the three zero-parameter calendar partitions, all of which use zero test
labels.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cissn.baselines.flat_conformal import FlatConformal
from cissn.conformal.aci import adaptive_conformal_quantiles, quantile_space_aci_quantiles
from cissn.conformal.phase import PhaseConformal, WeekdayPhaseConformal
from cissn.conformal.state_conditional import (
    StateConditionalConformal,
    StateScaledConformal,
    split_conformal_q_level,
)
from cissn.models.encoder import DisentangledStateEncoder

DEFAULT_BETA_GRID: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)


def _split_chronological_halves(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n < 4:
        raise ValueError(f"Need at least 4 calibration origins for chronological splitting; got {n}.")
    mid = n // 2
    return np.arange(0, mid, dtype=np.int64), np.arange(mid, n, dtype=np.int64)


def _validate_scores(scores: np.ndarray, name: str = "scores") -> np.ndarray:
    arr = np.asarray(scores)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64)
    if arr.ndim < 1 or arr.shape[0] == 0:
        raise ValueError(f"{name} must have a non-empty leading sample axis.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return arr


def _validate_alpha(alpha: float) -> float:
    val = float(alpha)
    if not 0.0 < val < 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha}.")
    return val


def _mean_winkler_from_residuals(residuals: np.ndarray, half_widths: np.ndarray, alpha: float) -> float:
    """Mean symmetric-interval Winkler score from absolute residuals and half-widths."""
    hw = np.broadcast_to(half_widths, residuals.shape)
    inv_alpha2 = 2.0 / alpha
    total = 0.0
    n_obs = residuals.shape[0]
    for start in range(0, n_obs, 128):
        stop = min(start + 128, n_obs)
        r = residuals[start:stop]
        w = hw[start:stop]
        excess = np.maximum(r - w, 0.0)
        total += float((2.0 * w + inv_alpha2 * excess).sum(dtype=np.float64))
    return total / float(residuals.size)


def _normalize_weights_with_test(
    weights: np.ndarray,
    test_weight: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Normalize calibration weights alongside a test-point weight w_{n+1}.

    When `test_weight` is None, uses the Kish effective-sample-size self-weight
    ``u_{n+1} = sum_i u_i^2 / sum_i u_i`` so that ``w_{n+1} = 1 / (n_eff + 1)``.
    For uniform calibration weights this reduces identically to ``w_i = w_{n+1}
    = 1 / (n + 1)``; for a uniform k-cluster indicator it gives ``1 / (k + 1)``.
    """
    w = np.asarray(weights, dtype=np.float64)
    single_query = w.ndim == 1
    if single_query:
        w = w[None, :]
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"weights must have shape (n,) or (T, n); got {weights.shape}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative.")

    sum_w = w.sum(axis=1)
    if np.any(sum_w <= 0.0):
        raise ValueError("Each query must have a strictly positive sum of calibration weights.")

    if test_weight is None:
        tw = np.sum(w * w, axis=1) / sum_w
    else:
        tw_arr = np.asarray(test_weight, dtype=np.float64)
        if tw_arr.ndim == 0:
            tw = np.full(w.shape[0], float(tw_arr), dtype=np.float64)
        elif tw_arr.shape == (w.shape[0],):
            tw = tw_arr
        else:
            raise ValueError(
                f"test_weight must be a scalar or shape ({w.shape[0]},); got {tw_arr.shape}."
            )
        if not np.all(np.isfinite(tw)) or np.any(tw < 0.0):
            raise ValueError("test_weight must be finite and non-negative.")

    denom = sum_w + tw
    if np.any(denom <= 0.0):
        raise ValueError("Total weight (sum(weights) + test_weight) must be strictly positive.")
    norm_w = w / denom[:, None]
    norm_tw = tw / denom
    return norm_w, norm_tw, single_query


def _weights_are_uniform(norm_w: np.ndarray, norm_tw: np.ndarray) -> bool:
    n = norm_w.shape[1]
    target = 1.0 / (n + 1.0)
    return bool(
        np.max(np.abs(norm_w - target)) <= 1e-12
        and np.max(np.abs(norm_tw - target)) <= 1e-12
    )


def _split_rank_index(n: int, alpha: float) -> int:
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    return min(max(rank, 1), n) - 1


def weighted_conformal_quantiles_multi_alpha(
    scores: np.ndarray,
    weights: np.ndarray,
    alphas: Sequence[float],
    *,
    test_weight: float | np.ndarray | None = None,
    precomputed_order: np.ndarray | None = None,
    precomputed_sorted: np.ndarray | None = None,
    use_gpu: bool = False,
    gpu_device: Optional[torch.device] = None,
    _gpu_cache: Optional[dict] = None,
) -> dict[float, np.ndarray]:
    """Compute exact Barber et al. (2023) weighted split-CP quantiles for multiple alphas.

    For calibration scores r_1, ..., r_n >= 0 and normalized weights
    w_i(x) >= 0 with test-point weight w_{n+1}(x) >= 0 (sum_i w_i + w_{n+1} = 1),
    returns inf{z : sum_{i: r_i <= z} w_i(x) >= 1 - alpha}, capped at max_i r_i
    when sum_i w_i(x) < 1 - alpha (matching finite-interval split CP).

    When all weights are equal (w_i = w_{n+1} = 1/(n+1)), returns the exact
    standard split-conformal order statistic k = min(ceil((n+1)(1-alpha)), n).
    """
    alpha_list = [_validate_alpha(a) for a in alphas]
    if not alpha_list:
        raise ValueError("alphas must be non-empty.")

    scores_arr = np.asarray(scores)
    if scores_arr.ndim < 1 or scores_arr.shape[0] == 0:
        raise ValueError("scores must have a non-empty leading sample axis.")
    if precomputed_sorted is None or precomputed_order is None:
        if not np.all(np.isfinite(scores_arr)) or np.any(scores_arr < 0):
            raise ValueError("scores must be finite and non-negative.")

    n = scores_arr.shape[0]
    cell_shape = scores_arr.shape[1:]
    n_cells = int(math.prod(cell_shape)) if cell_shape else 1
    norm_w, norm_tw, single_query = _normalize_weights_with_test(weights, test_weight=test_weight)
    if norm_w.shape[1] != n:
        raise ValueError(
            f"weights length ({norm_w.shape[1]}) must match calibration sample count ({n})."
        )
    n_queries = norm_w.shape[0]

    # Exact O(1) fast path when weights are strictly uniform (e.g., beta == 0).
    if _weights_are_uniform(norm_w, norm_tw):
        if precomputed_sorted is not None:
            sorted_2d = precomputed_sorted.reshape(n, n_cells)
        else:
            sorted_2d = np.sort(scores_arr.reshape(n, n_cells), axis=0)
        results: dict[float, np.ndarray] = {}
        for a in alpha_list:
            idx = _split_rank_index(n, a)
            q = np.asarray(sorted_2d[idx], dtype=np.float64).reshape(cell_shape)
            if single_query:
                results[a] = q if cell_shape else float(q)
            else:
                out = np.broadcast_to(q, (n_queries, *cell_shape)).copy()
                results[a] = out
        return results

    # Prepare sorted scores and permutation once (reusable across calls).
    use_gpu_cache_ready = (
        _gpu_cache is not None and "order_tm" in _gpu_cache and "sorted_tm" in _gpu_cache
    )
    order_2d = None
    sorted_2d = None
    if precomputed_order is not None and precomputed_sorted is not None:
        order_2d = precomputed_order.reshape(n, n_cells)
        sorted_2d = precomputed_sorted.reshape(n, n_cells)
    elif not (use_gpu and torch.cuda.is_available() and use_gpu_cache_ready):
        scores_2d = scores_arr.reshape(n, n_cells)
        order_2d = np.argsort(scores_2d, axis=0).astype(np.int32, copy=False)
        sorted_2d = np.take_along_axis(scores_2d, order_2d, axis=0)

    # Tolerance absorbs float64 cumulative-sum rounding (~n * 2.2e-16) without
    # perturbing genuine probability mass steps.
    tol = max(1e-12, 32.0 * n * np.finfo(np.float64).eps)
    thresholds = [max(0.0, (1.0 - a) - tol) for a in alpha_list]

    work_ops = n_queries * n * n_cells
    run_on_gpu = bool(use_gpu and torch.cuda.is_available() and work_ops >= 2_000_000)

    if run_on_gpu:
        device = gpu_device if gpu_device is not None else torch.device("cuda")
        if use_gpu_cache_ready:
            order_tm = _gpu_cache["order_tm"]
            sorted_tm = _gpu_cache["sorted_tm"]
        else:
            assert order_2d is not None and sorted_2d is not None
            order_tm = torch.as_tensor(order_2d.T, dtype=torch.int32, device=device).contiguous()
            sorted_tm = torch.as_tensor(
                sorted_2d.T, dtype=torch.float32 if scores_arr.dtype == np.float32 else torch.float64, device=device
            ).contiguous()
            if _gpu_cache is not None:
                _gpu_cache["order_tm"] = order_tm
                _gpu_cache["sorted_tm"] = sorted_tm

        w_gpu = torch.as_tensor(norm_w, dtype=torch.float64, device=device)
        out_dtype = np.float32 if scores_arr.dtype == np.float32 else np.float64
        outs = {a: np.empty((n_queries, n_cells), dtype=out_dtype) for a in alpha_list}

        # Choose tile sizes so working buffer (bt * mc * n * 8 bytes) stays ~128 MB.
        target_elems = 16_000_000
        mc_size = min(n_cells, max(64, min(512, target_elems // max(n, 1))))
        bt_size = max(1, min(n_queries, target_elems // max(mc_size * n, 1)))
        bt_size = min(bt_size, 32)
        thr_vec = torch.tensor(thresholds, dtype=torch.float64, device=device)

        with torch.no_grad():
            for m0 in range(0, n_cells, mc_size):
                m1 = min(n_cells, m0 + mc_size)
                mc = m1 - m0
                ord_c = order_tm[m0:m1]          # (mc, n)
                srt_c = sorted_tm[m0:m1]         # (mc, n)
                ord_flat = ord_c.reshape(-1).long()
                row_idx = torch.arange(mc, device=device).unsqueeze(0).unsqueeze(-1)
                chunk_gpu = torch.empty((n_queries, mc, len(alpha_list)), dtype=srt_c.dtype, device=device)
                for t0 in range(0, n_queries, bt_size):
                    t1 = min(n_queries, t0 + bt_size)
                    bt = t1 - t0
                    w_ord = w_gpu[t0:t1][:, ord_flat].reshape(bt, mc, n)
                    cs = torch.cumsum(w_ord, dim=-1)
                    thr_t = thr_vec.view(1, 1, len(alpha_list)).expand(bt, mc, len(alpha_list)).contiguous()
                    idx = torch.searchsorted(cs, thr_t, side="left")
                    idx = torch.clamp(idx, max=n - 1)
                    chunk_gpu[t0:t1] = srt_c[row_idx, idx]
                chunk_cpu = chunk_gpu.cpu().numpy().astype(out_dtype, copy=False)
                for a_i, a in enumerate(alpha_list):
                    outs[a][:, m0:m1] = chunk_cpu[:, :, a_i]
        results = {}
        for a in alpha_list:
            arr = outs[a].reshape((n_queries, *cell_shape))
            if single_query:
                q = arr[0]
                results[a] = q if cell_shape else float(q)
            else:
                results[a] = arr
        return results

    # Exact CPU float64 path (chunked over cells and queries for bounded RAM).
    if order_2d is None or sorted_2d is None:
        scores_2d = scores_arr.reshape(n, n_cells)
        order_2d = np.argsort(scores_2d, axis=0).astype(np.int32, copy=False)
        sorted_2d = np.take_along_axis(scores_2d, order_2d, axis=0)
    out_dtype = np.float32 if scores_arr.dtype == np.float32 else np.float64
    outs = {a: np.empty((n_queries, n_cells), dtype=out_dtype) for a in alpha_list}
    mc_size = min(n_cells, max(1, 2_000_000 // max(n, 1)))
    for m0 in range(0, n_cells, mc_size):
        m1 = min(n_cells, m0 + mc_size)
        ord_c = order_2d[:, m0:m1]       # (n, mc)
        srt_c = sorted_2d[:, m0:m1]      # (n, mc)
        col_idx = np.arange(m1 - m0)
        for q_idx in range(n_queries):
            w_ord = norm_w[q_idx][ord_c]  # (n, mc)
            cs = np.cumsum(w_ord, axis=0)
            for a, thr in zip(alpha_list, thresholds):
                ge = cs >= thr
                has_ge = ge[-1]
                pos = np.argmax(ge, axis=0)
                pos = np.where(has_ge, pos, n - 1)
                outs[a][q_idx, m0:m1] = srt_c[pos, col_idx]

    results = {}
    for a in alpha_list:
        arr = outs[a].reshape((n_queries, *cell_shape))
        if single_query:
            q = arr[0]
            results[a] = q if cell_shape else float(q)
        else:
            results[a] = arr
    return results


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    *,
    test_weight: float | np.ndarray | None = None,
    precomputed_order: np.ndarray | None = None,
    precomputed_sorted: np.ndarray | None = None,
    use_gpu: bool = False,
    gpu_device: Optional[torch.device] = None,
    _gpu_cache: Optional[dict] = None,
) -> np.ndarray | float:
    """Exact Barber et al. (2023) weighted split-conformal quantile for one alpha."""
    a = _validate_alpha(alpha)
    return weighted_conformal_quantiles_multi_alpha(
        scores,
        weights,
        [a],
        test_weight=test_weight,
        precomputed_order=precomputed_order,
        precomputed_sorted=precomputed_sorted,
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        _gpu_cache=_gpu_cache,
    )[a]


def revin_standardize_windows(lookbacks: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Causal per-window, per-channel RevIN standardization (zero target leakage).

    Args:
        lookbacks: Array of shape ``(N, L, C)`` containing only historical inputs.
        eps: Variance floor matching ``cissn.models.revin.RevIN`` (default 1e-5).
    """
    raw = np.asarray(lookbacks)
    dtype = np.float32 if raw.dtype == np.float32 else np.float64
    x = raw.astype(dtype, copy=False)
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0:
        raise ValueError(f"lookbacks must have non-empty shape (N, L, C); got {x.shape}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("lookbacks must contain only finite values.")
    mean = x.mean(axis=1, keepdims=True)
    var = np.var(x, axis=1, keepdims=True)
    std = np.sqrt(var + dtype(eps))
    return (x - mean) / std


def extract_revin_stats(lookbacks: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Extract strictly causal 4-D input-window RevIN statistics per origin.

    Returns ``u_t = [mean_d(mu_{t,d}), std_d(mu_{t,d}), mean_d(log sigma_{t,d}),
    std_d(log sigma_{t,d})]`` of shape ``(N, 4)``. Only input lookback windows
    are used; future targets never enter.
    """
    x = np.asarray(lookbacks, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0:
        raise ValueError(f"lookbacks must have non-empty shape (N, L, C); got {x.shape}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("lookbacks must contain only finite values.")
    mu = x.mean(axis=1)                             # (N, C)
    sigma = np.sqrt(np.var(x, axis=1) + float(eps)) # (N, C)
    log_sigma = np.log(sigma)
    feats = np.column_stack(
        [
            mu.mean(axis=1),
            mu.std(axis=1, ddof=0),
            log_sigma.mean(axis=1),
            log_sigma.std(axis=1, ddof=0),
        ]
    )
    return feats


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2-D non-empty feature matrix; got {arr.shape}.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 1e-12)


def _cosine_softmax_weights(
    query_unit: np.ndarray,
    key_unit: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unnormalized softmax weights and Kish test-point self-weights."""
    if beta < 0.0 or not math.isfinite(beta):
        raise ValueError(f"beta must be finite and non-negative; got {beta}.")
    n_q = query_unit.shape[0]
    n_k = key_unit.shape[0]
    if beta == 0.0:
        return np.ones((n_q, n_k), dtype=np.float64), np.ones(n_q, dtype=np.float64)
    sim = query_unit @ key_unit.T  # (n_q, n_k) in [-1, 1]
    shifted = beta * (sim - sim.max(axis=1, keepdims=True))
    u = np.exp(shifted)
    sum_u = u.sum(axis=1)
    test_w = np.sum(u * u, axis=1) / sum_u
    return u, test_w


def _effective_sample_sizes(weights: np.ndarray) -> np.ndarray:
    sum_w = weights.sum(axis=1)
    sum_w2 = np.sum(weights * weights, axis=1)
    return (sum_w * sum_w) / np.maximum(sum_w2, 1e-30)


class _CosineWeightedConformalBase:
    """Shared cosine-softmax weighted conformal predictor with D_fit beta selection."""

    def __init__(
        self,
        alpha: float = 0.1,
        beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
        use_gpu: bool = False,
        gpu_device: Optional[torch.device] = None,
    ):
        self.alpha = _validate_alpha(alpha)
        grid = sorted(float(b) for b in beta_grid)
        if not grid or any(b < 0.0 or not math.isfinite(b) for b in grid):
            raise ValueError("beta_grid must be non-empty finite non-negative floats.")
        self.beta_grid = tuple(grid)
        self.use_gpu = bool(use_gpu)
        self.gpu_device = gpu_device

        self.beta_: Optional[float] = None
        self.beta_validation_losses_: dict[float, float] = {}
        self._cal_unit_features: Optional[np.ndarray] = None
        self._cal_scores: Optional[np.ndarray] = None
        self._precomputed_order: Optional[np.ndarray] = None
        self._precomputed_sorted: Optional[np.ndarray] = None
        self._gpu_cache: Optional[dict] = None
        self.last_n_eff_summary_: Optional[dict[str, float]] = None

    def _fit_representation(self, raw_fit: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _transform_representation(self, raw_inputs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit(self, fit_inputs: np.ndarray, fit_residuals: np.ndarray) -> "_CosineWeightedConformalBase":
        """Fit representation & select temperature beta strictly on D_fit."""
        r_fit = _validate_scores(fit_residuals, "fit_residuals")
        unit_fit = self._fit_representation(fit_inputs)
        if unit_fit.shape[0] != r_fit.shape[0]:
            raise ValueError("fit_inputs and fit_residuals must share sample count.")

        idx_mem, idx_val = _split_chronological_halves(r_fit.shape[0])
        mem_feats, val_feats = unit_fit[idx_mem], unit_fit[idx_val]
        mem_res, val_res = r_fit[idx_mem], r_fit[idx_val]

        n_mem = mem_res.shape[0]
        n_cells = int(math.prod(mem_res.shape[1:])) if mem_res.ndim > 1 else 1
        mem_2d = mem_res.reshape(n_mem, n_cells)
        mem_order = np.argsort(mem_2d, axis=0)
        mem_sorted = np.take_along_axis(mem_2d, mem_order, axis=0)
        gpu_cache: dict = {}

        best_beta = self.beta_grid[0]
        best_loss = math.inf
        self.beta_validation_losses_ = {}
        for beta in self.beta_grid:
            weights, tw = _cosine_softmax_weights(val_feats, mem_feats, beta)
            hw = weighted_conformal_quantile(
                mem_res,
                weights,
                self.alpha,
                test_weight=tw,
                precomputed_order=mem_order,
                precomputed_sorted=mem_sorted,
                use_gpu=self.use_gpu,
                gpu_device=self.gpu_device,
                _gpu_cache=gpu_cache if self.use_gpu else None,
            )
            loss = _mean_winkler_from_residuals(val_res, np.asarray(hw), self.alpha)
            self.beta_validation_losses_[float(beta)] = float(loss)
            # Strict `<` breaks ties toward smaller beta since beta_grid is sorted ascending.
            if loss < best_loss:
                best_loss = loss
                best_beta = float(beta)

        self.beta_ = best_beta
        return self

    def fit_betas_multi_alpha(
        self,
        fit_inputs: np.ndarray,
        fit_residuals: np.ndarray,
        alphas: Sequence[float],
        *,
        max_val_origins: Optional[int] = 512,
        precomputed_fit_mem_cache: Optional[dict] = None,
    ) -> dict[float, float]:
        """Fit representation once and select beta per alpha on D_fit in one pass per beta."""
        alpha_list = [_validate_alpha(a) for a in alphas]
        r_fit = _validate_scores(fit_residuals, "fit_residuals")
        unit_fit = self._fit_representation(fit_inputs)
        if unit_fit.shape[0] != r_fit.shape[0]:
            raise ValueError("fit_inputs and fit_residuals must share sample count.")

        idx_mem, idx_val = _split_chronological_halves(r_fit.shape[0])
        if max_val_origins is not None and len(idx_val) > max_val_origins:
            # Chronologically evenly spaced validation queries across D_fit,2 (avoids
            # scoring 1800 99%-overlapping windows on large H*C while keeping all D_fit,1 memory).
            pick = np.linspace(0, len(idx_val) - 1, int(max_val_origins), dtype=np.int64)
            idx_val = idx_val[pick]
        mem_feats, val_feats = unit_fit[idx_mem], unit_fit[idx_val]
        mem_res, val_res = r_fit[idx_mem], r_fit[idx_val]

        n_mem = mem_res.shape[0]
        n_cells = int(math.prod(mem_res.shape[1:])) if mem_res.ndim > 1 else 1
        mem_order = None
        mem_sorted = None
        gpu_cache: dict = precomputed_fit_mem_cache if precomputed_fit_mem_cache is not None else {}
        if self.use_gpu and torch.cuda.is_available():
            if "order_tm" not in gpu_cache or "sorted_tm" not in gpu_cache:
                dev = self.gpu_device if self.gpu_device is not None else torch.device("cuda")
                m_t = torch.as_tensor(mem_res.reshape(n_mem, n_cells), device=dev)
                ord_t = torch.argsort(m_t, dim=0)
                srt_t = torch.gather(m_t, 0, ord_t)
                gpu_cache["order_tm"] = ord_t.T.to(torch.int32).contiguous()
                gpu_cache["sorted_tm"] = srt_t.T.contiguous()
                del m_t, ord_t, srt_t
            if "sorted_2d_cpu" in gpu_cache:
                mem_sorted = gpu_cache["sorted_2d_cpu"]
            else:
                mem_sorted = gpu_cache["sorted_tm"].T.cpu().numpy()
                gpu_cache["sorted_2d_cpu"] = mem_sorted
        else:
            mem_2d = mem_res.reshape(n_mem, n_cells)
            mem_order = np.argsort(mem_2d, axis=0).astype(np.int32, copy=False)
            mem_sorted = np.take_along_axis(mem_2d, mem_order, axis=0)

        best_beta = {a: self.beta_grid[0] for a in alpha_list}
        best_loss = {a: math.inf for a in alpha_list}
        losses_by_alpha: dict[float, dict[float, float]] = {a: {} for a in alpha_list}

        use_gpu_winkler = bool(
            self.use_gpu
            and torch.cuda.is_available()
            and (len(idx_val) * n_mem * n_cells >= 2_000_000)
            and "order_tm" in gpu_cache
            and "sorted_tm" in gpu_cache
        )
        val_res_gpu = None
        if use_gpu_winkler:
            dev = self.gpu_device if self.gpu_device is not None else torch.device("cuda")
            val_res_gpu = torch.as_tensor(val_res.reshape(len(idx_val), n_cells), dtype=torch.float64, device=dev)
            order_tm_fit = gpu_cache["order_tm"]
            sorted_tm_fit = gpu_cache["sorted_tm"]
            tol_fit = max(1e-12, 32.0 * n_mem * np.finfo(np.float64).eps)
            thr_vec_fit = torch.tensor(
                [max(0.0, (1.0 - a) - tol_fit) for a in alpha_list], dtype=torch.float64, device=dev
            )
            inv_alpha2_vec = torch.tensor([2.0 / a for a in alpha_list], dtype=torch.float64, device=dev)
            target_elems = 16_000_000
            mc_size = min(n_cells, max(64, min(512, target_elems // max(n_mem, 1))))
            bt_size = min(32, max(1, min(len(idx_val), target_elems // max(mc_size * n_mem, 1))))

        for beta in self.beta_grid:
            weights, tw = _cosine_softmax_weights(val_feats, mem_feats, beta)
            if beta == 0.0 or not use_gpu_winkler:
                hws = weighted_conformal_quantiles_multi_alpha(
                    mem_res,
                    weights,
                    alpha_list,
                    test_weight=tw,
                    precomputed_order=mem_order,
                    precomputed_sorted=mem_sorted,
                    use_gpu=self.use_gpu,
                    gpu_device=self.gpu_device,
                    _gpu_cache=gpu_cache if self.use_gpu else None,
                )
                for a in alpha_list:
                    loss = _mean_winkler_from_residuals(val_res, np.asarray(hws[a]), a)
                    losses_by_alpha[a][float(beta)] = float(loss)
                    if loss < best_loss[a]:
                        best_loss[a] = loss
                        best_beta[a] = float(beta)
            else:
                # Streamed on-GPU exact Winkler accumulation: zero large GPU->CPU transfers!
                norm_w, _, _ = _normalize_weights_with_test(weights, test_weight=tw)
                w_gpu = torch.as_tensor(norm_w, dtype=torch.float64, device=dev)
                totals = torch.zeros(len(alpha_list), dtype=torch.float64, device=dev)
                with torch.no_grad():
                    for m0 in range(0, n_cells, mc_size):
                        m1 = min(n_cells, m0 + mc_size)
                        mc = m1 - m0
                        ord_flat = order_tm_fit[m0:m1].reshape(-1).long()
                        srt_c = sorted_tm_fit[m0:m1]
                        row_idx = torch.arange(mc, device=dev).unsqueeze(0).unsqueeze(-1)
                        for t0 in range(0, len(idx_val), bt_size):
                            t1 = min(len(idx_val), t0 + bt_size)
                            bt = t1 - t0
                            w_ord = w_gpu[t0:t1][:, ord_flat].reshape(bt, mc, n_mem)
                            cs = torch.cumsum(w_ord, dim=-1)
                            thr_t = thr_vec_fit.view(1, 1, len(alpha_list)).expand(bt, mc, len(alpha_list)).contiguous()
                            idx = torch.clamp(torch.searchsorted(cs, thr_t, side="left"), max=n_mem - 1)
                            hw_t = srt_c[row_idx, idx].to(torch.float64)  # (bt, mc, A)
                            vr_t = val_res_gpu[t0:t1, m0:m1].unsqueeze(-1)  # (bt, mc, 1)
                            excess = torch.clamp(vr_t - hw_t, min=0.0)
                            totals += (2.0 * hw_t + inv_alpha2_vec.view(1, 1, -1) * excess).sum(dim=(0, 1))
                losses_cpu = (totals / float(val_res.size)).cpu().tolist()
                for a, loss in zip(alpha_list, losses_cpu):
                    losses_by_alpha[a][float(beta)] = float(loss)
                    if loss < best_loss[a]:
                        best_loss[a] = loss
                        best_beta[a] = float(beta)
        del val_res_gpu

        if precomputed_fit_mem_cache is None:
            gpu_cache.clear()
        self.beta_by_alpha_ = best_beta
        self.beta_validation_losses_by_alpha_ = losses_by_alpha
        self.beta_ = best_beta[self.alpha] if self.alpha in best_beta else best_beta[alpha_list[0]]
        self.beta_validation_losses_ = (
            losses_by_alpha[self.alpha] if self.alpha in losses_by_alpha else losses_by_alpha[alpha_list[0]]
        )
        return dict(best_beta)

    def half_widths_for_alpha_betas(
        self,
        test_inputs: np.ndarray,
        beta_by_alpha: dict[float, float],
    ) -> tuple[dict[float, np.ndarray], dict[float, dict[str, float]]]:
        """Compute half-widths grouping alphas that share the same selected beta."""
        if self._cal_scores is None or self._cal_unit_features is None:
            raise RuntimeError("Fit and calibrate before predicting half_widths.")
        by_beta: dict[float, list[float]] = {}
        for a, b in beta_by_alpha.items():
            by_beta.setdefault(float(b), []).append(_validate_alpha(a))

        unit_test = self._transform_representation(test_inputs)
        widths_out: dict[float, np.ndarray] = {}
        neff_out: dict[float, dict[str, float]] = {}
        for beta, a_list in by_beta.items():
            weights, tw = _cosine_softmax_weights(unit_test, self._cal_unit_features, beta)
            n_eff = _effective_sample_sizes(weights)
            summary = {
                "mean": float(n_eff.mean()),
                "median": float(np.median(n_eff)),
                "min": float(n_eff.min()),
                "max": float(n_eff.max()),
            }
            hws = weighted_conformal_quantiles_multi_alpha(
                self._cal_scores,
                weights,
                a_list,
                test_weight=tw,
                precomputed_order=self._precomputed_order,
                precomputed_sorted=self._precomputed_sorted,
                use_gpu=self.use_gpu,
                gpu_device=self.gpu_device,
                _gpu_cache=self._gpu_cache,
            )
            for a in a_list:
                widths_out[a] = np.asarray(hws[a])
                neff_out[a] = summary
        return widths_out, neff_out

    def calibrate(
        self,
        cal_inputs: np.ndarray,
        cal_residuals: np.ndarray,
        *,
        precomputed_order: np.ndarray | None = None,
        precomputed_sorted: np.ndarray | None = None,
        gpu_cache: Optional[dict] = None,
    ) -> "_CosineWeightedConformalBase":
        """Store D_q representations and scores for weighted quantile inference."""
        if self.beta_ is None:
            raise RuntimeError("Call fit() on D_fit before calibrate() on D_q.")
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        unit_cal = self._transform_representation(cal_inputs)
        if unit_cal.shape[0] != r_cal.shape[0]:
            raise ValueError("cal_inputs and cal_residuals must share sample count.")
        self._cal_unit_features = unit_cal
        self._cal_scores = r_cal
        has_gpu_cache = gpu_cache is not None and "order_tm" in gpu_cache and "sorted_tm" in gpu_cache
        if precomputed_order is not None and precomputed_sorted is not None:
            self._precomputed_order = precomputed_order
            self._precomputed_sorted = precomputed_sorted
        elif self.use_gpu and torch.cuda.is_available() and has_gpu_cache:
            self._precomputed_order = None
            self._precomputed_sorted = precomputed_sorted
        else:
            n_c = r_cal.shape[0]
            n_cells = int(math.prod(r_cal.shape[1:])) if r_cal.ndim > 1 else 1
            r2d = r_cal.reshape(n_c, n_cells)
            self._precomputed_order = np.argsort(r2d, axis=0).astype(np.int32, copy=False)
            self._precomputed_sorted = np.take_along_axis(r2d, self._precomputed_order, axis=0)
        self._gpu_cache = gpu_cache if gpu_cache is not None else ({} if self.use_gpu else None)
        return self

    def weights_for(self, test_inputs: np.ndarray, beta: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """Return unnormalized softmax weights and Kish test-point weights for test inputs."""
        if self._cal_unit_features is None or self.beta_ is None:
            raise RuntimeError("Fit and calibrate before computing weights.")
        use_beta = self.beta_ if beta is None else float(beta)
        unit_test = self._transform_representation(test_inputs)
        return _cosine_softmax_weights(unit_test, self._cal_unit_features, use_beta)

    def half_widths(self, test_inputs: np.ndarray, alpha: Optional[float] = None) -> np.ndarray:
        """Compute localized conformal half-widths for test_inputs."""
        if self._cal_scores is None or self._cal_unit_features is None or self.beta_ is None:
            raise RuntimeError("Fit and calibrate before predicting half_widths.")
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        weights, tw = self.weights_for(test_inputs)
        n_eff = _effective_sample_sizes(weights)
        self.last_n_eff_summary_ = {
            "mean": float(n_eff.mean()),
            "median": float(np.median(n_eff)),
            "min": float(n_eff.min()),
            "max": float(n_eff.max()),
        }
        return np.asarray(
            weighted_conformal_quantile(
                self._cal_scores,
                weights,
                use_alpha,
                test_weight=tw,
                precomputed_order=self._precomputed_order,
                precomputed_sorted=self._precomputed_sorted,
                use_gpu=self.use_gpu,
                gpu_device=self.gpu_device,
                _gpu_cache=self._gpu_cache,
            )
        )

    def half_widths_multi_alpha(
        self,
        test_inputs: np.ndarray,
        alphas: Sequence[float],
    ) -> dict[float, np.ndarray]:
        """Compute localized half-widths for multiple alphas in one cumulative-sum pass."""
        if self._cal_scores is None or self._cal_unit_features is None or self.beta_ is None:
            raise RuntimeError("Fit and calibrate before predicting half_widths.")
        weights, tw = self.weights_for(test_inputs)
        n_eff = _effective_sample_sizes(weights)
        self.last_n_eff_summary_ = {
            "mean": float(n_eff.mean()),
            "median": float(np.median(n_eff)),
            "min": float(n_eff.min()),
            "max": float(n_eff.max()),
        }
        return weighted_conformal_quantiles_multi_alpha(
            self._cal_scores,
            weights,
            alphas,
            test_weight=tw,
            precomputed_order=self._precomputed_order,
            precomputed_sorted=self._precomputed_sorted,
            use_gpu=self.use_gpu,
            gpu_device=self.gpu_device,
            _gpu_cache=self._gpu_cache,
        )


class HopCPTLocalizedConformal(_CosineWeightedConformalBase):
    """HopCPT-style attention-weighted localized conformal predictor (Auer et al., 2023).

    Applies causal per-window RevIN standardization to lookback windows
    ``X`` of shape ``(N, L, C)``, L2-normalizes the flattened shape vector, and
    weights calibration residuals by ``exp(beta * <x_tilde, x_tilde_i>)``.
    Temperature ``beta`` is selected strictly on ``D_fit`` via chronological
    split minimizing Winkler loss (ties broken toward smaller ``beta``).
    At ``beta = 0``, recovers exact `Flat paired` split conformal prediction.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
        eps: float = 1e-5,
        use_gpu: bool = False,
        gpu_device: Optional[torch.device] = None,
    ):
        super().__init__(alpha=alpha, beta_grid=beta_grid, use_gpu=use_gpu, gpu_device=gpu_device)
        self.eps = float(eps)

    def _encode(self, lookbacks: np.ndarray) -> np.ndarray:
        std_windows = revin_standardize_windows(lookbacks, eps=self.eps)
        flat = std_windows.reshape(std_windows.shape[0], -1)
        return _l2_normalize_rows(flat)

    def _fit_representation(self, raw_fit: np.ndarray) -> np.ndarray:
        return self._encode(raw_fit)

    def _transform_representation(self, raw_inputs: np.ndarray) -> np.ndarray:
        return self._encode(raw_inputs)


class EchoStateReservoir:
    """Fixed untrained Echo-State Network reservoir with exact spectral radius."""

    def __init__(
        self,
        input_dim: int,
        reservoir_dim: int = 32,
        spectral_radius: float = 0.9,
        input_scale: float = 1.0,
        seed: int = 0,
    ):
        if input_dim <= 0 or reservoir_dim <= 0:
            raise ValueError("input_dim and reservoir_dim must be positive.")
        if not 0.0 < spectral_radius < 1.0:
            raise ValueError(f"spectral_radius must lie in (0, 1); got {spectral_radius}.")
        self.input_dim = int(input_dim)
        self.reservoir_dim = int(reservoir_dim)
        self.spectral_radius = float(spectral_radius)
        self.input_scale = float(input_scale)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        w_res = rng.standard_normal((self.reservoir_dim, self.reservoir_dim))
        eigvals = np.linalg.eigvals(w_res)
        max_eig = float(np.max(np.abs(eigvals)))
        if max_eig <= 1e-12:
            w_res = np.eye(self.reservoir_dim, dtype=np.float64) * self.spectral_radius
        else:
            w_res = w_res * (self.spectral_radius / max_eig)
        self.W_res = w_res.astype(np.float64)
        self.W_in = (
            rng.standard_normal((self.input_dim, self.reservoir_dim))
            * (self.input_scale / math.sqrt(self.input_dim))
        ).astype(np.float64)

    def transform(
        self,
        std_windows: np.ndarray,
        *,
        use_gpu: bool = False,
        gpu_device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Roll the untrained reservoir over standardized lookbacks ``(N, L, C) -> (N, reservoir_dim)``."""
        raw = np.asarray(std_windows)
        if raw.ndim != 3 or raw.shape[2] != self.input_dim:
            raise ValueError(
                f"Expected standardized lookbacks (N, L, {self.input_dim}); got {raw.shape}."
            )
        n_samples, seq_len, _ = raw.shape
        if use_gpu and torch.cuda.is_available() and n_samples * seq_len * self.input_dim >= 500_000:
            dev = gpu_device if gpu_device is not None else torch.device("cuda")
            w_in_t = torch.as_tensor(self.W_in, dtype=torch.float64, device=dev)
            w_res_t = torch.as_tensor(self.W_res.T, dtype=torch.float64, device=dev)
            out = np.empty((n_samples, self.reservoir_dim), dtype=np.float64)
            with torch.no_grad():
                for start in range(0, n_samples, 1024):
                    stop = min(start + 1024, n_samples)
                    x_t = torch.as_tensor(np.ascontiguousarray(raw[start:stop]), dtype=torch.float64, device=dev)
                    proj = torch.matmul(x_t, w_in_t)  # (B, L, D_res)
                    h = torch.zeros((stop - start, self.reservoir_dim), dtype=torch.float64, device=dev)
                    for step in range(seq_len):
                        h = torch.tanh(torch.matmul(h, w_res_t) + proj[:, step, :])
                    out[start:stop] = h.cpu().numpy()
            return out

        # Project in chunks to keep peak memory small on wide datasets (Solar C=137, Traffic C=862).
        w_in = self.W_in.astype(np.float64, copy=False)
        w_res_t = self.W_res.T.astype(np.float64, copy=False)
        out = np.empty((n_samples, self.reservoir_dim), dtype=np.float64)
        for start in range(0, n_samples, 512):
            stop = min(start + 512, n_samples)
            proj = np.asarray(raw[start:stop], dtype=np.float64) @ w_in
            h = np.zeros((stop - start, self.reservoir_dim), dtype=np.float64)
            for step in range(seq_len):
                h = np.tanh(h @ w_res_t + proj[:, step, :])
            out[start:stop] = h
        return out


class ReservoirLocalizedConformal(_CosineWeightedConformalBase):
    """ResCP-style untrained echo-state reservoir localized CP (Neglia et al., ICLR 2026).

    Rolls a fixed untrained Echo-State reservoir (spectral radius 0.9, default
    32 units) over causally RevIN-standardized lookback windows, standardizes
    final states strictly on ``D_fit``, and applies cosine-softmax weighted
    conformal quantiles with ``beta`` tuned on ``D_fit``.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        reservoir_dim: int = 32,
        spectral_radius: float = 0.9,
        beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
        seed: int = 0,
        eps: float = 1e-5,
        use_gpu: bool = False,
        gpu_device: Optional[torch.device] = None,
    ):
        super().__init__(alpha=alpha, beta_grid=beta_grid, use_gpu=use_gpu, gpu_device=gpu_device)
        self.reservoir_dim = int(reservoir_dim)
        self.spectral_radius = float(spectral_radius)
        self.seed = int(seed)
        self.eps = float(eps)
        self.reservoir_: Optional[EchoStateReservoir] = None
        self.scaler_: Optional[StandardScaler] = None

    def extract_states(self, lookbacks: np.ndarray) -> np.ndarray:
        std_windows = revin_standardize_windows(lookbacks, eps=self.eps)
        if self.reservoir_ is None:
            self.reservoir_ = EchoStateReservoir(
                input_dim=std_windows.shape[2],
                reservoir_dim=self.reservoir_dim,
                spectral_radius=self.spectral_radius,
                seed=self.seed,
            )
        return self.reservoir_.transform(std_windows, use_gpu=self.use_gpu, gpu_device=self.gpu_device)

    def _fit_representation(self, raw_fit: np.ndarray) -> np.ndarray:
        states = self.extract_states(raw_fit)
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(states)
        return _l2_normalize_rows(scaled)

    def _transform_representation(self, raw_inputs: np.ndarray) -> np.ndarray:
        if self.scaler_ is None or self.reservoir_ is None:
            raise RuntimeError("Call fit() before transforming inputs.")
        states = self.extract_states(raw_inputs)
        scaled = self.scaler_.transform(states)
        return _l2_normalize_rows(scaled)


class UntrainedKMeansConformal:
    """5-means Mondrian CP on an UNTRAINED DisentangledStateEncoder.

    Tests whether the untrained structured oscillator dynamics alone induce
    phase-aligned conformal clusters with zero gradient steps.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        n_clusters: int = 5,
        seasonal_period: Optional[int] = None,
        hidden_dim: int = 64,
        seed: int = 0,
        kmeans_seed: Optional[int] = None,
        revin_standardize: bool = True,
        eps: float = 1e-5,
        batch_size: int = 256,
        device: Optional[torch.device] = None,
    ):
        self.alpha = _validate_alpha(alpha)
        self.n_clusters = int(n_clusters)
        self.seasonal_period = seasonal_period
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.kmeans_seed = int(seed if kmeans_seed is None else kmeans_seed)
        self.revin_standardize = bool(revin_standardize)
        self.eps = float(eps)
        self.batch_size = int(batch_size)
        self.device = device
        self.encoder_: Optional[DisentangledStateEncoder] = None
        self.sccp_: Optional[StateConditionalConformal] = None
        self._quantile_table: Optional[np.ndarray] = None

    def _ensure_encoder(self, input_dim: int) -> DisentangledStateEncoder:
        if self.encoder_ is None:
            # Seed torch RNG cleanly inside fork_rng so caller RNG is untouched.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                encoder = DisentangledStateEncoder(
                    input_dim=input_dim,
                    state_dim=5,
                    hidden_dim=self.hidden_dim,
                    dropout=0.0,
                    seasonal_period=self.seasonal_period,
                )
            dev = self.device if self.device is not None else (
                torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            )
            encoder = encoder.to(dev)
            encoder.eval()
            self.encoder_ = encoder
        return self.encoder_

    def extract_states(self, lookbacks: np.ndarray) -> np.ndarray:
        x = revin_standardize_windows(lookbacks, eps=self.eps) if self.revin_standardize else np.asarray(lookbacks, dtype=np.float64)
        encoder = self._ensure_encoder(x.shape[2])
        dev = next(encoder.parameters()).device
        out = np.empty((x.shape[0], 5), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, x.shape[0], self.batch_size):
                stop = min(start + self.batch_size, x.shape[0])
                bx = torch.as_tensor(x[start:stop], dtype=torch.float32, device=dev)
                out[start:stop] = encoder(bx).detach().cpu().numpy()
        return out

    def fit_partition(self, fit_lookbacks: np.ndarray) -> "UntrainedKMeansConformal":
        fit_states = self.extract_states(fit_lookbacks)
        self.sccp_ = StateConditionalConformal(
            alpha=0.1,
            n_clusters=self.n_clusters,
            random_state=self.kmeans_seed,
        )
        self.sccp_.fit_partition(fit_states)
        self.sccp_.alpha = self.alpha
        return self

    def calibrate(self, cal_lookbacks: np.ndarray, cal_residuals: np.ndarray, alpha: Optional[float] = None) -> "UntrainedKMeansConformal":
        if self.sccp_ is None:
            raise RuntimeError("Call fit_partition() on D_fit before calibrate() on D_q.")
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        self.alpha = use_alpha
        self.sccp_.alpha = use_alpha
        cal_states = self.extract_states(cal_lookbacks)
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        self.sccp_.calibrate(cal_states, r_cal)
        self._quantile_table = np.stack(
            [self.sccp_.quantiles[k] for k in range(self.sccp_.kmeans.n_clusters)], axis=0
        )
        return self

    def assign_clusters(self, lookbacks: np.ndarray) -> np.ndarray:
        if self.sccp_ is None:
            raise RuntimeError("Call fit_partition() before assign_clusters().")
        return self.sccp_.assign_clusters(self.extract_states(lookbacks))

    def half_widths(self, test_lookbacks: np.ndarray) -> np.ndarray:
        if self._quantile_table is None:
            raise RuntimeError("Calibrate before predicting half_widths.")
        labels = self.assign_clusters(test_lookbacks)
        return self._quantile_table[labels]


class PatchTSTEmbeddingExtractor:
    """Extract learned PatchTST encoder embeddings via a forward hook on `transformer`.

    Contains zero 2*pi/T rotational inductive bias. Supports:
      - ``pool="channel_mean_flat"`` (default): averages across channels D and
        flattens ``(n_patches, d_model)`` to preserve temporal patch order.
      - ``pool="mean"``: averages across both channels and patches to ``(d_model,)``.
    """

    VALID_POOLS = {"channel_mean_flat", "mean"}

    def __init__(self, pool: str = "channel_mean_flat"):
        if pool not in self.VALID_POOLS:
            raise ValueError(f"Unknown pool {pool!r}; expected one of {sorted(self.VALID_POOLS)}.")
        self.pool = pool

    def forward_with_embeddings(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        revin: Optional[torch.nn.Module] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run PatchTST forward pass and capture pooled encoder embeddings simultaneously."""
        if not hasattr(model, "transformer"):
            raise ValueError("PatchTSTEmbeddingExtractor requires a model with a `.transformer` module.")
        captured: list[torch.Tensor] = []

        def _hook(_module, _inputs, output):
            captured.append(output.detach())

        handle = model.transformer.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                x_in = revin(x, "norm") if revin is not None else x
                pred = model(x_in)
                if revin is not None:
                    pred = revin(pred, "denorm")
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError("Transformer forward hook captured no embeddings.")
        enc_out = torch.cat(captured, dim=0)  # (B * D, n_patches, d_model)
        b_size, _seq_len, n_channels = x.shape
        n_patches, d_model = enc_out.shape[1], enc_out.shape[2]
        enc_4d = enc_out.reshape(b_size, n_channels, n_patches, d_model)
        if self.pool == "mean":
            emb = enc_4d.mean(dim=(1, 2))
        else:
            emb = enc_4d.mean(dim=1).reshape(b_size, n_patches * d_model)
        return pred, emb


class _PCAProjector:
    """StandardScaler + optional PCA fitted strictly on D_fit."""

    def __init__(self, pca_dim: Optional[int] = 5):
        if pca_dim is not None and pca_dim <= 0:
            raise ValueError(f"pca_dim must be positive or None; got {pca_dim}.")
        self.pca_dim = pca_dim
        self.scaler_: Optional[StandardScaler] = None
        self.pca_: Optional[PCA] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"features must be 2-D non-empty; got {arr.shape}.")
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(arr)
        if self.pca_dim is not None and arr.shape[1] > self.pca_dim:
            n_comp = min(self.pca_dim, arr.shape[0], arr.shape[1])
            self.pca_ = PCA(n_components=n_comp, svd_solver="full")
            proj = self.pca_.fit_transform(scaled)
            self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_.copy()
            return proj
        self.pca_ = None
        self.explained_variance_ratio_ = None
        return scaled

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.scaler_ is None:
            raise RuntimeError("Call fit_transform() on D_fit before transform().")
        arr = np.asarray(features, dtype=np.float64)
        scaled = self.scaler_.transform(arr)
        if self.pca_ is not None:
            return self.pca_.transform(scaled)
        return scaled


class EmbeddingKMeansConformal:
    """5-means Mondrian CP on learned embeddings with optional D_fit-only PCA."""

    def __init__(
        self,
        alpha: float = 0.1,
        n_clusters: int = 5,
        pca_dim: Optional[int] = 5,
        random_state: int = 42,
    ):
        self.alpha = _validate_alpha(alpha)
        self.n_clusters = int(n_clusters)
        self.pca_dim = pca_dim
        self.random_state = int(random_state)
        self.projector_ = _PCAProjector(pca_dim=pca_dim)
        self.sccp_: Optional[StateConditionalConformal] = None
        self._quantile_table: Optional[np.ndarray] = None

    def fit_partition(self, fit_embeddings: np.ndarray) -> "EmbeddingKMeansConformal":
        z_fit = self.projector_.fit_transform(fit_embeddings)
        self.sccp_ = StateConditionalConformal(
            alpha=0.1,
            n_clusters=self.n_clusters,
            random_state=self.random_state,
        )
        self.sccp_.fit_partition(z_fit)
        self.sccp_.alpha = self.alpha
        return self

    def calibrate(
        self,
        cal_embeddings: np.ndarray,
        cal_residuals: np.ndarray,
        alpha: Optional[float] = None,
    ) -> "EmbeddingKMeansConformal":
        if self.sccp_ is None:
            raise RuntimeError("Call fit_partition() on D_fit before calibrate() on D_q.")
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        self.alpha = use_alpha
        self.sccp_.alpha = use_alpha
        z_cal = self.projector_.transform(cal_embeddings)
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        self.sccp_.calibrate(z_cal, r_cal)
        self._quantile_table = np.stack(
            [self.sccp_.quantiles[k] for k in range(self.sccp_.kmeans.n_clusters)], axis=0
        )
        return self

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        return self.projector_.transform(embeddings)

    def assign_clusters(self, embeddings: np.ndarray) -> np.ndarray:
        if self.sccp_ is None:
            raise RuntimeError("Call fit_partition() before assign_clusters().")
        return self.sccp_.assign_clusters(self.projector_.transform(embeddings))

    def half_widths(self, test_embeddings: np.ndarray) -> np.ndarray:
        if self._quantile_table is None:
            raise RuntimeError("Calibrate before predicting half_widths.")
        labels = self.assign_clusters(test_embeddings)
        return self._quantile_table[labels]


class EmbeddingLocalizedConformal(_CosineWeightedConformalBase):
    """Kernel-weighted localized CP over learned embeddings (e.g., PatchTST-lite)."""

    def __init__(
        self,
        alpha: float = 0.1,
        pca_dim: Optional[int] = 5,
        beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
        use_gpu: bool = False,
        gpu_device: Optional[torch.device] = None,
    ):
        super().__init__(alpha=alpha, beta_grid=beta_grid, use_gpu=use_gpu, gpu_device=gpu_device)
        self.pca_dim = pca_dim
        self.projector_ = _PCAProjector(pca_dim=pca_dim)

    def _fit_representation(self, raw_fit: np.ndarray) -> np.ndarray:
        proj = self.projector_.fit_transform(raw_fit)
        return _l2_normalize_rows(proj)

    def _transform_representation(self, raw_inputs: np.ndarray) -> np.ndarray:
        proj = self.projector_.transform(raw_inputs)
        return _l2_normalize_rows(proj)


class RevINStatsConformal:
    """Conformal conditioning on strictly causal input-window RevIN statistics.

    Supports:
      - ``mode="kmeans"`` (`revin_kmeans`): 5-means Mondrian CP on ``u_t``.
      - ``mode="scaled"`` (`revin_scaled`): per-cell log-linear ridge scaling
        on ``u_t`` (matching ``StateScaledConformal(scale_geometry='per_cell')``
        with overflow-guarded exponentiation).
    """

    VALID_MODES = {"kmeans", "scaled"}

    def __init__(
        self,
        alpha: float = 0.1,
        mode: str = "kmeans",
        n_clusters: int = 5,
        ridge: float = 1e-3,
        sigma_floor: float = 1e-3,
        log_sigma_clip: float = 10.0,
        random_state: int = 42,
    ):
        self.alpha = _validate_alpha(alpha)
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(self.VALID_MODES)}.")
        self.mode = mode
        self.n_clusters = int(n_clusters)
        self.ridge = float(ridge)
        self.sigma_floor = float(sigma_floor)
        self.log_sigma_clip = float(log_sigma_clip)
        self.random_state = int(random_state)

        self.sccp_: Optional[StateConditionalConformal] = None
        self.scaled_: Optional[StateScaledConformal] = None
        self._quantile_table: Optional[np.ndarray] = None
        self._norm_quantile: Optional[np.ndarray] = None

    def _safe_sigma(self, revin_stats: np.ndarray) -> np.ndarray:
        assert self.scaled_ is not None and self.scaled_.scaler is not None
        scaled_x = self.scaled_.scaler.transform(np.asarray(revin_stats, dtype=np.float64))
        log_sigma = scaled_x @ self.scaled_.beta_ + self.scaled_.intercept_
        log_sigma = np.clip(log_sigma, -self.log_sigma_clip, self.log_sigma_clip)
        sigma = np.maximum(np.exp(log_sigma), self.sigma_floor)
        if self.scaled_.sigma_shape_:
            return sigma.reshape(scaled_x.shape[0], *self.scaled_.sigma_shape_)
        return sigma

    def fit(self, fit_stats: np.ndarray, fit_residuals: Optional[np.ndarray] = None) -> "RevINStatsConformal":
        u_fit = np.asarray(fit_stats, dtype=np.float64)
        if u_fit.ndim != 2 or u_fit.shape[0] == 0:
            raise ValueError(f"fit_stats must have shape (N, D); got {u_fit.shape}.")
        if self.mode == "kmeans":
            self.sccp_ = StateConditionalConformal(
                alpha=0.1, n_clusters=self.n_clusters, random_state=self.random_state
            )
            self.sccp_.fit_partition(u_fit)
            self.sccp_.alpha = self.alpha
        else:
            if fit_residuals is None:
                raise ValueError("fit_residuals is required for RevINStatsConformal(mode='scaled').")
            r_fit = _validate_scores(fit_residuals, "fit_residuals")
            self.scaled_ = StateScaledConformal(
                alpha=self.alpha,
                ridge=self.ridge,
                sigma_floor=self.sigma_floor,
                scale_geometry="per_cell",
            )
            self.scaled_.fit_scale(u_fit, r_fit)
        return self

    def calibrate(
        self,
        cal_stats: np.ndarray,
        cal_residuals: np.ndarray,
        alpha: Optional[float] = None,
    ) -> "RevINStatsConformal":
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        self.alpha = use_alpha
        u_cal = np.asarray(cal_stats, dtype=np.float64)
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        if self.mode == "kmeans":
            if self.sccp_ is None:
                raise RuntimeError("Call fit() on D_fit before calibrate() on D_q.")
            self.sccp_.alpha = use_alpha
            self.sccp_.calibrate(u_cal, r_cal)
            self._quantile_table = np.stack(
                [self.sccp_.quantiles[k] for k in range(self.sccp_.kmeans.n_clusters)], axis=0
            )
        else:
            if self.scaled_ is None:
                raise RuntimeError("Call fit() on D_fit before calibrate() on D_q.")
            sigma = self._safe_sigma(u_cal).astype(r_cal.dtype, copy=False)
            normalized = r_cal / sigma
            idx = _split_rank_index(normalized.shape[0], use_alpha)
            normalized.partition(idx, axis=0)
            self._norm_quantile = np.array(normalized[idx], dtype=np.float64, copy=True)
        return self

    def assign_clusters(self, stats: np.ndarray) -> np.ndarray:
        if self.mode != "kmeans" or self.sccp_ is None:
            raise RuntimeError("assign_clusters is only valid for fitted mode='kmeans'.")
        return self.sccp_.assign_clusters(np.asarray(stats, dtype=np.float64))

    def half_widths(self, test_stats: np.ndarray) -> np.ndarray:
        u_test = np.asarray(test_stats, dtype=np.float64)
        if self.mode == "kmeans":
            if self._quantile_table is None:
                raise RuntimeError("Calibrate before predicting half_widths.")
            return self._quantile_table[self.assign_clusters(u_test)]
        if self._norm_quantile is None:
            raise RuntimeError("Calibrate before predicting half_widths.")
        sigma = self._safe_sigma(u_test)
        return sigma * self._norm_quantile


class PhaseScaledConformal:
    """Matched calendar control for per-cell StateScaledConformal.

    Fits per-phase, per-cell ridge-regularized log-residual scales strictly on
    ``D_fit`` (the exact ridge solution for one-hot phase indicators centered at
    the global log-residual mean), then calibrates ``r / s_hat_phase`` across all
    of ``D_q`` without group-size depletion.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        period: int = 24,
        ridge: float = 1e-3,
        sigma_floor: float = 1e-3,
    ):
        self.alpha = _validate_alpha(alpha)
        if period < 1:
            raise ValueError(f"period must be positive; got {period}.")
        if ridge < 0.0 or sigma_floor <= 0.0:
            raise ValueError("ridge must be non-negative and sigma_floor must be positive.")
        self.period = int(period)
        self.ridge = float(ridge)
        self.sigma_floor = float(sigma_floor)

        self.phase_scales_: Optional[np.ndarray] = None
        self.norm_quantile_: Optional[np.ndarray] = None
        self.phase_counts_fit_: Optional[np.ndarray] = None

    def _validate_phases(self, phases: np.ndarray, n: int) -> np.ndarray:
        arr = np.asarray(phases)
        if arr.shape != (n,) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("Provide one integer phase per origin.")
        if np.any((arr < 0) | (arr >= self.period)):
            raise ValueError(f"Phases must lie in [0, {self.period - 1}].")
        return arr

    def fit_scale(self, fit_residuals: np.ndarray, fit_phases: np.ndarray) -> "PhaseScaledConformal":
        r_fit = _validate_scores(fit_residuals, "fit_residuals")
        p_fit = self._validate_phases(fit_phases, r_fit.shape[0])

        nonzero = r_fit[r_fit > 0.0]
        log_floor = float(np.quantile(nonzero, 0.01)) if nonzero.size > 0 else 1e-8
        floor_val = np.asarray(log_floor, dtype=r_fit.dtype)
        log_r = np.log(np.maximum(r_fit, floor_val))
        global_log = log_r.mean(axis=0, dtype=np.float64)  # (*cell_shape,)

        cell_shape = r_fit.shape[1:]
        log_scales = np.empty((self.period, *cell_shape), dtype=np.float64)
        counts = np.bincount(p_fit, minlength=self.period)
        for p in range(self.period):
            cnt = int(counts[p])
            if cnt == 0:
                log_scales[p] = global_log
            else:
                phase_mean = log_r[p_fit == p].mean(axis=0, dtype=np.float64)
                log_scales[p] = (cnt * phase_mean + self.ridge * global_log) / (cnt + self.ridge)
        self.phase_scales_ = np.maximum(np.exp(log_scales), self.sigma_floor)
        self.phase_counts_fit_ = counts
        return self

    def calibrate(
        self,
        cal_residuals: np.ndarray,
        cal_phases: np.ndarray,
        alpha: Optional[float] = None,
    ) -> "PhaseScaledConformal":
        if self.phase_scales_ is None:
            raise RuntimeError("Call fit_scale() on D_fit before calibrate() on D_q.")
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        self.alpha = use_alpha
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        p_cal = self._validate_phases(cal_phases, r_cal.shape[0])
        scales = self.phase_scales_.astype(r_cal.dtype, copy=False)
        normalized = r_cal / scales[p_cal]
        idx = _split_rank_index(normalized.shape[0], use_alpha)
        normalized.partition(idx, axis=0)
        self.norm_quantile_ = np.array(normalized[idx], dtype=np.float64, copy=True)
        return self

    def half_widths(self, test_phases: np.ndarray) -> np.ndarray:
        if self.phase_scales_ is None or self.norm_quantile_ is None:
            raise RuntimeError("Fit and calibrate before predicting half_widths.")
        p_test = self._validate_phases(test_phases, len(test_phases))
        return self.phase_scales_[p_test] * self.norm_quantile_


class FullCalendarConformal:
    """Zero-split-tax deterministic calendar Mondrian CP (`phase_full` / `phase_coarse_full`).

    Uses all ``N_cal`` calibration origins (``D_fit U D_q``) because the calendar
    partition learns zero parameters.
    """

    def __init__(self, alpha: float = 0.1, period: int = 24, coarse_groups: Optional[int] = None):
        self.alpha = _validate_alpha(alpha)
        if period < 1:
            raise ValueError(f"period must be positive; got {period}.")
        if coarse_groups is not None and coarse_groups < 1:
            raise ValueError(f"coarse_groups must be positive; got {coarse_groups}.")
        self.period = int(period)
        self.coarse_groups = None if coarse_groups is None else int(coarse_groups)
        self.phase_map_: Optional[np.ndarray] = (
            np.arange(self.period, dtype=np.int64) * self.coarse_groups // self.period
            if self.coarse_groups is not None
            else None
        )
        self.calibrator_: Optional[PhaseConformal] = None

    def _map_phases(self, phases: np.ndarray) -> np.ndarray:
        arr = np.asarray(phases)
        if not np.issubdtype(arr.dtype, np.integer) or np.any((arr < 0) | (arr >= self.period)):
            raise ValueError(f"Phases must be integers in [0, {self.period - 1}].")
        if self.phase_map_ is not None:
            return self.phase_map_[arr]
        return arr

    def fit(self, full_residuals: np.ndarray, full_phases: np.ndarray) -> "FullCalendarConformal":
        r_full = _validate_scores(full_residuals, "full_residuals")
        mapped = self._map_phases(full_phases)
        n_groups = self.coarse_groups if self.coarse_groups is not None else self.period
        self.calibrator_ = PhaseConformal(self.alpha, n_groups).fit(r_full, mapped)
        return self

    def half_widths(self, test_phases: np.ndarray) -> np.ndarray:
        if self.calibrator_ is None:
            raise RuntimeError("Call fit() before predicting half_widths.")
        return self.calibrator_.half_widths(self._map_phases(test_phases))

    def stats(self) -> dict:
        if self.calibrator_ is None:
            raise RuntimeError("Call fit() before reading stats().")
        return self.calibrator_.stats()


class PhaseNormalizedConformal:
    """Non-sparse phase-normalized conformal predictor (`phase_norm_*`, `phase_aci`).

    Divides residuals by a shrunk per-phase per-cell scale ``s_hat_{p,h,d}``
    fitted strictly on ``D_fit`` (with strict floor ``scale_floor > 1e-3``), then
    calibrates on all of ``D_q`` without discrete ``T x G`` sample depletion:
      - ``mode="flat"`` (`phase_norm_flat`): static split CP on ``r / s_hat``.
      - ``mode="revin"`` (`phase_norm_revin`): multiplicative per-cell ridge scale
        from causal RevIN input stats on top of ``s_hat``.
      - ``mode="state"`` (`phase_norm_state`): multiplicative per-cell ridge scale
        from learned state/embedding on top of ``s_hat``.
      - ``mode="aci"`` (`phase_aci`): delayed-feedback ACI on phase-normalized
        residuals ``r / s_hat``; equals ``mode="flat"`` identically when ``eta=0``.
    """

    VALID_MODES = {"flat", "revin", "state", "aci"}

    def __init__(
        self,
        alpha: float = 0.1,
        period: int = 24,
        mode: str = "flat",
        *,
        scale_floor: float = 2e-3,
        phase_shrinkage: float = 2.0,
        aux_ridge: float = 1.0,
        aux_sigma_floor: float = 0.1,
        aux_log_clip: float = 4.0,
        aci_eta: float = 0.005,
        aci_clip_alpha: bool = True,
    ):
        self.alpha = _validate_alpha(alpha)
        if period < 1:
            raise ValueError(f"period must be positive; got {period}.")
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(self.VALID_MODES)}.")
        if scale_floor <= 1e-3:
            raise ValueError(f"scale_floor must strictly exceed 1e-3; got {scale_floor}.")
        if phase_shrinkage < 0.0 or aux_ridge < 0.0 or aci_eta < 0.0:
            raise ValueError("phase_shrinkage, aux_ridge, and aci_eta must be non-negative.")

        self.period = int(period)
        self.mode = mode
        self.scale_floor = float(scale_floor)
        self.phase_shrinkage = float(phase_shrinkage)
        self.aux_ridge = float(aux_ridge)
        self.aux_sigma_floor = float(aux_sigma_floor)
        self.aux_log_clip = float(aux_log_clip)
        self.aci_eta = float(aci_eta)
        self.aci_clip_alpha = bool(aci_clip_alpha)

        self.phase_scales_: Optional[np.ndarray] = None
        self.aux_scaler_: Optional[StandardScaler] = None
        self.aux_beta_: Optional[np.ndarray] = None
        self.aux_intercept_: Optional[np.ndarray] = None
        self.aux_sigma_shape_: tuple[int, ...] = ()
        self.norm_quantile_: Optional[np.ndarray] = None
        self._cal_norm_scores: Optional[np.ndarray] = None
        self._ordered_cal_norm_scores: Optional[np.ndarray] = None
        self.last_aci_diagnostics_: Optional[dict] = None

    def _validate_phases(self, phases: np.ndarray, n: int) -> np.ndarray:
        arr = np.asarray(phases)
        if arr.shape != (n,) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("Provide one integer phase per origin.")
        if np.any((arr < 0) | (arr >= self.period)):
            raise ValueError(f"Phases must lie in [0, {self.period - 1}].")
        return arr

    def _fit_aux_scale(self, aux_fit: np.ndarray, norm_residuals_fit: np.ndarray) -> None:
        z = np.asarray(aux_fit, dtype=np.float64)
        if z.ndim != 2 or z.shape[0] != norm_residuals_fit.shape[0]:
            raise ValueError("aux_features must be 2-D and match fit_residuals length.")
        self.aux_scaler_ = StandardScaler()
        z_std = self.aux_scaler_.fit_transform(z)
        n_rows = norm_residuals_fit.shape[0]
        flat = norm_residuals_fit.reshape(n_rows, -1)
        n_cols = flat.shape[1]
        nonzero = flat[flat > 0.0]
        log_floor = float(np.quantile(nonzero, 0.01)) if nonzero.size > 0 else 1e-8
        design = np.concatenate([z_std, np.ones((n_rows, 1), dtype=np.float64)], axis=1)
        reg = np.ones(design.shape[1], dtype=np.float64)
        reg[-1] = 0.0
        gram = design.T @ design + self.aux_ridge * np.diag(reg)
        # Accumulate design.T @ log(max(flat, log_floor)) in row chunks for bounded RAM.
        rhs = np.zeros((design.shape[1], n_cols), dtype=np.float64)
        for start in range(0, n_rows, 256):
            stop = min(start + 256, n_rows)
            chunk = np.log(np.maximum(np.asarray(flat[start:stop], dtype=np.float64), log_floor))
            rhs += design[start:stop].T @ chunk
        coefs = np.linalg.solve(gram, rhs)
        self.aux_beta_ = coefs[:-1]
        self.aux_intercept_ = coefs[-1]
        self.aux_sigma_shape_ = tuple(norm_residuals_fit.shape[1:])

    def _predict_aux_scale(self, aux_features: np.ndarray) -> np.ndarray:
        if self.aux_scaler_ is None or self.aux_beta_ is None or self.aux_intercept_ is None:
            raise RuntimeError("Auxiliary scale has not been fitted.")
        z = np.asarray(aux_features, dtype=np.float64)
        z_std = self.aux_scaler_.transform(z)
        log_s = np.clip(z_std @ self.aux_beta_ + self.aux_intercept_, -self.aux_log_clip, self.aux_log_clip)
        s = np.maximum(np.exp(log_s), self.aux_sigma_floor)
        return s.reshape(z.shape[0], *self.aux_sigma_shape_)

    def fit_scale(
        self,
        fit_residuals: np.ndarray,
        fit_phases: np.ndarray,
        fit_aux: Optional[np.ndarray] = None,
    ) -> "PhaseNormalizedConformal":
        """Fit per-phase per-cell scale (and optional auxiliary scale) strictly on D_fit."""
        r_fit = _validate_scores(fit_residuals, "fit_residuals")
        p_fit = self._validate_phases(fit_phases, r_fit.shape[0])

        global_mean = r_fit.mean(axis=0)
        scales = np.empty((self.period, *r_fit.shape[1:]), dtype=np.float64)
        counts = np.bincount(p_fit, minlength=self.period)
        for p in range(self.period):
            cnt = int(counts[p])
            if cnt == 0:
                raw_scale = global_mean
            else:
                phase_mean = r_fit[p_fit == p].mean(axis=0)
                raw_scale = (cnt * phase_mean + self.phase_shrinkage * global_mean) / (
                    cnt + self.phase_shrinkage
                )
            scales[p] = np.maximum(raw_scale, self.scale_floor)
        self.phase_scales_ = scales

        if self.mode in ("revin", "state"):
            if fit_aux is None:
                raise ValueError(f"fit_aux is required for PhaseNormalizedConformal(mode={self.mode!r}).")
            norm_fit = r_fit / self.phase_scales_[p_fit]
            self._fit_aux_scale(fit_aux, norm_fit)
        return self

    def calibrate(
        self,
        cal_residuals: np.ndarray,
        cal_phases: np.ndarray,
        cal_aux: Optional[np.ndarray] = None,
        alpha: Optional[float] = None,
    ) -> "PhaseNormalizedConformal":
        """Calibrate normalized residuals on all of D_q."""
        if self.phase_scales_ is None:
            raise RuntimeError("Call fit_scale() on D_fit before calibrate() on D_q.")
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        self.alpha = use_alpha
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        p_cal = self._validate_phases(cal_phases, r_cal.shape[0])
        denom = self.phase_scales_.astype(r_cal.dtype, copy=False)[p_cal]
        if self.mode in ("revin", "state"):
            if cal_aux is None:
                raise ValueError(f"cal_aux is required for mode={self.mode!r}.")
            denom = denom * self._predict_aux_scale(cal_aux).astype(r_cal.dtype, copy=False)
        normalized = r_cal / denom
        if self.mode == "aci":
            self._cal_norm_scores = None
            normalized.sort(axis=0)
            self._ordered_cal_norm_scores = normalized
            idx = _split_rank_index(normalized.shape[0], use_alpha)
            self.norm_quantile_ = np.array(normalized[idx], dtype=np.float64, copy=True)
        else:
            self._cal_norm_scores = None
            idx = _split_rank_index(normalized.shape[0], use_alpha)
            normalized.partition(idx, axis=0)
            self.norm_quantile_ = np.array(normalized[idx], dtype=np.float64, copy=True)
        return self

    def half_widths(
        self,
        test_phases: np.ndarray,
        *,
        test_aux: Optional[np.ndarray] = None,
        test_errors: Optional[np.ndarray] = None,
        test_origins: Optional[np.ndarray] = None,
        horizon: Optional[int] = None,
        aci_eta: Optional[float] = None,
        aci_clip_alpha: Optional[bool] = None,
    ) -> np.ndarray:
        """Compute half-widths for test origins."""
        if self.phase_scales_ is None or self.norm_quantile_ is None:
            raise RuntimeError("Fit and calibrate before predicting half_widths.")
        p_test = self._validate_phases(test_phases, len(test_phases))
        scale = self.phase_scales_[p_test]

        if self.mode == "flat":
            return scale * self.norm_quantile_
        if self.mode in ("revin", "state"):
            if test_aux is None:
                raise ValueError(f"test_aux is required for mode={self.mode!r}.")
            return scale * self._predict_aux_scale(test_aux) * self.norm_quantile_

        # mode == "aci"
        if test_errors is None or test_origins is None or horizon is None:
            raise ValueError("test_errors, test_origins, and horizon are required for mode='aci'.")
        if self._ordered_cal_norm_scores is None:
            raise RuntimeError("Calibrate before running phase_aci.")
        e_test = _validate_scores(test_errors, "test_errors")
        if e_test.shape[0] != len(p_test):
            raise ValueError("test_errors and test_phases must share sample count.")
        eta = self.aci_eta if aci_eta is None else float(aci_eta)
        clip = self.aci_clip_alpha if aci_clip_alpha is None else bool(aci_clip_alpha)

        # Normalize test errors by strictly causal D_fit phase scales so delayed
        # miss indicators (e_i / s_i > w_tilde_i) equal (e_i > s_i * w_tilde_i).
        norm_test_errors = e_test / scale
        # Ensure 3-D shape (T, H, C) required by adaptive_conformal_quantiles.
        orig_ndim = norm_test_errors.ndim
        if orig_ndim == 1:
            ord_3d = self._ordered_cal_norm_scores[:, None, None]
            test_3d = norm_test_errors[:, None, None]
        elif orig_ndim == 2:
            ord_3d = self._ordered_cal_norm_scores[:, :, None]
            test_3d = norm_test_errors[:, :, None]
        else:
            ord_3d = self._ordered_cal_norm_scores
            test_3d = norm_test_errors

        norm_hw, diag = adaptive_conformal_quantiles(
            ord_3d,
            test_3d,
            np.asarray(test_origins),
            int(horizon),
            self.alpha,
            eta,
            ordered_calibration_scores=ord_3d,
            clip_alpha=clip,
            return_diagnostics=True,
        )
        self.last_aci_diagnostics_ = dict(diag)
        norm_hw = norm_hw.reshape(e_test.shape)
        return scale * norm_hw


class CalSelectConformal:
    """Calibration-only selector among `{flat_full, phase_coarse_full, phase_full}`.

    Selects the lowest-Winkler deterministic partition via chronological
    ``D_fit -> D_q`` validation (zero test peeking, tie-breaking toward simpler
    partitions: ``flat_full < phase_coarse_full < phase_full``), then refits the
    selected zero-parameter partition on all of ``D_fit U D_q``.
    """

    CANDIDATES: tuple[str, ...] = ("flat_full", "phase_coarse_full", "phase_full")

    def __init__(self, alpha: float = 0.1, period: int = 24, coarse_groups: int = 5):
        self.alpha = _validate_alpha(alpha)
        if period < 1 or coarse_groups < 1:
            raise ValueError("period and coarse_groups must be positive.")
        self.period = int(period)
        self.coarse_groups = int(coarse_groups)
        self.phase_map_ = np.arange(self.period, dtype=np.int64) * self.coarse_groups // self.period

        self.selected_method_: Optional[str] = None
        self.validation_scores_: dict[str, float] = {}
        self.final_calibrator_: Optional[Union[FlatConformal, FullCalendarConformal]] = None

    def fit(
        self,
        full_residuals: np.ndarray,
        full_phases: np.ndarray,
        *,
        conditioning_indices: Optional[np.ndarray] = None,
        paired_indices: Optional[np.ndarray] = None,
    ) -> "CalSelectConformal":
        r_full = _validate_scores(full_residuals, "full_residuals")
        p_full = np.asarray(full_phases)
        if p_full.shape != (r_full.shape[0],) or not np.issubdtype(p_full.dtype, np.integer):
            raise ValueError("Provide one integer phase per calibration origin.")
        if np.any((p_full < 0) | (p_full >= self.period)):
            raise ValueError(f"Phases must lie in [0, {self.period - 1}].")

        if conditioning_indices is None or paired_indices is None:
            fit_idx, val_idx = _split_chronological_halves(r_full.shape[0])
        else:
            fit_idx = np.asarray(conditioning_indices, dtype=np.int64)
            val_idx = np.asarray(paired_indices, dtype=np.int64)

        r_fit, p_fit = r_full[fit_idx], p_full[fit_idx]
        r_val, p_val = r_full[val_idx], p_full[val_idx]

        # Fit all 3 deterministic partitions on D_fit and score sequentially on D_q (bounded RAM).
        flat_val = FlatConformal(self.alpha)
        flat_val.fit(r_fit)
        self.validation_scores_ = {
            "flat_full": float(_mean_winkler_from_residuals(r_val, flat_val.quantile_, self.alpha))
        }
        coarse_val = PhaseConformal(self.alpha, self.coarse_groups).fit(
            r_fit, self.phase_map_[p_fit], global_quantile=flat_val.quantile_
        )
        self.validation_scores_["phase_coarse_full"] = float(
            _mean_winkler_from_residuals(r_val, coarse_val.half_widths(self.phase_map_[p_val]), self.alpha)
        )
        del coarse_val
        phase_val = PhaseConformal(self.alpha, self.period).fit(
            r_fit, p_fit, global_quantile=flat_val.quantile_
        )
        self.validation_scores_["phase_full"] = float(
            _mean_winkler_from_residuals(r_val, phase_val.half_widths(p_val), self.alpha)
        )
        del phase_val, flat_val

        best_name = self.CANDIDATES[0]
        best_loss = math.inf
        for name in self.CANDIDATES:
            loss = self.validation_scores_[name]
            # Strict `<` breaks ties in candidate order: flat_full < phase_coarse_full < phase_full.
            if loss < best_loss:
                best_loss = loss
                best_name = name

        self.selected_method_ = best_name
        if best_name == "flat_full":
            final_flat = FlatConformal(self.alpha)
            final_flat.fit(r_full)
            self.final_calibrator_ = final_flat
        elif best_name == "phase_coarse_full":
            self.final_calibrator_ = FullCalendarConformal(
                self.alpha, self.period, coarse_groups=self.coarse_groups
            ).fit(r_full, p_full)
        else:
            self.final_calibrator_ = FullCalendarConformal(
                self.alpha, self.period, coarse_groups=None
            ).fit(r_full, p_full)
        return self

    def half_widths(self, test_phases: np.ndarray) -> np.ndarray:
        if self.final_calibrator_ is None or self.selected_method_ is None:
            raise RuntimeError("Call fit() before predicting half_widths.")
        p_test = np.asarray(test_phases)
        if self.selected_method_ == "flat_full":
            assert isinstance(self.final_calibrator_, FlatConformal)
            q = np.asarray(self.final_calibrator_.quantile_)
            return np.broadcast_to(q, (len(p_test), *q.shape)).copy()
        assert isinstance(self.final_calibrator_, FullCalendarConformal)
        return self.final_calibrator_.half_widths(p_test)


class CalSelectPlusConformal:
    """Drift-safe calibration-only selector over granularity and pooling mode.

    Splits ``D_fit`` chronologically into ``D_fit,1`` (older) and ``D_fit,2``
    (recent), then scores every ``(granularity, pooling_mode)`` pair on strictly
    future ``D_q`` using mean Winkler loss:
      - ``pooling_mode="full"`` fits on ``D_fit,1 U D_fit,2`` and, if selected,
        deploys calibrated on ``D_fit U D_q``.
      - ``pooling_mode="recent"`` fits on ``D_fit,2`` only and, if selected,
        deploys calibrated on ``D_q`` only (preventing over-pooling under drift).

    Granularities are ordered simplest-first for deterministic strict-``<``
    tie-breaking: ``flat < phase_coarse < phase < phase_wkday`` (when real
    calendar weekday phases are supplied), with ``full < recent`` within each
    granularity. Zero test data enters selection or calibration.
    """

    GRANULARITIES: tuple[str, ...] = ("flat", "phase_coarse", "phase", "phase_wkday")
    POOLING_MODES: tuple[str, ...] = ("full", "recent")

    def __init__(self, alpha: float = 0.1, period: int = 24, coarse_groups: int = 5):
        self.alpha = _validate_alpha(alpha)
        if period < 1 or coarse_groups < 1:
            raise ValueError("period and coarse_groups must be positive.")
        self.period = int(period)
        self.coarse_groups = int(coarse_groups)
        self.phase_map_ = np.arange(self.period, dtype=np.int64) * self.coarse_groups // self.period

        self.selected_granularity_: Optional[str] = None
        self.selected_pooling_: Optional[str] = None
        self.selected_method_: Optional[str] = None
        self.validation_scores_: dict[str, float] = {}
        self.final_calibrator_: Optional[Union[FlatConformal, PhaseConformal, WeekdayPhaseConformal]] = None
        self._has_wkday: bool = False

    def _fit_partition(
        self,
        granularity: str,
        residuals: np.ndarray,
        phases: np.ndarray,
        wkday_phases: Optional[np.ndarray],
        *,
        global_quantile: Optional[np.ndarray] = None,
    ) -> Union[FlatConformal, PhaseConformal, WeekdayPhaseConformal]:
        if granularity == "flat":
            cal = FlatConformal(self.alpha)
            cal.fit(residuals)
            return cal
        if granularity == "phase_coarse":
            return PhaseConformal(self.alpha, self.coarse_groups).fit(
                residuals, self.phase_map_[phases], global_quantile=global_quantile, _skip_score_validation=True
            )
        if granularity == "phase":
            return PhaseConformal(self.alpha, self.period).fit(
                residuals, phases, global_quantile=global_quantile, _skip_score_validation=True
            )
        if granularity == "phase_wkday":
            assert wkday_phases is not None
            return WeekdayPhaseConformal(self.alpha, self.period).fit(
                residuals, wkday_phases, global_quantile=global_quantile, _skip_score_validation=True
            )
        raise ValueError(f"Unknown granularity {granularity!r}.")

    def _predict_partition(
        self,
        granularity: str,
        calibrator: Union[FlatConformal, PhaseConformal, WeekdayPhaseConformal],
        phases: np.ndarray,
        wkday_phases: Optional[np.ndarray],
    ) -> np.ndarray:
        if granularity == "flat":
            assert isinstance(calibrator, FlatConformal)
            q = np.asarray(calibrator.quantile_)
            return np.broadcast_to(q, (len(phases), *q.shape)).copy()
        if granularity == "phase_coarse":
            assert isinstance(calibrator, PhaseConformal)
            return calibrator.half_widths(self.phase_map_[phases])
        if granularity == "phase":
            assert isinstance(calibrator, PhaseConformal)
            return calibrator.half_widths(phases)
        if granularity == "phase_wkday":
            assert isinstance(calibrator, WeekdayPhaseConformal) and wkday_phases is not None
            return calibrator.half_widths(wkday_phases)
        raise ValueError(f"Unknown granularity {granularity!r}.")

    def fit(
        self,
        full_residuals: np.ndarray,
        full_phases: np.ndarray,
        *,
        full_wkday_phases: Optional[np.ndarray] = None,
        conditioning_indices: Optional[np.ndarray] = None,
        paired_indices: Optional[np.ndarray] = None,
    ) -> "CalSelectPlusConformal":
        r_full = _validate_scores(full_residuals, "full_residuals")
        p_full = np.asarray(full_phases)
        if p_full.shape != (r_full.shape[0],) or not np.issubdtype(p_full.dtype, np.integer):
            raise ValueError("Provide one integer phase per calibration origin.")
        if np.any((p_full < 0) | (p_full >= self.period)):
            raise ValueError(f"Phases must lie in [0, {self.period - 1}].")

        wk_full: Optional[np.ndarray] = None
        if full_wkday_phases is not None:
            wk_full = np.asarray(full_wkday_phases)
            if wk_full.shape != (r_full.shape[0],) or not np.issubdtype(wk_full.dtype, np.integer):
                raise ValueError("Provide one integer weekday phase per calibration origin.")
            if np.any((wk_full < 0) | (wk_full >= 2 * self.period)):
                raise ValueError(f"Weekday phases must lie in [0, {2 * self.period - 1}].")
        self._has_wkday = wk_full is not None

        if conditioning_indices is None or paired_indices is None:
            fit_idx, val_idx = _split_chronological_halves(r_full.shape[0])
        else:
            fit_idx = np.asarray(conditioning_indices, dtype=np.int64)
            val_idx = np.asarray(paired_indices, dtype=np.int64)

        if len(fit_idx) < 2 or len(val_idx) < 1:
            raise ValueError("Need at least 2 conditioning origins and 1 validation origin for CalSelect+.")
        mid_fit = len(fit_idx) // 2
        fit_recent_idx = fit_idx[mid_fit:]

        r_val = r_full[val_idx]
        p_val = p_full[val_idx]
        wk_val = wk_full[val_idx] if wk_full is not None else None

        granularities = self.GRANULARITIES if wk_full is not None else self.GRANULARITIES[:-1]
        candidates = [(g, m) for g in granularities for m in self.POOLING_MODES]

        # Precompute flat quantiles for full (D_fit) and recent (D_fit,2) proxy sets.
        flat_full_proxy = FlatConformal(self.alpha)
        flat_full_proxy.fit(r_full[fit_idx])
        flat_recent_proxy = FlatConformal(self.alpha)
        flat_recent_proxy.fit(r_full[fit_recent_idx])
        proxy_globals = {
            "full": flat_full_proxy.quantile_,
            "recent": flat_recent_proxy.quantile_,
        }
        proxy_indices = {"full": fit_idx, "recent": fit_recent_idx}

        self.validation_scores_ = {}
        best_pair = candidates[0]
        best_loss = math.inf
        for gran, mode in candidates:
            name = f"{gran}_{mode}"
            idx = proxy_indices[mode]
            if gran == "flat":
                hw_val = proxy_globals[mode]
            else:
                cal_proxy = self._fit_partition(
                    gran,
                    r_full[idx],
                    p_full[idx],
                    wk_full[idx] if wk_full is not None else None,
                    global_quantile=proxy_globals[mode],
                )
                hw_val = self._predict_partition(gran, cal_proxy, p_val, wk_val)
                del cal_proxy
            loss = float(_mean_winkler_from_residuals(r_val, hw_val, self.alpha))
            self.validation_scores_[name] = loss
            # Strict `<` enforces tie-break order: flat_full < flat_recent < coarse_full < ...
            if loss < best_loss:
                best_loss = loss
                best_pair = (gran, mode)

        best_gran, best_mode = best_pair
        self.selected_granularity_ = best_gran
        self.selected_pooling_ = best_mode
        self.selected_method_ = f"{best_gran}_{best_mode}"

        if best_mode == "full":
            dep_r = r_full
            dep_p = p_full
            dep_wk = wk_full
        else:
            dep_r = r_full[val_idx]
            dep_p = p_full[val_idx]
            dep_wk = wk_full[val_idx] if wk_full is not None else None

        self.final_calibrator_ = self._fit_partition(best_gran, dep_r, dep_p, dep_wk)
        return self

    def half_widths(
        self,
        test_phases: np.ndarray,
        *,
        test_wkday_phases: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.final_calibrator_ is None or self.selected_granularity_ is None:
            raise RuntimeError("Call fit() before predicting half_widths.")
        p_test = np.asarray(test_phases)
        if self.selected_granularity_ == "phase_wkday" and test_wkday_phases is None:
            raise ValueError("test_wkday_phases is required because CalSelect+ selected phase_wkday.")
        wk_test = np.asarray(test_wkday_phases) if test_wkday_phases is not None else None
        return self._predict_partition(self.selected_granularity_, self.final_calibrator_, p_test, wk_test)


class PhaseQACIConformal:
    """Heavy-tail-safe unclipped quantile-space Phase-ACI+ (`phase_qaci`).

    1. **Robust scale fitting strictly on ``D_fit`` (zero ``D_q`` leakage):**
       When ``granularity="auto"``, selects the normalization granularity among
       ``{flat, phase_coarse, phase, phase_wkday}`` chronologically inside
       ``D_fit`` (``D_fit,1 -> D_fit,2``) using mean Winkler loss with strict
       ``<`` tie-breaking toward simpler partitions. Refits shrunk floored
       geometric-mean scales ``s_hat_b = max(exp(l_hat_b), scale_floor)`` on all
       of ``D_fit`` (hierarchical shrinkage ``(wknd, p) -> l_hat_p -> l_bar_glob``
       for ``phase_wkday``).
    2. **Split calibration on ``D_q``:**
       Computes normalized quantile ``q0 = Q_alpha({r_i / s_hat_{b(i)} : i in D_q})``.
    3. **Unclipped quantile-space delayed-feedback update:**
       Tracks unconstrained ``q_trk in R`` with scale-invariant step
       ``gamma = eta_q * max(q0, gamma_floor)`` and strict tracker error
       ``1{r_tilde_i > q_trk_i}`` after lag ``H``, outputting
       ``s_hat_{b(t_j)} * max(0.0, q_trk_j)``. Equals static geometric-scaled
       split CP bit-for-bit when ``eta_q == 0``.
    """

    VALID_GRANULARITIES: tuple[str, ...] = ("flat", "phase_coarse", "phase", "phase_wkday")

    def __init__(
        self,
        alpha: float = 0.1,
        period: int = 24,
        coarse_groups: int = 5,
        *,
        granularity: str = "auto",
        eta_q: float = 0.30,
        normalize_by_delay: bool = True,
        scale_shrinkage: float = 2.0,
        scale_floor: float = 2e-3,
        gamma_floor: float = 1e-3,
    ):
        self.alpha = _validate_alpha(alpha)
        if period < 1 or coarse_groups < 1:
            raise ValueError("period and coarse_groups must be positive.")
        if granularity != "auto" and granularity not in self.VALID_GRANULARITIES:
            raise ValueError(f"Unknown granularity {granularity!r}.")
        if eta_q < 0.0 or scale_shrinkage < 0.0 or scale_floor <= 1e-3 or gamma_floor <= 0.0:
            raise ValueError("Require eta_q >= 0, scale_shrinkage >= 0, scale_floor > 1e-3, gamma_floor > 0.")

        self.period = int(period)
        self.coarse_groups = int(coarse_groups)
        self.granularity = granularity
        self.eta_q = float(eta_q)
        self.normalize_by_delay = bool(normalize_by_delay)
        self.scale_shrinkage = float(scale_shrinkage)
        self.scale_floor = float(scale_floor)
        self.gamma_floor = float(gamma_floor)
        self.phase_map_ = np.arange(self.period, dtype=np.int64) * self.coarse_groups // self.period

        self.selected_granularity_: Optional[str] = None
        self.granularity_val_scores_: dict[str, float] = {}
        self.scales_: Optional[np.ndarray] = None
        self.norm_quantile_: Optional[np.ndarray] = None
        self.last_diagnostics_: Optional[dict[str, Any]] = None

    def _bin_ids(
        self,
        granularity: str,
        phases: np.ndarray,
        wkday_phases: Optional[np.ndarray],
    ) -> tuple[np.ndarray, int]:
        p = np.asarray(phases)
        if granularity == "flat":
            return np.zeros(len(p), dtype=np.int64), 1
        if granularity == "phase_coarse":
            return self.phase_map_[p], self.coarse_groups
        if granularity == "phase":
            return p.astype(np.int64, copy=False), self.period
        if granularity == "phase_wkday":
            if wkday_phases is None:
                raise ValueError("wkday_phases required for granularity='phase_wkday'.")
            wk = np.asarray(wkday_phases, dtype=np.int64)
            return wk, 2 * self.period
        raise ValueError(f"Unknown granularity {granularity!r}.")

    @staticmethod
    def _compute_log_residuals(residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute floored log residuals once in native float precision, plus float64 global mean."""
        r = np.asarray(residuals)
        pos = r[r > 0.0]
        log_floor = float(np.quantile(pos, 0.01)) if pos.size > 0 else 1e-8
        del pos
        floor_val = np.asarray(log_floor, dtype=r.dtype if np.issubdtype(r.dtype, np.floating) else np.float64)
        log_r = np.log(np.maximum(r, floor_val))
        l_glob = log_r.mean(axis=0, dtype=np.float64)
        return log_r, l_glob

    @staticmethod
    def _grouped_log_means(log_r: np.ndarray, bins: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
        """Single-pass bin counts and float64 mean log-residuals (avoids n_bins full-array scans)."""
        counts = np.bincount(bins, minlength=n_bins)
        order = np.argsort(bins, kind="stable")
        splits = np.cumsum(counts[:-1])
        groups = np.split(order, splits) if n_bins > 1 else [order]
        means = np.zeros((n_bins, *log_r.shape[1:]), dtype=np.float64)
        for b, idx in enumerate(groups):
            if idx.size > 0:
                means[b] = log_r[idx].mean(axis=0, dtype=np.float64)
        return counts, means

    def _fit_geom_scales(
        self,
        residuals: np.ndarray,
        granularity: str,
        phases: np.ndarray,
        wkday_phases: Optional[np.ndarray],
        *,
        precomputed_log: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        """Fit shrunk floored geometric-mean scales strictly on a calibration subset."""
        if precomputed_log is None:
            log_r, l_glob = self._compute_log_residuals(residuals)
        else:
            log_r, l_glob = precomputed_log
        lam = self.scale_shrinkage

        if granularity == "flat":
            return np.maximum(np.exp(l_glob), self.scale_floor)[None, ...]

        if granularity == "phase_wkday":
            assert wkday_phases is not None
            wk = np.asarray(wkday_phases, dtype=np.int64)
            slots = wk % self.period
            # First fit parent diurnal shrunk log-scales (single pass).
            p_counts, p_means = self._grouped_log_means(log_r, slots, self.period)
            p_w = p_counts.astype(np.float64).reshape((self.period,) + (1,) * l_glob.ndim)
            l_diurnal = np.where(
                p_w > 0.0, (p_w * p_means + lam * l_glob[None, ...]) / (p_w + lam), l_glob[None, ...]
            )
            # Then shrink each (wknd, slot) bin toward its parent diurnal log-scale (single pass).
            b_counts, b_means = self._grouped_log_means(log_r, wk, 2 * self.period)
            parent = np.concatenate([l_diurnal, l_diurnal], axis=0)
            b_w = b_counts.astype(np.float64).reshape((2 * self.period,) + (1,) * l_glob.ndim)
            l_bins = np.where(b_w > 0.0, (b_w * b_means + lam * parent) / (b_w + lam), parent)
            return np.maximum(np.exp(l_bins), self.scale_floor)

        bins, n_bins = self._bin_ids(granularity, phases, wkday_phases)
        b_counts, b_means = self._grouped_log_means(log_r, bins, n_bins)
        b_w = b_counts.astype(np.float64).reshape((n_bins,) + (1,) * l_glob.ndim)
        l_bins = np.where(b_w > 0.0, (b_w * b_means + lam * l_glob[None, ...]) / (b_w + lam), l_glob[None, ...])
        return np.maximum(np.exp(l_bins), self.scale_floor)

    def fit_scale(
        self,
        fit_residuals: np.ndarray,
        fit_phases: np.ndarray,
        *,
        fit_wkday_phases: Optional[np.ndarray] = None,
    ) -> "PhaseQACIConformal":
        """Select (if auto) and fit shrunk geometric-mean scales strictly on D_fit."""
        r_fit = _validate_scores(fit_residuals, "fit_residuals")
        p_fit = np.asarray(fit_phases)
        if p_fit.shape != (r_fit.shape[0],) or not np.issubdtype(p_fit.dtype, np.integer):
            raise ValueError("Provide one integer phase per fit origin.")
        if np.any((p_fit < 0) | (p_fit >= self.period)):
            raise ValueError(f"Phases must lie in [0, {self.period - 1}].")

        wk_fit: Optional[np.ndarray] = None
        if fit_wkday_phases is not None:
            wk_fit = np.asarray(fit_wkday_phases)
            if wk_fit.shape != (r_fit.shape[0],) or not np.issubdtype(wk_fit.dtype, np.integer):
                raise ValueError("Provide one integer weekday phase per fit origin.")
            if np.any((wk_fit < 0) | (wk_fit >= 2 * self.period)):
                raise ValueError(f"Weekday phases must lie in [0, {2 * self.period - 1}].")

        self.granularity_val_scores_ = {}
        if self.granularity == "auto":
            f1_idx, f2_idx = _split_chronological_halves(r_fit.shape[0])
            r_f1, r_f2 = r_fit[f1_idx], r_fit[f2_idx]
            p_f1, p_f2 = p_fit[f1_idx], p_fit[f2_idx]
            wk_f1 = wk_fit[f1_idx] if wk_fit is not None else None
            wk_f2 = wk_fit[f2_idx] if wk_fit is not None else None

            # Compute D_fit,1 floored log-residuals ONCE across all candidate granularities.
            pre_f1 = self._compute_log_residuals(r_f1)
            cands = self.VALID_GRANULARITIES if wk_fit is not None else self.VALID_GRANULARITIES[:-1]
            best_g = cands[0]
            best_loss = math.inf
            for g in cands:
                sc = self._fit_geom_scales(r_f1, g, p_f1, wk_f1, precomputed_log=pre_f1)
                b1, _ = self._bin_ids(g, p_f1, wk_f1)
                b2, _ = self._bin_ids(g, p_f2, wk_f2)
                norm1 = r_f1 / sc.astype(r_f1.dtype, copy=False)[b1]
                idx = _split_rank_index(norm1.shape[0], self.alpha)
                norm1.partition(idx, axis=0)
                q1 = norm1[idx]
                loss = float(_mean_winkler_from_residuals(r_f2, sc[b2] * q1, self.alpha))
                self.granularity_val_scores_[g] = loss
                if loss < best_loss:
                    best_loss = loss
                    best_g = g
            del pre_f1
            chosen = best_g
        else:
            chosen = self.granularity

        self.selected_granularity_ = chosen
        self.scales_ = self._fit_geom_scales(r_fit, chosen, p_fit, wk_fit)
        return self

    def calibrate(
        self,
        cal_residuals: np.ndarray,
        cal_phases: np.ndarray,
        *,
        cal_wkday_phases: Optional[np.ndarray] = None,
        alpha: Optional[float] = None,
    ) -> "PhaseQACIConformal":
        """Calibrate initial normalized quantile q0 strictly on D_q."""
        if self.scales_ is None or self.selected_granularity_ is None:
            raise RuntimeError("Call fit_scale() on D_fit before calibrate() on D_q.")
        use_alpha = self.alpha if alpha is None else _validate_alpha(alpha)
        self.alpha = use_alpha
        r_cal = _validate_scores(cal_residuals, "cal_residuals")
        b_cal, _ = self._bin_ids(self.selected_granularity_, cal_phases, cal_wkday_phases)
        denom = self.scales_.astype(r_cal.dtype, copy=False)[b_cal]
        normalized = r_cal / denom
        idx = _split_rank_index(normalized.shape[0], use_alpha)
        normalized.partition(idx, axis=0)
        self.norm_quantile_ = np.array(normalized[idx], dtype=np.float64, copy=True)
        return self

    def half_widths(
        self,
        test_phases: np.ndarray,
        *,
        test_wkday_phases: Optional[np.ndarray] = None,
        test_errors: np.ndarray,
        test_origins: np.ndarray,
        horizon: int,
        eta_q: Optional[float] = None,
        normalize_by_delay: Optional[bool] = None,
    ) -> np.ndarray:
        """Compute unclipped quantile-space Phase-ACI+ half-widths on test stream."""
        if self.scales_ is None or self.norm_quantile_ is None or self.selected_granularity_ is None:
            raise RuntimeError("Call fit_scale() and calibrate() before half_widths().")
        e_test = _validate_scores(test_errors, "test_errors")
        b_test, _ = self._bin_ids(self.selected_granularity_, test_phases, test_wkday_phases)
        if e_test.shape[0] != len(b_test):
            raise ValueError("test_errors and test_phases must share sample count.")
        scale_test = self.scales_[b_test]
        norm_test_errors = e_test / scale_test
        use_eta = self.eta_q if eta_q is None else float(eta_q)
        use_norm = self.normalize_by_delay if normalize_by_delay is None else bool(normalize_by_delay)
        norm_hw, diag = quantile_space_aci_quantiles(
            self.norm_quantile_,
            norm_test_errors,
            np.asarray(test_origins, dtype=np.int64),
            int(horizon),
            self.alpha,
            use_eta,
            gamma_floor=self.gamma_floor,
            normalize_by_delay=use_norm,
            return_diagnostics=True,
        )
        diag["selected_granularity"] = self.selected_granularity_
        self.last_diagnostics_ = diag
        return scale_test * norm_hw


__all__ = [
    "DEFAULT_BETA_GRID",
    "weighted_conformal_quantile",
    "weighted_conformal_quantiles_multi_alpha",
    "revin_standardize_windows",
    "extract_revin_stats",
    "HopCPTLocalizedConformal",
    "EchoStateReservoir",
    "ReservoirLocalizedConformal",
    "UntrainedKMeansConformal",
    "PatchTSTEmbeddingExtractor",
    "EmbeddingKMeansConformal",
    "EmbeddingLocalizedConformal",
    "RevINStatsConformal",
    "PhaseScaledConformal",
    "FullCalendarConformal",
    "PhaseNormalizedConformal",
    "CalSelectConformal",
    "CalSelectPlusConformal",
    "PhaseQACIConformal",
]
