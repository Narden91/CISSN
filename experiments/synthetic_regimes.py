"""Controlled regime simulations validating Proposition 1, Theorem 1, Corollary 1, and Proposition 2.

These are controlled simulation benchmarks (not real-world research datasets) that
numerically verify the exact Winkler regret decompositions, matched-control behavior,
finite-sample heavy-tail reversal, phase-profile drift crossover, and non-sparse
phase-normalized multiplicative conditioning.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cissn.conformal.phase import PhaseConformal
from cissn.conformal.state_conditional import split_conformal_q_level


# ---------------------------------------------------------------------------
# Exact analytical distribution & Winkler-score primitives
# ---------------------------------------------------------------------------

def empirical_winkler_array(widths: np.ndarray, residuals: np.ndarray, alpha: float) -> np.ndarray:
    """Per-sample symmetric Winkler score S_alpha(q, R) = 2q + (2/alpha)*(R - q)_+."""
    w = np.asarray(widths, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    return 2.0 * w + (2.0 / alpha) * np.maximum(r - w, 0.0)


def split_conformal_quantile_1d(residuals: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal order statistic matching repo convention."""
    r = np.asarray(residuals, dtype=np.float64).ravel()
    n = r.size
    if n == 0:
        raise ValueError("Calibration residuals must be non-empty.")
    q_level = split_conformal_q_level(n, alpha)
    k = min(int(np.ceil((n - 1) * q_level)), n - 1)
    buf = np.array(r, copy=True)
    buf.partition(k)
    return float(buf[k])


_INV_SQRT2 = 1.0 / np.sqrt(2.0)
_INV_SQRT2PI = 1.0 / np.sqrt(2.0 * np.pi)
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(96)


def halfnorm_cdf(u: np.ndarray | float, scale: np.ndarray | float) -> np.ndarray:
    """CDF of R = scale * |Z|, Z ~ N(0, 1); handles scale == 0 (atom at 0)."""
    u_arr, s_arr = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(scale, dtype=np.float64))
    pos = s_arr > 0.0
    z = np.divide(u_arr, s_arr, out=np.zeros_like(u_arr), where=pos)
    cdf_pos = np.where(u_arr >= 0.0, special.erf(z * _INV_SQRT2), 0.0)
    return np.where(pos, cdf_pos, np.where(u_arr >= 0.0, 1.0, 0.0))


def halfnorm_pdf(u: np.ndarray | float, scale: np.ndarray | float) -> np.ndarray:
    """PDF of R = scale * |Z|, Z ~ N(0, 1) for scale > 0."""
    u_arr, s_arr = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(scale, dtype=np.float64))
    pos = (s_arr > 0.0) & (u_arr >= 0.0)
    z = np.divide(u_arr, s_arr, out=np.zeros_like(u_arr), where=pos)
    denom = np.where(pos, s_arr, 1.0)
    return np.where(pos, (2.0 * _INV_SQRT2PI) * np.exp(-0.5 * z * z) / denom, 0.0)


def halfnorm_expected_winkler(q: np.ndarray | float, scale: np.ndarray | float, alpha: float) -> np.ndarray:
    """Exact closed-form E[S_alpha(q, scale * |Z|)], Z ~ N(0, 1), valid for scale >= 0."""
    q_arr, s_arr = np.broadcast_arrays(np.asarray(q, dtype=np.float64), np.asarray(scale, dtype=np.float64))
    pos = s_arr > 0.0
    z = np.divide(q_arr, s_arr, out=np.zeros_like(q_arr), where=pos)
    phi_z = _INV_SQRT2PI * np.exp(-0.5 * z * z)
    sf_z = 0.5 * special.erfc(z * _INV_SQRT2)
    excess = np.where(
        pos,
        2.0 * s_arr * phi_z - 2.0 * q_arr * sf_z,
        0.0,
    )
    return 2.0 * q_arr + (2.0 / alpha) * excess


def student_t3_unit_var_cdf(u: np.ndarray | float, scale: np.ndarray | float) -> np.ndarray:
    """CDF of R = scale * |T_3| / sqrt(3) (unit variance when scale = 1)."""
    u_arr, s_arr = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(scale, dtype=np.float64))
    pos = s_arr > 0.0
    x = np.divide(u_arr, s_arr, out=np.zeros_like(u_arr), where=pos)
    # F_{|T_3|/sqrt(3)}(x) = (2/pi) * (arctan(x) + x / (1 + x^2)) for x >= 0
    cdf_pos = np.where(x >= 0.0, (2.0 / np.pi) * (np.arctan(x) + x / (1.0 + x * x)), 0.0)
    return np.where(pos, cdf_pos, np.where(u_arr >= 0.0, 1.0, 0.0))


def student_t3_unit_var_pdf(u: np.ndarray | float, scale: np.ndarray | float) -> np.ndarray:
    """PDF of R = scale * |T_3| / sqrt(3) for scale > 0."""
    u_arr, s_arr = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(scale, dtype=np.float64))
    pos = (s_arr > 0.0) & (u_arr >= 0.0)
    x = np.divide(u_arr, s_arr, out=np.zeros_like(u_arr), where=pos)
    denom = np.where(pos, s_arr, 1.0)
    return np.where(pos, (4.0 / np.pi) / (denom * (1.0 + x * x) ** 2), 0.0)


def student_t3_unit_var_expected_winkler(q: np.ndarray | float, scale: np.ndarray | float, alpha: float) -> np.ndarray:
    """Exact closed-form E[S_alpha(q, scale * |T_3| / sqrt(3))], valid for scale >= 0.

    Uses E[(s*|T_3|/sqrt(3) - q)_+] = 2s/pi - q + (2q/pi)*arctan(q/s).
    """
    q_arr, s_arr = np.broadcast_arrays(np.asarray(q, dtype=np.float64), np.asarray(scale, dtype=np.float64))
    pos = s_arr > 0.0
    ratio = np.divide(q_arr, s_arr, out=np.zeros_like(q_arr), where=pos)
    excess = np.where(
        pos,
        (2.0 * s_arr / np.pi) - q_arr + (2.0 * q_arr / np.pi) * np.arctan(ratio),
        0.0,
    )
    return 2.0 * q_arr + (2.0 / alpha) * excess


def mixture_lower_quantile(
    weights: np.ndarray,
    scales: np.ndarray,
    alpha: float,
    family: str = "halfnorm",
    tol: float = 1e-10,
    max_iter: int = 80,
) -> np.ndarray:
    """Vectorized lower (1-alpha)-quantile for finite mixtures of halfnorm or |t_3|/sqrt(3).

    Args:
        weights: shape (N, K) or (K,) mixture probabilities summing to 1 along axis -1.
        scales: shape (K,) non-negative component scales.
        alpha: miscoverage level in (0, 1).
        family: 'halfnorm' or 't3'.
    """
    w = np.asarray(weights, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    squeeze = w.ndim == 1
    if squeeze:
        w = w[None, :]
    target = 1.0 - alpha
    zero_mass = (w * (s[None, :] == 0.0)).sum(axis=1)
    lo = np.zeros(w.shape[0], dtype=np.float64)
    s_max = float(np.max(s))
    if s_max == 0.0:
        return lo[0] if squeeze else lo
    if family == "halfnorm":
        hi_val = float(s_max * stats.halfnorm.ppf(min(1.0 - alpha * 1e-4, 1.0 - 1e-12)))
    elif family == "t3":
        hi_val = float(s_max * stats.t.ppf(0.5 + 0.5 * min(1.0 - alpha * 1e-3, 1.0 - 1e-9), df=3) / np.sqrt(3.0))
    else:
        raise ValueError(f"Unsupported family: {family}")
    hi = np.where(zero_mass >= target, 0.0, hi_val)
    active = zero_mass < target
    if np.any(active):
        w_act = w[active]
        lo_act = lo[active]
        hi_act = hi[active]
        for _ in range(max_iter):
            mid = 0.5 * (lo_act + hi_act)
            if family == "halfnorm":
                cdf_mat = halfnorm_cdf(mid[:, None], s[None, :])
            else:
                cdf_mat = student_t3_unit_var_cdf(mid[:, None], s[None, :])
            cdf_mix = (w_act * cdf_mat).sum(axis=1)
            hi_act = np.where(cdf_mix >= target, mid, hi_act)
            lo_act = np.where(cdf_mix < target, mid, lo_act)
            if np.max(hi_act - lo_act) <= tol:
                break
        hi[active] = hi_act
    return float(hi[0]) if squeeze else hi


def exact_tonelli_group_est_cost(
    scales: np.ndarray,
    weights: np.ndarray,
    n_g: int,
    alpha: float,
    family: str,
) -> tuple[float, float, float]:
    """Compute Theorem 1(b) exact Tonelli--Beta estimation cost and local quadratic estimate.

    Returns:
        (exact_cost, quad_beta_cost, asymp_cost) for a single group whose residual law is a
        finite mixture sum_j weights[j] * family(scales[j]).
    """
    k_g = min(int(np.ceil((n_g + 1) * (1.0 - alpha))), n_g)
    w = np.asarray(weights, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    w = w / w.sum()
    q_star = float(mixture_lower_quantile(w, s, alpha, family=family))
    p0 = float(w[s == 0.0].sum())

    if p0 >= 1.0 - 1e-15:
        return 0.0, 0.0, 0.0

    def cdf_vec(v: np.ndarray) -> np.ndarray:
        if family == "halfnorm":
            return (halfnorm_cdf(v[:, None], s[None, :]) * w[None, :]).sum(axis=1)
        return (student_t3_unit_var_cdf(v[:, None], s[None, :]) * w[None, :]).sum(axis=1)

    def pdf_scalar(v: float) -> float:
        if family == "halfnorm":
            return float(np.dot(w, halfnorm_pdf(v, s)))
        return float(np.dot(w, student_t3_unit_var_pdf(v, s)))

    def upper_integrand_vec(v: np.ndarray) -> np.ndarray:
        fv = np.clip(cdf_vec(v), 0.0, 1.0)
        prob_gt = special.betainc(n_g - k_g + 1, k_g, 1.0 - fv)
        return prob_gt * np.maximum(fv - (1.0 - alpha), 0.0)

    def lower_integrand_vec(v: np.ndarray) -> np.ndarray:
        fv = np.clip(cdf_vec(v), 0.0, 1.0)
        prob_le = special.betainc(k_g, n_g - k_g + 1, fv)
        return prob_le * np.maximum((1.0 - alpha) - fv, 0.0)

    # Vectorized Gauss-Legendre quadrature on [0, q*], [q*, split_pt], and [split_pt, inf)
    # via rational tail map v = split_pt + L * t / (1 - t), t in [0, 1).
    s_max = float(np.max(s))
    u01 = 0.5 * (_GL_NODES + 1.0)
    w01 = 0.5 * _GL_WEIGHTS

    split_pt = q_star + 6.0 * s_max
    v_up1 = q_star + (split_pt - q_star) * u01
    up1 = float(np.dot(w01, upper_integrand_vec(v_up1)) * (split_pt - q_star))

    tail_scale = 4.0 * s_max
    one_m_t = 1.0 - u01
    v_up2 = split_pt + tail_scale * (u01 / one_m_t)
    jac_up2 = tail_scale / (one_m_t * one_m_t)
    up2 = float(np.dot(w01, upper_integrand_vec(v_up2) * jac_up2))

    lo = 0.0
    if q_star > 0.0:
        v_lo = q_star * u01
        lo = float(np.dot(w01, lower_integrand_vec(v_lo)) * q_star)
    exact_cost = (2.0 / alpha) * (up1 + up2 + lo)

    if p0 >= 1.0 - alpha:
        return exact_cost, 0.0, 0.0

    fq = pdf_scalar(q_star)
    p_g = k_g / (n_g + 1.0)
    eps_g = k_g - (n_g + 1.0) * (1.0 - alpha)
    quad_beta = (1.0 / (alpha * fq)) * (p_g * (1.0 - p_g) / (n_g + 2.0) + (eps_g / (n_g + 1.0)) ** 2)
    asymp = (1.0 - alpha) / (n_g * fq)
    return exact_cost, quad_beta, asymp


# ---------------------------------------------------------------------------
# Calibrators (strictly zero test leakage)
# ---------------------------------------------------------------------------

def weighted_split_conformal_quantiles(
    cal_residuals: np.ndarray,
    weights_matrix: np.ndarray,
    alpha: float,
    test_self_weight: float = 1.0,
    *,
    already_sorted: bool = False,
    overwrite_weights: bool = False,
) -> np.ndarray:
    """Barber et al. (2023) weighted split-conformal quantile capped at max(cal_residuals).

    When weights_matrix is constant (e.g. all ones) and test_self_weight == 1.0, this
    recovers the exact flat split-conformal order statistic k = min(ceil((n+1)(1-alpha)), n).
    """
    r = np.asarray(cal_residuals, dtype=np.float64).ravel()
    w = np.asarray(weights_matrix, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != r.size:
        raise ValueError("weights_matrix must have shape (n_query, n_cal).")
    if already_sorted:
        r_sorted = r
        w_sorted = w if overwrite_weights else w.copy()
    else:
        order = np.argsort(r, kind="mergesort")
        r_sorted = r[order]
        w_sorted = w[:, order]
    np.cumsum(w_sorted, axis=1, out=w_sorted)
    totals = w_sorted[:, -1] + float(test_self_weight)
    thresholds = (1.0 - alpha - 1e-12) * totals
    # Vectorized search over monotone rows using binary-style boolean check via argmax
    mask = w_sorted >= thresholds[:, None]
    idx = np.argmax(mask, axis=1)
    reached = w_sorted[:, -1] >= thresholds
    return np.where(reached, r_sorted[idx], r_sorted[-1])


class KernelLocalizedConformal:
    """RBF similarity-weighted localized CP with bandwidth selected strictly on D_fit."""

    def __init__(self, alpha: float = 0.1, bandwidth_grid: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 100.0)):
        self.alpha = float(alpha)
        self.bandwidth_grid = bandwidth_grid
        self.scaler_: StandardScaler | None = None
        self.bandwidth_: float = 1.0
        self.cal_x_sorted_: np.ndarray | None = None
        self.cal_r_sorted_: np.ndarray | None = None

    def fit(self, x_fit: np.ndarray, r_fit: np.ndarray, x_q: np.ndarray, r_q: np.ndarray) -> "KernelLocalizedConformal":
        x_fit = np.asarray(x_fit, dtype=np.float64)
        r_fit = np.asarray(r_fit, dtype=np.float64).ravel()
        x_q = np.asarray(x_q, dtype=np.float64)
        r_q = np.asarray(r_q, dtype=np.float64).ravel()

        self.scaler_ = StandardScaler().fit(x_fit)
        xf = self.scaler_.transform(x_fit)
        mid = len(xf) // 2
        xf_cal, rf_cal = xf[:mid], r_fit[:mid]
        xf_val, rf_val = xf[mid:], r_fit[mid:]
        ord_fit = np.argsort(rf_cal, kind="mergesort")
        xf_cal = xf_cal[ord_fit]
        rf_cal = rf_cal[ord_fit]

        # Pairwise squared distances inside D_fit only (GEMM formula avoids 3D temporary)
        val_n2 = np.sum(xf_val ** 2, axis=1)[:, None]
        cal_n2 = np.sum(xf_cal ** 2, axis=1)[None, :]
        dist2 = np.maximum(val_n2 + cal_n2 - 2.0 * (xf_val @ xf_cal.T), 0.0)
        best_bw = self.bandwidth_grid[-1]
        best_score = np.inf
        for bw in self.bandwidth_grid:
            w = np.exp(-0.5 * dist2 / (bw * bw))
            q_val = weighted_split_conformal_quantiles(
                rf_cal, w, self.alpha, test_self_weight=1.0, already_sorted=True, overwrite_weights=True
            )
            score = float(empirical_winkler_array(q_val, rf_val, self.alpha).mean())
            if score < best_score - 1e-12:
                best_score = score
                best_bw = bw
        self.bandwidth_ = float(best_bw)
        ord_q = np.argsort(r_q, kind="mergesort")
        self.cal_x_sorted_ = self.scaler_.transform(x_q)[ord_q]
        self.cal_r_sorted_ = r_q[ord_q].copy()
        return self

    def predict(self, x_query: np.ndarray, chunk_size: int = 1024) -> np.ndarray:
        if self.scaler_ is None or self.cal_x_sorted_ is None or self.cal_r_sorted_ is None:
            raise RuntimeError("Call fit() before predict().")
        xq = self.scaler_.transform(np.asarray(x_query, dtype=np.float64))
        n_q = len(xq)
        out = np.empty(n_q, dtype=np.float64)
        inv_2bw2 = 0.5 / (self.bandwidth_ * self.bandwidth_)
        cal_norm2 = np.sum(self.cal_x_sorted_ ** 2, axis=1)[None, :]
        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            xb = xq[start:end]
            q_norm2 = np.sum(xb ** 2, axis=1)[:, None]
            w = np.maximum(q_norm2 + cal_norm2 - 2.0 * (xb @ self.cal_x_sorted_.T), 0.0)
            w *= -inv_2bw2
            np.exp(w, out=w)
            out[start:end] = weighted_split_conformal_quantiles(
                self.cal_r_sorted_, w, self.alpha, test_self_weight=1.0, already_sorted=True, overwrite_weights=True
            )
        return out


class RidgeStateScaledConformal1D:
    """1-D scalar State-scaled CP matching StateScaledConformal's exact ridge formulation."""

    def __init__(self, alpha: float = 0.1, ridge: float = 1e-3, sigma_floor: float = 1e-3):
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.sigma_floor = float(sigma_floor)
        self.scaler_: StandardScaler | None = None
        self.beta_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.q0_: float = 0.0

    def fit(self, x_fit: np.ndarray, r_fit: np.ndarray, x_q: np.ndarray, r_q: np.ndarray) -> "RidgeStateScaledConformal1D":
        x_fit = np.asarray(x_fit, dtype=np.float64)
        r_fit = np.asarray(r_fit, dtype=np.float64).ravel()
        x_q = np.asarray(x_q, dtype=np.float64)
        r_q = np.asarray(r_q, dtype=np.float64).ravel()

        self.scaler_ = StandardScaler().fit(x_fit)
        xf = self.scaler_.transform(x_fit)
        nonzero = r_fit[r_fit > 0.0]
        log_floor = float(np.quantile(nonzero, 0.01)) if nonzero.size > 0 else 1e-8
        target = np.log(np.maximum(r_fit, log_floor))
        design = np.concatenate([xf, np.ones((len(xf), 1))], axis=1)
        pen = np.ones(design.shape[1])
        pen[-1] = 0.0
        coefs = np.linalg.solve(design.T @ design + self.ridge * np.diag(pen), design.T @ target)
        self.beta_ = coefs[:-1]
        self.intercept_ = float(coefs[-1])

        sigma_q = self.sigma(x_q)
        self.q0_ = split_conformal_quantile_1d(r_q / sigma_q, self.alpha)
        return self

    def sigma(self, x: np.ndarray) -> np.ndarray:
        if self.scaler_ is None or self.beta_ is None:
            raise RuntimeError("Call fit() before sigma().")
        xs = self.scaler_.transform(np.asarray(x, dtype=np.float64))
        return np.maximum(np.exp(xs @ self.beta_ + self.intercept_), self.sigma_floor)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.sigma(x) * self.q0_


class KMeansStateConformal1D:
    """1-D K-means Mondrian SCCP matching Algorithm 1 occupancy & fallback rules."""

    def __init__(self, alpha: float = 0.1, n_clusters: int = 5, random_state: int = 0):
        self.alpha = float(alpha)
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.scaler_: StandardScaler | None = None
        self.kmeans_: KMeans | None = None
        self.quantiles_: np.ndarray | None = None
        self.n_groups_: int = 1
        self.n_fallbacks_: int = 0

    def fit(self, x_fit: np.ndarray, r_fit: np.ndarray, x_q: np.ndarray, r_q: np.ndarray) -> "KMeansStateConformal1D":
        x_fit = np.asarray(x_fit, dtype=np.float64)
        x_q = np.asarray(x_q, dtype=np.float64)
        r_q = np.asarray(r_q, dtype=np.float64).ravel()

        self.scaler_ = StandardScaler().fit(x_fit)
        xf = self.scaler_.transform(x_fit)
        chosen = None
        for k in range(self.n_clusters, 0, -1):
            km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit(xf)
            counts = np.bincount(km.labels_, minlength=k)
            if np.all(counts >= 10) or k == 1:
                chosen = km
                break
        assert chosen is not None
        self.kmeans_ = chosen
        self.n_groups_ = int(chosen.n_clusters)

        labels_q = self.assign(x_q)
        global_q = split_conformal_quantile_1d(r_q, self.alpha)
        minimum = max(5, int(np.ceil(1.0 / self.alpha)))
        qs = np.empty(self.n_groups_, dtype=np.float64)
        fallbacks = 0
        for g in range(self.n_groups_):
            sub = r_q[labels_q == g]
            if sub.size >= minimum:
                qs[g] = split_conformal_quantile_1d(sub, self.alpha)
            else:
                qs[g] = global_q
                fallbacks += 1
        self.quantiles_ = qs
        self.n_fallbacks_ = fallbacks
        return self

    def assign(self, x: np.ndarray) -> np.ndarray:
        if self.scaler_ is None or self.kmeans_ is None:
            raise RuntimeError("Call fit() before assign().")
        return self.kmeans_.predict(self.scaler_.transform(np.asarray(x, dtype=np.float64))).astype(np.int64)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.quantiles_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self.quantiles_[self.assign(x)]


class PhaseNormalizedScaleConformal:
    """Non-sparse phase-normalized multiplicative conditioning (Proposition 2).

    Fits per-phase scale s_hat(p) on D_fit, forms phase-standardized residuals
    r_tilde = r / s_hat(p) on D_fit, fits log-linear ridge state scale sigma_hat(x)
    on D_fit, and calibrates ONE global split-conformal quantile q_0 on all n_q
    doubly standardized residuals in D_q (zero T x G cross-cell fallbacks).
    """

    def __init__(self, alpha: float = 0.1, period: int = 144, ridge: float = 1e-3, sigma_floor: float = 1e-3):
        self.alpha = float(alpha)
        self.period = int(period)
        self.ridge = float(ridge)
        self.sigma_floor = float(sigma_floor)
        self.phase_scale_: np.ndarray | None = None
        self.zero_phase_mask_: np.ndarray | None = None
        self.state_model_: RidgeStateScaledConformal1D | None = None
        self.q0_: float = 0.0
        self.effective_cal_n_: int = 0

    def fit(
        self,
        p_fit: np.ndarray,
        x_fit: np.ndarray,
        r_fit: np.ndarray,
        p_q: np.ndarray,
        x_q: np.ndarray,
        r_q: np.ndarray,
    ) -> "PhaseNormalizedScaleConformal":
        p_fit = np.asarray(p_fit, dtype=np.int64)
        p_q = np.asarray(p_q, dtype=np.int64)
        r_fit = np.asarray(r_fit, dtype=np.float64).ravel()
        r_q = np.asarray(r_q, dtype=np.float64).ravel()

        global_mean = float(np.mean(r_fit)) if r_fit.size else 1.0
        phase_scale = np.full(self.period, max(global_mean, self.sigma_floor), dtype=np.float64)
        zero_mask = np.zeros(self.period, dtype=bool)
        for p in range(self.period):
            sub = r_fit[p_fit == p]
            if sub.size > 0:
                if np.all(sub == 0.0):
                    phase_scale[p] = 0.0
                    zero_mask[p] = True
                else:
                    phase_scale[p] = max(float(np.mean(sub)), self.sigma_floor)
        self.phase_scale_ = phase_scale
        self.zero_phase_mask_ = zero_mask

        active_fit = ~zero_mask[p_fit]
        r_tilde_fit = r_fit[active_fit] / phase_scale[p_fit[active_fit]]
        self.state_model_ = RidgeStateScaledConformal1D(
            alpha=self.alpha, ridge=self.ridge, sigma_floor=self.sigma_floor
        )
        # Fit ridge scale strictly on D_fit active rows; calibrate global q0 on ALL active D_q rows
        active_q = ~zero_mask[p_q]
        r_tilde_q = r_q[active_q] / phase_scale[p_q[active_q]]
        self.state_model_.fit(x_fit[active_fit], r_tilde_fit, x_q[active_q], r_tilde_q)
        self.q0_ = float(self.state_model_.q0_)
        self.effective_cal_n_ = int(active_q.sum())
        return self

    def predict(self, phases: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.phase_scale_ is None or self.zero_phase_mask_ is None or self.state_model_ is None:
            raise RuntimeError("Call fit() before predict().")
        p = np.asarray(phases, dtype=np.int64)
        s_p = self.phase_scale_[p]
        sig_x = self.state_model_.sigma(x)
        return np.where(self.zero_phase_mask_[p], 0.0, s_p * sig_x * self.q0_)


class PhaseNormalizedClusterConformal:
    """Discrete cluster variant on phase-standardized residuals (n/G instead of n/(TG))."""

    def __init__(self, alpha: float = 0.1, period: int = 144, n_clusters: int = 5, random_state: int = 0):
        self.alpha = float(alpha)
        self.period = int(period)
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.phase_scale_: np.ndarray | None = None
        self.zero_phase_mask_: np.ndarray | None = None
        self.cluster_model_: KMeansStateConformal1D | None = None

    def fit(
        self,
        p_fit: np.ndarray,
        x_fit: np.ndarray,
        r_fit: np.ndarray,
        p_q: np.ndarray,
        x_q: np.ndarray,
        r_q: np.ndarray,
    ) -> "PhaseNormalizedClusterConformal":
        p_fit = np.asarray(p_fit, dtype=np.int64)
        p_q = np.asarray(p_q, dtype=np.int64)
        r_fit = np.asarray(r_fit, dtype=np.float64).ravel()
        r_q = np.asarray(r_q, dtype=np.float64).ravel()
        global_mean = float(np.mean(r_fit)) if r_fit.size else 1.0
        phase_scale = np.full(self.period, max(global_mean, 1e-3), dtype=np.float64)
        zero_mask = np.zeros(self.period, dtype=bool)
        for p in range(self.period):
            sub = r_fit[p_fit == p]
            if sub.size > 0:
                if np.all(sub == 0.0):
                    phase_scale[p] = 0.0
                    zero_mask[p] = True
                else:
                    phase_scale[p] = max(float(np.mean(sub)), 1e-3)
        self.phase_scale_ = phase_scale
        self.zero_phase_mask_ = zero_mask
        active_fit = ~zero_mask[p_fit]
        active_q = ~zero_mask[p_q]
        r_tilde_fit = r_fit[active_fit] / phase_scale[p_fit[active_fit]]
        r_tilde_q = r_q[active_q] / phase_scale[p_q[active_q]]
        self.cluster_model_ = KMeansStateConformal1D(
            alpha=self.alpha, n_clusters=self.n_clusters, random_state=self.random_state
        ).fit(x_fit[active_fit], r_tilde_fit, x_q[active_q], r_tilde_q)
        return self

    def predict(self, phases: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.phase_scale_ is None or self.zero_phase_mask_ is None or self.cluster_model_ is None:
            raise RuntimeError("Call fit() before predict().")
        p = np.asarray(phases, dtype=np.int64)
        return np.where(self.zero_phase_mask_[p], 0.0, self.phase_scale_[p] * self.cluster_model_.predict(x))


# ---------------------------------------------------------------------------
# Regime I: Pure Phase Proxy (Delta_{X|P} = 0, Proposition 1 verification)
# ---------------------------------------------------------------------------

def _regime1_phase_scales(period: int = 24) -> np.ndarray:
    """Smooth strong diurnal residual scale cycle s(P) = exp(0.95 * sin(2*pi*P/T))."""
    p = np.arange(period, dtype=np.float64)
    return np.exp(0.95 * np.sin(2.0 * np.pi * p / period))


def _regime1_sample(rng: np.random.Generator, n: int, scales: np.ndarray, kappa: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (P, X, R) with R _|_ X | P (exact pure phase proxy on S^1 via von Mises noise)."""
    period = len(scales)
    phases = rng.integers(0, period, size=n, dtype=np.int64)
    true_angles = 2.0 * np.pi * phases / period
    noisy_angles = rng.vonmises(true_angles, kappa)
    x = np.column_stack([np.cos(noisy_angles), np.sin(noisy_angles)])
    r = scales[phases] * np.abs(rng.normal(size=n))
    return phases, x, r


def run_regime1(
    seed: int = 2026,
    alpha: float = 0.1,
    n_reps: int = 30,
    n_fit: int = 2000,
    n_q: int = 2000,
    n_test: int = 10000,
    n_identity_x: int = 72000,
    n_identity_r_per_x: int = 20,
    kappa: float = 4.5,
    period: int = 24,
    n_clusters: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run Regime I (pure phase proxy) and verify Proposition 1 to <1% MC error."""
    rng = np.random.default_rng(seed)
    scales = _regime1_phase_scales(period)
    phase_map = np.arange(period) * n_clusters // period

    # --- Part 1A: Exact Proposition 1 numerical identity check on one frozen fit ---
    p_fit, x_fit, r_fit = _regime1_sample(rng, n_fit, scales, kappa)
    p_q, x_q, r_q = _regime1_sample(rng, n_q, scales, kappa)

    kmeans_cal = KMeansStateConformal1D(alpha=alpha, n_clusters=n_clusters, random_state=seed).fit(x_fit, r_fit, x_q, r_q)
    kernel_cal = KernelLocalizedConformal(alpha=alpha).fit(x_fit, r_fit, x_q, r_q)
    scaled_cal = RidgeStateScaledConformal1D(alpha=alpha).fit(x_fit, r_fit, x_q, r_q)

    # Exact population Proposition 1 quantities via periodic trapezoidal quadrature on S^1
    angles_all = 2.0 * np.pi * np.arange(period) / period
    centers = np.column_stack([np.cos(angles_all), np.sin(angles_all)])
    n_grid = 2400
    th_grid = np.linspace(-np.pi, np.pi, n_grid, endpoint=False)
    x_grid = np.column_stack([np.cos(th_grid), np.sin(th_grid)])
    lik = np.exp(kappa * (x_grid @ centers.T)) / (2.0 * np.pi * special.i0(kappa))
    grid_w = lik.mean(axis=1) * (2.0 * np.pi / n_grid)
    post_grid = lik / lik.sum(axis=1, keepdims=True)

    uniform_w = np.full(period, 1.0 / period)
    q_flat_pop = float(mixture_lower_quantile(uniform_w, scales, alpha, family="halfnorm"))
    q_phase_pop_table = scales * float(stats.halfnorm.ppf(1.0 - alpha))
    q_x_grid = mixture_lower_quantile(post_grid, scales, alpha, family="halfnorm")

    s_flat_exact = float(halfnorm_expected_winkler(q_flat_pop, scales, alpha).mean())
    s_phase_exact = float(halfnorm_expected_winkler(q_phase_pop_table, scales, alpha).mean())

    def expected_score_from_x_rule(q_on_grid: np.ndarray) -> float:
        ew = halfnorm_expected_winkler(q_on_grid[:, None], scales[None, :], alpha)
        return float(np.dot(grid_w, (post_grid * ew).sum(axis=1)))

    s_qx_exact = expected_score_from_x_rule(q_x_grid)
    delta_cal = s_flat_exact - s_phase_exact
    delta_p_given_x = s_qx_exact - s_phase_exact
    delta_x_given_p = 0.0  # Exact by R _|_ X | P

    # Independent unbiased MC verification (stratified phases + antithetic von Mises pairs)
    n_half = max(1, n_identity_x // (2 * period))
    p_base = np.repeat(np.arange(period, dtype=np.int64), n_half)
    eta = rng.vonmises(0.0, kappa, size=p_base.size)
    p_id = np.concatenate([p_base, p_base])
    angles_id = np.concatenate([2.0 * np.pi * p_base / period + eta, 2.0 * np.pi * p_base / period - eta])
    x_id = np.column_stack([np.cos(angles_id), np.sin(angles_id)])
    n_id_eff = int(p_id.size)
    r_id = scales[p_id][:, None] * np.abs(rng.normal(size=(n_id_eff, n_identity_r_per_x)))
    q_phase_pop = q_phase_pop_table[p_id]

    s_flat_mc = empirical_winkler_array(np.full((n_id_eff, 1), q_flat_pop), r_id, alpha)
    s_phase_mc = empirical_winkler_array(q_phase_pop[:, None], r_id, alpha)

    identity_rows = []
    for name, cal_obj in (
        ("kmeans", kmeans_cal),
        ("kernel_localized", kernel_cal),
        ("state_scaled", scaled_cal),
    ):
        s_rule_exact = expected_score_from_x_rule(cal_obj.predict(x_grid))
        regret_q_qstar = s_rule_exact - s_qx_exact
        rhs_flat_gain = delta_cal - delta_p_given_x + delta_x_given_p - regret_q_qstar
        rhs_phase_excess = delta_p_given_x + regret_q_qstar - delta_x_given_p

        q_rule = cal_obj.predict(x_id)
        s_rule_mc = empirical_winkler_array(q_rule[:, None], r_id, alpha)
        lhs_flat_gain_mc = float(np.mean(s_flat_mc - s_rule_mc))
        lhs_phase_excess_mc = float(np.mean(s_rule_mc - s_phase_mc))

        abs_err_flat = abs(lhs_flat_gain_mc - rhs_flat_gain)
        rel_err_flat_pct = 100.0 * abs_err_flat / max(abs(rhs_flat_gain), 1e-12)
        abs_err_phase = abs(lhs_phase_excess_mc - rhs_phase_excess)
        rel_err_phase_pct = 100.0 * abs_err_phase / max(abs(rhs_phase_excess), 1e-12)
        identity_rows.append(
            {
                "calibrator": name,
                "delta_cal": delta_cal,
                "delta_p_given_x": delta_p_given_x,
                "delta_x_given_p": delta_x_given_p,
                "regret_q_qstar": regret_q_qstar,
                "rhs_gain_vs_flat": rhs_flat_gain,
                "lhs_mc_gain_vs_flat": lhs_flat_gain_mc,
                "rel_err_flat_pct": rel_err_flat_pct,
                "rhs_excess_vs_phase": rhs_phase_excess,
                "lhs_mc_excess_vs_phase": lhs_phase_excess_mc,
                "rel_err_phase_pct": rel_err_phase_pct,
                "proxy_condition_holds": bool(0.0 < (delta_p_given_x + regret_q_qstar) < delta_cal),
            }
        )
    identity_df = pd.DataFrame(identity_rows)

    # --- Part 1B: Multi-replicate finite-sample Outcome A verification ---
    rep_records: list[dict[str, Any]] = []
    for rep in range(n_reps):
        pf, xf, rf = _regime1_sample(rng, n_fit, scales, kappa)
        pq, xq, rq = _regime1_sample(rng, n_q, scales, kappa)
        pt, xt, rt = _regime1_sample(rng, n_test, scales, kappa)

        q_flat = split_conformal_quantile_1d(rq, alpha)
        phase_cal = PhaseConformal(alpha, period).fit(rq[:, None, None], pq, global_quantile=np.array([[q_flat]]))
        coarse_cal = PhaseConformal(alpha, n_clusters).fit(
            rq[:, None, None], phase_map[pq], global_quantile=np.array([[q_flat]])
        )
        km_cal = KMeansStateConformal1D(alpha=alpha, n_clusters=n_clusters, random_state=seed + rep).fit(xf, rf, xq, rq)
        kern_cal = KernelLocalizedConformal(alpha=alpha).fit(xf, rf, xq, rq)
        sc_cal = RidgeStateScaledConformal1D(alpha=alpha).fit(xf, rf, xq, rq)

        widths_map = {
            "flat_paired": np.full(n_test, q_flat),
            "kmeans": km_cal.predict(xt),
            "kernel_localized": kern_cal.predict(xt),
            "state_scaled": sc_cal.predict(xt),
            "phase_coarse": coarse_cal.half_widths(phase_map[pt]).ravel(),
            "phase": phase_cal.half_widths(pt).ravel(),
        }
        scores = {m: float(empirical_winkler_array(w, rt, alpha).mean()) for m, w in widths_map.items()}
        covs = {m: float(np.mean(rt <= w)) for m, w in widths_map.items()}
        mean_ws = {m: float(np.mean(2.0 * w)) for m, w in widths_map.items()}
        for m in widths_map:
            rep_records.append(
                {
                    "rep": rep,
                    "method": m,
                    "winkler": scores[m],
                    "coverage": covs[m],
                    "width": mean_ws[m],
                    "rel_vs_flat_pct": 100.0 * (scores[m] - scores["flat_paired"]) / scores["flat_paired"],
                    "rel_vs_coarse_pct": 100.0 * (scores[m] - scores["phase_coarse"]) / scores["phase_coarse"],
                    "rel_vs_phase_pct": 100.0 * (scores[m] - scores["phase"]) / scores["phase"],
                    "beats_flat": float(scores[m] < scores["flat_paired"]),
                    "loses_to_coarse": float(scores[m] > scores["phase_coarse"]),
                    "loses_to_phase": float(scores[m] > scores["phase"]),
                }
            )
    rep_df = pd.DataFrame(rep_records)
    summary_df = (
        rep_df.groupby("method", sort=False)
        .agg(
            winkler_mean=("winkler", "mean"),
            winkler_sd=("winkler", "std"),
            coverage_mean=("coverage", "mean"),
            width_mean=("width", "mean"),
            rel_vs_flat_pct=("rel_vs_flat_pct", "mean"),
            rel_vs_coarse_pct=("rel_vs_coarse_pct", "mean"),
            rel_vs_phase_pct=("rel_vs_phase_pct", "mean"),
            beats_flat_rate=("beats_flat", "mean"),
            loses_to_coarse_rate=("loses_to_coarse", "mean"),
            loses_to_phase_rate=("loses_to_phase", "mean"),
        )
        .reset_index()
    )

    meta = {
        "n_reps": n_reps,
        "n_fit": n_fit,
        "n_q": n_q,
        "n_test": n_test,
        "n_identity_mc_evals": int(n_id_eff * n_identity_r_per_x),
        "kappa": kappa,
        "period": period,
        "n_clusters": n_clusters,
        "max_prop1_rel_err_flat_pct": float(identity_df["rel_err_flat_pct"].max()),
        "max_prop1_rel_err_phase_pct": float(identity_df["rel_err_phase_pct"].max()),
        "all_regrets_nonnegative": bool(
            (identity_df["delta_cal"] >= 0).all()
            and (identity_df["delta_p_given_x"] >= 0).all()
            and (identity_df["regret_q_qstar"] >= -1e-12).all()
        ),
        "outcome_a_all_three_confirmed": bool(
            all(
                (summary_df.loc[summary_df["method"] == m, "beats_flat_rate"].iloc[0] == 1.0)
                and (summary_df.loc[summary_df["method"] == m, "loses_to_coarse_rate"].iloc[0] == 1.0)
                and (summary_df.loc[summary_df["method"] == m, "loses_to_phase_rate"].iloc[0] == 1.0)
                for m in ("kmeans", "kernel_localized", "state_scaled")
            )
        ),
    }
    return summary_df, identity_df, meta


# ---------------------------------------------------------------------------
# Regime II: Within-Phase Non-Calendar State (Outcome B + Proposition 2)
# ---------------------------------------------------------------------------

def _regime2_phase_scales(period: int = 144) -> np.ndarray:
    """Moderate strictly positive diurnal cycle s(P) over T=144 slots."""
    p = np.arange(period, dtype=np.float64)
    return np.exp(0.45 * np.sin(2.0 * np.pi * p / period))


def _regime2_sample(
    rng: np.random.Generator,
    n: int,
    phase_scales: np.ndarray,
    z_slope: float = 0.85,
    x_noise: float = 0.08,
    cyclic_phases: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (P, Z, X, R) with R = s(P) * sigma(Z) * |eps|, eps ~ N(0,1), Z _|_ P.

    Z is bounded in [-2.0, 2.0] (truncated Gaussian) so Proposition 2's uniform
    relative error delta_n is finite on the entire support.
    X mixes the volatility state Z with noisy phase coordinates, matching a learned state.
    """
    period = len(phase_scales)
    if cyclic_phases:
        phases = (np.arange(n, dtype=np.int64) + int(rng.integers(0, period))) % period
    else:
        phases = rng.integers(0, period, size=n, dtype=np.int64)
    z = np.clip(rng.normal(size=n), -2.0, 2.0)
    sigma_z = np.exp(z_slope * z)
    r = phase_scales[phases] * sigma_z * np.abs(rng.normal(size=n))
    angles = 2.0 * np.pi * phases / period
    # Learned state X carries strong volatility signal plus mild noisy phase encoding
    x = np.column_stack(
        [
            z + x_noise * rng.normal(size=n),
            0.35 * np.cos(angles) + 0.25 * rng.normal(size=n),
            0.35 * np.sin(angles) + 0.25 * rng.normal(size=n),
        ]
    )
    return phases, z, x, r


def _regime2_population_oracles(
    phase_scales: np.ndarray,
    z_slope: float,
    alpha: float,
    rng: np.random.Generator,
    n_mc: int = 80000,
) -> dict[str, float]:
    """Compute exact oracle Phase, oracle Joint (P, Z), and Delta_{Z|P} for Regime II."""
    z_grid = np.clip(rng.normal(size=n_mc), -2.0, 2.0)
    sig_grid = np.exp(z_slope * z_grid)
    # R = s(P) * sigma(Z) * |eps| with Z _|_ P:
    # q*(P, Z) = s(P) * sigma(Z) * q0, where q0 = halfnorm.ppf(1 - alpha)
    q0 = float(stats.halfnorm.ppf(1.0 - alpha))
    # For oracle Phase: conditional distribution of R/s(P) = sigma(Z)*|eps| does not depend on P!
    # Find q_tilde_phase = quantile_{1-alpha}(sigma(Z) * |eps|) by bisection on empirical/exact mixture
    # Subsample 2000 stratified quantiles of sig_grid for exact mixture bisection
    q_pts = np.linspace(0.0005, 0.9995, 2000)
    z_strat = np.clip(stats.norm.ppf(q_pts), -2.0, 2.0)
    sig_strat = np.exp(z_slope * z_strat)
    w_strat = np.full(len(sig_strat), 1.0 / len(sig_strat))
    q_tilde_phase = float(mixture_lower_quantile(w_strat, sig_strat, alpha, family="halfnorm"))

    mean_s = float(np.mean(phase_scales))
    # E[S(s(P)*q_tilde_phase, s(P)*sigma(Z)*|eps|)] = E[s(P)] * E[S(q_tilde_phase, sigma(Z)*|eps|)]
    oracle_phase_winkler = mean_s * float(halfnorm_expected_winkler(q_tilde_phase, sig_strat, alpha).mean())
    # E[S(s(P)*sigma(Z)*q0, s(P)*sigma(Z)*|eps|)] = E[s(P)] * E[sigma(Z)] * E[S(q0, |eps|)]
    oracle_joint_winkler = mean_s * float(np.mean(sig_strat)) * float(halfnorm_expected_winkler(q0, 1.0, alpha))
    delta_z_given_p = oracle_phase_winkler - oracle_joint_winkler
    return {
        "q0": q0,
        "q_tilde_phase": q_tilde_phase,
        "oracle_phase_winkler": oracle_phase_winkler,
        "oracle_joint_winkler": oracle_joint_winkler,
        "delta_z_given_p": delta_z_given_p,
    }


def run_regime2(
    seed: int = 2027,
    alpha: float = 0.1,
    n_reps: int = 30,
    n_fit: int = 3600,
    n_q: int = 3600,
    n_test: int = 12000,
    period: int = 144,
    n_clusters: int = 5,
    z_slope: float = 0.85,
    convergence_ns: tuple[int, ...] = (1440, 3600, 14400),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run Regime II (within-phase state: Outcome B detection & Proposition 2 validation)."""
    rng = np.random.default_rng(seed)
    phase_scales = _regime2_phase_scales(period)
    phase_map = np.arange(period) * n_clusters // period
    oracles = _regime2_population_oracles(phase_scales, z_slope, alpha, rng)

    rep_records: list[dict[str, Any]] = []
    phase_state_fallback_rates: list[float] = []
    coarse_state_fallback_rates: list[float] = []
    pn_effective_ns: list[int] = []

    for rep in range(n_reps):
        pf, zf, xf, rf = _regime2_sample(rng, n_fit, phase_scales, z_slope=z_slope)
        pq, zq, xq, rq = _regime2_sample(rng, n_q, phase_scales, z_slope=z_slope)
        pt, zt, xt, rt = _regime2_sample(rng, n_test, phase_scales, z_slope=z_slope, cyclic_phases=False)

        q_flat = split_conformal_quantile_1d(rq, alpha)
        g_q = np.array([[q_flat]])
        km_cal = KMeansStateConformal1D(alpha=alpha, n_clusters=n_clusters, random_state=seed + rep).fit(xf, rf, xq, rq)
        labels_q = km_cal.assign(xq)
        labels_t = km_cal.assign(xt)
        groups = km_cal.n_groups_

        phase_cal = PhaseConformal(alpha, period).fit(rq[:, None, None], pq, global_quantile=g_q)
        coarse_cal = PhaseConformal(alpha, groups).fit(rq[:, None, None], phase_map[pq], global_quantile=g_q)
        phase_state_cal = PhaseConformal(alpha, period).fit(
            rq[:, None, None], pq, labels_q, groups,
            global_quantile=g_q, precomputed_phase_quantiles=phase_cal.phase_quantiles_,
        )
        coarse_state_cal = PhaseConformal(alpha, groups).fit(
            rq[:, None, None], phase_map[pq], labels_q, groups,
            global_quantile=g_q, precomputed_phase_quantiles=coarse_cal.phase_quantiles_,
        )
        pn_scale_cal = PhaseNormalizedScaleConformal(alpha=alpha, period=period).fit(pf, xf, rf, pq, xq, rq)
        pn_cluster_cal = PhaseNormalizedClusterConformal(
            alpha=alpha, period=period, n_clusters=n_clusters, random_state=seed + rep
        ).fit(pf, xf, rf, pq, xq, rq)

        # Fallback statistics for sparse Cartesian crossing
        ps_stats = phase_state_cal.stats()["fallbacks"]
        cross_keys = [k for k in ps_stats if ":" in k]
        phase_state_fallback_rates.append(float(np.mean([ps_stats[k] is not None for k in cross_keys])))
        cs_stats = coarse_state_cal.stats()["fallbacks"]
        cs_keys = [k for k in cs_stats if ":" in k]
        coarse_state_fallback_rates.append(float(np.mean([cs_stats[k] is not None for k in cs_keys])))
        pn_effective_ns.append(pn_scale_cal.effective_cal_n_)

        widths_map = {
            "flat_paired": np.full(n_test, q_flat),
            "phase_coarse": coarse_cal.half_widths(phase_map[pt]).ravel(),
            "phase": phase_cal.half_widths(pt).ravel(),
            "state": km_cal.predict(xt),
            "phase_coarse_state": coarse_state_cal.half_widths(phase_map[pt], labels_t).ravel(),
            "phase_state": phase_state_cal.half_widths(pt, labels_t).ravel(),
            "phase_norm_cluster": pn_cluster_cal.predict(pt, xt),
            "phase_norm_scale": pn_scale_cal.predict(pt, xt),
            "oracle_phase": phase_scales[pt] * oracles["q_tilde_phase"],
            "oracle_joint": phase_scales[pt] * np.exp(z_slope * zt) * oracles["q0"],
        }
        scores = {m: float(empirical_winkler_array(w, rt, alpha).mean()) for m, w in widths_map.items()}
        covs = {m: float(np.mean(rt <= w)) for m, w in widths_map.items()}
        mean_ws = {m: float(np.mean(2.0 * w)) for m, w in widths_map.items()}

        for m in widths_map:
            rep_records.append(
                {
                    "rep": rep,
                    "method": m,
                    "winkler": scores[m],
                    "coverage": covs[m],
                    "width": mean_ws[m],
                    "rel_vs_flat_pct": 100.0 * (scores[m] - scores["flat_paired"]) / scores["flat_paired"],
                    "rel_vs_coarse_pct": 100.0 * (scores[m] - scores["phase_coarse"]) / scores["phase_coarse"],
                    "rel_vs_phase_pct": 100.0 * (scores[m] - scores["phase"]) / scores["phase"],
                    "gain_over_oracle_phase": scores["oracle_phase"] - scores[m],
                    "excess_over_oracle_joint": scores[m] - scores["oracle_joint"],
                    "beats_coarse": float(scores[m] < scores["phase_coarse"]),
                    "beats_phase": float(scores[m] < scores["phase"]),
                    "beats_phase_state": float(scores[m] < scores["phase_state"]),
                }
            )

    rep_df = pd.DataFrame(rep_records)
    summary_df = (
        rep_df.groupby("method", sort=False)
        .agg(
            winkler_mean=("winkler", "mean"),
            winkler_sd=("winkler", "std"),
            coverage_mean=("coverage", "mean"),
            width_mean=("width", "mean"),
            rel_vs_flat_pct=("rel_vs_flat_pct", "mean"),
            rel_vs_coarse_pct=("rel_vs_coarse_pct", "mean"),
            rel_vs_phase_pct=("rel_vs_phase_pct", "mean"),
            gain_over_oracle_phase=("gain_over_oracle_phase", "mean"),
            excess_over_oracle_joint=("excess_over_oracle_joint", "mean"),
            beats_coarse_rate=("beats_coarse", "mean"),
            beats_phase_rate=("beats_phase", "mean"),
            beats_phase_state_rate=("beats_phase_state", "mean"),
        )
        .reset_index()
    )

    # --- Proposition 2 sample-size convergence check (noise-free Z to test exact recovery of Delta_{Z|P}) ---
    conv_rows: list[dict[str, Any]] = []
    pt_big, zt_big, xt_big, rt_big = _regime2_sample(
        rng, max(n_test, 20000), phase_scales, z_slope=z_slope, x_noise=0.0, cyclic_phases=False
    )
    true_scales_big = phase_scales[pt_big] * np.exp(z_slope * zt_big)
    s_oracle_phase_big = float(halfnorm_expected_winkler(phase_scales[pt_big] * oracles["q_tilde_phase"], true_scales_big, alpha).mean())
    s_oracle_joint_big = float(halfnorm_expected_winkler(true_scales_big * oracles["q0"], true_scales_big, alpha).mean())
    delta_zp_big = s_oracle_phase_big - s_oracle_joint_big

    for n_each in convergence_ns:
        pn_excess_list = []
        pn_gain_list = []
        ps_excess_list = []
        ps_fb_list = []
        for sub_rep in range(min(n_reps, 15)):
            pf, zf, xf, rf = _regime2_sample(rng, n_each, phase_scales, z_slope=z_slope, x_noise=0.0)
            pq, zq, xq, rq = _regime2_sample(rng, n_each, phase_scales, z_slope=z_slope, x_noise=0.0)
            # Clean 1-D feature Z for exact Proposition 2 check
            pn = PhaseNormalizedScaleConformal(alpha=alpha, period=period).fit(pf, xf[:, :1], rf, pq, xq[:, :1], rq)
            w_pn = pn.predict(pt_big, xt_big[:, :1])
            s_pn = float(halfnorm_expected_winkler(w_pn, true_scales_big, alpha).mean())
            pn_excess_list.append(s_pn - s_oracle_joint_big)
            pn_gain_list.append(s_oracle_phase_big - s_pn)

            q_fl = split_conformal_quantile_1d(rq, alpha)
            km = KMeansStateConformal1D(alpha=alpha, n_clusters=n_clusters, random_state=seed + 100 + sub_rep).fit(
                xf[:, :1], rf, xq[:, :1], rq
            )
            ph = PhaseConformal(alpha, period).fit(rq[:, None, None], pq, global_quantile=np.array([[q_fl]]))
            ps = PhaseConformal(alpha, period).fit(
                rq[:, None, None], pq, km.assign(xq[:, :1]), km.n_groups_,
                global_quantile=np.array([[q_fl]]), precomputed_phase_quantiles=ph.phase_quantiles_,
            )
            w_ps = ps.half_widths(pt_big, km.assign(xt_big[:, :1])).ravel()
            s_ps = float(halfnorm_expected_winkler(w_ps, true_scales_big, alpha).mean())
            ps_excess_list.append(s_ps - s_oracle_joint_big)
            fb_map = ps.stats()["fallbacks"]
            ckeys = [k for k in fb_map if ":" in k]
            ps_fb_list.append(float(np.mean([fb_map[k] is not None for k in ckeys])))

        conv_rows.append(
            {
                "n_q": int(n_each),
                "avg_phase_state_cell_n": float(n_each / (period * n_clusters)),
                "phase_norm_effective_n": int(n_each),
                "phase_state_fallback_rate": float(np.mean(ps_fb_list)),
                "delta_z_given_p_exact": float(delta_zp_big),
                "phase_norm_gain_over_oracle_phase": float(np.mean(pn_gain_list)),
                "phase_norm_recovery_ratio": float(np.mean(pn_gain_list) / delta_zp_big),
                "phase_norm_excess_over_oracle_joint": float(np.mean(pn_excess_list)),
                "phase_state_excess_over_oracle_joint": float(np.mean(ps_excess_list)),
            }
        )
    conv_df = pd.DataFrame(conv_rows)

    state_row = summary_df.loc[summary_df["method"] == "state"].iloc[0]
    pn_row = summary_df.loc[summary_df["method"] == "phase_norm_scale"].iloc[0]
    ps_row = summary_df.loc[summary_df["method"] == "phase_state"].iloc[0]

    meta = {
        "n_reps": n_reps,
        "n_fit": n_fit,
        "n_q": n_q,
        "n_test": n_test,
        "period": period,
        "n_clusters": n_clusters,
        "z_slope": z_slope,
        "oracle_delta_z_given_p": float(oracles["delta_z_given_p"]),
        "outcome_b_state_beats_coarse_rate": float(state_row["beats_coarse_rate"]),
        "outcome_b_state_beats_phase_rate": float(state_row["beats_phase_rate"]),
        "phase_state_fallback_rate_mean": float(np.mean(phase_state_fallback_rates)),
        "coarse_state_fallback_rate_mean": float(np.mean(coarse_state_fallback_rates)),
        "phase_norm_effective_n_mean": float(np.mean(pn_effective_ns)),
        "phase_norm_fallback_rate": 0.0,
        "phase_norm_beats_phase_state_rate": float(pn_row["beats_phase_state_rate"]),
        "phase_norm_rel_vs_phase_pct": float(pn_row["rel_vs_phase_pct"]),
        "phase_state_rel_vs_phase_pct": float(ps_row["rel_vs_phase_pct"]),
        "prop2_convergence_monotone": bool(
            np.all(np.diff(conv_df["phase_norm_excess_over_oracle_joint"].to_numpy()) < 0.0)
        ),
    }
    return summary_df, conv_df, meta


# ---------------------------------------------------------------------------
# Regime III(a): Heavy-tail G-sweep & Solar-vs-Weather reversal (Theorem 1 + Corollary 1)
# ---------------------------------------------------------------------------

def _regime3a_scales(scenario: str, period: int = 144) -> tuple[np.ndarray, str]:
    p = np.arange(period, dtype=np.float64)
    if scenario == "solar_like":
        # 50% exact nighttime atom at R=0, sharp daytime irradiance error cycle, light-tailed halfnorm
        scales = np.zeros(period, dtype=np.float64)
        day = (p >= 36) & (p < 108)
        scales[day] = 0.25 + 2.50 * np.sin(np.pi * (p[day] - 35.5) / 72.0)
        return scales, "halfnorm"
    if scenario == "weather_like":
        # Continuous heavy-tailed |t_3|/sqrt(3) with mild diurnal cycle
        scales = 1.0 + 0.28 * np.sin(2.0 * np.pi * p / period)
        return scales, "t3"
    raise ValueError(f"Unknown scenario: {scenario}")


def _sample_residuals_from_scales(rng: np.random.Generator, scales: np.ndarray, family: str) -> np.ndarray:
    if family == "halfnorm":
        return scales * np.abs(rng.normal(size=scales.shape))
    if family == "t3":
        return scales * np.abs(rng.standard_t(df=3, size=scales.shape)) / np.sqrt(3.0)
    raise ValueError(f"Unknown family: {family}")


def _expected_winkler_for_family(q: np.ndarray, scales: np.ndarray, alpha: float, family: str) -> np.ndarray:
    if family == "halfnorm":
        return halfnorm_expected_winkler(q, scales, alpha)
    if family == "t3":
        return student_t3_unit_var_expected_winkler(q, scales, alpha)
    raise ValueError(f"Unknown family: {family}")


def run_regime3a(
    seed: int = 2028,
    alpha: float = 0.1,
    n_q: int = 3500,
    n_full: int = 7000,
    n_reps: int = 60,
    period: int = 144,
    group_grid: tuple[int, ...] = (1, 5, 12, 24, 72, 144),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify Theorem 1(a)-(b) and Corollary 1 across Solar-like vs Weather-like G-sweep."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for scenario in ("solar_like", "weather_like"):
        scales, family = _regime3a_scales(scenario, period)
        w_all = np.full(period, 1.0 / period)
        q_flat_pop = float(mixture_lower_quantile(w_all, scales, alpha, family=family))
        s_flat_pop = float(_expected_winkler_for_family(np.full(period, q_flat_pop), scales, alpha, family).mean())

        for budget_name, n_cal in (("paired_half", n_q), ("full_cal", n_full)):
            # Deterministic cyclic calendar design matching strided periodic sampling
            cal_phases = np.arange(n_cal, dtype=np.int64) % period
            cal_scales = scales[cal_phases]

            # Precompute flat MC and exact Theorem 1 baseline for this budget
            flat_exact_est, flat_quad_beta, flat_asymp = exact_tonelli_group_est_cost(
                scales, w_all, n_cal, alpha, family
            )
            flat_pred_winkler = s_flat_pop + flat_exact_est

            # Draw all replications once so paired G comparisons share calibration draws
            rep_resids = _sample_residuals_from_scales(rng, np.broadcast_to(cal_scales, (n_reps, n_cal)), family)
            flat_mc_scores = np.empty(n_reps, dtype=np.float64)
            for rep in range(n_reps):
                q_fl = split_conformal_quantile_1d(rep_resids[rep], alpha)
                flat_mc_scores[rep] = float(_expected_winkler_for_family(np.full(period, q_fl), scales, alpha, family).mean())
            flat_mc_mean = float(flat_mc_scores.mean())

            for g_count in group_grid:
                bin_map = np.arange(period) * g_count // period
                cal_bins = bin_map[cal_phases]
                # Exact population & Theorem 1 Tonelli--Beta analytical terms
                pop_winkler_g = 0.0
                est_exact_g = 0.0
                est_quad_beta_g = 0.0
                est_asymp_g = 0.0
                bin_counts = []
                for b in range(g_count):
                    slots = np.where(bin_map == b)[0]
                    pi_b = len(slots) / period
                    s_b = scales[slots]
                    w_b = np.full(len(slots), 1.0 / len(slots))
                    q_b_pop = float(mixture_lower_quantile(w_b, s_b, alpha, family=family))
                    pop_winkler_g += pi_b * float(_expected_winkler_for_family(np.full(len(slots), q_b_pop), s_b, alpha, family).mean())
                    n_b = int(np.sum(cal_bins == b))
                    bin_counts.append(n_b)
                    e_ex, e_qb, e_as = exact_tonelli_group_est_cost(s_b, w_b, n_b, alpha, family)
                    est_exact_g += pi_b * e_ex
                    est_quad_beta_g += pi_b * e_qb
                    est_asymp_g += pi_b * e_as

                delta_test = s_flat_pop - pop_winkler_g
                pred_winkler = pop_winkler_g + est_exact_g
                pred_diff = pred_winkler - flat_pred_winkler
                pred_rel_pct = 100.0 * pred_diff / flat_pred_winkler
                quad_pred_winkler = pop_winkler_g + est_quad_beta_g
                quad_rel_pct = 100.0 * (quad_pred_winkler - (s_flat_pop + flat_quad_beta)) / (s_flat_pop + flat_quad_beta)

                # Empirical MC across replications (evaluating exact test expectation for each rep's hat_q)
                mc_scores = np.empty(n_reps, dtype=np.float64)
                bin_indices = [np.where(cal_bins == b)[0] for b in range(g_count)]
                for rep in range(n_reps):
                    r_rep = rep_resids[rep]
                    q_bins = np.array([split_conformal_quantile_1d(r_rep[idx], alpha) for idx in bin_indices])
                    q_per_slot = q_bins[bin_map]
                    mc_scores[rep] = float(_expected_winkler_for_family(q_per_slot, scales, alpha, family).mean())
                mc_mean = float(mc_scores.mean())
                mc_se = float(mc_scores.std(ddof=1) / np.sqrt(n_reps))
                mc_diff = mc_mean - flat_mc_mean
                mc_rel_pct = 100.0 * mc_diff / flat_mc_mean
                err_abs = abs(mc_mean - pred_winkler)
                err_rel_pct = 100.0 * err_abs / pred_winkler

                rows.append(
                    {
                        "scenario": scenario,
                        "family": family,
                        "budget": budget_name,
                        "n_cal": int(n_cal),
                        "G": int(g_count),
                        "min_n_g": int(min(bin_counts)),
                        "mean_n_g": float(np.mean(bin_counts)),
                        "pop_winkler": float(pop_winkler_g),
                        "delta_test": float(delta_test),
                        "est_exact_thm1": float(est_exact_g),
                        "est_quad_beta": float(est_quad_beta_g),
                        "est_asymp_g_over_n": float(est_asymp_g),
                        "thm1_pred_winkler": float(pred_winkler),
                        "thm1_pred_rel_vs_flat_pct": float(pred_rel_pct),
                        "quad_pred_rel_vs_flat_pct": float(quad_rel_pct),
                        "mc_winkler_mean": float(mc_mean),
                        "mc_winkler_se": float(mc_se),
                        "mc_rel_vs_flat_pct": float(mc_rel_pct),
                        "mc_vs_thm1_abs_err": float(err_abs),
                        "mc_vs_thm1_rel_err_pct": float(err_rel_pct),
                    }
                )

    df = pd.DataFrame(rows)
    sol_144 = df.query("scenario == 'solar_like' and budget == 'paired_half' and G == 144").iloc[0]
    sol_5 = df.query("scenario == 'solar_like' and budget == 'paired_half' and G == 5").iloc[0]
    wea_144 = df.query("scenario == 'weather_like' and budget == 'paired_half' and G == 144").iloc[0]
    wea_5 = df.query("scenario == 'weather_like' and budget == 'paired_half' and G == 5").iloc[0]
    wea_144_full = df.query("scenario == 'weather_like' and budget == 'full_cal' and G == 144").iloc[0]

    meta = {
        "n_q": n_q,
        "n_full": n_full,
        "n_reps": n_reps,
        "solar_g5_rel_pct": float(sol_5["mc_rel_vs_flat_pct"]),
        "solar_g144_rel_pct": float(sol_144["mc_rel_vs_flat_pct"]),
        "solar_g144_thm1_rel_pct": float(sol_144["thm1_pred_rel_vs_flat_pct"]),
        "weather_g5_rel_pct": float(wea_5["mc_rel_vs_flat_pct"]),
        "weather_g144_rel_pct": float(wea_144["mc_rel_vs_flat_pct"]),
        "weather_g144_thm1_rel_pct": float(wea_144["thm1_pred_rel_vs_flat_pct"]),
        "weather_g144_full_rel_pct": float(wea_144_full["mc_rel_vs_flat_pct"]),
        "corollary1_weather_g144_est_ratio": float(wea_144_full["est_exact_thm1"] / wea_144["est_exact_thm1"]),
        "reversal_confirmed": bool(
            (sol_144["mc_rel_vs_flat_pct"] < sol_5["mc_rel_vs_flat_pct"] < 0.0)
            and (wea_5["mc_rel_vs_flat_pct"] < 0.0 < wea_144["mc_rel_vs_flat_pct"])
        ),
        "max_mc_vs_thm1_rel_err_pct": float(df["mc_vs_thm1_rel_err_pct"].max()),
    }
    return df, meta


# ---------------------------------------------------------------------------
# Regime III(b)-(c): Phase-profile drift crossover & pooling under drift
# ---------------------------------------------------------------------------

def _calibration_profile_r(r_fit: np.ndarray, p_fit: np.ndarray, r_q: np.ndarray, p_q: np.ndarray, period: int) -> float:
    """Exact calibration Prof. r matching experiments/run_paper_suite.py::calendar_diagnostic."""
    early = np.array([r_fit[p_fit == p].mean() for p in range(period)], dtype=np.float64)
    late = np.array([r_q[p_q == p].mean() for p in range(period)], dtype=np.float64)
    ec = early - early.mean()
    lc = late - late.mean()
    denom = float(np.linalg.norm(ec) * np.linalg.norm(lc))
    return float(np.dot(ec, lc) / denom) if denom > 0.0 else 0.0


def run_regime3b_drift(
    seed: int = 2029,
    alpha: float = 0.1,
    n_fit: int = 2400,
    n_q: int = 2400,
    n_test: int = 12000,
    n_reps: int = 25,
    period: int = 24,
    n_clusters: int = 5,
    amplitude: float = 0.55,
    sigma_x: float = 0.55,
    rho_grid: tuple[float, ...] = (-0.2, 0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sweep phase-profile drift rho in [-0.2, 1.0] verifying Theorem 1(c)(i) crossover."""
    rng = np.random.default_rng(seed)
    phase_map = np.arange(period) * n_clusters // period
    p_vals = np.arange(period, dtype=np.float64)
    angles_all = 2.0 * np.pi * p_vals / period
    centers = np.column_stack([np.cos(angles_all), np.sin(angles_all)])
    rows: list[dict[str, Any]] = []

    for rho in rho_grid:
        # Progressive angular shift phi = arccos(rho) between D_fit -> D_q -> D_test:
        # corr(profile_fit, profile_q) = corr(profile_q, profile_test) = cos(phi) = rho!
        phi = float(np.arccos(np.clip(rho, -1.0, 1.0)))
        s_fit = np.exp(amplitude * np.cos(angles_all + phi))
        s_q = np.exp(amplitude * np.cos(angles_all))
        s_test = np.exp(amplitude * np.cos(angles_all - phi))

        # Exact Theorem 1(a) population shift & test heterogeneity for Coarse phase vs Flat
        w_all = np.full(period, 1.0 / period)
        q_flat_test = float(mixture_lower_quantile(w_all, s_test, alpha, family="halfnorm"))
        q_flat_cal = float(mixture_lower_quantile(w_all, s_q, alpha, family="halfnorm"))
        s_flat_test_pop = float(halfnorm_expected_winkler(q_flat_test, s_test, alpha).mean())
        e_shift_flat = float(halfnorm_expected_winkler(q_flat_cal, s_test, alpha).mean()) - s_flat_test_pop

        s_coarse_test_pop = 0.0
        e_shift_coarse = 0.0
        q_coarse_cal_pop = np.empty(n_clusters, dtype=np.float64)
        q_coarse_test_pop = np.empty(n_clusters, dtype=np.float64)
        for b in range(n_clusters):
            slots = np.where(phase_map == b)[0]
            pi_b = len(slots) / period
            w_b = np.full(len(slots), 1.0 / len(slots))
            q_bt = float(mixture_lower_quantile(w_b, s_test[slots], alpha, family="halfnorm"))
            q_bc = float(mixture_lower_quantile(w_b, s_q[slots], alpha, family="halfnorm"))
            q_coarse_test_pop[b] = q_bt
            q_coarse_cal_pop[b] = q_bc
            opt_b = float(halfnorm_expected_winkler(q_bt, s_test[slots], alpha).mean())
            cal_b = float(halfnorm_expected_winkler(q_bc, s_test[slots], alpha).mean())
            s_coarse_test_pop += pi_b * opt_b
            e_shift_coarse += pi_b * (cal_b - opt_b)
        delta_coarse_test = s_flat_test_pop - s_coarse_test_pop
        pop_coarse_minus_flat = -delta_coarse_test + (e_shift_coarse - e_shift_flat)

        # True coarse-bin quantile correlation r_prof
        pi_bins = np.array([np.sum(phase_map == b) / period for b in range(n_clusters)])
        qc_c = q_coarse_cal_pop - np.dot(pi_bins, q_coarse_cal_pop)
        qt_c = q_coarse_test_pop - np.dot(pi_bins, q_coarse_test_pop)
        r_prof_true = float(np.dot(pi_bins, qc_c * qt_c) / np.sqrt(np.dot(pi_bins, qc_c ** 2) * np.dot(pi_bins, qt_c ** 2)))

        prof_rs, c_vs_f, s_vs_f, s_vs_c, e_est_diff_list, e_cross_diff_list = [], [], [], [], [], []
        for rep in range(n_reps):
            pf = np.arange(n_fit, dtype=np.int64) % period
            pq = np.arange(n_q, dtype=np.int64) % period
            pt = rng.integers(0, period, size=n_test, dtype=np.int64)

            rf = s_fit[pf] * np.abs(rng.normal(size=n_fit))
            rq = s_q[pq] * np.abs(rng.normal(size=n_q))
            rt = s_test[pt] * np.abs(rng.normal(size=n_test))

            xf = centers[pf] + sigma_x * rng.normal(size=(n_fit, 2))
            xq = centers[pq] + sigma_x * rng.normal(size=(n_q, 2))
            xt = centers[pt] + sigma_x * rng.normal(size=(n_test, 2))

            prof_rs.append(_calibration_profile_r(rf, pf, rq, pq, period))

            q_fl = split_conformal_quantile_1d(rq, alpha)
            coarse_cal = PhaseConformal(alpha, n_clusters).fit(
                rq[:, None, None], phase_map[pq], global_quantile=np.array([[q_fl]])
            )
            km_cal = KMeansStateConformal1D(alpha=alpha, n_clusters=n_clusters, random_state=seed + rep).fit(xf, rf, xq, rq)

            w_fl = np.full(n_test, q_fl)
            w_co = coarse_cal.half_widths(phase_map[pt]).ravel()
            w_st = km_cal.predict(xt)

            sc_fl = float(empirical_winkler_array(w_fl, rt, alpha).mean())
            sc_co = float(empirical_winkler_array(w_co, rt, alpha).mean())
            sc_st = float(empirical_winkler_array(w_st, rt, alpha).mean())

            c_vs_f.append(100.0 * (sc_co - sc_fl) / sc_fl)
            s_vs_f.append(100.0 * (sc_st - sc_fl) / sc_fl)
            s_vs_c.append(100.0 * (sc_st - sc_co) / sc_co)

            # Exact Theorem 1(a) E_est and E_cross for this rep (Coarse vs Flat)
            # E_est(Q) = E_cal[S(q_hat, R_cal)] - E_cal[S(q*_cal, R_cal)]
            # Total excess on test = E_est + E_shift + E_cross
            fl_cal_opt = float(halfnorm_expected_winkler(q_flat_cal, s_q, alpha).mean())
            fl_est = float(halfnorm_expected_winkler(q_fl, s_q, alpha).mean()) - fl_cal_opt
            fl_tot_test = float(halfnorm_expected_winkler(q_fl, s_test, alpha).mean()) - s_flat_test_pop
            fl_cross = fl_tot_test - fl_est - e_shift_flat

            q_co_bins = np.array([float(coarse_cal.phase_quantiles_[b].ravel()[0]) for b in range(n_clusters)])
            co_est = 0.0
            co_tot_test = 0.0
            for b in range(n_clusters):
                slots = np.where(phase_map == b)[0]
                pi_b = len(slots) / period
                co_est += pi_b * (
                    float(halfnorm_expected_winkler(q_co_bins[b], s_q[slots], alpha).mean())
                    - float(halfnorm_expected_winkler(q_coarse_cal_pop[b], s_q[slots], alpha).mean())
                )
                co_tot_test += pi_b * (
                    float(halfnorm_expected_winkler(q_co_bins[b], s_test[slots], alpha).mean())
                    - float(halfnorm_expected_winkler(q_coarse_test_pop[b], s_test[slots], alpha).mean())
                )
            co_cross = co_tot_test - co_est - e_shift_coarse
            e_est_diff_list.append(co_est - fl_est)
            e_cross_diff_list.append(co_cross - fl_cross)

        thm1_total_diff = pop_coarse_minus_flat + float(np.mean(e_est_diff_list)) + float(np.mean(e_cross_diff_list))
        thm1_flat_expected = s_flat_test_pop + e_shift_flat
        rows.append(
            {
                "rho_drift": float(rho),
                "r_prof_true_coarse": float(r_prof_true),
                "cal_prof_r_mean": float(np.mean(prof_rs)),
                "cal_prof_r_sd": float(np.std(prof_rs, ddof=1)),
                "coarse_minus_flat_pct": float(np.mean(c_vs_f)),
                "state_minus_flat_pct": float(np.mean(s_vs_f)),
                "state_minus_coarse_pct": float(np.mean(s_vs_c)),
                "delta_coarse_test": float(delta_coarse_test),
                "e_shift_diff": float(e_shift_coarse - e_shift_flat),
                "e_est_diff": float(np.mean(e_est_diff_list)),
                "e_cross_diff": float(np.mean(e_cross_diff_list)),
                "thm1_coarse_minus_flat_abs": float(thm1_total_diff),
                "thm1_coarse_minus_flat_pct": float(100.0 * thm1_total_diff / thm1_flat_expected),
            }
        )

    df = pd.DataFrame(rows)
    # Estimate empirical crossover where coarse_minus_flat_pct crosses 0 (linear interpolation)
    vals = df["coarse_minus_flat_pct"].to_numpy()
    rhos = df["rho_drift"].to_numpy()
    crossover_rho = None
    for i in range(len(vals) - 1):
        if vals[i] > 0.0 >= vals[i + 1]:
            t = vals[i] / (vals[i] - vals[i + 1])
            crossover_rho = float(rhos[i] + t * (rhos[i + 1] - rhos[i]))
            break

    s_minus_c_vals = df["state_minus_coarse_pct"].to_numpy()
    state_coarse_crossover = None
    for i in range(len(s_minus_c_vals) - 1):
        if s_minus_c_vals[i] < 0.0 <= s_minus_c_vals[i + 1]:
            t = (-s_minus_c_vals[i]) / (s_minus_c_vals[i + 1] - s_minus_c_vals[i])
            state_coarse_crossover = float(rhos[i] + t * (rhos[i + 1] - rhos[i]))
            break

    meta = {
        "n_reps": n_reps,
        "coarse_vs_flat_crossover_rho": crossover_rho,
        "state_vs_coarse_crossover_rho": state_coarse_crossover,
        "coarse_beats_flat_at_rho_1": bool(df.loc[df["rho_drift"] == 1.0, "coarse_minus_flat_pct"].iloc[0] < 0.0),
        "coarse_loses_flat_at_rho_0": bool(df.loc[df["rho_drift"] == 0.0, "coarse_minus_flat_pct"].iloc[0] > 0.0),
        "coarse_beats_state_at_rho_1": bool(df.loc[df["rho_drift"] == 1.0, "state_minus_coarse_pct"].iloc[0] > 0.0),
        "state_beats_coarse_at_rho_035": bool(df.loc[df["rho_drift"] == 0.35, "state_minus_coarse_pct"].iloc[0] < 0.0),
    }
    return df, meta


def run_regime3c_pooling(
    seed: int = 2030,
    alpha: float = 0.1,
    n_fit: int = 3500,
    n_q: int = 3500,
    n_reps: int = 40,
    period: int = 144,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify Theorem 1(c)(ii) & Corollary 1: when pooling D_fit U D_q helps vs hurts."""
    rng = np.random.default_rng(seed)
    base_scales, family = _regime3a_scales("weather_like", period)
    regimes = [
        ("stationary", 1.00, 1.00, 1.00),
        ("monotone_drift", 0.80, 1.00, 1.20),
        ("mean_reverting_drift", 0.90, 1.25, 0.90),
    ]
    rows: list[dict[str, Any]] = []
    for name, m_fit, m_q, m_test in regimes:
        s_fit = m_fit * base_scales
        s_q = m_q * base_scales
        s_test = m_test * base_scales

        p_fit = np.arange(n_fit, dtype=np.int64) % period
        p_q = np.arange(n_q, dtype=np.int64) % period
        p_full = np.concatenate([p_fit, p_q])

        for g_count in (5, 144):
            bin_map = np.arange(period) * g_count // period
            b_q = bin_map[p_q]
            b_full = bin_map[p_full]
            idx_q = [np.where(b_q == b)[0] for b in range(g_count)]
            idx_full = [np.where(b_full == b)[0] for b in range(g_count)]

            w_q_list, w_full_list = [], []
            for _ in range(n_reps):
                rf = _sample_residuals_from_scales(rng, s_fit[p_fit], family)
                rq = _sample_residuals_from_scales(rng, s_q[p_q], family)
                rfull = np.concatenate([rf, rq])

                qq = np.array([split_conformal_quantile_1d(rq[idx], alpha) for idx in idx_q])
                qfull = np.array([split_conformal_quantile_1d(rfull[idx], alpha) for idx in idx_full])

                w_q_list.append(float(_expected_winkler_for_family(qq[bin_map], s_test, alpha, family).mean()))
                w_full_list.append(float(_expected_winkler_for_family(qfull[bin_map], s_test, alpha, family).mean()))

            mean_q = float(np.mean(w_q_list))
            mean_full = float(np.mean(w_full_list))
            rel_pct = 100.0 * (mean_full - mean_q) / mean_q
            rows.append(
                {
                    "drift_regime": name,
                    "G": int(g_count),
                    "mult_fit": m_fit,
                    "mult_q": m_q,
                    "mult_test": m_test,
                    "paired_winkler": mean_q,
                    "full_winkler": mean_full,
                    "full_minus_paired_pct": float(rel_pct),
                    "pooling_helps": bool(mean_full < mean_q),
                }
            )
    df = pd.DataFrame(rows)
    meta = {
        "stationary_g144_full_minus_paired_pct": float(
            df.query("drift_regime == 'stationary' and G == 144")["full_minus_paired_pct"].iloc[0]
        ),
        "monotone_g5_full_minus_paired_pct": float(
            df.query("drift_regime == 'monotone_drift' and G == 5")["full_minus_paired_pct"].iloc[0]
        ),
        "mean_reverting_g5_full_minus_paired_pct": float(
            df.query("drift_regime == 'mean_reverting_drift' and G == 5")["full_minus_paired_pct"].iloc[0]
        ),
        "stationary_pooling_helps": bool(df.query("drift_regime == 'stationary'")["pooling_helps"].all()),
        "monotone_g5_pooling_hurts": bool(not df.query("drift_regime == 'monotone_drift' and G == 5")["pooling_helps"].iloc[0]),
        "mean_reverting_pooling_helps": bool(df.query("drift_regime == 'mean_reverting_drift'")["pooling_helps"].all()),
    }
    return df, meta


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_all(output_dir: Path, seed: int = 2026, alpha: float = 0.1, fast: bool = False) -> dict[str, Any]:
    """Run all three simulation regimes and write CSV/JSON summaries to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scale_reps = 0.25 if fast else 1.0

    r1_summary, r1_identity, r1_meta = run_regime1(
        seed=seed,
        alpha=alpha,
        n_reps=max(6, int(30 * scale_reps)),
        n_identity_x=24000 if fast else 72000,
        n_identity_r_per_x=20,
    )
    r2_summary, r2_conv, r2_meta = run_regime2(
        seed=seed + 1,
        alpha=alpha,
        n_reps=max(6, int(30 * scale_reps)),
        convergence_ns=(1440, 3600, 7200) if fast else (1440, 3600, 14400),
    )
    r3a_df, r3a_meta = run_regime3a(
        seed=seed + 2,
        alpha=alpha,
        n_reps=max(15, int(60 * scale_reps)),
    )
    r3b_df, r3b_meta = run_regime3b_drift(
        seed=seed + 3,
        alpha=alpha,
        n_reps=max(6, int(25 * scale_reps)),
    )
    r3c_df, r3c_meta = run_regime3c_pooling(
        seed=seed + 4,
        alpha=alpha,
        n_reps=max(10, int(40 * scale_reps)),
    )

    r1_summary.to_csv(output_dir / "regime1_pure_proxy.csv", index=False)
    r1_identity.to_csv(output_dir / "regime1_prop1_identity.csv", index=False)
    r2_summary.to_csv(output_dir / "regime2_within_phase_state.csv", index=False)
    r2_conv.to_csv(output_dir / "regime2_prop2_convergence.csv", index=False)
    r3a_df.to_csv(output_dir / "regime3a_tail_gsweep.csv", index=False)
    r3b_df.to_csv(output_dir / "regime3b_drift_sweep.csv", index=False)
    r3c_df.to_csv(output_dir / "regime3c_pooling_drift.csv", index=False)

    summary = {
        "role": "controlled_simulation_theory_verification",
        "seed": seed,
        "alpha": alpha,
        "fast_mode": fast,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "regime1": r1_meta,
        "regime2": r2_meta,
        "regime3a": r3a_meta,
        "regime3b": r3b_meta,
        "regime3c": r3c_meta,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tmlr_extension_20261224/synthetic"),
    )
    parser.add_argument("--fast", action="store_true", help="Reduced replication count for quick smoke checks.")
    args = parser.parse_args(argv)
    summary = run_all(args.output, seed=args.seed, alpha=args.alpha, fast=args.fast)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
