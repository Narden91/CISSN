"""Unit tests for localized, embedding, RevIN-stat, and phase-normalized conformal predictors."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from cissn.baselines.flat_conformal import FlatConformal
from cissn.baselines.patchtst import PatchTST
from cissn.conformal.aci import quantile_space_aci_quantiles
from cissn.conformal.localized import (
    CalSelectConformal,
    CalSelectPlusConformal,
    EchoStateReservoir,
    EmbeddingKMeansConformal,
    EmbeddingLocalizedConformal,
    FullCalendarConformal,
    HopCPTLocalizedConformal,
    PatchTSTEmbeddingExtractor,
    PhaseNormalizedConformal,
    PhaseQACIConformal,
    PhaseScaledConformal,
    ReservoirLocalizedConformal,
    RevINStatsConformal,
    UntrainedKMeansConformal,
    extract_revin_stats,
    revin_standardize_windows,
    weighted_conformal_quantile,
    weighted_conformal_quantiles_multi_alpha,
)
from cissn.conformal.phase import (
    PhaseConformal,
    WeekdayPhaseConformal,
    WeeklyPhaseConformal,
    has_real_calendar_timestamps,
    phase_from_timestamps,
    weekday_phase_from_timestamps,
    weekly_phase_from_timestamps,
)
from cissn.models.revin import RevIN


def _brute_force_weighted_quantile(scores_1d: np.ndarray, weights_1d: np.ndarray, test_weight: float, alpha: float) -> float:
    order = np.argsort(scores_1d)
    s_sorted = scores_1d[order]
    total = float(np.sum(weights_1d)) + float(test_weight)
    w_sorted = weights_1d[order] / total
    cs = np.cumsum(w_sorted)
    thr = 1.0 - alpha - 1e-12
    idx = np.where(cs >= thr)[0]
    if idx.size == 0:
        return float(s_sorted[-1])
    return float(s_sorted[idx[0]])


@pytest.mark.parametrize(
    "n,alpha",
    [(5, 0.1), (9, 0.1), (17, 0.1), (50, 0.05), (50, 0.2), (99, 0.1), (100, 0.1), (100, 0.05)],
)
def test_weighted_conformal_quantile_uniform_matches_flat_paired(n: int, alpha: float):
    rng = np.random.default_rng(100 + n)
    scores = rng.exponential(scale=1.5, size=(n, 4, 3))
    flat = FlatConformal(alpha)
    flat.fit(scores)

    # Explicit equal weights + equal test weight, and Kish default test_weight=None.
    w_single = np.full(n, 3.7, dtype=np.float64)
    q_explicit = weighted_conformal_quantile(scores, w_single, alpha, test_weight=3.7)
    q_kish = weighted_conformal_quantile(scores, w_single, alpha, test_weight=None)
    np.testing.assert_allclose(q_explicit, flat.quantile_, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(q_kish, flat.quantile_, rtol=0.0, atol=0.0)

    # Batch of queries should broadcast identically.
    w_batch = np.ones((7, n), dtype=np.float64)
    q_batch = weighted_conformal_quantile(scores, w_batch, alpha, test_weight=1.0)
    assert q_batch.shape == (7, 4, 3)
    for row in q_batch:
        np.testing.assert_allclose(row, flat.quantile_, rtol=0.0, atol=0.0)


def test_weighted_conformal_quantile_nonuniform_ties_cap_and_gpu_parity():
    rng = np.random.default_rng(7)
    n, h, c = 60, 5, 4
    scores = rng.exponential(1.0, size=(n, h, c))
    # Inject Solar-like exact zeros (ties).
    scores[scores < 0.35] = 0.0
    weights = rng.exponential(1.0, size=(12, n))
    test_weights = rng.uniform(0.05, 2.0, size=(12,))

    for alpha in (0.05, 0.10, 0.20):
        got = weighted_conformal_quantile(scores, weights, alpha, test_weight=test_weights, use_gpu=False)
        for q_idx in range(12):
            for hi in range(h):
                for ci in range(c):
                    ref = _brute_force_weighted_quantile(scores[:, hi, ci], weights[q_idx], test_weights[q_idx], alpha)
                    assert got[q_idx, hi, ci] == pytest.approx(ref, rel=0.0, abs=1e-12)

    # Capping when test_weight dominates (w_{n+1} > alpha) must return sample max, finite.
    huge_tw = 1e6 * weights.sum(axis=1)
    q_cap = weighted_conformal_quantile(scores, weights, 0.1, test_weight=huge_tw)
    np.testing.assert_allclose(q_cap, np.broadcast_to(scores.max(axis=0), q_cap.shape))

    # Multi-alpha & GPU parity check (forces GPU kernel via large enough work_ops when CUDA present).
    if torch.cuda.is_available():
        big_scores = rng.exponential(1.0, size=(200, 16, 16)).astype(np.float32)
        big_scores[big_scores < 0.3] = 0.0
        big_w = rng.dirichlet(np.ones(200), size=64)
        cpu_res = weighted_conformal_quantiles_multi_alpha(
            big_scores, big_w, (0.05, 0.10, 0.20), use_gpu=False
        )
        gpu_res = weighted_conformal_quantiles_multi_alpha(
            big_scores, big_w, (0.05, 0.10, 0.20), use_gpu=True
        )
        for a in (0.05, 0.10, 0.20):
            np.testing.assert_allclose(gpu_res[a], cpu_res[a], rtol=0.0, atol=0.0)


def test_hopcpt_beta_zero_equals_flat_paired_and_tie_breaks():
    rng = np.random.default_rng(11)
    n_fit, n_q, n_test, seq_len, channels, horizon = 40, 45, 15, 12, 3, 4
    x_fit = rng.normal(size=(n_fit, seq_len, channels))
    x_q = rng.normal(size=(n_q, seq_len, channels))
    x_test = rng.normal(size=(n_test, seq_len, channels))
    r_fit = rng.exponential(size=(n_fit, horizon, channels))
    r_q = rng.exponential(size=(n_q, horizon, channels))

    # Forced beta=0 recovers exact Flat paired.
    hop_zero = HopCPTLocalizedConformal(alpha=0.1, beta_grid=(0.0,))
    hop_zero.fit(x_fit, r_fit).calibrate(x_q, r_q)
    assert hop_zero.beta_ == 0.0
    hw = hop_zero.half_widths(x_test)
    flat = FlatConformal(0.1)
    flat.fit(r_q)
    np.testing.assert_allclose(hw, np.broadcast_to(flat.quantile_, hw.shape), rtol=0.0, atol=0.0)

    # Constant residuals -> exact tie across beta grid -> tie-break to smallest beta (0.0).
    hop_tie = HopCPTLocalizedConformal(alpha=0.1)
    hop_tie.fit(x_fit, np.ones_like(r_fit))
    assert hop_tie.beta_ == 0.0

    # Zero-variance constant Solar-midnight lookbacks produce finite non-negative widths.
    x_zero = np.zeros((n_test, seq_len, channels))
    hw_zero = hop_zero.half_widths(x_zero)
    assert np.all(np.isfinite(hw_zero)) and np.all(hw_zero >= 0.0)


def test_hopcpt_learns_localization_on_structured_regimes():
    rng = np.random.default_rng(19)
    n_fit, n_q, n_test, seq_len, channels, horizon = 80, 80, 40, 16, 2, 3
    t_grid = np.linspace(0, 2 * np.pi, seq_len)

    def make_split(n):
        regime = rng.integers(0, 2, size=n)
        x = np.empty((n, seq_len, channels), dtype=np.float64)
        for i in range(n):
            sign = 1.0 if regime[i] == 0 else -1.0
            x[i] = sign * np.sin(t_grid)[:, None] + 0.05 * rng.normal(size=(seq_len, channels))
        scale = np.where(regime == 0, 0.2, 4.0)[:, None, None]
        r = scale * rng.exponential(1.0, size=(n, horizon, channels))
        return x, r

    x_fit, r_fit = make_split(n_fit)
    x_q, r_q = make_split(n_q)
    x_test, r_test = make_split(n_test)

    hop = HopCPTLocalizedConformal(alpha=0.1)
    hop.fit(x_fit, r_fit).calibrate(x_q, r_q)
    assert hop.beta_ > 0.0
    hw_hop = hop.half_widths(x_test)
    flat = FlatConformal(0.1)
    flat.fit(r_q)

    winkler_hop = float((2 * hw_hop + 20.0 * np.maximum(r_test - hw_hop, 0.0)).mean())
    winkler_flat = float((2 * flat.quantile_ + 20.0 * np.maximum(r_test - flat.quantile_, 0.0)).mean())
    assert winkler_hop < winkler_flat


def test_reservoir_and_untrained_kmeans_properties():
    res = EchoStateReservoir(input_dim=6, reservoir_dim=32, spectral_radius=0.9, seed=3)
    rho = float(np.max(np.abs(np.linalg.eigvals(res.W_res))))
    assert rho == pytest.approx(0.9, rel=1e-6, abs=1e-6)

    rng = np.random.default_rng(23)
    x_fit = rng.normal(size=(40, 16, 6))
    x_q = rng.normal(size=(40, 16, 6))
    x_test = rng.normal(size=(12, 16, 6))
    r_fit = rng.exponential(size=(40, 4, 6))
    r_q = rng.exponential(size=(40, 4, 6))

    # beta=0 recovers exact Flat paired.
    rcp0 = ReservoirLocalizedConformal(alpha=0.1, beta_grid=(0.0,), seed=2)
    rcp0.fit(x_fit, r_fit).calibrate(x_q, r_q)
    flat = FlatConformal(0.1)
    flat.fit(r_q)
    np.testing.assert_allclose(rcp0.half_widths(x_test), np.broadcast_to(flat.quantile_, (12, 4, 6)))

    # 5 fixed seeds 0..4 are deterministic and finite.
    widths_by_seed = []
    for seed in range(5):
        rcp = ReservoirLocalizedConformal(alpha=0.1, seed=seed)
        rcp.fit(x_fit, r_fit).calibrate(x_q, r_q)
        w = rcp.half_widths(x_test)
        assert w.shape == (12, 4, 6) and np.all(np.isfinite(w)) and np.all(w >= 0.0)
        widths_by_seed.append(w)

    # Exact determinism on repeated seed=0.
    rcp_rep = ReservoirLocalizedConformal(alpha=0.1, seed=0)
    rcp_rep.fit(x_fit, r_fit).calibrate(x_q, r_q)
    np.testing.assert_allclose(rcp_rep.half_widths(x_test), widths_by_seed[0], rtol=0.0, atol=0.0)

    # UntrainedKMeansConformal leaves caller RNG intact and runs cleanly.
    torch.manual_seed(999)
    before = torch.rand(3)
    torch.manual_seed(999)
    ukm = UntrainedKMeansConformal(alpha=0.1, n_clusters=5, seasonal_period=24, seed=1, device=torch.device("cpu"))
    ukm.fit_partition(x_fit).calibrate(x_q, r_q)
    after = torch.rand(3)
    torch.testing.assert_close(before, after)
    uw = ukm.half_widths(x_test)
    assert uw.shape == (12, 4, 6) and np.all(np.isfinite(uw)) and np.all(uw >= 0.0)


def test_patchtst_embedding_extractor_and_conformal():
    torch.manual_seed(5)
    model = PatchTST(input_dim=4, seq_len=32, pred_len=8, patch_len=8, stride=4, d_model=16, nhead=4, num_layers=1, dim_feedforward=32)
    revin = RevIN(num_features=4)
    model.eval()
    revin.eval()

    x = torch.randn(30, 32, 4)
    with torch.no_grad():
        ref_pred = revin(model(revin(x, "norm")), "denorm")

    extractor_flat = PatchTSTEmbeddingExtractor(pool="channel_mean_flat")
    pred_flat, emb_flat = extractor_flat.forward_with_embeddings(model, x, revin=revin)
    torch.testing.assert_close(pred_flat, ref_pred)
    assert emb_flat.shape == (30, model.n_patches * model.d_model)

    extractor_mean = PatchTSTEmbeddingExtractor(pool="mean")
    pred_mean, emb_mean = extractor_mean.forward_with_embeddings(model, x, revin=revin)
    torch.testing.assert_close(pred_mean, ref_pred)
    assert emb_mean.shape == (30, model.d_model)

    # Fit EmbeddingKMeansConformal and EmbeddingLocalizedConformal strictly on D_fit -> D_q.
    rng = np.random.default_rng(31)
    emb_np = emb_flat.numpy()
    r = rng.exponential(size=(30, 8, 4))
    ekm = EmbeddingKMeansConformal(alpha=0.1, n_clusters=3, pca_dim=5, random_state=42)
    ekm.fit_partition(emb_np[:15]).calibrate(emb_np[15:25], r[15:25])
    w_km = ekm.half_widths(emb_np[25:])
    assert w_km.shape == (5, 8, 4) and np.all(np.isfinite(w_km)) and np.all(w_km >= 0.0)

    eloc = EmbeddingLocalizedConformal(alpha=0.1, pca_dim=5, beta_grid=(0.0,))
    eloc.fit(emb_np[:15], r[:15]).calibrate(emb_np[15:25], r[15:25])
    w_loc = eloc.half_widths(emb_np[25:])
    flat = FlatConformal(0.1)
    flat.fit(r[15:25])
    np.testing.assert_allclose(w_loc, np.broadcast_to(flat.quantile_, w_loc.shape))


def test_revin_stats_zero_target_leakage_and_solar_zeros():
    rng = np.random.default_rng(41)
    x = rng.normal(loc=2.0, scale=1.5, size=(60, 24, 5))
    # Inject Solar-like constant zero windows.
    x[:15] = 0.0

    stats = extract_revin_stats(x, eps=1e-5)
    assert stats.shape == (60, 4)
    assert np.all(np.isfinite(stats))

    # Cross-check exact equivalence with RevIN._store_statistics.
    rev = RevIN(num_features=5, eps=1e-5, affine=False)
    _ = rev(torch.from_numpy(x).float(), "norm")
    mu_ref = rev._mean.squeeze(1).numpy()
    std_ref = rev._stdev.squeeze(1).numpy()
    np.testing.assert_allclose(stats[:, 0], mu_ref.mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(stats[:, 1], mu_ref.std(axis=1, ddof=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(stats[:, 2], np.log(std_ref).mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(stats[:, 3], np.log(std_ref).std(axis=1, ddof=0), rtol=1e-5, atol=1e-5)

    # Zero target leakage: RevIN extraction depends only on lookback x, never targets.
    r_fit = rng.exponential(size=(25, 4, 5))
    r_fit[:10] = 0.0
    r_q = rng.exponential(size=(25, 4, 5))
    r_q[:10] = 0.0
    for mode in ("kmeans", "scaled"):
        cal = RevINStatsConformal(alpha=0.1, mode=mode, n_clusters=3, random_state=42)
        cal.fit(stats[:25], r_fit).calibrate(stats[25:50], r_q)
        hw = cal.half_widths(stats[50:])
        assert hw.shape == (10, 4, 5) and np.all(np.isfinite(hw)) and np.all(hw >= 0.0)


def test_phase_scaled_and_full_calendar_conformal():
    rng = np.random.default_rng(53)
    period = 12
    n_fit, n_q, n_test = 120, 120, 48
    p_fit = np.arange(n_fit) % period
    p_q = np.arange(n_q) % period
    p_test = np.arange(n_test) % period
    # Leave phase 11 missing in D_fit to verify graceful ridge fallback.
    p_fit_missing = np.where(p_fit == 11, 10, p_fit)

    scale_by_p = np.where(np.arange(period) < 6, 0.0, 3.0)
    r_fit = scale_by_p[p_fit_missing][:, None, None] * rng.exponential(1.0, size=(n_fit, 3, 2))
    r_q = scale_by_p[p_q][:, None, None] * rng.exponential(1.0, size=(n_q, 3, 2))

    ps = PhaseScaledConformal(alpha=0.1, period=period, ridge=1e-3, sigma_floor=1e-3)
    ps.fit_scale(r_fit, p_fit_missing).calibrate(r_q, p_q)
    hw = ps.half_widths(p_test)
    assert hw.shape == (n_test, 3, 2) and np.all(np.isfinite(hw)) and np.all(hw >= 0.0)

    # FullCalendarConformal matches PhaseConformal on all N_cal samples.
    r_full = np.concatenate([r_fit, r_q], axis=0)
    p_full = np.concatenate([p_fit, p_q], axis=0)
    fc = FullCalendarConformal(alpha=0.1, period=period, coarse_groups=None).fit(r_full, p_full)
    ref = PhaseConformal(0.1, period).fit(r_full, p_full)
    assert fc.stats()["n_calibration"] == len(r_full)
    np.testing.assert_allclose(fc.half_widths(p_test), ref.half_widths(p_test), rtol=0.0, atol=0.0)

    fcc = FullCalendarConformal(alpha=0.1, period=period, coarse_groups=4).fit(r_full, p_full)
    pmap = np.arange(period) * 4 // period
    ref_c = PhaseConformal(0.1, 4).fit(r_full, pmap[p_full])
    np.testing.assert_allclose(fcc.half_widths(p_test), ref_c.half_widths(pmap[p_test]), rtol=0.0, atol=0.0)


def test_phase_normalized_eta_zero_identity_causality_and_solar_zeros():
    with pytest.raises(ValueError, match="scale_floor"):
        PhaseNormalizedConformal(alpha=0.1, period=8, mode="flat", scale_floor=1e-3)

    rng = np.random.default_rng(67)
    period = 8
    n_fit, n_q, n_test, horizon, channels = 80, 96, 40, 6, 3
    p_fit = np.arange(n_fit) % period
    p_q = np.arange(n_q) % period
    p_test = np.arange(n_test) % period
    origins = np.arange(n_test, dtype=np.int64) * 2

    # Zero-inflated Solar-like residuals (nighttime phases 0..3 identically zero).
    amp = np.where(np.arange(period) < 4, 0.0, 2.5)
    r_fit = amp[p_fit][:, None, None] * rng.exponential(1.0, size=(n_fit, horizon, channels))
    r_q = amp[p_q][:, None, None] * rng.exponential(1.0, size=(n_q, horizon, channels))
    e_test = amp[p_test][:, None, None] * rng.exponential(1.0, size=(n_test, horizon, channels))

    # Identity: eta=0 phase_aci MUST equal static phase_norm_flat bit-for-bit across alphas.
    for alpha in (0.05, 0.10, 0.20):
        static_cp = PhaseNormalizedConformal(alpha=alpha, period=period, mode="flat")
        static_cp.fit_scale(r_fit, p_fit).calibrate(r_q, p_q)
        hw_static = static_cp.half_widths(p_test)

        aci_zero = PhaseNormalizedConformal(alpha=alpha, period=period, mode="aci", aci_eta=0.0)
        aci_zero.fit_scale(r_fit, p_fit).calibrate(r_q, p_q)
        hw_aci0 = aci_zero.half_widths(p_test, test_errors=e_test, test_origins=origins, horizon=horizon)
        np.testing.assert_allclose(hw_aci0, hw_static, rtol=0.0, atol=0.0)
        assert np.all(np.isfinite(hw_static)) and np.all(hw_static >= 0.0)

    # Strict delayed-feedback causality: modifying error at origin idx=5 (t=10, H=6 -> observed at t>=16 -> idx>=8)
    # cannot change any half-width at idx < 8!
    e_pert = e_test.copy()
    e_pert[5] = 1e4  # guaranteed miss at idx=5
    paci = PhaseNormalizedConformal(alpha=0.1, period=period, mode="aci", aci_eta=0.02)
    paci.fit_scale(r_fit, p_fit).calibrate(r_q, p_q)
    hw_base = paci.half_widths(p_test, test_errors=e_test, test_origins=origins, horizon=horizon)
    hw_pert = paci.half_widths(p_test, test_errors=e_pert, test_origins=origins, horizon=horizon)
    np.testing.assert_allclose(hw_pert[:8], hw_base[:8], rtol=0.0, atol=0.0)
    assert not np.allclose(hw_pert[8:], hw_base[8:])

    # Auxiliary modes (`revin`, `state`) produce finite non-negative widths even with zero-inflated residuals.
    aux_fit = rng.normal(size=(n_fit, 4))
    aux_q = rng.normal(size=(n_q, 4))
    aux_test = rng.normal(size=(n_test, 4))
    for mode in ("revin", "state"):
        aux_cp = PhaseNormalizedConformal(alpha=0.1, period=period, mode=mode)
        aux_cp.fit_scale(r_fit, p_fit, fit_aux=aux_fit).calibrate(r_q, p_q, cal_aux=aux_q)
        hw_aux = aux_cp.half_widths(p_test, test_aux=aux_test)
        assert hw_aux.shape == (n_test, horizon, channels)
        assert np.all(np.isfinite(hw_aux)) and np.all(hw_aux >= 0.0)


def test_calselect_zero_test_peeking_and_selection_behavior():
    rng = np.random.default_rng(79)
    period = 12
    n_cal, n_test = 480, 60
    p_cal = np.arange(n_cal) % period
    p_test = np.arange(n_test) % period

    # 1. Sharp periodic signal -> CalSelect chooses phase_full and matches FullCalendarConformal.
    amp = np.where(np.arange(period) % 2 == 0, 0.05, 5.0)
    r_periodic = amp[p_cal][:, None, None] * rng.exponential(1.0, size=(n_cal, 3, 2))
    cs_per = CalSelectConformal(alpha=0.1, period=period, coarse_groups=4).fit(r_periodic, p_cal)
    assert cs_per.selected_method_ == "phase_full"
    ref_full = FullCalendarConformal(alpha=0.1, period=period, coarse_groups=None).fit(r_periodic, p_cal)
    np.testing.assert_allclose(cs_per.half_widths(p_test), ref_full.half_widths(p_test), rtol=0.0, atol=0.0)

    # 2. Constant residuals -> exact tie -> tie-breaks to simplest candidate flat_full.
    r_const = np.ones((n_cal, 3, 2), dtype=np.float64)
    cs_tie = CalSelectConformal(alpha=0.1, period=period, coarse_groups=4).fit(r_const, p_cal)
    assert cs_tie.selected_method_ == "flat_full"
    ref_flat = FlatConformal(0.1)
    ref_flat.fit(r_const)
    np.testing.assert_allclose(cs_tie.half_widths(p_test), np.broadcast_to(ref_flat.quantile_, (n_test, 3, 2)))


def test_multiperiod_weekday_weekly_calendar_hierarchy_and_solar_guard():
    import pandas as pd

    # Period=48 (30-min cadence) and calendar guards (Solar synthetic dates & period 7/52 -> False).
    assert has_real_calendar_timestamps("aus_elec", 48) is True
    assert has_real_calendar_timestamps("traffic", 24) is True
    assert has_real_calendar_timestamps("solar", 144) is False
    assert has_real_calendar_timestamps("exchange_rate", 7) is False

    ts_30m = pd.date_range("2024-01-01 00:00:00", periods=48 * 49, freq="30min")  # 7 full weeks (Mon start)
    slots = phase_from_timestamps(ts_30m, 48)
    wkday = weekday_phase_from_timestamps(ts_30m, 48)
    weekly = weekly_phase_from_timestamps(ts_30m, 48)
    assert slots.min() == 0 and slots.max() == 47
    assert wkday.min() == 0 and wkday.max() == 95
    assert weekly.min() == 0 and weekly.max() == 335
    # Saturday 00:00 (day index 5) maps to weekend offset + slot 0 = 48.
    assert int(wkday[5 * 48]) == 48 and int(wkday[0]) == 0

    with pytest.raises(ValueError, match="sub-daily"):
        weekday_phase_from_timestamps(ts_30m, 7)

    # Full-support 2T parity: WeekdayPhaseConformal == flat 2T PhaseConformal when all bins >= m.
    rng = np.random.default_rng(101)
    ts_hr = pd.date_range("2024-01-01 00:00:00", periods=24 * 70, freq="h")  # 10 weeks -> 20 weekend days/slot
    wk_hr = weekday_phase_from_timestamps(ts_hr, 24)
    scale = np.where(wk_hr >= 24, 0.5, 4.0)
    res = scale[:, None, None] * rng.exponential(1.0, size=(len(ts_hr), 2, 2))
    cal_wk = WeekdayPhaseConformal(alpha=0.1, period=24).fit(res, wk_hr)
    ref_2t = PhaseConformal(alpha=0.1, period=48).fit(res, wk_hr)
    assert cal_wk.all_bins_supported_ is True
    np.testing.assert_allclose(cal_wk.half_widths(wk_hr[:72]), ref_2t.half_widths(wk_hr[:72]), rtol=0.0, atol=0.0)

    # Hierarchical fallback boundary: only 4 weekend days (< m=10) -> weekend bins fall back to diurnal phase, not flat!
    ts_short = ts_hr[: 24 * 14]  # 2 weeks -> 10 weekdays, 4 weekend days
    wk_short = weekday_phase_from_timestamps(ts_short, 24)
    p_short = phase_from_timestamps(ts_short, 24)
    res_short = (1.0 + p_short.astype(np.float64))[:, None, None] * rng.exponential(1.0, size=(len(ts_short), 2, 2))
    cal_fb = WeekdayPhaseConformal(alpha=0.1, period=24).fit(res_short, wk_short)
    ref_diurnal = PhaseConformal(alpha=0.1, period=24).fit(res_short, p_short)
    assert cal_fb.all_bins_supported_ is False
    # Weekend indices (day 5, hours 0..23) must match diurnal phase quantiles exactly.
    wknd_slice = wk_short[5 * 24 : 6 * 24]
    np.testing.assert_allclose(
        cal_fb.half_widths(wknd_slice), ref_diurnal.half_widths(p_short[5 * 24 : 6 * 24]), rtol=0.0, atol=0.0
    )

    # WeeklyPhaseConformal with sparse 7T falls back to wkday (not flat) when wkday has >= m samples.
    weekly_hr = weekly_phase_from_timestamps(ts_hr, 24)
    cal_w7 = WeeklyPhaseConformal(alpha=0.05, period=24).fit(res, weekly_hr)
    ref_wk2 = WeekdayPhaseConformal(alpha=0.05, period=24).fit(res, wk_hr)
    assert cal_w7.all_bins_supported_ is False
    np.testing.assert_allclose(cal_w7.half_widths(weekly_hr[:168]), ref_wk2.half_widths(wk_hr[:168]), rtol=0.0, atol=0.0)


def test_calselect_plus_drift_safety_multiperiod_and_tie_break():
    import pandas as pd

    rng = np.random.default_rng(202)
    # 1. Stationary strong weekday/weekend regime -> selects phase_wkday_full & deploys on D_fit U D_q.
    ts = pd.date_range("2024-01-01 00:00:00", periods=24 * 112, freq="h")  # 16 weeks = 2688 origins
    p = phase_from_timestamps(ts, 24)
    wk = weekday_phase_from_timestamps(ts, 24)
    amp_wk = np.where(wk >= 24, 0.2, 5.0) * (1.0 + 0.5 * ((p >= 7) & (p <= 19)))
    r_stat = amp_wk[:, None, None] * rng.exponential(1.0, size=(len(ts), 2, 2))
    csp_stat = CalSelectPlusConformal(alpha=0.1, period=24, coarse_groups=5).fit(
        r_stat, p, full_wkday_phases=wk
    )
    assert csp_stat.selected_method_ == "phase_wkday_full"
    ref_full = WeekdayPhaseConformal(0.1, 24).fit(r_stat, wk)
    np.testing.assert_allclose(
        csp_stat.half_widths(p[:96], test_wkday_phases=wk[:96]),
        ref_full.half_widths(wk[:96]),
        rtol=0.0,
        atol=0.0,
    )

    # 2. Monotone upward drift regime (no phase structure) -> rejects pooling and selects flat_recent (deployed on D_q).
    n = 1200
    p_drift = np.arange(n, dtype=np.int64) % 24
    scale_t = np.where(np.arange(n) < n // 4, 0.5, 4.0)
    r_drift = scale_t[:, None, None] * rng.exponential(1.0, size=(n, 2, 2))
    csp_drift = CalSelectPlusConformal(alpha=0.1, period=24, coarse_groups=5).fit(r_drift, p_drift)
    assert csp_drift.selected_pooling_ == "recent"
    assert csp_drift.selected_granularity_ == "flat"
    ref_dq = FlatConformal(0.1)
    ref_dq.fit(r_drift[n // 2 :])
    np.testing.assert_allclose(
        csp_drift.half_widths(p_drift[:32]),
        np.broadcast_to(ref_dq.quantile_, (32, 2, 2)),
        rtol=0.0,
        atol=0.0,
    )

    # 3. Exact tie (constant residuals) -> strict `<` tie-breaks to simplest candidate flat_full.
    r_const = np.ones((400, 2, 2), dtype=np.float64)
    p_c = np.arange(400, dtype=np.int64) % 12
    csp_tie = CalSelectPlusConformal(alpha=0.1, period=12, coarse_groups=4).fit(r_const, p_c)
    assert csp_tie.selected_method_ == "flat_full"


def test_phase_qaci_eta_zero_causality_zero_atoms_and_telescoping_bound():
    rng = np.random.default_rng(303)
    period = 8
    n_fit, n_q, n_test, horizon, channels = 160, 160, 400, 4, 2
    p_fit = np.arange(n_fit, dtype=np.int64) % period
    p_q = np.arange(n_q, dtype=np.int64) % period
    p_test = np.arange(n_test, dtype=np.int64) % period
    origins = np.arange(n_test, dtype=np.int64) * 2

    # 1. Exact eta_q=0 equivalence to static geometric-scaled split CP & strict lag-H causality.
    amp = np.where(np.arange(period) < 4, 0.0, 3.0)  # Solar-like zero-atom phases
    r_fit = amp[p_fit][:, None, None] * rng.exponential(1.0, size=(n_fit, horizon, channels))
    r_q = amp[p_q][:, None, None] * rng.exponential(1.0, size=(n_q, horizon, channels))
    e_test = amp[p_test][:, None, None] * rng.exponential(1.0, size=(n_test, horizon, channels))

    qaci0 = PhaseQACIConformal(alpha=0.1, period=period, coarse_groups=4, eta_q=0.0)
    qaci0.fit_scale(r_fit, p_fit).calibrate(r_q, p_q)
    hw0 = qaci0.half_widths(p_test, test_errors=e_test, test_origins=origins, horizon=horizon)
    b_test, _ = qaci0._bin_ids(qaci0.selected_granularity_, p_test, None)
    expected_static = qaci0.scales_[b_test] * qaci0.norm_quantile_
    np.testing.assert_allclose(hw0, expected_static, rtol=0.0, atol=0.0)

    # Causality: perturbing origin idx=10 (t=20, H=4 -> resolved at t>=24 -> idx>=12) cannot alter idx < 12.
    e_pert = e_test.copy()
    e_pert[10] = 1e4
    qaci_live = PhaseQACIConformal(alpha=0.1, period=period, coarse_groups=4, eta_q=0.05)
    qaci_live.fit_scale(r_fit, p_fit).calibrate(r_q, p_q)
    hw_base = qaci_live.half_widths(p_test, test_errors=e_test, test_origins=origins, horizon=horizon)
    hw_pert = qaci_live.half_widths(p_test, test_errors=e_pert, test_origins=origins, horizon=horizon)
    np.testing.assert_allclose(hw_pert[:12], hw_base[:12], rtol=0.0, atol=0.0)
    assert not np.allclose(hw_pert[12:], hw_base[12:])

    # 2. Zero-atom stream (r_tilde == 0 identically): tracker MUST NOT wind down to -inf!
    alpha = 0.1
    eta_blk = 0.30
    q0_zero = np.array([[0.5]], dtype=np.float64)
    zeros_stream = np.zeros((500, 1, 1), dtype=np.float64)
    orig_1 = np.arange(500, dtype=np.int64)
    hw_z, diag_z = quantile_space_aci_quantiles(
        q0_zero, zeros_stream, orig_1, horizon=6, alpha=alpha, eta_q=eta_blk, normalize_by_delay=True
    )
    assert diag_z["delay_count"] == 6
    # Block-normalized lower bound: -eta_blk * alpha * max(q0, 1e-3), invariant to horizon K!
    assert diag_z["q_min"] >= -eta_blk * alpha * float(q0_zero[0, 0]) - 1e-12
    assert np.all(hw_z >= 0.0) and diag_z["interval_cov"] == 1.0

    # 3. Exact finite-sample two-sided telescoping coverage bound on bounded positive shifted stream
    #    (both delay-block normalized and raw per-origin modes)!
    n_stream = 600
    h_delay = 5
    q0_pos = np.array([[1.0]], dtype=np.float64)
    stream = np.where(
        np.arange(n_stream)[:, None, None] < n_stream // 2,
        rng.uniform(0.1, 2.0, size=(n_stream, 1, 1)),
        rng.uniform(0.5, 8.0, size=(n_stream, 1, 1)),
    )
    B = float(stream.max())
    for norm_delay, eta_in in ((True, 0.30), (False, 0.05)):
        _, diag_b = quantile_space_aci_quantiles(
            q0_pos, stream, np.arange(n_stream, dtype=np.int64),
            horizon=h_delay, alpha=alpha, eta_q=eta_in, normalize_by_delay=norm_delay,
        )
        gamma_eff = (eta_in / h_delay if norm_delay else eta_in) * 1.0
        assert diag_b["q_min"] >= -gamma_eff * alpha * h_delay - 1e-12
        assert diag_b["q_max"] <= max(1.0, B) + gamma_eff * (1.0 - alpha) * h_delay + 1e-12
        err_trk = 1.0 - diag_b["tracker_cov"]
        lower_bound = -1.0 / (gamma_eff * n_stream) - alpha * h_delay / n_stream
        upper_bound = max(B - 1.0, 0.0) / (gamma_eff * n_stream) + (1.0 - alpha) * h_delay / n_stream
        assert lower_bound - 1e-12 <= (err_trk - alpha) <= upper_bound + 1e-12
        assert diag_b["interval_cov"] >= diag_b["tracker_cov"] - 1e-12
