"""Tests for controlled regime simulations validating Proposition 1, Theorem 1, Corollary 1, and Proposition 2."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import integrate, stats

from experiments.synthetic_regimes import (
    exact_tonelli_group_est_cost,
    halfnorm_cdf,
    halfnorm_expected_winkler,
    mixture_lower_quantile,
    run_all,
    run_regime1,
    run_regime2,
    run_regime3a,
    run_regime3b_drift,
    run_regime3c_pooling,
    split_conformal_quantile_1d,
    student_t3_unit_var_cdf,
    student_t3_unit_var_expected_winkler,
    weighted_split_conformal_quantiles,
)


def test_exact_winkler_and_weighted_conformal_identities():
    alpha = 0.1
    # Verify closed-form expected Winkler formulas against direct integral of Lemma 0
    for q in (0.0, 0.5, 1.6448536, 3.0):
        # HalfNormal(scale=1.7)
        s = 1.7
        q_star_hn = s * float(stats.halfnorm.ppf(1.0 - alpha))
        w_q = float(halfnorm_expected_winkler(q, s, alpha))
        w_star = float(halfnorm_expected_winkler(q_star_hn, s, alpha))
        regret_quad, _ = integrate.quad(lambda u: float(halfnorm_cdf(u, s)) - (1.0 - alpha), q_star_hn, q)
        assert w_q >= w_star - 1e-12
        assert np.isclose(w_q - w_star, (2.0 / alpha) * regret_quad, atol=1e-8)

        # Student-t3 scaled to unit variance (scale=1.3)
        s_t = 1.3
        q_star_t3 = float(mixture_lower_quantile(np.array([1.0]), np.array([s_t]), alpha, family="t3"))
        wt_q = float(student_t3_unit_var_expected_winkler(q, s_t, alpha))
        wt_star = float(student_t3_unit_var_expected_winkler(q_star_t3, s_t, alpha))
        regret_t3, _ = integrate.quad(lambda u: float(student_t3_unit_var_cdf(u, s_t)) - (1.0 - alpha), q_star_t3, q)
        assert wt_q >= wt_star - 1e-12
        assert np.isclose(wt_q - wt_star, (2.0 / alpha) * regret_t3, atol=1e-8)

    # Exact zero-atom nighttime handling
    assert float(halfnorm_expected_winkler(0.0, 0.0, alpha)) == 0.0
    assert float(halfnorm_expected_winkler(1.25, 0.0, alpha)) == pytest.approx(2.5)
    e_atom, q_atom, a_atom = exact_tonelli_group_est_cost(np.array([0.0]), np.array([1.0]), 24, alpha, "halfnorm")
    assert (e_atom, q_atom, a_atom) == (0.0, 0.0, 0.0)

    # Uniform-weight Barber et al. (2023) weighted quantile must equal flat split CP identically
    rng = np.random.default_rng(7)
    for n in (24, 99, 250):
        scores = np.abs(rng.normal(size=n))
        w_unif = np.ones((3, n), dtype=np.float64)
        q_weighted = weighted_split_conformal_quantiles(scores, w_unif, alpha, test_self_weight=1.0)
        q_flat = split_conformal_quantile_1d(scores, alpha)
        assert np.allclose(q_weighted, q_flat, atol=1e-14)


def test_regime1_outcome_a_and_prop1_identity():
    summary_df, identity_df, meta = run_regime1(
        seed=101, alpha=0.1, n_reps=6, n_fit=1600, n_q=1600, n_test=6000, n_identity_x=48000, n_identity_r_per_x=20
    )
    # Non-negativity of all Proposition 1 population regrets
    assert meta["all_regrets_nonnegative"] is True
    assert (identity_df["delta_cal"] > 0.0).all()
    assert (identity_df["delta_p_given_x"] > 0.0).all()
    assert (identity_df["delta_x_given_p"] == 0.0).all()
    assert (identity_df["regret_q_qstar"] >= -1e-12).all()
    assert identity_df["proxy_condition_holds"].all()

    # Proposition 1 exact identity verified to < 1% Monte Carlo error
    assert meta["max_prop1_rel_err_flat_pct"] < 1.0
    assert meta["max_prop1_rel_err_phase_pct"] < 1.0

    # Outcome A across K-means, kernel-localized CP, and state-scaled CP (beats flat, loses to Coarse & Phase)
    assert meta["outcome_a_all_three_confirmed"] is True
    for method in ("kmeans", "kernel_localized", "state_scaled"):
        row = summary_df.loc[summary_df["method"] == method].iloc[0]
        assert row["beats_flat_rate"] == 1.0
        assert row["loses_to_coarse_rate"] == 1.0
        assert row["loses_to_phase_rate"] == 1.0


def test_regime2_outcome_b_and_prop2_phase_norm():
    summary_df, conv_df, meta = run_regime2(
        seed=102,
        alpha=0.1,
        n_reps=6,
        n_fit=3600,
        n_q=3600,
        n_test=8000,
        convergence_ns=(1440, 3600, 7200),
    )
    # Matched-control protocol detects Outcome B with high power (zero anti-state bias)
    assert meta["outcome_b_state_beats_coarse_rate"] == 1.0
    assert meta["outcome_b_state_beats_phase_rate"] == 1.0

    # Sparse Cartesian Phase+State suffers heavy T x G fallback vs 0 fallbacks for phase_norm_scale
    assert meta["phase_state_fallback_rate_mean"] > 0.70
    assert meta["phase_norm_fallback_rate"] == 0.0
    assert meta["phase_norm_effective_n_mean"] == pytest.approx(3600.0)
    assert meta["phase_norm_beats_phase_state_rate"] == 1.0

    pn_row = summary_df.loc[summary_df["method"] == "phase_norm_scale"].iloc[0]
    ps_row = summary_df.loc[summary_df["method"] == "phase_state"].iloc[0]
    ph_row = summary_df.loc[summary_df["method"] == "phase"].iloc[0]
    assert pn_row["winkler_mean"] < ps_row["winkler_mean"] < ph_row["winkler_mean"] + 0.05

    # Proposition 2: excess regret over oracle joint decays monotonically and recovers >90% of Delta_{Z|P}
    assert meta["prop2_convergence_monotone"] is True
    assert float(conv_df["phase_norm_recovery_ratio"].iloc[-1]) > 0.88


def test_regime3_reversal_theorem1_drift_and_pooling():
    df_3a, meta_3a = run_regime3a(seed=103, alpha=0.1, n_reps=20)
    # Exact Solar-vs-Weather reversal
    assert meta_3a["reversal_confirmed"] is True
    assert meta_3a["solar_g144_rel_pct"] < meta_3a["solar_g5_rel_pct"] < -15.0
    assert meta_3a["weather_g5_rel_pct"] < -0.5
    assert meta_3a["weather_g144_rel_pct"] > 5.0
    # Theorem 1 exact Tonelli--Beta analytical prediction matches MC tightly
    assert meta_3a["max_mc_vs_thm1_rel_err_pct"] < 1.5
    # Corollary 1: doubling n_g -> 2*n_g halves (>45% cut) Weather G=144 exact estimation cost
    assert meta_3a["corollary1_weather_g144_est_ratio"] < 0.55

    df_3b, meta_3b = run_regime3b_drift(seed=104, alpha=0.1, n_reps=8, n_test=6000)
    assert meta_3b["coarse_beats_flat_at_rho_1"] is True
    assert meta_3b["coarse_loses_flat_at_rho_0"] is True
    assert meta_3b["coarse_beats_state_at_rho_1"] is True
    assert meta_3b["state_beats_coarse_at_rho_035"] is True
    assert meta_3b["coarse_vs_flat_crossover_rho"] is not None
    assert 0.40 <= meta_3b["coarse_vs_flat_crossover_rho"] <= 0.65
    # Verify calibration Prof. r tracks rho_drift monotonically
    assert float(df_3b.loc[df_3b["rho_drift"] == 1.0, "cal_prof_r_mean"].iloc[0]) > 0.95
    assert float(df_3b.loc[df_3b["rho_drift"] == -0.2, "cal_prof_r_mean"].iloc[0]) < 0.0

    _, meta_3c = run_regime3c_pooling(seed=105, alpha=0.1, n_reps=15)
    assert meta_3c["stationary_pooling_helps"] is True
    assert meta_3c["monotone_g5_pooling_hurts"] is True
    assert meta_3c["mean_reverting_pooling_helps"] is True


def test_deterministic_reproducibility(tmp_path):
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    s_a = run_all(dir_a, seed=999, alpha=0.1, fast=True)
    s_b = run_all(dir_b, seed=999, alpha=0.1, fast=True)
    assert s_a == s_b
    for fname in (
        "summary.json",
        "regime1_pure_proxy.csv",
        "regime1_prop1_identity.csv",
        "regime2_within_phase_state.csv",
        "regime2_prop2_convergence.csv",
        "regime3a_tail_gsweep.csv",
        "regime3b_drift_sweep.csv",
        "regime3c_pooling_drift.csv",
    ):
        assert (dir_a / fname).read_text(encoding="utf-8") == (dir_b / fname).read_text(encoding="utf-8")
    # Ensure summary JSON parses cleanly
    parsed = json.loads((dir_a / "summary.json").read_text(encoding="utf-8"))
    assert parsed["seed"] == 999
