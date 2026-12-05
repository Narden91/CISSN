"""Checks for the calendar control and paired frozen-checkpoint analysis."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

from cissn.baselines.flat_conformal import FlatConformal
from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.phase import PhaseConformal, phase_from_timestamps
from cissn.conformal.state_conditional import split_conformal_q_level
from experiments.run_paper_suite import (METHODS, assert_aligned, calibration_selection, fit_methods, score_bounds,
                                        choose_flat_scale, method_widths, calendar_diagnostic, diagnostics, summarize,
                                        reproduction_report)
from cissn.evaluation.inference import moving_block_bootstrap_ci, moving_block_bootstrap_ratio_ci
from experiments.run_benchmark import Experiment


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("n", [20, 99, 100, 101])
def test_order_statistic_index(alpha, n):
    residuals = np.arange(1, n + 1, dtype=float)[:, None, None]
    flat = FlatConformal(alpha)
    flat.fit(residuals)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    assert flat.quantile_.item() == rank
    phase = PhaseConformal(alpha, 1).fit(residuals, np.zeros(n, dtype=int))
    np.testing.assert_array_equal(phase.half_widths([0])[0], flat.quantile_)


def test_q_level_rejects_alpha_above_half_and_warns_on_small_n():
    # np.quantile(method="higher") is one rank high above alpha=0.5, so that range is refused.
    with pytest.raises(ValueError, match=r"\(0, 0.5\]"):
        split_conformal_q_level(100, 0.6)
    with pytest.warns(UserWarning, match="too few"):
        split_conformal_q_level(3, 0.05)


def test_too_small_quantile_is_capped_not_exact_finite_sample():
    assert split_conformal_q_level(3, 0.05) == 1
    flat = FlatConformal(0.05)
    flat.fit(np.arange(3))
    assert flat.quantile_ == 2  # The proper unattainable order statistic would be infinity.


@pytest.mark.parametrize("period,dates,expected", [
    (24, ["2016-07-01 02:00", "2016-07-02 00:00"], [2, 0]),
    (144, ["2006-01-01 00:10", "2006-01-01 23:50"], [1, 143]),
    (96, ["2016-07-01 00:15", "2016-07-01 23:45"], [1, 95]),
    (7, ["2026-10-12", "2026-10-18"], [0, 6]),
    (52, ["2020-12-31", "2021-01-04"], [0, 0]),
])
def test_calendar_phase(period, dates, expected):
    np.testing.assert_array_equal(phase_from_timestamps(dates, period), expected)


def test_sparse_phase_and_cross_fallback_and_counts():
    residuals = np.arange(60, dtype=float)[:, None, None]
    phases = np.r_[np.zeros(30, int), np.ones(25, int), np.full(5, 2)]
    labels = np.r_[np.zeros(29, int), np.ones(31, int)]
    fitted = PhaseConformal(0.1, 4).fit(residuals, phases, labels, 2)
    assert fitted.group_counts_["0:1"] == 1
    assert fitted.group_counts_["3"] == 0
    assert fitted.fallbacks_["0:1"] == "phase"
    assert fitted.fallbacks_["2:1"] == "paired_global"
    np.testing.assert_array_equal(fitted.half_widths([0], [1])[0], fitted.phase_quantiles_[0])
    np.testing.assert_array_equal(fitted.half_widths([3], [1])[0], fitted.global_quantile_)
    assert sum(fitted.group_counts_[str(p)] for p in range(4)) == len(residuals)


def test_full_flat_uses_all_origins_and_paired_uses_exact_subset():
    states = np.arange(120, dtype=np.float32).reshape(60, 2)
    residuals = np.r_[np.full(30, 100.), np.ones(30)][:, None, None]
    phases = np.arange(60) % 2
    fitted = fit_methods(residuals, states, phases, 0.1, 2, 42, 3, 2)
    conditioning, paired, full = calibration_selection(60, 3)
    np.testing.assert_array_equal(conditioning, np.arange(0, 30, 3))
    np.testing.assert_array_equal(paired, np.arange(30, 60, 3))
    np.testing.assert_array_equal(full, np.arange(60))
    assert fitted["flat_paired"].quantile_.item() == 1
    assert fitted["flat_full"].quantile_.item() == 100
    assert fitted["phase"].calibration_samples_ == len(paired)


def test_fitting_and_assignment_do_not_use_test_labels():
    rng = np.random.default_rng(4)
    states, residuals = rng.normal(size=(100, 3)).astype("float32"), rng.uniform(size=(100, 2, 1))
    fitted = fit_methods(residuals, states, np.arange(100) % 2, 0.1, 2, 42, 1, 2)
    test_states = rng.normal(size=(20, 3)).astype("float32")
    centers = fitted["cluster"].kmeans.cluster_centers_.copy()
    before = fitted["cluster"].assign_clusters(test_states)
    first = fitted["phase"].half_widths(np.arange(20) % 2)
    score_bounds(np.zeros((20, 2, 1)), np.zeros((20, 2, 1)), first, 0.1)
    score_bounds(np.zeros((20, 2, 1)), np.full((20, 2, 1), 1e8), first, 0.1)
    np.testing.assert_array_equal(centers, fitted["cluster"].kmeans.cluster_centers_)
    np.testing.assert_array_equal(before, fitted["cluster"].assign_clusters(test_states))
    np.testing.assert_array_equal(first, fitted["phase"].half_widths(np.arange(20) % 2))
    for method in ("phase_coarse", "phase_coarse_state", "flat_scaled"):
        labels = fitted["cluster"].assign_clusters(test_states)
        args = (method, fitted, np.arange(20) % 2, labels, residuals)
        before, _ = method_widths(*args, np.zeros((20, 2, 1)), np.arange(20), 2, 0.1, 0.005)
        after, _ = method_widths(*args, np.full((20, 2, 1), 1e8), np.arange(20), 2, 0.1, 0.005)
        np.testing.assert_array_equal(before, after)


def test_all_registered_methods_and_coarse_identity():
    rng = np.random.default_rng(32)
    phases = np.arange(400) % 2
    residuals = rng.uniform(0, 1, (400, 3, 2)) * (1 + 3 * phases[:, None, None])
    fitted = fit_methods(residuals, phases[:, None].astype("float32"), phases, 0.1, 2, 42, 1, 2)
    errors = np.ones((12, 3, 2))
    labels = fitted["cluster"].assign_clusters(phases[:12, None].astype("float32"))
    for method in METHODS:
        widths, capped = method_widths(method, fitted, phases[:12], labels, residuals, errors,
                                      np.arange(12), 3, 0.1, 0.005)
        assert widths.shape == errors.shape
        assert np.all(widths > 0)
        assert capped >= 0
    np.testing.assert_array_equal(fitted["phase_coarse"].half_widths(phases[:12]),
                                  fitted["phase"].half_widths(phases[:12]))
    with pytest.raises(ValueError, match="Unknown interval method"):
        method_widths("typo", fitted, phases[:12], labels, residuals, errors, np.arange(12), 3, 0.1, 0.005)
    fitted["flat_scale"] = 1.0
    widths, _ = method_widths("flat_scaled", fitted, phases[:12], labels, residuals, errors,
                             np.arange(12), 3, 0.1, 0.005)
    np.testing.assert_array_equal(widths, np.broadcast_to(fitted["flat_paired"].quantile_, errors.shape))


def test_coarse_phase_bin_sizes():
    rng = np.random.default_rng(7)
    fitted = fit_methods(rng.uniform(size=(480, 2, 1)), rng.normal(size=(480, 3)).astype("float32"),
                         np.arange(480) % 24, 0.1, 5, 42, 1, 24)
    assert fitted["cluster"].kmeans.n_clusters == 5
    np.testing.assert_array_equal(np.bincount(fitted["phase_map"]), [5, 5, 5, 5, 4])


def test_scale_selection_identity_shrinkage_and_ties():
    import inspect
    residuals = np.full((100, 2, 1), 0.9)
    assert choose_flat_scale(residuals, np.ones((2, 1)), 0.1, [1.0]) == 1.0
    assert choose_flat_scale(residuals, np.ones((2, 1)), 0.1, np.arange(80, 121, 2) / 100) == 0.9
    assert choose_flat_scale(residuals, np.zeros((2, 1)), 0.1, [0.8, 1.0, 1.2]) == 1.0
    assert not any(word in name for name in inspect.signature(choose_flat_scale).parameters
                   for word in ("test", "val", "target"))


@pytest.mark.parametrize("factor", [1.0, 0.9])
def test_ratio_bootstrap_proportional_scores(factor):
    flat = np.linspace(1, 4, 101)
    result = moving_block_bootstrap_ratio_ci(factor * flat, flat, 7, 200, 0)
    np.testing.assert_allclose([result["mean"], result["ci_low"], result["ci_high"]], factor - 1, atol=1e-14)


@pytest.mark.parametrize("n_boot", [1, 63, 64, 65, 200])
@pytest.mark.parametrize("block", [1, 4, 17])
def test_difference_bootstrap_seed_unchanged(n_boot, block):
    delta = np.arange(17, dtype=float)
    rng = np.random.default_rng(11)
    starts = rng.integers(0, 17 - block + 1, size=(n_boot, -(-17 // block)))
    indices = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :17]
    tail = (1 - 0.95) / 2
    expected = np.quantile(delta[indices].mean(axis=1), [tail, 1 - tail])
    actual = moving_block_bootstrap_ci(delta, block, n_boot, 11)
    np.testing.assert_array_equal([actual["ci_low"], actual["ci_high"]], expected)


def test_calendar_diagnostic_noise_and_strong_phase_effect():
    rng = np.random.default_rng(40)
    phases = np.tile(np.arange(24), 80)
    first, second = np.arange(960), np.arange(960, 1920)
    noise = rng.uniform(1, 2, size=(1920, 200, 1))
    null = calendar_diagnostic(noise, phases, first, second, 24, 5)
    assert abs(null["equal_arc_share"] - 4 / 23) < 0.04
    assert abs(null["kmeans_share"] - 4 / 23) < 0.04
    trend = calendar_diagnostic(noise + np.arange(200)[None, :, None] * 1000,
                                phases, first, second, 24, 5)
    np.testing.assert_allclose(trend["profile_correlation"], null["profile_correlation"], atol=1e-9)
    signal = noise + 20 * (phases * 5 // 24)[:, None, None]
    strong = calendar_diagnostic(signal, phases, first, second, 24, 5)
    assert strong["equal_arc_share"] > 0.99
    assert strong["kmeans_share"] > 0.99
    assert strong["profile_correlation"] > 0.99
    missing = calendar_diagnostic(noise, np.zeros(1920, dtype=int), first, second, 24, 5)
    assert missing["status"] == "missing_calibration_phases"


@pytest.mark.parametrize("dataset_subdirectory", [False, True])
def test_summary_nested_pair_and_ratio(tmp_path, dataset_subdirectory):
    root = tmp_path
    (root / "cache" / "run").mkdir(parents=True)
    (root / "scores" / "run").mkdir(parents=True)
    for name, values in (("test_origins", np.arange(30)), ("test_phases", np.arange(30) % 2),
                         ("test_true", np.zeros((30, 2, 1)))):
        np.save(root / "cache" / "run" / f"{name}.npy", values)
    rows = []
    for i, method in enumerate(METHODS):
        scores = np.tile([0.9, 1.0, 2.0 + i], (30, 1))
        np.save(root / "scores" / "run" / f"{method}_alpha0.1.npy", scores)
        np.save(root / "scores" / "run" / f"{method}_alpha0.1_horizon.npy", np.tile([0.9, 1, 2 + i], (2, 1)))
        rows.append(dict(run="run", dataset="ETTh2", horizon=2, model="cissn", alpha=0.1,
                         method=method, mae=0.5, mse=0.4))
    summarize(rows, {"output_root": str(root), "test_strides": {"ETTh2": 1},
                     "bootstrap": {"multipliers": [1], "n_boot": 20, "seed": 0, "confidence": 0.95}})
    import pandas as pd
    uncertainty = pd.read_csv(root / "uncertainty.csv")
    nested = uncertainty[(uncertainty.kind == "nested") & (uncertainty.metric == "winkler")].iloc[0]
    assert nested["mean"] == 1
    ratio = uncertainty[uncertainty.kind == "ratio_of_means"].iloc[0]
    assert ratio["mean"] == 1.5
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    (root / "inventory.json").write_text(json.dumps([dict(run="run", dataset="ETTh2", horizon=2,
                                                         model="cissn", seed=42, status="completed")]))
    (root / "scores" / "run" / "diagnostics.json").write_text(json.dumps(
        {"cluster_phase_counts": [[2, 2], [2, 2]], "cluster_phase_nmi": 0.0}))
    (root / "scores" / "run" / "calibration_alpha0.1.json").write_text(json.dumps(
        {"phase": {"counts": {"0": 2, "1": 2}}, "phase_state": {"fallbacks": {"0:0": None}},
         "paired_indices": [0, 1, 2, 3], "n_full": 8}))
    # A portable report bundle contains scores and inventory, without prediction caches.
    shutil.rmtree(root / "cache")
    if dataset_subdirectory:
        (root / "ETTh2").mkdir()
        shutil.move(str(root / "scores"), str(root / "ETTh2" / "scores"))
    script = Path(__file__).resolve().parents[1] / "manuscript" / "analysis" / "build_strengthening.py"
    result = subprocess.run([sys.executable, str(script), "--results", str(root),
                             "--generated-dir", str(root / "generated"), "--table-dir", str(root / "tables"),
                             "--figure-dir", str(root / "figures")],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    table = (root / "tables" / "tab_strengthening_main.tex").read_text()
    assert "Miss cost" in table and "Coarse phase+State" in table and "Flat scaled" in table
    assert "0.9000" in (root / "tables" / "tab_strengthening_horizon_coverage.tex").read_text()
    assert (root / "generated" / "strengthening_numbers.tex").is_file()
    assert "ETTh2" in (root / "tables" / "tab_strengthening_counts.tex").read_text()
    assert not list((root / "generated").glob("tab_*.tex"))
    # The fixture scores grow by one per method, so State minus paired Flat is 3 of 2.
    assert "$+150.0$ [$+150.0$, $+150.0$]" in (root / "tables" / "tab_strengthening_relative.tex").read_text()
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_strengthening", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    below, above = (-2.0, -1.0), (-1.0, 0.5)
    assert module.reading_outcome({"phase": below, "phase_coarse": above, "flat_scaled": below}) == "A"
    assert module.reading_outcome({"phase": below, "phase_coarse": below, "flat_scaled": above}) == "C"
    assert module.reading_outcome({"phase": below, "phase_coarse": below, "flat_scaled": below}) == "B"


def test_metrics_exact_and_alignment():
    pred = np.zeros((2, 1, 1))
    true = np.array([0., 2.])[:, None, None]
    per_origin, per_horizon = score_bounds(pred, true, 1., 0.1)
    np.testing.assert_allclose(per_origin, [[1, 2, 2], [0, 2, 22]])
    np.testing.assert_allclose(per_horizon, [[0.5, 2, 12]])
    assert_aligned(np.arange(2), np.arange(2), true, true.copy())
    with pytest.raises(ValueError):
        assert_aligned(np.arange(2), np.arange(2)[::-1], true, true)
    with pytest.raises(ValueError):
        assert_aligned(np.arange(2), np.arange(2), true, true + 1)


@pytest.mark.parametrize("coverage", [0.0, 0.7350973236009732])
def test_frozen_reproduction_accepts_one_cell_cpu_boundary_drift(coverage):
    # Solar H=96: one coverage cell exceeds the old relative-only threshold.
    cells = 96 * 137
    saved = np.array([[coverage, 1.2454568147659302, 2.9754345417022705]])
    new = saved + [[1 / cells, -2.384185791015625e-7, -2.47955322265625e-5]]
    report = reproduction_report(saved, new, cells)
    assert report["passed"]
    assert report["max_relative_drift"] > 1e-4
    assert report["metrics"]["coverage"]["max_absolute_drift"] == pytest.approx(1 / cells)
    assert report["coverage_absolute_tolerance"] == pytest.approx(1 / cells)


def test_frozen_reproduction_rejects_coverage_change_beyond_one_cell():
    cells = 96 * 137
    report = reproduction_report([[0.735, 1, 2]], [[0.735 - 2 / cells, 1, 2]], cells)
    assert not report["passed"]
    assert not report["metrics"]["coverage"]["passed"]


def test_frozen_reproduction_retains_relative_coverage_tolerance():
    # At large cell counts the pre-existing relative allowance can exceed a cell.
    report = reproduction_report([[0.9, 1, 2]], [[0.9 + 5e-5, 1, 2]], 336 * 321)
    assert report["passed"]


@pytest.mark.parametrize("column", [1, 2])
def test_frozen_reproduction_keeps_continuous_scores_strict(column):
    saved = np.array([[0.9, 1., 2.]])
    new = saved.copy()
    new[0, column] *= 1 + 2e-4
    report = reproduction_report(saved, new, 96 * 137)
    assert not report["passed"]
    assert not report["metrics"][("coverage", "width", "winkler")[column]]["passed"]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("reference", [False, True])
def test_frozen_reproduction_rejects_nonfinite_scores(value, reference):
    saved = np.array([[0.9, 1., 2.]])
    new = saved.copy()
    (saved if reference else new)[0, 1] = value
    with pytest.raises(ValueError, match="finite"):
        reproduction_report(saved, new, 96 * 137)


def test_seed_and_alpha_do_not_change_partition():
    rng = np.random.default_rng(10)
    states = rng.normal(size=(200, 3)).astype("float32")
    residuals, phases = rng.uniform(size=(200, 2, 1)), np.arange(200) % 2
    first = fit_methods(residuals, states, phases, 0.1, 3, 42, 1, 2)
    repeat = fit_methods(residuals, states, phases, 0.1, 3, 42, 1, 2)
    other_alpha = fit_methods(residuals, states, phases, 0.05, 3, 42, 1, 2)
    for result in (repeat, other_alpha):
        np.testing.assert_array_equal(first["cluster"].kmeans.cluster_centers_, result["cluster"].kmeans.cluster_centers_)


def test_feedback_cannot_read_future_labels():
    rng = np.random.default_rng(0)
    cal = np.abs(rng.normal(size=(100, 4, 1)))
    test = np.abs(rng.normal(size=(20, 4, 1)))
    q, _ = adaptive_conformal_quantiles(cal, test, np.arange(20), 4, 0.1, 0.005)
    changed = test.copy()
    changed[6:] = 1e6
    q_changed, _ = adaptive_conformal_quantiles(cal, changed, np.arange(20), 4, 0.1, 0.005)
    np.testing.assert_array_equal(q[:10], q_changed[:10])


def test_state_encoder_and_point_prediction_do_not_read_targets():
    torch.manual_seed(1)
    args = SimpleNamespace(enc_in=2, c_out=2, state_dim=5, d_model=8, dropout=0.0,
                           pred_len=3, data="ETTh1", features="M", revin=True, require_gpu=False)
    experiment = Experiment(args)
    experiment._set_train_mode(False)
    x, y = torch.randn(4, 12, 2), torch.randn(4, 5, 2)
    with torch.no_grad():
        state, pred, _ = experiment._forward_and_slice(x, y)
        changed_state, changed_pred, _ = experiment._forward_and_slice(x, y + 1e6)
    torch.testing.assert_close(state, changed_state, rtol=0, atol=0)
    torch.testing.assert_close(pred, changed_pred, rtol=0, atol=0)


def test_heteroskedastic_exchangeable_regimes():
    rng = np.random.default_rng(17)
    phase = rng.integers(0, 2, size=4000)
    residuals = np.abs(rng.normal(size=4000) * np.where(phase == 0, 1, 4))[:, None, None]
    states = phase[:, None].astype("float32")
    fitted = fit_methods(residuals, states, phase, 0.1, 2, 42, 1, 2)
    test_phase = rng.integers(0, 2, size=20000)
    true = (rng.normal(size=20000) * np.where(test_phase == 0, 1, 4))[:, None, None]
    pred = np.zeros_like(true)
    q = fitted["phase"].half_widths(test_phase)
    labels = fitted["cluster"].assign_clusters(test_phase[:, None].astype("float32"))
    state_q = np.stack([fitted["cluster"].quantiles[int(k)] for k in labels])
    np.testing.assert_allclose(state_q, q)
    assert q[test_phase == 1].mean() > 3 * q[test_phase == 0].mean()
    flat_q = fitted["flat_paired"].quantile_
    assert flat_q.shape == (1, 1)
    for p in (0, 1):
        cov = score_bounds(pred[test_phase == p], true[test_phase == p], q[test_phase == p], 0.1)[0][:, 0].mean()
        assert 0.87 < cov < 0.93


@pytest.mark.parametrize("scores,phases", [(np.array([1., np.nan]), [0, 1]), (np.array([-1., 2.]), [0, 1]), (np.ones(2), [0, 3])])
def test_invalid_phase_data_rejected(scores, phases):
    with pytest.raises(ValueError):
        PhaseConformal(0.1, 2).fit(scores, np.array(phases))


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20, 0.50, 0.55, 0.80, 0.95])
@pytest.mark.parametrize("n", [19, 20, 100, 101])
def test_aci_exact_order_statistic_across_alpha_range(alpha, n):
    # Values 1..n make the 1-indexed order statistic equal to its value.
    cal = np.arange(1.0, n + 1.0)[:, None, None]
    test = np.ones((5, 1, 1))
    hw, diag = adaptive_conformal_quantiles(
        cal, test, np.arange(5), horizon=1, alpha=alpha, gamma=0.0, return_diagnostics=True
    )
    expected_rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    expected_val = float(min(expected_rank, n))
    np.testing.assert_array_equal(hw, np.full((5, 1, 1), expected_val))
    assert diag["n_capped"] == (5 if expected_rank > n else 0)
    if alpha <= 0.5:
        flat = FlatConformal(alpha)
        flat.fit(cal)
        np.testing.assert_array_equal(hw[0], flat.quantile_)


def test_aci_clipping_prevents_integral_windup_and_zero_width_at_one():
    cal = np.arange(1.0, 21.0)[:, None, None]  # n=20
    # First 40 origins miss heavily (test=100), then 5 origins cover (test=0).
    test = np.r_[np.full(40, 100.0), np.zeros(5)][:, None, None]
    origins = np.arange(len(test))
    hw_clip, diag_clip = adaptive_conformal_quantiles(
        cal, test, origins, horizon=1, alpha=0.1, gamma=0.05, clip_alpha=True, return_diagnostics=True
    )
    hw_unclip, diag_unclip = adaptive_conformal_quantiles(
        cal, test, origins, horizon=1, alpha=0.1, gamma=0.05, clip_alpha=False, return_diagnostics=True
    )
    assert diag_clip["level_min"] == 0.0
    assert diag_clip["n_clipped_low"] > 0
    assert diag_unclip["level_min"] < -1.0
    # After 40 misses + 2 covered steps, clipped alpha_t = 0.0 + 2*0.005 = 0.01 (rank = ceil(21*0.99)=21, capped),
    # and by 5 covered steps alpha_t = 0.025 (rank = ceil(21*0.975)=21) -- use gamma=0.1 to unwind in 1 step:
    hw_fast_clip, _ = adaptive_conformal_quantiles(
        cal, test, origins, horizon=1, alpha=0.1, gamma=0.5, clip_alpha=True
    )
    hw_fast_unclip, _ = adaptive_conformal_quantiles(
        cal, test, origins, horizon=1, alpha=0.1, gamma=0.5, clip_alpha=False
    )
    # Clipped recovers below cap (20.0) immediately once covered; unclipped stays wound up at 20.0.
    assert hw_fast_clip[-1, 0, 0] < 20.0
    assert hw_fast_unclip[-1, 0, 0] == 20.0

    # When all origins cover with large gamma, alpha_t clips to 1.0 and yields 0.0 half-width.
    hw_hi, diag_hi = adaptive_conformal_quantiles(
        cal, np.zeros((15, 1, 1)), np.arange(15), horizon=1, alpha=0.5, gamma=0.2, clip_alpha=True, return_diagnostics=True
    )
    assert diag_hi["level_max"] == 1.0
    assert diag_hi["n_clipped_high"] > 0
    assert diag_hi["n_zero_width"] > 0
    assert hw_hi[-1, 0, 0] == 0.0


def test_diagnostics_stepwise_nmi_avoids_multiday_horizon_pooling():
    # Period P = 3, horizon H = 6 (= 2 full periods). Residual at step h depends strictly on (phase + h) % 3,
    # so averaging over H=6 steps cancels diurnal variance completely while h=1 and step-mean preserve it.
    period, horizon = 3, 6
    n_cal, n_test = 600, 300
    cal_phases = np.arange(n_cal) % period
    test_phases = np.arange(n_test) % period
    phase_amp = np.array([1.0, 5.0, 10.0])

    def make_res(ph):
        idx = (ph[:, None] + np.arange(horizon)[None, :]) % period
        return phase_amp[idx][:, :, None]

    cal_res = make_res(cal_phases)
    test_res = make_res(test_phases)
    # States encode phase directly so K-means recovers the three phase groups cleanly.
    cal_states = np.column_stack([np.sin(2 * np.pi * cal_phases / period), np.cos(2 * np.pi * cal_phases / period)]).astype("float32")
    test_states = np.column_stack([np.sin(2 * np.pi * test_phases / period), np.cos(2 * np.pi * test_phases / period)]).astype("float32")
    fitted = fit_methods(cal_res, cal_states, cal_phases, 0.1, 3, 42, 1, period)
    diag = diagnostics(fitted, cal_states, cal_res, cal_phases, test_states, test_res, test_phases)
    # Origin-mean pooling washes out diurnal amplitude (constant mean across all origins => NMI = 0).
    assert diag["origin_mean_resid_nmi"] == pytest.approx(0.0, abs=1e-12)
    assert diag["cluster_residual_regime_nmi"] == diag["origin_mean_resid_nmi"]
    # Step-aligned metrics retain full diurnal residual-regime alignment (NMI = 1.0).
    assert diag["first_step_resid_nmi"] == pytest.approx(1.0, abs=1e-12)
    assert diag["mean_step_resid_nmi"] == pytest.approx(1.0, abs=1e-12)
    assert diag["phase_first_step_resid_nmi"] == pytest.approx(1.0, abs=1e-12)
    # Conditioned on exact phase, clusters carry zero extra residual information.
    assert diag["cond_phase_resid_mi_norm"] == pytest.approx(0.0, abs=1e-12)
