"""Regression and equivalence tests for Milestone 2 optimizations."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.phase import PhaseConformal, phase_from_timestamps
from cissn.conformal.state_conditional import StateConditionalConformal, split_conformal_q_level
from cissn.data.dataset import Dataset_ETT_hour
from cissn.evaluation.inference import (
    moving_block_bootstrap_ci,
    moving_block_bootstrap_ci_batch,
    moving_block_bootstrap_paired_batch,
    moving_block_bootstrap_ratio_ci,
)
from cissn.evaluation.metrics import (
    mean_absolute_error,
    mean_squared_error,
    per_origin_interval_scores,
)
from experiments.run_paper_suite import (
    METHODS,
    SHARED_CACHE_FILES,
    _group_indices,
    cached_sha256,
    calibration_selection,
    choose_flat_scale,
    first_target_phases,
    fit_methods,
    method_widths,
    prepare_cache,
    score_bounds,
    summarize,
)


def _naive_mbb(delta: np.ndarray, block_len: int, n_boot: int, seed: int, confidence: float = 0.95):
    n = delta.size
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block_len)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 64):
        size = min(64, n_boot - start)
        starts = rng.integers(0, n - block_len + 1, size=(size, n_blocks))
        indices = (starts[:, :, None] + np.arange(block_len)).reshape(size, -1)[:, :n]
        means[start:start + size] = delta[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(delta.mean()), float(lo), float(hi)


def _assert_ci_close(actual: dict, expected: dict) -> None:
    assert actual.keys() == expected.keys()
    for k in expected:
        if isinstance(expected[k], float):
            assert actual[k] == pytest.approx(expected[k], abs=1e-13, rel=1e-13)
        else:
            assert actual[k] == expected[k]


@pytest.mark.parametrize("n", [17, 50, 127])
@pytest.mark.parametrize("block_len", [1, 4, 7, 17])
@pytest.mark.parametrize("n_boot", [1, 64, 65, 130])
def test_prefix_bootstrap_matches_naive_and_batched(n, block_len, n_boot):
    if block_len > n:
        pytest.skip("block_len exceeds series length")
    rng = np.random.default_rng(123)
    cols = rng.uniform(0.5, 3.5, size=(n, 4))
    for j in range(4):
        mean, lo, hi = _naive_mbb(cols[:, j], block_len, n_boot, seed=19)
        res = moving_block_bootstrap_ci(cols[:, j], block_len, n_boot, seed=19)
        assert res["mean"] == pytest.approx(mean, abs=1e-13, rel=1e-13)
        assert res["ci_low"] == pytest.approx(lo, abs=1e-13, rel=1e-13)
        assert res["ci_high"] == pytest.approx(hi, abs=1e-13, rel=1e-13)

    batched = moving_block_bootstrap_ci_batch(cols, block_len, n_boot, seed=19)
    assert len(batched) == 4
    for j in range(4):
        single = moving_block_bootstrap_ci(cols[:, j], block_len, n_boot, seed=19)
        _assert_ci_close(batched[j], single)

    state = rng.uniform(1.0, 4.0, size=n)
    flat = rng.uniform(1.0, 4.0, size=n)
    paired_cis, ratio_ci = moving_block_bootstrap_paired_batch(cols, state, flat, block_len, n_boot, seed=19)
    for got, want in zip(paired_cis, batched):
        _assert_ci_close(got, want)
    _assert_ci_close(ratio_ci, moving_block_bootstrap_ratio_ci(state, flat, block_len, n_boot, seed=19))


def test_chunked_mse_mae_above_threshold():
    rng = np.random.default_rng(5)
    # Exceeds 32_000_000 elements to trigger chunked float64 path.
    shape = (330, 100, 1000)
    y_true = rng.normal(size=shape).astype(np.float32)
    y_pred = rng.normal(size=shape).astype(np.float32)

    mse = mean_squared_error(y_true.ravel(), y_pred.ravel())
    mae = mean_absolute_error(y_true.ravel(), y_pred.ravel())

    ref_mse = 0.0
    ref_mae = 0.0
    for start in range(0, shape[0], 64):
        diff = y_true[start:start + 64].astype(np.float64) - y_pred[start:start + 64].astype(np.float64)
        ref_mse += float(np.sum(diff * diff))
        ref_mae += float(np.sum(np.abs(diff)))
    ref_mse /= y_true.size
    ref_mae /= y_true.size
    assert mse == pytest.approx(ref_mse, rel=1e-6, abs=1e-6)
    assert mae == pytest.approx(ref_mae, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_per_origin_interval_scores_chunked_exact(dtype):
    rng = np.random.default_rng(9)
    pred = rng.normal(size=(300, 12, 4)).astype(dtype)
    true = rng.normal(size=(300, 12, 4)).astype(dtype)
    w = rng.uniform(0.1, 2.0, size=(12, 4)).astype(dtype)
    lo, hi = pred - w, pred + w
    actual = per_origin_interval_scores(lo, hi, true, alpha=0.1)

    cov = (true >= lo) & (true <= hi)
    width = hi - lo
    score = width + (2.0 / 0.1) * np.maximum(lo - true, 0) + (2.0 / 0.1) * np.maximum(true - hi, 0)
    expected = np.column_stack((cov.mean(axis=(1, 2)), width.mean(axis=(1, 2)), score.mean(axis=(1, 2))))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_phase_conformal_parity_and_validation(alpha):
    rng = np.random.default_rng(77)
    n, period, n_clusters = 180, 12, 4
    residuals = rng.uniform(0.0, 5.0, size=(n, 6, 3)).astype(np.float32)
    phases = rng.integers(0, period, size=n, dtype=np.int64)
    clusters = rng.integers(0, n_clusters, size=n, dtype=np.int64)

    fitted = PhaseConformal(alpha, period).fit(residuals, phases, clusters, n_clusters)
    q_global_ref = np.quantile(residuals, split_conformal_q_level(n, alpha), axis=0, method="higher")
    np.testing.assert_array_equal(fitted.global_quantile_, q_global_ref)

    minimum = max(5, int(np.ceil(1 / alpha)))
    for p in range(period):
        mask_p = phases == p
        if mask_p.sum() >= minimum:
            ref_p = np.quantile(residuals[mask_p], split_conformal_q_level(int(mask_p.sum()), alpha), axis=0, method="higher")
            np.testing.assert_array_equal(fitted.phase_quantiles_[p], ref_p)
        else:
            np.testing.assert_array_equal(fitted.phase_quantiles_[p], q_global_ref)
        for c in range(n_clusters):
            mask_pc = mask_p & (clusters == c)
            if mask_pc.sum() >= minimum:
                ref_pc = np.quantile(
                    residuals[mask_pc], split_conformal_q_level(int(mask_pc.sum()), alpha), axis=0, method="higher"
                )
                np.testing.assert_array_equal(fitted.cross_quantiles_[(p, c)], ref_pc)

    test_p = rng.integers(0, period, size=35, dtype=np.int64)
    test_c = rng.integers(0, n_clusters, size=35, dtype=np.int64)
    hw = fitted.half_widths(test_p, test_c)
    expected_hw = np.stack([fitted.cross_quantiles_[(int(p), int(c))] for p, c in zip(test_p, test_c)])
    np.testing.assert_array_equal(hw, expected_hw)

    # Reject negative, out-of-range, and non-integer cluster labels explicitly.
    with pytest.raises(ValueError):
        fitted.half_widths(np.array([0]), np.array([-1]))
    with pytest.raises(ValueError):
        fitted.half_widths(np.array([0]), np.array([n_clusters]))
    with pytest.raises(ValueError):
        fitted.half_widths(np.array([0]), np.array([0.0]))


def test_state_conditional_precomputed_labels_and_lazy_global():
    rng = np.random.default_rng(14)
    states = rng.normal(size=(150, 4)).astype(np.float32)
    residuals = rng.uniform(0.1, 3.0, size=(150, 4, 2)).astype(np.float32)

    ref = StateConditionalConformal(alpha=0.1, n_clusters=3, random_state=42)
    ref.fit_partition(states[:75])
    ref.calibrate(states[75:], residuals[75:])

    opt = StateConditionalConformal(alpha=0.1, n_clusters=3, random_state=42)
    opt.fit_partition(states[:75])
    pre_labels = opt.assign_clusters(states[75:])
    opt.calibrate(states[75:], residuals[75:], precomputed_labels=pre_labels)

    for k in range(ref.kmeans.n_clusters):
        np.testing.assert_array_equal(opt.quantiles[k], ref.quantiles[k])
    assert opt.cluster_sizes_ == ref.cluster_sizes_
    assert opt.cluster_fallbacks_ == ref.cluster_fallbacks_


def test_aci_ordered_scores_and_unchanged_pending_parity():
    rng = np.random.default_rng(21)
    cal = rng.uniform(0.1, 4.0, size=(90, 5, 3)).astype(np.float32)
    test = rng.uniform(0.1, 4.0, size=(40, 5, 3)).astype(np.float32)
    origins = np.arange(0, 80, 2, dtype=np.int64)
    ordered = np.sort(cal, axis=0)

    hw_ref, cap_ref = adaptive_conformal_quantiles(cal, test, origins, horizon=12, alpha=0.1, gamma=0.02)
    hw_opt, cap_opt = adaptive_conformal_quantiles(
        cal, test, origins, horizon=12, alpha=0.1, gamma=0.02, ordered_calibration_scores=ordered
    )
    assert hw_opt.dtype == np.float64
    assert cap_opt == cap_ref
    np.testing.assert_array_equal(hw_opt, hw_ref)


def test_score_bounds_chunked_and_choose_flat_scale_parity():
    rng = np.random.default_rng(33)
    pred = rng.normal(size=(300, 10, 5)).astype(np.float32)
    true = rng.normal(size=(300, 10, 5)).astype(np.float32)

    for w in (
        np.float32(1.25),
        rng.uniform(0.2, 2.0, size=(10, 5)).astype(np.float32),
        rng.uniform(0.2, 2.0, size=(300, 10, 5)).astype(np.float64),
    ):
        po, ph = score_bounds(pred, true, w, 0.1)
        lo, hi = pred - w, pred + w
        expected_po = per_origin_interval_scores(lo, hi, true, 0.1)
        np.testing.assert_array_equal(po, expected_po)
        expected_cov_h = ((true >= lo) & (true <= hi)).mean(axis=(0, 2))
        np.testing.assert_allclose(ph[:, 0], expected_cov_h, rtol=1e-14, atol=1e-14)
        expected_w_h = (hi - lo).mean(axis=(0, 2), dtype=np.float64)
        np.testing.assert_allclose(ph[:, 1], expected_w_h, rtol=1e-13, atol=1e-13)

    cond_res = rng.uniform(0.0, 3.0, size=(150, 10, 5)).astype(np.float32)
    q = rng.uniform(0.5, 2.0, size=(10, 5)).astype(np.float32)
    grid = np.arange(80, 121, 2) / 100
    best = choose_flat_scale(cond_res, q, 0.1, grid)
    # Reference scale-outer loop
    ref_best, ref_loss = None, np.inf
    for scale in grid:
        widths = scale * q
        total = 0.0
        for start in range(0, len(cond_res), 64):
            total += float(np.maximum(cond_res[start:start + 64] - widths, 0).sum(dtype=np.float64))
        loss = 2 * float(widths.mean()) + 2 / 0.1 * total / cond_res.size
        if loss < ref_loss or (loss == ref_loss and (abs(scale - 1), scale) < (abs(ref_best - 1), ref_best)):
            ref_best, ref_loss = float(scale), loss
    assert best == ref_best


def test_fit_methods_hoisted_context_matches_standalone():
    rng = np.random.default_rng(88)
    n, H, C, period, n_clusters, seed, stride = 240, 4, 2, 12, 3, 42, 1
    states = rng.normal(size=(n, 5)).astype(np.float32)
    residuals = rng.uniform(0.05, 3.0, size=(n, H, C)).astype(np.float32)
    phases = rng.integers(0, period, size=n, dtype=np.int64)

    conditioning, paired, full = calibration_selection(n, stride)
    base_cluster = StateConditionalConformal(alpha=0.1, n_clusters=n_clusters, random_state=seed)
    base_cluster.fit_partition(states[conditioning])
    paired_states = np.asarray(states[paired])
    paired_labels = base_cluster.assign_clusters(paired_states)
    paired_residuals = np.asarray(residuals[paired])
    cond_residuals = np.asarray(residuals[conditioning])
    paired_phases = np.asarray(phases[paired])
    ordered_paired = np.sort(paired_residuals, axis=0)
    groups = base_cluster.kmeans.n_clusters
    phase_map = np.arange(period) * groups // period
    coarse_phases = phase_map[paired_phases]
    ctx = {
        "conditioning": conditioning,
        "paired": paired,
        "full": full,
        "base_cluster": base_cluster,
        "paired_states": paired_states,
        "paired_residuals": paired_residuals,
        "cond_residuals": cond_residuals,
        "paired_phases": paired_phases,
        "paired_labels": paired_labels,
        "ordered_paired": ordered_paired,
        "phase_map": phase_map,
        "coarse_phases": coarse_phases,
        "phase_groups": _group_indices(paired_phases, period),
        "cross_groups": _group_indices(paired_phases * groups + paired_labels, period * groups),
        "coarse_groups": _group_indices(coarse_phases, groups),
        "coarse_cross_groups": _group_indices(coarse_phases * groups + paired_labels, groups * groups),
    }

    test_states = rng.normal(size=(30, 5)).astype(np.float32)
    test_phases = rng.integers(0, period, size=30, dtype=np.int64)
    test_errors = rng.uniform(0.05, 3.0, size=(30, H, C)).astype(np.float32)
    test_origins = np.arange(30, dtype=np.int64)

    for alpha in (0.05, 0.1, 0.2):
        ref = fit_methods(residuals, states, phases, alpha, n_clusters, seed, stride, period)
        opt = fit_methods(residuals, states, phases, alpha, n_clusters, seed, stride, period, _context=ctx)
        assert opt["flat_scale"] == ref["flat_scale"]
        ref_labels = ref["cluster"].assign_clusters(test_states)
        opt_labels = opt["cluster"].assign_clusters(test_states)
        np.testing.assert_array_equal(opt_labels, ref_labels)
        for method in METHODS:
            w_ref, c_ref = method_widths(method, ref, test_phases, ref_labels, residuals, test_errors,
                                         test_origins, H, alpha, 0.005)
            w_opt, c_opt = method_widths(method, opt, test_phases, opt_labels, residuals, test_errors,
                                         test_origins, H, alpha, 0.005, ordered_paired_residuals=ordered_paired)
            assert c_opt == c_ref
            np.testing.assert_array_equal(w_opt, w_ref)


def test_cached_sha256_and_first_target_phases_fastpath(tmp_path):
    target = tmp_path / "sample.bin"
    target.write_bytes(b"abc123")
    cache = {}
    d1 = cached_sha256(target, cache)
    d2 = cached_sha256(target, cache)
    assert d1 == d2
    assert len(cache) == 1
    target.write_bytes(b"changed_bytes")
    d3 = cached_sha256(target, cache)
    assert d3 != d1

    root_path = Path(__file__).resolve().parents[1] / "data" / "ETT"
    assert (root_path / "ETTh2.csv").is_file()
    for flag in ("cal", "test"):
        ds = Dataset_ETT_hour(root_path=str(root_path), flag=flag, size=[96, 48, 96],
                              features="M", data_path="ETTh2.csv", include_marks=False)
        origins = np.arange(0, len(ds), 10, dtype=np.int64)
        cfg = {"root_path": str(root_path), "data_path": "ETTh2.csv", "data": "ETTh2"}
        fast = first_target_phases(ds, cfg, flag, origins, 24)
        dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root_path / "ETTh2.csv", usecols=["date"])["date"]))
        borders, _ = ds._get_borders(pd.DataFrame(index=np.arange(len(dates))))
        split_idx = ds._resolve_split_index(len(borders))
        slow = phase_from_timestamps(dates[borders[split_idx] + ds.seq_len + origins], 24)
        np.testing.assert_array_equal(fast, slow)


def test_prepare_cache_reuses_cissn_encoder_cache_and_hardlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("CISSN_SKIP_DATA_VERIFY", "1")
    # Create tiny synthetic CSV dataset
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dates = pd.date_range("2020-01-01", periods=300, freq="1h")
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d %H:%M:%S"),
                       "f0": np.linspace(0, 1, 300), "OT": np.sin(np.arange(300) / 5.0)})
    csv_path = data_dir / "tiny.csv"
    df.to_csv(csv_path, index=False)

    results_root = tmp_path / "results"
    ckpt_root = tmp_path / "checkpoints"
    out_root = tmp_path / "out"
    cissn_run = results_root / "CISSN_tiny"
    dlinear_run = results_root / "BASELINE_dlinear_tiny"
    for r in (cissn_run, dlinear_run):
        r.mkdir(parents=True)
        (ckpt_root / r.name).mkdir(parents=True)

    base_cfg = {
        "data": "weather",
        "root_path": str(data_dir),
        "data_path": "tiny.csv",
        "seq_len": 16,
        "label_len": 8,
        "pred_len": 8,
        "features": "M",
        "target": "OT",
        "cal_fraction": 0.2,
        "enc_in": 2,
        "c_out": 2,
        "state_dim": 5,
        "d_model": 8,
        "dropout": 0.0,
        "batch_size": 16,
        "seed": 42,
        "revin": True,
        "architecture": "legacy",
    }
    dlinear_cfg = {**base_cfg, "model": "dlinear", "architecture": "baseline", "kernel_size": 5}
    (cissn_run / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    (dlinear_run / "config.json").write_text(json.dumps(dlinear_cfg), encoding="utf-8")

    # Save valid initialized weights for CISSN and DLinear + RevIN
    from experiments.run_benchmark import Experiment
    from experiments.run_baseline import build_single_model
    from cissn.models.revin import RevIN

    exp = Experiment(SimpleNamespace(**{**base_cfg, "require_gpu": False, "no_progress": True}))
    torch.save(exp.model.state_dict(), ckpt_root / cissn_run.name / "checkpoint.pth")
    torch.save(exp.head.state_dict(), ckpt_root / cissn_run.name / "checkpoint_head.pth")
    torch.save(exp.revin.state_dict(), ckpt_root / cissn_run.name / "checkpoint_revin.pth")

    pt_model = build_single_model(SimpleNamespace(**dlinear_cfg))
    pt_revin = RevIN(dlinear_cfg["enc_in"])
    torch.save(pt_model.state_dict(), ckpt_root / dlinear_run.name / "checkpoint.pth")
    torch.save(pt_revin.state_dict(), ckpt_root / dlinear_run.name / "checkpoint_revin.pth")

    settings = {
        "results_root": str(results_root),
        "checkpoints_root": str(ckpt_root),
        "output_root": str(out_root),
        "test_strides": {"weather": 1},
        "batch_size": 16,
    }
    sha_cache = {}
    c_cache = prepare_cache(cissn_run, base_cfg, "cissn", cissn_run, settings, sha_cache=sha_cache)
    d_cache = prepare_cache(dlinear_run, dlinear_cfg, "dlinear", cissn_run, settings, sha_cache=sha_cache)

    for fname in SHARED_CACHE_FILES:
        np.testing.assert_array_equal(np.load(c_cache / fname), np.load(d_cache / fname))
        assert os.path.samefile(c_cache / fname, d_cache / fname)

    assert (d_cache / "cal_residuals.npy").is_file()
    assert (d_cache / "test_residuals.npy").is_file()
    assert (d_cache / "test_pred.npy").is_file()


def test_summarize_block_longer_than_series_guard(tmp_path):
    root = tmp_path
    (root / "cache" / "run").mkdir(parents=True)
    (root / "scores" / "run").mkdir(parents=True)
    for name, values in (("test_origins", np.arange(10)), ("test_phases", np.arange(10) % 2),
                         ("test_true", np.zeros((10, 8, 1)))):
        np.save(root / "cache" / "run" / f"{name}.npy", values)
    rows = []
    for i, method in enumerate(METHODS):
        np.save(root / "scores" / "run" / f"{method}_alpha0.1.npy", np.tile([0.9, 1.0, 2.0 + i], (10, 1)))
        rows.append(dict(run="run", dataset="ETTh2", horizon=8, model="cissn", alpha=0.1,
                         method=method, mae=0.5, mse=0.4))
    summarize(rows, {"output_root": str(root), "test_strides": {"ETTh2": 1},
                     "bootstrap": {"multipliers": [1, 2], "n_boot": 20, "seed": 0, "confidence": 0.95}})
    uncertainty = pd.read_csv(root / "uncertainty.csv")
    m2 = uncertainty[uncertainty.block_multiplier == 2]
    assert (m2["status"] == "block_longer_than_series").all()
    assert not ((uncertainty.block_multiplier == 2) & (uncertainty.kind == "ratio_of_means")).any()
