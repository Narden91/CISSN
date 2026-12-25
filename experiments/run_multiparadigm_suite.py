"""Multi-paradigm localized CP benchmark (Suite A), RevIN mechanistic ablation (Suite B),
and ACI clipping / step-size sensitivity (Suite C) on frozen checkpoints.

Usage:
    python -m experiments.run_multiparadigm_suite --suite all
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import normalized_mutual_info_score
from torch.utils.data import DataLoader, Subset

from cissn.baselines.flat_conformal import FlatConformal
from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.localized import (
    CalSelectConformal,
    EmbeddingKMeansConformal,
    EmbeddingLocalizedConformal,
    FullCalendarConformal,
    HopCPTLocalizedConformal,
    PatchTSTEmbeddingExtractor,
    PhaseNormalizedConformal,
    PhaseScaledConformal,
    ReservoirLocalizedConformal,
    RevINStatsConformal,
    UntrainedKMeansConformal,
    extract_revin_stats,
)
from cissn.conformal.phase import PhaseConformal
from cissn.conformal.state_conditional import StateConditionalConformal, StateScaledConformal
from cissn.data.data_loader import get_data_loader
from cissn.data.registry import get_dataset_spec
from cissn.evaluation.inference import _prefix_block_means
from cissn.evaluation.metrics import mean_squared_error
from cissn.models.revin import RevIN
from cissn.utils import select_device
from experiments.run_baseline import build_single_model, load_revin_checkpoint, load_single_checkpoint
from experiments.run_benchmark import Experiment, environment_snapshot, set_random_seed
from experiments.run_paper_suite import (
    METRICS,
    _conditional_residual_info,
    _group_indices,
    assert_aligned,
    calendar_diagnostic,
    calibration_selection,
    first_target_phases,
    reproduction_report,
    score_bounds,
    write_json,
)

ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)
SEEDS: tuple[int, ...] = (42, 123, 456)
RESERVOIR_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
ACI_ETAS: tuple[float, ...] = (0.002, 0.005, 0.01)
BOOT_N: int = 5000
BOOT_SEED: int = 0
BOOT_CONFIDENCE: float = 0.95
BOOT_MULTIPLIERS: tuple[int, ...] = (1, 2, 4)
DEFAULT_TEST_STRIDES: dict[str, int] = {
    "solar": 25,
    "weather": 1,
    "ETTh2": 1,
    "exchange_rate": 1,
    "ETTh1": 1,
}

SUITE_A_OUT = Path("results/tmlr_extension_20261224/multiparadigm")
SUITE_B_OUT = Path("results/tmlr_extension_20261224/mechanistic")
PUB_RESULTS_ROOT = Path("results/publication")
PUB_CKPT_ROOT = Path("checkpoints/publication")
SEL_CKPT_ROOT = Path("checkpoints/selection")
FOLLOWUP_SCORES_ROOT = Path("results/paper_strengthening_followup/scores")
CLUSTER_SUMMARY_CSV = Path("results/paper_cluster_20261128_fixed/summary.csv")


def discover_suite_a_runs(
    datasets: Optional[Sequence[str]] = None,
    include_etth1_diag: bool = True,
) -> list[dict[str, Any]]:
    """Discover the exact frozen publication checkpoints for Suite A."""
    target_specs: list[tuple[str, int, str, str]] = [
        ("solar", 96, "patchtst", "multiparadigm_frozen"),
        ("solar", 336, "patchtst", "multiparadigm_frozen"),
        ("solar", 96, "dlinear", "multiparadigm_frozen"),
        ("solar", 336, "dlinear", "multiparadigm_frozen"),
        ("weather", 96, "cissn", "multiparadigm_frozen"),
        ("weather", 336, "cissn", "multiparadigm_frozen"),
        ("ETTh2", 96, "cissn", "multiparadigm_frozen"),
        ("ETTh2", 336, "cissn", "multiparadigm_frozen"),
        ("exchange_rate", 96, "cissn", "multiparadigm_frozen"),
        ("exchange_rate", 336, "cissn", "multiparadigm_frozen"),
    ]
    if include_etth1_diag:
        target_specs.append(("ETTh1", 336, "cissn", "development_diagnostic"))

    allowed_ds = set(datasets) if datasets is not None else None
    wanted = {
        (ds, h, mdl): role
        for ds, h, mdl, role in target_specs
        if allowed_ds is None or ds in allowed_ds
    }

    found: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for cfg_path in sorted(PUB_RESULTS_ROOT.glob("*/config.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not cfg.get("revin"):
            continue
        ds = cfg.get("data")
        h = int(cfg.get("pred_len", -1))
        seed = int(cfg.get("seed", -1))
        model = "cissn" if cfg.get("architecture") == "legacy" else cfg.get("model")
        if (ds, h, model) not in wanted or seed not in SEEDS:
            continue
        run_name = cfg_path.parent.name
        ckpt_dir = PUB_CKPT_ROOT / run_name
        req = [ckpt_dir / "checkpoint.pth", ckpt_dir / "checkpoint_revin.pth"]
        if model == "cissn":
            req.append(ckpt_dir / "checkpoint_head.pth")
        if not all(p.is_file() for p in req):
            continue
        key = (ds, h, model, seed)
        if key in found:
            raise RuntimeError(f"Duplicate frozen publication checkpoint for {key}: {run_name}")
        found[key] = {
            "run": run_name,
            "dataset": ds,
            "horizon": h,
            "model": model,
            "seed": seed,
            "evidence_role": wanted[(ds, h, model)],
            "config": cfg,
            "ckpt_dir": ckpt_dir,
            "test_stride": DEFAULT_TEST_STRIDES[ds],
        }

    expected_count = len(wanted) * len(SEEDS)
    if len(found) != expected_count:
        missing = [
            (ds, h, mdl, s)
            for (ds, h, mdl) in sorted(wanted)
            for s in SEEDS
            if (ds, h, mdl, s) not in found
        ]
        raise FileNotFoundError(
            f"Expected {expected_count} frozen Suite A checkpoints; found {len(found)}. Missing: {missing}"
        )
    return [found[k] for k in sorted(found)]


def discover_suite_b_runs() -> list[dict[str, Any]]:
    """Discover the 12 saved RevIN vs no-RevIN CISSN checkpoints in checkpoints/selection/."""
    runs: list[dict[str, Any]] = []
    for ds in ("weather", "ETTh2"):
        for arm, tag, expect_revin in (("revin", "fullrevin_", True), ("no_revin", "", False)):
            for seed in SEEDS:
                run_name = f"CISSN_{ds}_M_sl96_pl336_sd5_dm64_{tag}lc1_lt0p5_a0p1_per_feature_seed{seed}"
                ckpt_dir = SEL_CKPT_ROOT / run_name
                cfg_path = ckpt_dir / "config.json"
                if not cfg_path.is_file():
                    raise FileNotFoundError(f"Missing selection checkpoint config: {cfg_path}")
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if bool(cfg.get("revin", False)) != expect_revin:
                    raise ValueError(
                        f"Selection checkpoint {run_name} has revin={cfg.get('revin')}, expected {expect_revin}."
                    )
                req = [ckpt_dir / "checkpoint.pth", ckpt_dir / "checkpoint_head.pth"]
                if expect_revin:
                    req.append(ckpt_dir / "checkpoint_revin.pth")
                missing = [str(p) for p in req if not p.is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing selection weights: {missing}")
                runs.append(
                    {
                        "run": run_name,
                        "dataset": ds,
                        "horizon": 336,
                        "model": f"cissn_{arm}",
                        "revin_arm": arm,
                        "seed": seed,
                        "evidence_role": "mechanistic_ablation",
                        "config": cfg,
                        "ckpt_dir": ckpt_dir,
                        "test_stride": DEFAULT_TEST_STRIDES[ds],
                    }
                )
    return runs


def extract_checkpoint_arrays(
    run_info: dict[str, Any],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Run deterministic eval forward pass on cal (stride 1) and test (configured stride)."""
    cfg = run_info["config"]
    model_type = "cissn" if run_info["model"].startswith("cissn") else run_info["model"]
    ckpt_dir = Path(run_info["ckpt_dir"])
    test_stride = int(run_info["test_stride"])
    inf_bs = min(batch_size, int(cfg.get("batch_size", batch_size)))
    period = int(get_dataset_spec(cfg["data"])["seasonal_period"])
    f_dim = -1 if cfg.get("features", "M") == "MS" else 0
    pred_len = int(cfg["pred_len"])

    set_random_seed(int(cfg["seed"]), strict=True)
    args = Namespace(
        **{
            **cfg,
            "batch_size": inf_bs,
            "num_workers": 0,
            "no_progress": True,
            "evidence_role": "descriptive",
            "require_gpu": False,
        }
    )

    out: dict[str, np.ndarray] = {}
    if model_type == "cissn":
        exp = Experiment(args)
        exp._load_checkpoint(ckpt_dir)
        exp._set_train_mode(False)
        for flag in ("cal", "test"):
            dataset, _ = exp._get_data(flag)
            origins = np.arange(0, len(dataset), 1 if flag == "cal" else test_stride, dtype=np.int64)
            loader = DataLoader(
                Subset(dataset, origins.tolist()), batch_size=inf_bs, shuffle=False, num_workers=0
            )
            out[f"{flag}_origins"] = origins
            out[f"{flag}_phases"] = first_target_phases(dataset, cfg, flag, origins, period)
            xs, states_list, res_list, preds_list, trues_list = [], [], [], [], []
            with torch.no_grad():
                for bx, by, _, _ in loader:
                    xs.append(bx.numpy().astype(np.float32, copy=False))
                    state, pred, target = exp._forward_and_slice(bx, by)
                    states_list.append(state.detach().cpu().numpy().astype(np.float32, copy=False))
                    res_list.append((pred - target).abs().detach().cpu().numpy().astype(np.float32, copy=False))
                    if flag == "test":
                        preds_list.append(pred.detach().cpu().numpy().astype(np.float32, copy=False))
                        trues_list.append(target.detach().cpu().numpy().astype(np.float32, copy=False))
            out[f"{flag}_lookbacks"] = np.concatenate(xs, axis=0)
            out[f"{flag}_states"] = np.concatenate(states_list, axis=0)
            out[f"{flag}_residuals"] = np.concatenate(res_list, axis=0)
            if flag == "test":
                out["test_pred"] = np.concatenate(preds_list, axis=0)
                out["test_true"] = np.concatenate(trues_list, axis=0)
        del exp
    else:
        point_args = Namespace(**cfg)
        point_model = build_single_model(point_args).to(device)
        point_revin = RevIN(int(cfg["enc_in"])).to(device) if cfg.get("revin") else None
        load_single_checkpoint(ckpt_dir, point_model, device)
        load_revin_checkpoint(point_revin, ckpt_dir, device)
        point_model.eval()
        if point_revin is not None:
            point_revin.eval()
        extractor = PatchTSTEmbeddingExtractor(pool="channel_mean_flat") if model_type == "patchtst" else None

        for flag in ("cal", "test"):
            dataset, _ = get_data_loader(args, flag)
            origins = np.arange(0, len(dataset), 1 if flag == "cal" else test_stride, dtype=np.int64)
            loader = DataLoader(
                Subset(dataset, origins.tolist()), batch_size=inf_bs, shuffle=False, num_workers=0
            )
            out[f"{flag}_origins"] = origins
            out[f"{flag}_phases"] = first_target_phases(dataset, cfg, flag, origins, period)
            xs, emb_list, res_list, preds_list, trues_list = [], [], [], [], []
            with torch.no_grad():
                for bx, by, _, _ in loader:
                    xs.append(bx.numpy().astype(np.float32, copy=False))
                    bx_dev = bx.to(device, dtype=torch.float32, non_blocking=True)
                    by_dev = by.to(device, dtype=torch.float32, non_blocking=True)
                    target = by_dev[:, -pred_len:, f_dim:]
                    if extractor is not None:
                        pred, emb = extractor.forward_with_embeddings(point_model, bx_dev, revin=point_revin)
                        emb_list.append(emb.detach().cpu().numpy().astype(np.float32, copy=False))
                    else:
                        x_in = point_revin(bx_dev, "norm") if point_revin is not None else bx_dev
                        pred = point_model(x_in)
                        if point_revin is not None:
                            pred = point_revin(pred, "denorm")
                    pred = pred[:, -pred_len:, f_dim:]
                    res_list.append((pred - target).abs().detach().cpu().numpy().astype(np.float32, copy=False))
                    if flag == "test":
                        preds_list.append(pred.detach().cpu().numpy().astype(np.float32, copy=False))
                        trues_list.append(target.detach().cpu().numpy().astype(np.float32, copy=False))
            out[f"{flag}_lookbacks"] = np.concatenate(xs, axis=0)
            out[f"{flag}_residuals"] = np.concatenate(res_list, axis=0)
            if emb_list:
                out[f"{flag}_embeddings"] = np.concatenate(emb_list, axis=0)
            if flag == "test":
                out["test_pred"] = np.concatenate(preds_list, axis=0)
                out["test_true"] = np.concatenate(trues_list, axis=0)
        del point_model, point_revin

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _residual_nmi_diagnostics(
    cluster_labels: np.ndarray,
    cal_paired_res: np.ndarray,
    test_res: np.ndarray,
    test_phases: np.ndarray,
    coarse_test_phases: np.ndarray,
) -> dict[str, float]:
    """Compute step-aligned, origin-mean, and phase-conditional NMI/AMI metrics."""
    cal_scale = cal_paired_res.mean(axis=(1, 2))
    edges = np.quantile(cal_scale, [1.0 / 3.0, 2.0 / 3.0])
    test_scale = test_res.mean(axis=(1, 2))
    origin_mean_nmi = float(normalized_mutual_info_score(cluster_labels, np.digitize(test_scale, edges)))

    cal_step = cal_paired_res.mean(axis=2)
    test_step = test_res.mean(axis=2)
    h1_edges = np.quantile(cal_step[:, 0], [1.0 / 3.0, 2.0 / 3.0])
    test_h1_bins = np.digitize(test_step[:, 0], h1_edges)
    first_step_nmi = float(normalized_mutual_info_score(cluster_labels, test_h1_bins))

    step_nmis = []
    for h_idx in range(cal_step.shape[1]):
        eh = np.quantile(cal_step[:, h_idx], [1.0 / 3.0, 2.0 / 3.0])
        step_nmis.append(float(normalized_mutual_info_score(cluster_labels, np.digitize(test_step[:, h_idx], eh))))
    mean_step_nmi = float(np.mean(step_nmis))

    cond_coarse = _conditional_residual_info(cluster_labels, test_h1_bins, coarse_test_phases)
    cond_phase = _conditional_residual_info(cluster_labels, test_h1_bins, test_phases)
    return {
        "phase_nmi": float(normalized_mutual_info_score(cluster_labels, test_phases)),
        "coarse_phase_nmi": float(normalized_mutual_info_score(cluster_labels, coarse_test_phases)),
        "origin_mean_resid_nmi": origin_mean_nmi,
        "first_step_resid_nmi": first_step_nmi,
        "mean_step_resid_nmi": mean_step_nmi,
        "cond_coarse_phase_resid_mi_norm": cond_coarse["cond_mi_norm"],
        "cond_coarse_phase_resid_ami": cond_coarse["cond_ami"],
        "cond_phase_resid_mi_norm": cond_phase["cond_mi_norm"],
        "cond_phase_resid_ami": cond_phase["cond_ami"],
    }


def _check_widths_valid(method: str, widths: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    arr = np.broadcast_to(widths, target_shape)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite half-widths produced by {method}.")
    if np.any(arr < 0.0):
        raise ValueError(f"Negative half-widths produced by {method}.")
    return arr


def _split_quantiles_multi_alpha(
    arr: np.ndarray,
    alphas: Sequence[float],
    *,
    use_gpu: bool,
    device: torch.device,
) -> dict[float, np.ndarray]:
    """Compute exact split-conformal quantiles across multiple alphas in one sort pass."""
    n = arr.shape[0]
    cell_shape = arr.shape[1:]
    n_cells = int(math.prod(cell_shape))
    idxs = {float(a): min(max(int(math.ceil((n + 1) * (1.0 - float(a)))), 1), n) - 1 for a in alphas}
    if use_gpu and torch.cuda.is_available() and n * n_cells >= 2_000_000:
        out: dict[float, np.ndarray] = {float(a): np.empty(n_cells, dtype=np.float64) for a in alphas}
        a2d = arr.reshape(n, n_cells)
        mc_size = min(n_cells, max(256, 16_000_000 // max(n, 1)))
        with torch.no_grad():
            for m0 in range(0, n_cells, mc_size):
                m1 = min(n_cells, m0 + mc_size)
                t_col = torch.as_tensor(np.ascontiguousarray(a2d[:, m0:m1]), device=device)
                srt, _ = torch.sort(t_col, dim=0)
                for a, idx in idxs.items():
                    out[a][m0:m1] = srt[idx].to(torch.float64).cpu().numpy()
                del t_col, srt
        return {a: v.reshape(cell_shape) for a, v in out.items()}
    srt_cpu = np.sort(arr, axis=0)
    return {a: np.array(srt_cpu[idx], dtype=np.float64, copy=True) for a, idx in idxs.items()}


def _fast_winkler_from_residuals(
    residuals: np.ndarray,
    half_widths: np.ndarray,
    alpha: float,
    *,
    use_gpu: bool,
    device: torch.device,
) -> float:
    """Exact float64 mean Winkler loss from absolute residuals and symmetric half-widths."""
    hw_bc = np.broadcast_to(half_widths, residuals.shape)
    inv_alpha2 = 2.0 / float(alpha)
    n_obs = residuals.shape[0]
    cells = int(math.prod(residuals.shape[1:]))
    if use_gpu and torch.cuda.is_available() and n_obs * cells >= 2_000_000:
        chunk = max(16, min(256, 2_000_000 // max(cells, 1)))
        total = 0.0
        with torch.no_grad():
            for start in range(0, n_obs, chunk):
                stop = min(start + chunk, n_obs)
                r = torch.as_tensor(np.ascontiguousarray(residuals[start:stop]), dtype=torch.float64, device=device)
                w = torch.as_tensor(np.ascontiguousarray(hw_bc[start:stop]), dtype=torch.float64, device=device)
                excess = torch.clamp(r - w, min=0.0)
                total += float((2.0 * w + inv_alpha2 * excess).sum().item())
        return total / float(residuals.size)
    total = 0.0
    for start in range(0, n_obs, 128):
        stop = min(start + 128, n_obs)
        r = residuals[start:stop]
        w = hw_bc[start:stop]
        total += float((2.0 * w + inv_alpha2 * np.maximum(r - w, 0.0)).sum(dtype=np.float64))
    return total / float(residuals.size)


def _fast_score_bounds(
    pred: np.ndarray,
    true: np.ndarray,
    widths: np.ndarray,
    alpha: float,
    *,
    method: str,
    use_gpu: bool,
    device: torch.device,
    pred_gpu: Optional[torch.Tensor] = None,
    true_gpu: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Validate finite non-negative widths and compute exact float64 per-origin (cov, width, winkler)."""
    w_bc = np.broadcast_to(widths, pred.shape)
    if not (use_gpu and pred_gpu is not None and true_gpu is not None):
        _check_widths_valid(method, widths, pred.shape)
        po, _ = score_bounds(pred, true, w_bc, alpha)
        return po

    t_len = pred.shape[0]
    per_origin = np.empty((t_len, 3), dtype=np.float64)
    inv_alpha2 = 2.0 / float(alpha)
    # Chunk origins so float64 working memory stays ~100 MB on GPU.
    cells_per_origin = int(math.prod(pred.shape[1:]))
    chunk = max(16, min(256, 2_000_000 // max(cells_per_origin, 1)))
    with torch.no_grad():
        for start in range(0, t_len, chunk):
            stop = min(start + chunk, t_len)
            w = torch.as_tensor(np.ascontiguousarray(w_bc[start:stop]), dtype=torch.float64, device=device)
            if not bool(torch.isfinite(w).all()):
                raise ValueError(f"Non-finite half-widths produced by {method}.")
            if bool((w < 0.0).any()):
                raise ValueError(f"Negative half-widths produced by {method}.")
            p = pred_gpu[start:stop].to(torch.float64)
            t = true_gpu[start:stop].to(torch.float64)
            lo = p - w
            hi = p + w
            width = hi - lo
            cov = (t >= lo) & (t <= hi)
            score = width + inv_alpha2 * (torch.clamp(lo - t, min=0.0) + torch.clamp(t - hi, min=0.0))
            per_origin[start:stop, 0] = cov.to(torch.float64).mean(dim=(1, 2)).cpu().numpy()
            per_origin[start:stop, 1] = width.mean(dim=(1, 2)).cpu().numpy()
            per_origin[start:stop, 2] = score.mean(dim=(1, 2)).cpu().numpy()
    return per_origin


def evaluate_run(
    run_info: dict[str, Any],
    arrays: dict[str, np.ndarray],
    out_root: Path,
    *,
    use_gpu: bool,
    device: torch.device,
    run_localized: bool = True,
    run_aci_sensitivity: bool = False,
    verify_v3_repro: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Fit and score all conformal calibrators for one frozen checkpoint."""
    cfg = run_info["config"]
    ds = run_info["dataset"]
    horizon = int(run_info["horizon"])
    model = run_info["model"]
    seed = int(run_info["seed"])
    run_name = run_info["run"]
    revin_flag = bool(cfg.get("revin", True))
    cal_stride = int(cfg.get("calibration_stride", 1))
    n_clusters = int(cfg.get("n_clusters", 5))
    period = int(get_dataset_spec(ds)["seasonal_period"])

    cal_res = arrays["cal_residuals"]
    cal_phases = arrays["cal_phases"]
    cal_x = arrays["cal_lookbacks"]
    test_x = arrays["test_lookbacks"]
    test_phases = arrays["test_phases"]
    test_origins = arrays["test_origins"]
    test_pred = arrays["test_pred"]
    test_true = arrays["test_true"]
    test_errors = np.abs(test_pred - test_true)
    target_shape = test_errors.shape
    pred_gpu = torch.as_tensor(test_pred, dtype=torch.float32, device=device) if (use_gpu and torch.cuda.is_available()) else None
    true_gpu = torch.as_tensor(test_true, dtype=torch.float32, device=device) if (use_gpu and torch.cuda.is_available()) else None

    def _score(method_name: str, hw_arr: np.ndarray, a_val: float) -> np.ndarray:
        return _fast_score_bounds(
            test_pred, test_true, hw_arr, a_val,
            method=method_name, use_gpu=use_gpu, device=device,
            pred_gpu=pred_gpu, true_gpu=true_gpu,
        )

    conditioning, paired, full = calibration_selection(len(cal_res), cal_stride)
    # Keep large residual tensors in float32 (exact model output dtype) to bound RAM on Solar H=336.
    r_fit = np.asarray(cal_res[conditioning], dtype=np.float32)
    r_q = np.asarray(cal_res[paired], dtype=np.float32)
    r_full = cal_res if len(full) == len(cal_res) else np.asarray(cal_res[full], dtype=np.float32)
    p_fit = np.asarray(cal_phases[conditioning], dtype=np.int64)
    p_q = np.asarray(cal_phases[paired], dtype=np.int64)
    p_full = np.asarray(cal_phases[full], dtype=np.int64)
    x_fit = cal_x[conditioning]
    x_q = cal_x[paired]

    mae_val = float(np.sum(test_errors, dtype=np.float64) / test_errors.size)
    mse_val = float(mean_squared_error(test_true, test_pred))

    # Pre-sort D_q residuals once for Flat, ACI, and all weighted-quantile methods.
    n_q = r_q.shape[0]
    n_cells = int(math.prod(r_q.shape[1:]))
    r_q_2d = r_q.reshape(n_q, n_cells)
    shared_gpu_cache: dict[str, Any] = {}
    shared_fit_mem_cache: dict[str, Any] = {}
    if use_gpu and torch.cuda.is_available():
        r_gpu = torch.as_tensor(r_q_2d, dtype=torch.float32, device=device)
        ord_gpu = torch.argsort(r_gpu, dim=0)
        srt_gpu = torch.gather(r_gpu, 0, ord_gpu)
        shared_gpu_cache["order_tm"] = ord_gpu.T.to(torch.int32).contiguous()
        shared_gpu_cache["sorted_tm"] = srt_gpu.T.contiguous()
        order_q = None
        sorted_q = srt_gpu.cpu().numpy()
        del r_gpu, ord_gpu, srt_gpu
    else:
        order_q = np.argsort(r_q_2d, axis=0).astype(np.int32, copy=False)
        sorted_q = np.take_along_axis(r_q_2d, order_q, axis=0)
    ordered_paired_3d = sorted_q.reshape(r_q.shape)

    # Causal RevIN input statistics (4-D, zero target leakage).
    u_cal = extract_revin_stats(cal_x)
    u_fit, u_q = u_cal[conditioning], u_cal[paired]
    u_test = extract_revin_stats(test_x)

    has_cissn_state = "cal_states" in arrays
    has_patchtst_emb = "cal_embeddings" in arrays

    # Fit shared alpha-independent partitions / scales strictly on D_fit.
    revin_km = RevINStatsConformal(alpha=0.1, mode="kmeans", n_clusters=n_clusters, random_state=seed)
    revin_km.fit(u_fit)
    revin_sc = RevINStatsConformal(alpha=0.1, mode="scaled", ridge=1e-3, sigma_floor=1e-3)
    revin_sc.fit(u_fit, r_fit)

    phase_sc = PhaseScaledConformal(alpha=0.1, period=period, ridge=1e-3, sigma_floor=1e-3)
    phase_sc.fit_scale(r_fit, p_fit)

    pnorm_flat = PhaseNormalizedConformal(alpha=0.1, period=period, mode="flat")
    pnorm_flat.fit_scale(r_fit, p_fit)

    pnorm_revin = PhaseNormalizedConformal(alpha=0.1, period=period, mode="revin")
    pnorm_revin.fit_scale(r_fit, p_fit, fit_aux=u_fit)

    pnorm_aci = PhaseNormalizedConformal(
        alpha=0.1, period=period, mode="aci", aci_eta=0.005, aci_clip_alpha=True
    )
    pnorm_aci.fit_scale(r_fit, p_fit)

    # Learned state / embedding models (strictly D_fit).
    base_state_cluster: Optional[StateConditionalConformal] = None
    state_scaled_model: Optional[StateScaledConformal] = None
    pnorm_state: Optional[PhaseNormalizedConformal] = None
    ptst_km: Optional[EmbeddingKMeansConformal] = None
    ptst_pca5_var_sum: Optional[float] = None
    z_fit = z_q = z_test = None

    if has_cissn_state:
        s_cal = arrays["cal_states"]
        z_fit = np.asarray(s_cal[conditioning], dtype=np.float64)
        z_q = np.asarray(s_cal[paired], dtype=np.float64)
        z_test = np.asarray(arrays["test_states"], dtype=np.float64)
        base_state_cluster = StateConditionalConformal(
            alpha=0.1, n_clusters=n_clusters, random_state=seed
        )
        base_state_cluster.fit_partition(z_fit)
        state_scaled_model = StateScaledConformal(
            alpha=0.1, ridge=1e-3, sigma_floor=1e-3, scale_geometry="per_cell"
        )
        state_scaled_model.fit_scale(z_fit, r_fit)
        pnorm_state = PhaseNormalizedConformal(alpha=0.1, period=period, mode="state")
        pnorm_state.fit_scale(r_fit, p_fit, fit_aux=z_fit)
    elif has_patchtst_emb:
        e_cal = arrays["cal_embeddings"]
        e_fit = np.asarray(e_cal[conditioning], dtype=np.float64)
        e_q = np.asarray(e_cal[paired], dtype=np.float64)
        e_test = np.asarray(arrays["test_embeddings"], dtype=np.float64)
        ptst_km = EmbeddingKMeansConformal(
            alpha=0.1, n_clusters=n_clusters, pca_dim=5, random_state=seed
        )
        ptst_km.fit_partition(e_fit)
        if ptst_km.projector_.explained_variance_ratio_ is not None:
            ptst_pca5_var_sum = float(np.sum(ptst_km.projector_.explained_variance_ratio_))
        # Reuse the exact D_fit-only top-5 PCA projection for continuous state scaling & phase_norm_state.
        z_fit = ptst_km.project(e_fit)
        z_q = ptst_km.project(e_q)
        z_test = ptst_km.project(e_test)
        state_scaled_model = StateScaledConformal(
            alpha=0.1, ridge=1e-3, sigma_floor=1e-3, scale_geometry="per_cell"
        )
        state_scaled_model.fit_scale(z_fit, r_fit)
        pnorm_state = PhaseNormalizedConformal(alpha=0.1, period=period, mode="state")
        pnorm_state.fit_scale(r_fit, p_fit, fit_aux=z_fit)

    # Pre-compute localized weighted-CP predictions across all alphas in grouped GPU passes.
    hopcpt_widths_by_alpha: dict[float, np.ndarray] = {}
    hopcpt_betas: dict[float, float] = {}
    hopcpt_neff: dict[float, dict[str, float]] = {}

    rescp_per_origin_by_alpha: dict[float, np.ndarray] = {}
    rescp_betas_a01: list[float] = []
    rescp_neff_a01: list[float] = []
    rescp_winkler_spread_a01: list[float] = []

    ptst_kern_widths_by_alpha: dict[float, np.ndarray] = {}
    ptst_kern_betas: dict[float, float] = {}
    ptst_kern_neff: dict[float, dict[str, float]] = {}

    if run_localized:
        hop = HopCPTLocalizedConformal(alpha=0.1, use_gpu=use_gpu, gpu_device=device)
        hopcpt_betas = hop.fit_betas_multi_alpha(
            x_fit, r_fit, ALPHAS, precomputed_fit_mem_cache=shared_fit_mem_cache if use_gpu else None
        )
        hop.calibrate(
            x_q, r_q, precomputed_order=order_q, precomputed_sorted=sorted_q, gpu_cache=shared_gpu_cache
        )
        hopcpt_widths_by_alpha, hopcpt_neff = hop.half_widths_for_alpha_betas(test_x, hopcpt_betas)
        del hop

        # ResCP averaged across 5 fixed untrained reservoir seeds 0..4 (zero test selection).
        rescp_accum = {a: np.zeros((len(test_origins), 3), dtype=np.float64) for a in ALPHAS}
        for r_seed in RESERVOIR_SEEDS:
            rcp = ReservoirLocalizedConformal(
                alpha=0.1,
                reservoir_dim=32,
                spectral_radius=0.9,
                seed=r_seed,
                use_gpu=use_gpu,
                gpu_device=device,
            )
            r_betas = rcp.fit_betas_multi_alpha(
                x_fit, r_fit, ALPHAS, precomputed_fit_mem_cache=shared_fit_mem_cache if use_gpu else None
            )
            rcp.calibrate(
                x_q, r_q, precomputed_order=order_q, precomputed_sorted=sorted_q, gpu_cache=shared_gpu_cache
            )
            r_widths, r_neff = rcp.half_widths_for_alpha_betas(test_x, r_betas)
            rescp_betas_a01.append(float(r_betas[0.10]))
            rescp_neff_a01.append(float(r_neff[0.10]["mean"]))
            for a in ALPHAS:
                po = _score(f"rescp_seed{r_seed}", r_widths[a], a)
                rescp_accum[a] += po / float(len(RESERVOIR_SEEDS))
                if a == 0.10:
                    rescp_winkler_spread_a01.append(float(po[:, 2].mean()))
            del rcp, r_widths
        rescp_per_origin_by_alpha = rescp_accum

        if has_patchtst_emb:
            e_cal = arrays["cal_embeddings"]
            ekern = EmbeddingLocalizedConformal(alpha=0.1, pca_dim=5, use_gpu=use_gpu, gpu_device=device)
            ptst_kern_betas = ekern.fit_betas_multi_alpha(
                np.asarray(e_cal[conditioning], dtype=np.float64),
                r_fit,
                ALPHAS,
                precomputed_fit_mem_cache=shared_fit_mem_cache if use_gpu else None,
            )
            ekern.calibrate(
                np.asarray(e_cal[paired], dtype=np.float64),
                r_q,
                precomputed_order=order_q,
                precomputed_sorted=sorted_q,
                gpu_cache=shared_gpu_cache,
            )
            ptst_kern_widths_by_alpha, ptst_kern_neff = ekern.half_widths_for_alpha_betas(
                np.asarray(arrays["test_embeddings"], dtype=np.float64), ptst_kern_betas
            )
            del ekern

    shared_fit_mem_cache.clear()

    # Untrained DisentangledStateEncoder 5-means averaged over 5 fixed seeds 0..4 (for CISSN runs).
    untrained_per_origin_by_alpha: dict[float, np.ndarray] = {}
    untrained_phase_nmis_a01: list[float] = []
    untrained_h1_nmis_a01: list[float] = []
    if has_cissn_state:
        untrained_accum = {a: np.zeros((len(test_origins), 3), dtype=np.float64) for a in ALPHAS}
        h1_edges_tmp = np.quantile(r_q.mean(axis=2)[:, 0], [1.0 / 3.0, 2.0 / 3.0])
        test_h1_bins_tmp = np.digitize(test_errors.mean(axis=2)[:, 0], h1_edges_tmp)
        for u_seed in RESERVOIR_SEEDS:
            ukm = UntrainedKMeansConformal(
                alpha=0.1,
                n_clusters=n_clusters,
                seasonal_period=period,
                seed=u_seed,
                kmeans_seed=seed,
                revin_standardize=revin_flag,
                device=device,
            )
            # Extract untrained states once per seed (avoid redundant forward passes across alphas).
            u_fit_states = ukm.extract_states(x_fit)
            u_q_states = ukm.extract_states(x_q)
            u_test_states = ukm.extract_states(test_x)
            u_sccp = StateConditionalConformal(alpha=0.1, n_clusters=n_clusters, random_state=seed)
            u_sccp.fit_partition(u_fit_states)
            u_q_labels = u_sccp.assign_clusters(u_q_states)
            u_test_labels = u_sccp.assign_clusters(u_test_states)
            untrained_phase_nmis_a01.append(float(normalized_mutual_info_score(u_test_labels, test_phases)))
            untrained_h1_nmis_a01.append(float(normalized_mutual_info_score(u_test_labels, test_h1_bins_tmp)))
            for a in ALPHAS:
                u_sccp.alpha = a
                u_sccp.calibrate(u_q_states, r_q, precomputed_labels=u_q_labels)
                u_table = np.stack([u_sccp.quantiles[k] for k in range(u_sccp.kmeans.n_clusters)], axis=0)
                po = _score(f"untrained_cissn_seed{u_seed}", u_table[u_test_labels], a)
                untrained_accum[a] += po / float(len(RESERVOIR_SEEDS))
            del ukm, u_sccp
        untrained_per_origin_by_alpha = untrained_accum

    # Release GPU cache before CPU conformal methods.
    shared_gpu_cache.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Determine exact method list for this model.
    methods: list[str] = [
        "flat_paired",
        "flat_full",
        "phase",
        "phase_coarse",
        "phase_full",
        "phase_coarse_full",
        "phase_scaled",
    ]
    if run_localized:
        methods.extend(["hopcpt", "rescp"])
    methods.extend(["revin_kmeans", "revin_scaled"])
    if has_cissn_state:
        methods.extend(["state", "state_scaled_per_cell", "untrained_cissn"])
    elif has_patchtst_emb:
        methods.extend(["patchtst_kmeans", "state_scaled_per_cell"])
        if run_localized:
            methods.append("patchtst_kernel")
    methods.extend(["phase_norm_flat", "phase_norm_revin"])
    if has_cissn_state or has_patchtst_emb:
        methods.append("phase_norm_state")
    methods.extend(["phase_aci", "aci", "calselect"])

    po_dir = out_root / "per_origin" / run_name
    po_dir.mkdir(parents=True, exist_ok=True)
    np.save(po_dir / "test_origins.npy", test_origins)
    np.save(po_dir / "test_phases.npy", test_phases)

    run_rows: list[dict[str, Any]] = []
    aci_sens_rows: list[dict[str, Any]] = []
    calselect_choices: dict[float, str] = {}
    calselect_val_a01: dict[str, float] = {}
    repro_summary: dict[str, Any] = {}

    phase_map = np.arange(period, dtype=np.int64) * n_clusters // period
    coarse_fit = phase_map[p_fit]
    coarse_q = phase_map[p_q]
    coarse_full = phase_map[p_full]
    coarse_test = phase_map[test_phases]

    # Precompute phase group indices once across all alphas (exact run_paper_suite.py optimization).
    phase_groups_fit = _group_indices(p_fit, period)
    coarse_groups_fit = _group_indices(coarse_fit, n_clusters)
    phase_groups_q = _group_indices(p_q, period)
    coarse_groups_q = _group_indices(coarse_q, n_clusters)
    phase_groups_full = _group_indices(p_full, period)
    coarse_groups_full = _group_indices(coarse_full, n_clusters)

    # Precompute multi-alpha quantiles for flat & scaled calibrators in ONE pass each (zero redundant divisions/sorts).
    flat_paired_q_map = {
        float(a): np.array(ordered_paired_3d[min(max(int(math.ceil((n_q + 1) * (1.0 - float(a)))), 1), n_q) - 1], dtype=np.float64, copy=True)
        for a in ALPHAS
    }
    flat_fit_q_map = _split_quantiles_multi_alpha(r_fit, ALPHAS, use_gpu=use_gpu, device=device)
    flat_full_q_map = _split_quantiles_multi_alpha(r_full, ALPHAS, use_gpu=use_gpu, device=device)

    phase_sc_q_map = _split_quantiles_multi_alpha(
        r_q / phase_sc.phase_scales_.astype(r_q.dtype, copy=False)[p_q], ALPHAS, use_gpu=use_gpu, device=device
    )
    revin_sc_q_map = _split_quantiles_multi_alpha(
        r_q / revin_sc._safe_sigma(u_q).astype(r_q.dtype, copy=False), ALPHAS, use_gpu=use_gpu, device=device
    )
    pnorm_base_norm_q = r_q / pnorm_flat.phase_scales_.astype(r_q.dtype, copy=False)[p_q]
    if use_gpu and torch.cuda.is_available() and pnorm_base_norm_q.size >= 2_000_000:
        n_c = int(math.prod(pnorm_base_norm_q.shape[1:]))
        pn2d = pnorm_base_norm_q.reshape(n_q, n_c)
        ordered_pnorm_3d = np.empty_like(pn2d)
        mc_sz = min(n_c, max(256, 16_000_000 // max(n_q, 1)))
        with torch.no_grad():
            for m0 in range(0, n_c, mc_sz):
                m1 = min(n_c, m0 + mc_sz)
                tc = torch.as_tensor(np.ascontiguousarray(pn2d[:, m0:m1]), device=device)
                sc, _ = torch.sort(tc, dim=0)
                ordered_pnorm_3d[:, m0:m1] = sc.cpu().numpy()
                del tc, sc
        ordered_pnorm_3d = ordered_pnorm_3d.reshape(r_q.shape)
    else:
        ordered_pnorm_3d = np.sort(pnorm_base_norm_q, axis=0)
    del pnorm_base_norm_q
    pnorm_flat_q_map = {
        float(a): np.array(ordered_pnorm_3d[min(max(int(math.ceil((n_q + 1) * (1.0 - float(a)))), 1), n_q) - 1], dtype=np.float64, copy=True)
        for a in ALPHAS
    }
    pnorm_revin_q_map = _split_quantiles_multi_alpha(
        r_q / (pnorm_revin.phase_scales_.astype(r_q.dtype, copy=False)[p_q] * pnorm_revin._predict_aux_scale(u_q).astype(r_q.dtype, copy=False)),
        ALPHAS, use_gpu=use_gpu, device=device,
    )
    pnorm_state_q_map: Optional[dict[float, np.ndarray]] = None
    if pnorm_state is not None and z_q is not None:
        pnorm_state_q_map = _split_quantiles_multi_alpha(
            r_q / (pnorm_state.phase_scales_.astype(r_q.dtype, copy=False)[p_q] * pnorm_state._predict_aux_scale(z_q).astype(r_q.dtype, copy=False)),
            ALPHAS, use_gpu=use_gpu, device=device,
        )
    state_scaled_q_map: Optional[dict[float, np.ndarray]] = None
    state_scaled_sig_test: Optional[np.ndarray] = None
    if state_scaled_model is not None and z_q is not None and z_test is not None:
        sig_q_st = state_scaled_model._sigma_for(z_q, r_q.ndim).astype(r_q.dtype, copy=False)
        state_scaled_q_map = _split_quantiles_multi_alpha(
            r_q / sig_q_st, ALPHAS, use_gpu=use_gpu, device=device
        )
        state_scaled_sig_test = state_scaled_model._sigma_for(z_test, test_errors.ndim)
        del sig_q_st

    test_phase_scale = pnorm_aci.phase_scales_[test_phases]
    norm_test_errors = test_errors / test_phase_scale
    phase_sc_test_scale = phase_sc.phase_scales_[test_phases]
    revin_sc_test_sigma = revin_sc._safe_sigma(u_test)
    pnorm_revin_test_scale = pnorm_revin.phase_scales_[test_phases] * pnorm_revin._predict_aux_scale(u_test)
    pnorm_state_test_scale = (
        pnorm_state.phase_scales_[test_phases] * pnorm_state._predict_aux_scale(z_test)
        if (pnorm_state is not None and z_test is not None)
        else None
    )

    revin_q_labels = revin_km.assign_clusters(u_q)
    revin_test_labels = revin_km.assign_clusters(u_test)
    ptst_q_z = ptst_km.project(np.asarray(arrays["cal_embeddings"][paired], dtype=np.float64)) if (has_patchtst_emb and ptst_km is not None) else None
    ptst_q_labels = ptst_km.sccp_.assign_clusters(ptst_q_z) if (has_patchtst_emb and ptst_km is not None and ptst_q_z is not None) else None
    ptst_test_labels = ptst_km.assign_clusters(np.asarray(arrays["test_embeddings"], dtype=np.float64)) if (has_patchtst_emb and ptst_km is not None) else None
    state_q_labels = base_state_cluster.assign_clusters(z_q) if (has_cissn_state and base_state_cluster is not None and z_q is not None) else None
    state_test_labels_fixed = base_state_cluster.assign_clusters(z_test) if (has_cissn_state and base_state_cluster is not None and z_test is not None) else None

    for alpha in ALPHAS:
        phase_cp = PhaseConformal(alpha, period).fit(
            r_q, p_q, global_quantile=flat_paired_q_map[alpha],
            grouped_indices=phase_groups_q, _skip_score_validation=True,
        )
        phase_coarse_cp = PhaseConformal(alpha, n_clusters).fit(
            r_q, coarse_q, global_quantile=flat_paired_q_map[alpha],
            grouped_indices=coarse_groups_q, _skip_score_validation=True,
        )
        phase_full_cp = PhaseConformal(alpha, period).fit(
            r_full, p_full, global_quantile=flat_full_q_map[alpha],
            grouped_indices=phase_groups_full, _skip_score_validation=True,
        )
        phase_coarse_full_cp = PhaseConformal(alpha, n_clusters).fit(
            r_full, coarse_full, global_quantile=flat_full_q_map[alpha],
            grouped_indices=coarse_groups_full, _skip_score_validation=True,
        )

        # CalSelect: exact D_fit -> D_q chronological validation among {flat_full, phase_coarse_full, phase_full}.
        val_losses = {
            "flat_full": _fast_winkler_from_residuals(r_q, flat_fit_q_map[alpha], alpha, use_gpu=use_gpu, device=device)
        }
        coarse_val_cp = PhaseConformal(alpha, n_clusters).fit(
            r_fit, coarse_fit, global_quantile=flat_fit_q_map[alpha],
            grouped_indices=coarse_groups_fit, _skip_score_validation=True,
        )
        val_losses["phase_coarse_full"] = _fast_winkler_from_residuals(
            r_q, coarse_val_cp.half_widths(coarse_q), alpha, use_gpu=use_gpu, device=device
        )
        del coarse_val_cp
        phase_val_cp = PhaseConformal(alpha, period).fit(
            r_fit, p_fit, global_quantile=flat_fit_q_map[alpha],
            grouped_indices=phase_groups_fit, _skip_score_validation=True,
        )
        val_losses["phase_full"] = _fast_winkler_from_residuals(
            r_q, phase_val_cp.half_widths(p_q), alpha, use_gpu=use_gpu, device=device
        )
        del phase_val_cp
        best_cs_name = "flat_full"
        best_cs_loss = math.inf
        for cand in CalSelectConformal.CANDIDATES:
            if val_losses[cand] < best_cs_loss:
                best_cs_loss = val_losses[cand]
                best_cs_name = cand
        calselect_choices[alpha] = best_cs_name
        if alpha == 0.10:
            calselect_val_a01 = dict(val_losses)

        revin_km.sccp_.alpha = alpha
        revin_km.sccp_.calibrate(u_q, r_q, precomputed_labels=revin_q_labels)
        revin_km_table = np.stack(
            [revin_km.sccp_.quantiles[k] for k in range(revin_km.sccp_.kmeans.n_clusters)], axis=0
        )

        state_table = None
        if has_cissn_state and base_state_cluster is not None:
            sc_a = StateConditionalConformal(alpha=alpha, n_clusters=n_clusters, random_state=seed)
            sc_a.kmeans = base_state_cluster.kmeans
            sc_a.scaler = base_state_cluster.scaler
            sc_a.partition_fitted = True
            sc_a.calibrate(z_q, r_q, precomputed_labels=state_q_labels)
            state_table = np.stack([sc_a.quantiles[k] for k in range(sc_a.kmeans.n_clusters)], axis=0)

        ptst_km_table = None
        if has_patchtst_emb and ptst_km is not None and ptst_q_z is not None:
            ptst_km.sccp_.alpha = alpha
            ptst_km.sccp_.calibrate(ptst_q_z, r_q, precomputed_labels=ptst_q_labels)
            ptst_km_table = np.stack(
                [ptst_km.sccp_.quantiles[k] for k in range(ptst_km.sccp_.kmeans.n_clusters)], axis=0
            )

        cached_aci_a: dict[str, tuple[np.ndarray, dict]] = {}
        for method in methods:
            aci_capped = 0
            if method == "rescp":
                per_origin = rescp_per_origin_by_alpha[alpha]
                n_cal_used = n_q
            elif method == "untrained_cissn":
                per_origin = untrained_per_origin_by_alpha[alpha]
                n_cal_used = n_q
            else:
                if method == "flat_paired":
                    hw = flat_paired_q_map[alpha]
                    n_cal_used = n_q
                elif method == "flat_full":
                    hw = flat_full_q_map[alpha]
                    n_cal_used = len(r_full)
                elif method == "phase":
                    hw = phase_cp.half_widths(test_phases)
                    n_cal_used = n_q
                elif method == "phase_coarse":
                    hw = phase_coarse_cp.half_widths(coarse_test)
                    n_cal_used = n_q
                elif method == "phase_full":
                    hw = phase_full_cp.half_widths(test_phases)
                    n_cal_used = len(r_full)
                elif method == "phase_coarse_full":
                    hw = phase_coarse_full_cp.half_widths(coarse_test)
                    n_cal_used = len(r_full)
                elif method == "phase_scaled":
                    hw = phase_sc_test_scale * phase_sc_q_map[alpha]
                    n_cal_used = n_q
                elif method == "hopcpt":
                    hw = hopcpt_widths_by_alpha[alpha]
                    n_cal_used = n_q
                elif method == "revin_kmeans":
                    hw = revin_km_table[revin_test_labels]
                    n_cal_used = n_q
                elif method == "revin_scaled":
                    hw = revin_sc_test_sigma * revin_sc_q_map[alpha]
                    n_cal_used = n_q
                elif method == "state":
                    assert state_table is not None and state_test_labels_fixed is not None
                    hw = state_table[state_test_labels_fixed]
                    n_cal_used = n_q
                elif method == "state_scaled_per_cell":
                    assert state_scaled_sig_test is not None and state_scaled_q_map is not None
                    hw = state_scaled_sig_test * state_scaled_q_map[alpha]
                    n_cal_used = n_q
                elif method == "patchtst_kmeans":
                    assert ptst_km_table is not None and ptst_test_labels is not None
                    hw = ptst_km_table[ptst_test_labels]
                    n_cal_used = n_q
                elif method == "patchtst_kernel":
                    hw = ptst_kern_widths_by_alpha[alpha]
                    n_cal_used = n_q
                elif method == "phase_norm_flat":
                    hw = test_phase_scale * pnorm_flat_q_map[alpha]
                    n_cal_used = n_q
                elif method == "phase_norm_revin":
                    hw = pnorm_revin_test_scale * pnorm_revin_q_map[alpha]
                    n_cal_used = n_q
                elif method == "phase_norm_state":
                    assert pnorm_state_test_scale is not None and pnorm_state_q_map is not None
                    hw = pnorm_state_test_scale * pnorm_state_q_map[alpha]
                    n_cal_used = n_q
                elif method == "phase_aci":
                    norm_hw, paci_diag = adaptive_conformal_quantiles(
                        ordered_pnorm_3d,
                        norm_test_errors,
                        test_origins,
                        horizon,
                        alpha,
                        0.005,
                        ordered_calibration_scores=ordered_pnorm_3d,
                        clip_alpha=True,
                        return_diagnostics=True,
                    )
                    hw = test_phase_scale * norm_hw
                    aci_capped = int(paci_diag["n_capped"])
                    n_cal_used = n_q
                elif method == "aci":
                    hw, aci_diag = adaptive_conformal_quantiles(
                        ordered_paired_3d,
                        test_errors,
                        test_origins,
                        horizon,
                        alpha,
                        0.005,
                        ordered_calibration_scores=ordered_paired_3d,
                        clip_alpha=True,
                        return_diagnostics=True,
                    )
                    aci_capped = int(aci_diag["n_capped"])
                    n_cal_used = n_q
                elif method == "calselect":
                    if best_cs_name == "flat_full":
                        hw = flat_full_q_map[alpha]
                    elif best_cs_name == "phase_coarse_full":
                        hw = phase_coarse_full_cp.half_widths(coarse_test)
                    else:
                        hw = phase_full_cp.half_widths(test_phases)
                    n_cal_used = len(r_full)
                else:
                    raise ValueError(f"Unhandled conformal method: {method}")

                per_origin = _score(method, hw, alpha)
                if method == "aci":
                    cached_aci_a["aci"] = (per_origin, dict(aci_diag))
                elif method == "phase_aci":
                    cached_aci_a["phase_aci"] = (per_origin, dict(paci_diag))

            np.save(po_dir / f"{method}_alpha{alpha}.npy", per_origin)

            # Verify exact reproduction against paper_strengthening_followup on overlapping CISSN runs.
            if verify_v3_repro and alpha == 0.10 and method in ("flat_paired", "state", "phase", "phase_coarse", "aci"):
                ref_path = FOLLOWUP_SCORES_ROOT / run_name / f"{method}_alpha0.1.npy"
                if ref_path.is_file():
                    ref_po = np.load(ref_path)
                    rep = reproduction_report(ref_po, per_origin, math.prod(target_shape[1:]))
                    repro_summary[method] = {
                        "passed": bool(rep["passed"]),
                        "max_relative_drift": float(rep["max_relative_drift"]),
                    }
                    if not rep["passed"]:
                        raise RuntimeError(
                            f"Reproduction mismatch on {run_name} ({method}): drift={rep['max_relative_drift']}"
                        )

            means = per_origin.mean(axis=0)
            row = {
                "run": run_name,
                "dataset": ds,
                "horizon": horizon,
                "model": model,
                "seed": seed,
                "evidence_role": run_info["evidence_role"],
                "alpha": float(alpha),
                "method": method,
                "stride": int(run_info["test_stride"]),
                "n_origins": int(len(test_origins)),
                "n_calibration": int(n_cal_used),
                "nominal_coverage": float(1.0 - alpha),
                "coverage": float(means[0]),
                "width": float(means[1]),
                "winkler": float(means[2]),
                "miss_cost": float(means[2] - means[1]),
                "absolute_coverage_error": float(abs(means[0] - (1.0 - alpha))),
                "aci_capped_cells": int(aci_capped),
                "mae": mae_val,
                "mse": mse_val,
            }
            if "revin_arm" in run_info:
                row["revin_arm"] = run_info["revin_arm"]
            run_rows.append(row)

        # Suite C: ACI clipping & step-size sensitivity across eta in {0.002, 0.005, 0.01} x clip in {True, False}.
        if run_aci_sensitivity:
            for eta_val in ACI_ETAS:
                for clip_flag in (True, False):
                    clip_tag = "clipped" if clip_flag else "unclipped"
                    for m_kind in ("aci", "phase_aci"):
                        if clip_flag and abs(eta_val - 0.005) < 1e-12 and m_kind in cached_aci_a:
                            po_val, diag_val = cached_aci_a[m_kind]
                        elif m_kind == "aci":
                            hw_v, diag_val = adaptive_conformal_quantiles(
                                ordered_paired_3d,
                                test_errors,
                                test_origins,
                                horizon,
                                alpha,
                                eta_val,
                                ordered_calibration_scores=ordered_paired_3d,
                                clip_alpha=clip_flag,
                                return_diagnostics=True,
                            )
                            po_val = _score("aci_sens", hw_v, alpha)
                        else:
                            norm_hw_v, diag_val = adaptive_conformal_quantiles(
                                ordered_pnorm_3d,
                                norm_test_errors,
                                test_origins,
                                horizon,
                                alpha,
                                eta_val,
                                ordered_calibration_scores=ordered_pnorm_3d,
                                clip_alpha=clip_flag,
                                return_diagnostics=True,
                            )
                            po_val = _score("phase_aci_sens", test_phase_scale * norm_hw_v, alpha)
                        np.save(po_dir / f"aci_sens_{m_kind}_{clip_tag}_eta{eta_val}_alpha{alpha}.npy", po_val)
                        mv = po_val.mean(axis=0)
                        aci_sens_rows.append(
                            {
                                "run": run_name,
                                "dataset": ds,
                                "horizon": horizon,
                                "model": model,
                                "seed": seed,
                                "evidence_role": run_info["evidence_role"],
                                "alpha": float(alpha),
                                "method": m_kind,
                                "eta": float(eta_val),
                                "clip_alpha": bool(clip_flag),
                                "n_origins": int(len(test_origins)),
                                "stride": int(run_info["test_stride"]),
                                "nominal_coverage": float(1.0 - alpha),
                                "coverage": float(mv[0]),
                                "absolute_coverage_error": float(abs(mv[0] - (1.0 - alpha))),
                                "width": float(mv[1]),
                                "winkler": float(mv[2]),
                                "miss_cost": float(mv[2] - mv[1]),
                                "n_capped": int(diag_val["n_capped"]),
                                "n_clipped_low": int(diag_val["n_clipped_low"]),
                                "n_clipped_high": int(diag_val["n_clipped_high"]),
                                "n_zero_width": int(diag_val["n_zero_width"]),
                                "level_min": float(diag_val["level_min"]),
                                "level_max": float(diag_val["level_max"]),
                            }
                        )

    # Rich diagnostics at alpha=0.10 (strictly descriptive).
    cal_diag = calendar_diagnostic(cal_res, cal_phases, conditioning, paired, period, n_clusters, seed=0)
    cal_step_h1 = r_q.mean(axis=2)[:, 0]
    h1_edges = np.quantile(cal_step_h1, [1.0 / 3.0, 2.0 / 3.0])
    test_h1_bins = np.digitize(test_errors.mean(axis=2)[:, 0], h1_edges)

    revin_labels_test = revin_km.assign_clusters(u_test)
    revin_diag = _residual_nmi_diagnostics(revin_labels_test, r_q, test_errors, test_phases, coarse_test)

    diag_row: dict[str, Any] = {
        "run": run_name,
        "dataset": ds,
        "horizon": horizon,
        "model": model,
        "seed": seed,
        "evidence_role": run_info["evidence_role"],
        "revin": revin_flag,
        "period": period,
        "n_cal_total": int(len(cal_res)),
        "n_fit": int(len(conditioning)),
        "n_q": int(n_q),
        "n_test": int(len(test_origins)),
        "mae": mae_val,
        "mse": mse_val,
        "profile_correlation": cal_diag.get("profile_correlation"),
        "equal_arc_share": cal_diag.get("equal_arc_share"),
        "phase_first_step_resid_nmi": float(normalized_mutual_info_score(test_phases, test_h1_bins)),
        "coarse_phase_first_step_resid_nmi": float(normalized_mutual_info_score(coarse_test, test_h1_bins)),
        "revin_stats_phase_nmi": revin_diag["phase_nmi"],
        "revin_stats_coarse_phase_nmi": revin_diag["coarse_phase_nmi"],
        "revin_stats_first_step_resid_nmi": revin_diag["first_step_resid_nmi"],
        "revin_stats_origin_mean_resid_nmi": revin_diag["origin_mean_resid_nmi"],
        "revin_stats_mean_step_resid_nmi": revin_diag["mean_step_resid_nmi"],
        "revin_stats_cond_coarse_phase_resid_mi_norm": revin_diag["cond_coarse_phase_resid_mi_norm"],
        "revin_stats_cond_coarse_phase_resid_ami": revin_diag["cond_coarse_phase_resid_ami"],
        "revin_stats_cond_phase_resid_mi_norm": revin_diag["cond_phase_resid_mi_norm"],
        "revin_stats_cond_phase_resid_ami": revin_diag["cond_phase_resid_ami"],
        "calselect_alpha0.05": calselect_choices.get(0.05),
        "calselect_alpha0.10": calselect_choices.get(0.10),
        "calselect_alpha0.20": calselect_choices.get(0.20),
        "calselect_val_flat_a01": calselect_val_a01.get("flat_full"),
        "calselect_val_coarse_a01": calselect_val_a01.get("phase_coarse_full"),
        "calselect_val_phase_a01": calselect_val_a01.get("phase_full"),
        "hopcpt_beta_a01": hopcpt_betas.get(0.10),
        "hopcpt_neff_mean_a01": hopcpt_neff.get(0.10, {}).get("mean"),
        "hopcpt_neff_min_a01": hopcpt_neff.get(0.10, {}).get("min"),
        "rescp_beta_mean_a01": float(np.mean(rescp_betas_a01)) if rescp_betas_a01 else None,
        "rescp_betas_a01": json.dumps(rescp_betas_a01) if rescp_betas_a01 else None,
        "rescp_neff_mean_a01": float(np.mean(rescp_neff_a01)) if rescp_neff_a01 else None,
        "rescp_winkler_std_across_5seeds_a01": float(np.std(rescp_winkler_spread_a01)) if rescp_winkler_spread_a01 else None,
        "patchtst_pca5_var_explained": ptst_pca5_var_sum,
        "patchtst_kernel_beta_a01": ptst_kern_betas.get(0.10),
        "patchtst_kernel_neff_mean_a01": ptst_kern_neff.get(0.10, {}).get("mean"),
        "v3_repro_passed": all(v["passed"] for v in repro_summary.values()) if repro_summary else None,
        "v3_repro_max_rel_drift": max(v["max_relative_drift"] for v in repro_summary.values()) if repro_summary else None,
    }
    if "revin_arm" in run_info:
        diag_row["revin_arm"] = run_info["revin_arm"]

    if has_cissn_state and base_state_cluster is not None and z_test is not None:
        st_labels = base_state_cluster.assign_clusters(z_test)
        st_diag = _residual_nmi_diagnostics(st_labels, r_q, test_errors, test_phases, coarse_test)
        diag_row.update(
            {
                "state_phase_nmi": st_diag["phase_nmi"],
                "state_coarse_phase_nmi": st_diag["coarse_phase_nmi"],
                "state_first_step_resid_nmi": st_diag["first_step_resid_nmi"],
                "state_origin_mean_resid_nmi": st_diag["origin_mean_resid_nmi"],
                "state_mean_step_resid_nmi": st_diag["mean_step_resid_nmi"],
                "state_cond_coarse_phase_resid_mi_norm": st_diag["cond_coarse_phase_resid_mi_norm"],
                "state_cond_coarse_phase_resid_ami": st_diag["cond_coarse_phase_resid_ami"],
                "state_cond_phase_resid_mi_norm": st_diag["cond_phase_resid_mi_norm"],
                "state_cond_phase_resid_ami": st_diag["cond_phase_resid_ami"],
                "revin_stats_to_state_nmi": float(normalized_mutual_info_score(revin_labels_test, st_labels)),
                "untrained_state_phase_nmi": float(np.mean(untrained_phase_nmis_a01)),
                "untrained_first_step_resid_nmi": float(np.mean(untrained_h1_nmis_a01)),
            }
        )
    elif has_patchtst_emb and ptst_km is not None:
        pt_labels = ptst_km.assign_clusters(np.asarray(arrays["test_embeddings"], dtype=np.float64))
        pt_diag = _residual_nmi_diagnostics(pt_labels, r_q, test_errors, test_phases, coarse_test)
        diag_row.update(
            {
                "state_phase_nmi": pt_diag["phase_nmi"],
                "state_coarse_phase_nmi": pt_diag["coarse_phase_nmi"],
                "state_first_step_resid_nmi": pt_diag["first_step_resid_nmi"],
                "state_origin_mean_resid_nmi": pt_diag["origin_mean_resid_nmi"],
                "state_mean_step_resid_nmi": pt_diag["mean_step_resid_nmi"],
                "state_cond_coarse_phase_resid_mi_norm": pt_diag["cond_coarse_phase_resid_mi_norm"],
                "state_cond_coarse_phase_resid_ami": pt_diag["cond_coarse_phase_resid_ami"],
                "state_cond_phase_resid_mi_norm": pt_diag["cond_phase_resid_mi_norm"],
                "state_cond_phase_resid_ami": pt_diag["cond_phase_resid_ami"],
                "revin_stats_to_state_nmi": float(normalized_mutual_info_score(revin_labels_test, pt_labels)),
            }
        )

    del pred_gpu, true_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return run_rows, diag_row, aci_sens_rows


def _build_pair_list(available_methods: Sequence[str]) -> list[tuple[str, str]]:
    """Build exact scientific pairwise comparisons for moving-block bootstrap CIs."""
    avail = set(available_methods)
    candidates = [
        # Learned / localized methods vs Flat paired, Coarse phase, Phase, Phase scaled
        *[
            (m, b)
            for m in (
                "state",
                "state_scaled_per_cell",
                "patchtst_kmeans",
                "patchtst_kernel",
                "hopcpt",
                "rescp",
                "untrained_cissn",
                "revin_kmeans",
                "revin_scaled",
            )
            for b in ("flat_paired", "phase_coarse", "phase", "phase_scaled")
        ],
        # Zero-split-tax full calendar vs split calendar & flat_full
        ("phase_full", "phase"),
        ("phase_coarse_full", "phase_coarse"),
        ("phase_full", "flat_full"),
        ("phase_coarse_full", "flat_full"),
        ("phase_full", "flat_paired"),
        ("phase_coarse_full", "flat_paired"),
        ("phase", "flat_paired"),
        ("phase_coarse", "flat_paired"),
        ("phase_scaled", "flat_paired"),
        ("phase_scaled", "phase"),
        ("phase_scaled", "phase_coarse"),
        # Constructive non-sparse remedies
        ("phase_norm_flat", "flat_paired"),
        ("phase_norm_flat", "phase"),
        ("phase_norm_flat", "phase_coarse"),
        ("phase_norm_revin", "phase_norm_flat"),
        ("phase_norm_revin", "phase_coarse"),
        ("phase_norm_revin", "phase"),
        ("phase_norm_revin", "flat_paired"),
        ("phase_norm_state", "phase_norm_flat"),
        ("phase_norm_state", "phase_coarse"),
        ("phase_norm_state", "phase"),
        ("phase_norm_state", "state"),
        ("phase_aci", "aci"),
        ("phase_aci", "phase"),
        ("phase_aci", "phase_coarse"),
        ("phase_aci", "phase_norm_flat"),
        ("phase_aci", "flat_paired"),
        # CalSelect
        ("calselect", "flat_paired"),
        ("calselect", "flat_full"),
        ("calselect", "phase_coarse"),
        ("calselect", "phase"),
        ("calselect", "state"),
        ("calselect", "patchtst_kmeans"),
        ("calselect", "hopcpt"),
        ("calselect", "rescp"),
    ]
    seen = set()
    pairs = []
    for m, b in candidates:
        if m in avail and b in avail and m != b and (m, b) not in seen:
            seen.add((m, b))
            pairs.append((m, b))
    return pairs


def summarize_suite(
    run_rows: list[dict[str, Any]],
    diag_rows: list[dict[str, Any]],
    out_root: Path,
    *,
    cross_arm_revin: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute seed-averaged summaries and 5000-resample moving-block bootstrap CIs."""
    out_root.mkdir(parents=True, exist_ok=True)
    runs_df = pd.DataFrame(run_rows)
    diag_df = pd.DataFrame(diag_rows)
    runs_df.to_csv(out_root / "runs.csv", index=False)
    diag_df.to_csv(out_root / "diagnostics.csv", index=False)

    tail = (1.0 - BOOT_CONFIDENCE) / 2.0
    summary_rows: list[dict[str, Any]] = []
    unc_rows: list[dict[str, Any]] = []

    group_cols = ["dataset", "horizon", "model", "alpha"]
    for key, grp in runs_df.groupby(group_cols):
        ds, horizon, model, alpha = key
        run_names = sorted(grp["run"].unique())
        methods = list(dict.fromkeys(grp["method"].tolist()))
        stride_val = int(grp["stride"].iloc[0])
        evidence_role = str(grp["evidence_role"].iloc[0])

        origins_list = [np.load(out_root / "per_origin" / rn / "test_origins.npy") for rn in run_names]
        phases_list = [np.load(out_root / "per_origin" / rn / "test_phases.npy") for rn in run_names]
        if any(not np.array_equal(origins_list[0], o) for o in origins_list[1:]):
            raise ValueError(f"Seeds disagree on test_origins for {key}.")
        if any(not np.array_equal(phases_list[0], p) for p in phases_list[1:]):
            raise ValueError(f"Seeds disagree on test_phases for {key}.")

        n_origins = len(origins_list[0])
        values: dict[str, np.ndarray] = {}
        for m in methods:
            values[m] = np.mean(
                [np.load(out_root / "per_origin" / rn / f"{m}_alpha{alpha}.npy") for rn in run_names],
                axis=0,
            )

        base = {
            "dataset": ds,
            "horizon": int(horizon),
            "model": model,
            "evidence_role": evidence_role,
            "alpha": float(alpha),
            "n_seeds": len(run_names),
            "n_origins": int(n_origins),
            "stride": stride_val,
        }
        for m in methods:
            sc = values[m]
            means = sc.mean(axis=0)
            m_sub = grp[grp["method"] == m]
            summary_rows.append(
                {
                    **base,
                    "method": m,
                    "nominal_coverage": float(1.0 - alpha),
                    "coverage": float(means[0]),
                    "width": float(means[1]),
                    "winkler": float(means[2]),
                    "miss_cost": float(means[2] - means[1]),
                    "absolute_coverage_error": float(abs(means[0] - (1.0 - alpha))),
                    "mae": float(m_sub["mae"].mean()),
                    "mse": float(m_sub["mse"].mean()),
                }
            )

        pairs = _build_pair_list(methods)
        pair_deltas = []
        for m, b in pairs:
            d = values[m] - values[b]
            d = np.column_stack((d, d[:, 2] - d[:, 1]))  # cov, width, winkler, miss
            pair_deltas.append(d)

        diff_stack = np.hstack(pair_deltas)
        winkler_stack = np.column_stack([values[m][:, 2] for m in methods])
        m_idx_map = {m: idx for idx, m in enumerate(methods)}
        method_stack = np.hstack([values[m] for m in methods])

        for mult in BOOT_MULTIPLIERS:
            block = math.ceil(mult * int(horizon) / stride_val)
            if block > n_origins:
                for m, b in pairs:
                    for col, metric in enumerate((*METRICS, "miss")):
                        unc_rows.append(
                            {
                                **base,
                                "method": m,
                                "baseline": b,
                                "metric": metric,
                                "kind": "paired_diff",
                                "block_multiplier": int(mult),
                                "block_len": int(block),
                                "effective_blocks": float(n_origins / block),
                                "mean": float(pair_deltas[pairs.index((m, b))][:, col].mean()),
                                "ci_low": None,
                                "ci_high": None,
                                "status": "block_longer_than_series",
                            }
                        )
                continue

            cols = [diff_stack, winkler_stack]
            if mult == 1:
                cols.append(method_stack)
            stacked = np.hstack(cols)
            means_boot = _prefix_block_means(stacked, block, BOOT_N, BOOT_SEED)

            n_diff = diff_stack.shape[1]
            n_wink = winkler_stack.shape[1]
            diff_q = np.quantile(means_boot[:, :n_diff], [tail, 1.0 - tail], axis=0)
            wink_boot = means_boot[:, n_diff : n_diff + n_wink]

            status = "descriptive_fewer_than_10_blocks" if (n_origins / block) < 10.0 else "descriptive"
            for p_idx, (m, b) in enumerate(pairs):
                offset = p_idx * 4
                for col, metric in enumerate((*METRICS, "miss")):
                    j = offset + col
                    unc_rows.append(
                        {
                            **base,
                            "method": m,
                            "baseline": b,
                            "metric": metric,
                            "kind": "paired_diff",
                            "block_multiplier": int(mult),
                            "block_len": int(block),
                            "effective_blocks": float(n_origins / block),
                            "mean": float(pair_deltas[p_idx][:, col].mean()),
                            "ci_low": float(diff_q[0, j]),
                            "ci_high": float(diff_q[1, j]),
                            "n_boot": BOOT_N,
                            "seed": BOOT_SEED,
                            "confidence": BOOT_CONFIDENCE,
                            "status": status,
                        }
                    )
                # Ratio-of-means relative Winkler change: E[W_m]/E[W_b] - 1.
                wm_mean = float(values[m][:, 2].mean())
                wb_mean = float(values[b][:, 2].mean())
                if wb_mean > 0.0:
                    ratios = wink_boot[:, m_idx_map[m]] / wink_boot[:, m_idx_map[b]] - 1.0
                    r_lo, r_hi = np.quantile(ratios, [tail, 1.0 - tail])
                    unc_rows.append(
                        {
                            **base,
                            "method": m,
                            "baseline": b,
                            "metric": "winkler",
                            "kind": "ratio_of_means",
                            "block_multiplier": int(mult),
                            "block_len": int(block),
                            "effective_blocks": float(n_origins / block),
                            "mean": float(wm_mean / wb_mean - 1.0),
                            "ci_low": float(r_lo),
                            "ci_high": float(r_hi),
                            "n_boot": BOOT_N,
                            "seed": BOOT_SEED,
                            "confidence": BOOT_CONFIDENCE,
                            "status": status,
                        }
                    )

            if mult == 1:
                meth_q = np.quantile(means_boot[:, n_diff + n_wink :], [tail, 1.0 - tail], axis=0)
                for m_i, m in enumerate(methods):
                    off = m_i * 3
                    for col, metric in enumerate(METRICS):
                        unc_rows.append(
                            {
                                **base,
                                "method": m,
                                "baseline": m,
                                "metric": metric,
                                "kind": "method_mean",
                                "block_multiplier": 1,
                                "block_len": int(block),
                                "effective_blocks": float(n_origins / block),
                                "mean": float(values[m][:, col].mean()),
                                "ci_low": float(meth_q[0, off + col]),
                                "ci_high": float(meth_q[1, off + col]),
                                "n_boot": BOOT_N,
                                "seed": BOOT_SEED,
                                "confidence": BOOT_CONFIDENCE,
                                "status": status,
                            }
                        )

    # Cross-arm paired RevIN vs no-RevIN bootstrap for Suite B mechanistic ablation.
    if cross_arm_revin:
        for (ds, horizon, alpha), grp in runs_df.groupby(["dataset", "horizon", "alpha"]):
            rev_runs = sorted(grp[grp["model"] == "cissn_revin"]["run"].unique())
            norev_runs = sorted(grp[grp["model"] == "cissn_no_revin"]["run"].unique())
            if not rev_runs or not norev_runs:
                continue
            stride_val = int(grp["stride"].iloc[0])
            o_rev = np.load(out_root / "per_origin" / rev_runs[0] / "test_origins.npy")
            o_norev = np.load(out_root / "per_origin" / norev_runs[0] / "test_origins.npy")
            if not np.array_equal(o_rev, o_norev):
                raise ValueError("RevIN and no-RevIN arms must share identical test_origins.")
            n_origins = len(o_rev)

            def arm_mean(rnames, mname):
                return np.mean(
                    [np.load(out_root / "per_origin" / rn / f"{mname}_alpha{alpha}.npy")[:, 2] for rn in rnames],
                    axis=0,
                )

            rev_state_minus_flat = arm_mean(rev_runs, "state") - arm_mean(rev_runs, "flat_paired")
            norev_state_minus_flat = arm_mean(norev_runs, "state") - arm_mean(norev_runs, "flat_paired")
            rev_state_minus_coarse = arm_mean(rev_runs, "state") - arm_mean(rev_runs, "phase_coarse")
            norev_state_minus_coarse = arm_mean(norev_runs, "state") - arm_mean(norev_runs, "phase_coarse")

            dd_cols = np.column_stack(
                [
                    rev_state_minus_flat - norev_state_minus_flat,
                    rev_state_minus_coarse - norev_state_minus_coarse,
                ]
            )
            labels_dd = [
                ("revin_minus_norevin__state_minus_flat_paired", "flat_paired"),
                ("revin_minus_norevin__state_minus_phase_coarse", "phase_coarse"),
            ]
            for mult in BOOT_MULTIPLIERS:
                block = math.ceil(mult * int(horizon) / stride_val)
                if block > n_origins:
                    continue
                mb = _prefix_block_means(dd_cols, block, BOOT_N, BOOT_SEED)
                qs = np.quantile(mb, [tail, 1.0 - tail], axis=0)
                status = "descriptive_fewer_than_10_blocks" if (n_origins / block) < 10.0 else "descriptive"
                for idx, (m_tag, b_tag) in enumerate(labels_dd):
                    unc_rows.append(
                        {
                            "dataset": ds,
                            "horizon": int(horizon),
                            "model": "cissn_revin_vs_no_revin",
                            "evidence_role": "mechanistic_ablation",
                            "alpha": float(alpha),
                            "n_seeds": len(rev_runs),
                            "n_origins": int(n_origins),
                            "stride": stride_val,
                            "method": m_tag,
                            "baseline": b_tag,
                            "metric": "winkler",
                            "kind": "diff_in_diff",
                            "block_multiplier": int(mult),
                            "block_len": int(block),
                            "effective_blocks": float(n_origins / block),
                            "mean": float(dd_cols[:, idx].mean()),
                            "ci_low": float(qs[0, idx]),
                            "ci_high": float(qs[1, idx]),
                            "n_boot": BOOT_N,
                            "seed": BOOT_SEED,
                            "confidence": BOOT_CONFIDENCE,
                            "status": status,
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    unc_df = pd.DataFrame(unc_rows)
    summary_df.to_csv(out_root / "summary.csv", index=False)
    unc_df.to_csv(out_root / "uncertainty.csv", index=False)
    return summary_df, unc_df, diag_df


def summarize_aci_sensitivity(aci_rows: list[dict[str, Any]], out_root: Path) -> None:
    """Summarize Suite C (ACI clipping & step-size sensitivity) with moving-block CIs."""
    if not aci_rows:
        return
    runs_df = pd.DataFrame(aci_rows)
    runs_df.to_csv(out_root / "aci_sensitivity_runs.csv", index=False)

    tail = (1.0 - BOOT_CONFIDENCE) / 2.0
    summary_rows: list[dict[str, Any]] = []
    unc_rows: list[dict[str, Any]] = []

    for (ds, horizon, model, alpha), grp in runs_df.groupby(["dataset", "horizon", "model", "alpha"]):
        run_names = sorted(grp["run"].unique())
        stride_val = int(grp["stride"].iloc[0])
        n_origins = int(grp["n_origins"].iloc[0])
        evidence_role = str(grp["evidence_role"].iloc[0])

        # Cell summary per (method, eta, clip_alpha)
        po_map: dict[tuple[str, float, bool], np.ndarray] = {}
        for (m, eta, clip_flag), sub in grp.groupby(["method", "eta", "clip_alpha"]):
            clip_b = bool(clip_flag)
            clip_tag = "clipped" if clip_b else "unclipped"
            po = np.mean(
                [
                    np.load(out_root / "per_origin" / rn / f"aci_sens_{m}_{clip_tag}_eta{eta}_alpha{alpha}.npy")
                    for rn in run_names
                ],
                axis=0,
            )
            po_map[(str(m), float(eta), clip_b)] = po
            means = po.mean(axis=0)
            summary_rows.append(
                {
                    "dataset": ds,
                    "horizon": int(horizon),
                    "model": model,
                    "evidence_role": evidence_role,
                    "alpha": float(alpha),
                    "method": str(m),
                    "eta": float(eta),
                    "clip_alpha": clip_b,
                    "n_seeds": len(run_names),
                    "n_origins": n_origins,
                    "nominal_coverage": float(1.0 - alpha),
                    "coverage": float(means[0]),
                    "absolute_coverage_error": float(abs(means[0] - (1.0 - alpha))),
                    "width": float(means[1]),
                    "winkler": float(means[2]),
                    "miss_cost": float(means[2] - means[1]),
                    "n_capped_mean": float(sub["n_capped"].mean()),
                    "n_clipped_low_mean": float(sub["n_clipped_low"].mean()),
                    "n_clipped_high_mean": float(sub["n_clipped_high"].mean()),
                    "n_zero_width_mean": float(sub["n_zero_width"].mean()),
                    "level_min": float(sub["level_min"].min()),
                    "level_max": float(sub["level_max"].max()),
                }
            )

        # Moving-block CIs at multiplier=1 for phase_aci - aci and clipped - unclipped
        block = math.ceil(int(horizon) / stride_val)
        if block <= n_origins:
            comp_cols = []
            comp_meta = []
            for eta in ACI_ETAS:
                for clip_b in (True, False):
                    d = po_map[("phase_aci", eta, clip_b)] - po_map[("aci", eta, clip_b)]
                    comp_cols.append(d)
                    comp_meta.append(("phase_aci_minus_aci", eta, clip_b))
                for m in ("aci", "phase_aci"):
                    d = po_map[(m, eta, True)] - po_map[(m, eta, False)]
                    comp_cols.append(d)
                    comp_meta.append((f"{m}_clipped_minus_unclipped", eta, True))
            stacked = np.hstack(comp_cols)
            mb = _prefix_block_means(stacked, block, BOOT_N, BOOT_SEED)
            qs = np.quantile(mb, [tail, 1.0 - tail], axis=0)
            for idx, (comp_name, eta, clip_b) in enumerate(comp_meta):
                for c_i, metric in enumerate(METRICS):
                    j = idx * 3 + c_i
                    unc_rows.append(
                        {
                            "dataset": ds,
                            "horizon": int(horizon),
                            "model": model,
                            "evidence_role": evidence_role,
                            "alpha": float(alpha),
                            "comparison": comp_name,
                            "eta": float(eta),
                            "clip_alpha": bool(clip_b),
                            "metric": metric,
                            "block_len": int(block),
                            "effective_blocks": float(n_origins / block),
                            "mean": float(comp_cols[idx][:, c_i].mean()),
                            "ci_low": float(qs[0, j]),
                            "ci_high": float(qs[1, j]),
                        }
                    )

    pd.DataFrame(summary_rows).to_csv(out_root / "aci_sensitivity_summary.csv", index=False)
    pd.DataFrame(unc_rows).to_csv(out_root / "aci_sensitivity_uncertainty.csv", index=False)


def verify_solar_cluster_reproduction(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Cross-check Solar PatchTST & DLinear flat_paired/phase/phase_coarse against frozen cluster summary."""
    if not CLUSTER_SUMMARY_CSV.is_file():
        return {"status": "reference_missing"}
    ref = pd.read_csv(CLUSTER_SUMMARY_CSV)
    ref = ref[(ref["dataset"] == "solar") & (np.isclose(ref["alpha"], 0.1))]
    sub = summary_df[(summary_df["dataset"] == "solar") & (np.isclose(summary_df["alpha"], 0.1))]
    checks = []
    max_rel_drift = 0.0
    for (h, mdl, m), row_df in sub[sub["method"].isin(["flat_paired", "flat_full", "phase", "phase_coarse"])].groupby(
        ["horizon", "model", "method"]
    ):
        ref_row = ref[(ref["horizon"] == h) & (ref["model"] == mdl) & (ref["method"] == m)]
        if ref_row.empty:
            continue
        new_w = float(row_df["winkler"].iloc[0])
        old_w = float(ref_row["winkler"].iloc[0])
        rel = abs(new_w - old_w) / max(abs(old_w), 1e-8)
        max_rel_drift = max(max_rel_drift, rel)
        checks.append({"horizon": int(h), "model": str(mdl), "method": str(m), "new_winkler": new_w, "ref_winkler": old_w, "rel_drift": rel})
    return {
        "status": "checked",
        "n_checks": len(checks),
        "max_rel_drift": float(max_rel_drift),
        "passed": bool(max_rel_drift <= 5e-4),
        "details": checks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run TMLR multi-paradigm localized CP & mechanistic suites.")
    parser.add_argument("--suite", choices=["all", "A", "B"], default="all")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of Suite A datasets.")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    device = torch.device("cpu") if args.no_gpu else select_device(require_gpu=False)
    use_gpu = device.type == "cuda"
    print(f"[multiparadigm] device={device} use_gpu={use_gpu} suite={args.suite}", flush=True)

    t_start = time.perf_counter()

    if args.suite in ("all", "A"):
        suite_a_runs = discover_suite_a_runs(datasets=args.datasets)
        print(f"[Suite A+C] discovered {len(suite_a_runs)} frozen publication checkpoints", flush=True)
        SUITE_A_OUT.mkdir(parents=True, exist_ok=True)
        a_rows: list[dict[str, Any]] = []
        a_diags: list[dict[str, Any]] = []
        c_rows: list[dict[str, Any]] = []

        for idx, rinfo in enumerate(suite_a_runs, start=1):
            res_cache_file = SUITE_A_OUT / "per_origin" / rinfo["run"] / "run_result.json"
            if res_cache_file.is_file():
                cached = json.loads(res_cache_file.read_text(encoding="utf-8"))
                a_rows.extend(cached["run_rows"])
                a_diags.append(cached["diag_row"])
                c_rows.extend(cached["aci_sens_rows"])
                print(f"[Suite A+C {idx:02d}/{len(suite_a_runs)}] CACHED {rinfo['dataset']} H={rinfo['horizon']} {rinfo['model']} seed={rinfo['seed']}", flush=True)
                continue
            t0 = time.perf_counter()
            print(
                f"[Suite A+C {idx:02d}/{len(suite_a_runs)}] {rinfo['dataset']} H={rinfo['horizon']} "
                f"{rinfo['model']} seed={rinfo['seed']} ({rinfo['run']})",
                flush=True,
            )
            arrs = extract_checkpoint_arrays(rinfo, device=device, batch_size=args.batch_size)
            t_fwd = time.perf_counter() - t0
            rows_i, diag_i, aci_i = evaluate_run(
                rinfo,
                arrs,
                SUITE_A_OUT,
                use_gpu=use_gpu,
                device=device,
                run_localized=True,
                run_aci_sensitivity=True,
                verify_v3_repro=(rinfo["dataset"] in ("weather", "ETTh2", "exchange_rate") and rinfo["model"] == "cissn"),
            )
            write_json(res_cache_file, {"run_rows": rows_i, "diag_row": diag_i, "aci_sens_rows": aci_i})
            a_rows.extend(rows_i)
            a_diags.append(diag_i)
            c_rows.extend(aci_i)
            del arrs
            gc.collect()
            print(
                f"  done in {time.perf_counter() - t0:.1f}s (fwd={t_fwd:.1f}s) | "
                f"Prof.r={diag_i['profile_correlation']:.3f} calselect={diag_i['calselect_alpha0.10']} "
                f"hopcpt_b={diag_i['hopcpt_beta_a01']} repro={diag_i['v3_repro_passed']}",
                flush=True,
            )

        print("[Suite A] summarizing and running 5000-resample moving-block bootstrap...", flush=True)
        sum_a, _, _ = summarize_suite(a_rows, a_diags, SUITE_A_OUT, cross_arm_revin=False)
        print("[Suite C] summarizing ACI clipping & eta sensitivity...", flush=True)
        summarize_aci_sensitivity(c_rows, SUITE_A_OUT)
        solar_repro = verify_solar_cluster_reproduction(sum_a)
        print(f"[Suite A] Solar cluster reproduction: {solar_repro['passed']} (max_rel_drift={solar_repro.get('max_rel_drift')})", flush=True)

        write_json(
            SUITE_A_OUT / "manifest.json",
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "suite": "A+C",
                "n_runs": len(suite_a_runs),
                "alphas": list(ALPHAS),
                "seeds": list(SEEDS),
                "reservoir_seeds": list(RESERVOIR_SEEDS),
                "aci_etas": list(ACI_ETAS),
                "bootstrap": {
                    "n_boot": BOOT_N,
                    "seed": BOOT_SEED,
                    "confidence": BOOT_CONFIDENCE,
                    "multipliers": list(BOOT_MULTIPLIERS),
                },
                "test_strides": DEFAULT_TEST_STRIDES,
                "solar_cluster_reproduction": solar_repro,
                "runs": [
                    {k: (str(v) if isinstance(v, Path) else v) for k, v in r.items() if k != "config"}
                    for r in suite_a_runs
                ],
                "environment": environment_snapshot(device),
                "elapsed_seconds": float(time.perf_counter() - t_start),
            },
        )

    if args.suite in ("all", "B"):
        t_b = time.perf_counter()
        suite_b_runs = discover_suite_b_runs()
        print(f"[Suite B] discovered {len(suite_b_runs)} RevIN vs no-RevIN selection checkpoints", flush=True)
        SUITE_B_OUT.mkdir(parents=True, exist_ok=True)
        b_rows: list[dict[str, Any]] = []
        b_diags: list[dict[str, Any]] = []

        for idx, rinfo in enumerate(suite_b_runs, start=1):
            res_cache_file = SUITE_B_OUT / "per_origin" / rinfo["run"] / "run_result.json"
            if res_cache_file.is_file():
                cached = json.loads(res_cache_file.read_text(encoding="utf-8"))
                b_rows.extend(cached["run_rows"])
                b_diags.append(cached["diag_row"])
                print(f"[Suite B {idx:02d}/{len(suite_b_runs)}] CACHED {rinfo['dataset']} H={rinfo['horizon']} {rinfo['revin_arm']} seed={rinfo['seed']}", flush=True)
                continue
            t0 = time.perf_counter()
            print(
                f"[Suite B {idx:02d}/{len(suite_b_runs)}] {rinfo['dataset']} H={rinfo['horizon']} "
                f"{rinfo['revin_arm']} seed={rinfo['seed']}",
                flush=True,
            )
            arrs = extract_checkpoint_arrays(rinfo, device=device, batch_size=args.batch_size)
            rows_i, diag_i, _ = evaluate_run(
                rinfo,
                arrs,
                SUITE_B_OUT,
                use_gpu=use_gpu,
                device=device,
                run_localized=False,
                run_aci_sensitivity=False,
                verify_v3_repro=False,
            )
            write_json(res_cache_file, {"run_rows": rows_i, "diag_row": diag_i})
            b_rows.extend(rows_i)
            b_diags.append(diag_i)
            del arrs
            gc.collect()
            print(
                f"  done in {time.perf_counter() - t0:.1f}s | "
                f"state_phase_nmi={diag_i['state_phase_nmi']:.3f} "
                f"state_h1_nmi={diag_i['state_first_step_resid_nmi']:.3f} "
                f"revin_h1_nmi={diag_i['revin_stats_first_step_resid_nmi']:.3f}",
                flush=True,
            )

        print("[Suite B] summarizing mechanistic ablation + RevIN vs no-RevIN diff-in-diff bootstrap...", flush=True)
        summarize_suite(b_rows, b_diags, SUITE_B_OUT, cross_arm_revin=True)
        write_json(
            SUITE_B_OUT / "manifest.json",
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "suite": "B_mechanistic_dual_cause",
                "n_runs": len(suite_b_runs),
                "alphas": list(ALPHAS),
                "seeds": list(SEEDS),
                "bootstrap": {
                    "n_boot": BOOT_N,
                    "seed": BOOT_SEED,
                    "confidence": BOOT_CONFIDENCE,
                    "multipliers": list(BOOT_MULTIPLIERS),
                },
                "runs": [
                    {k: (str(v) if isinstance(v, Path) else v) for k, v in r.items() if k != "config"}
                    for r in suite_b_runs
                ],
                "environment": environment_snapshot(device),
                "elapsed_seconds": float(time.perf_counter() - t_b),
            },
        )

    print(f"[multiparadigm] ALL DONE in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
