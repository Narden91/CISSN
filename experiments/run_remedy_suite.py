"""Offline conformal remedy suite on ALL existing frozen checkpoints (zero retraining).

Reloads frozen checkpoints from:
  - results/tmlr_extension_20261224/prospective/checkpoints/ (45 runs: Traffic, ETTm1, ETTm2, ECL)
  - checkpoints/publication/ (33 Suite A runs: Solar, Weather, ETTh2, Exchange, ETTh1)

Verifies numeric parity against saved base per-origin arrays, scores the three remedies
(`phase_wkday`, `phase_wkday_full`, `phase_weekly_full`, `calselect_plus`, and
`phase_qaci` across eta_q in {0.0, 0.01, 0.02, 0.05} and delay-block eta_blk), computes
exact moving-block bootstrap CIs (B=5000, seed=0, m in {1, 2, 4}), and writes all outputs to
results/remedy_and_cohort2/existing_remedies/.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from cissn.baselines.dlinear import DLinear
from cissn.baselines.flat_conformal import FlatConformal
from cissn.baselines.patchtst import PatchTST
from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.localized import (
    CalSelectConformal,
    CalSelectPlusConformal,
    FullCalendarConformal,
    PhaseNormalizedConformal,
    PhaseQACIConformal,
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
from cissn.data.data_loader import get_data_loader, make_gpu_window_loader
from cissn.data.registry import get_dataset_spec
from cissn.models.encoder import DisentangledStateEncoder
from cissn.models.forecast_head import ForecastHead
from cissn.models.revin import RevIN
from cissn.utils.device import select_device
from experiments.run_benchmark import environment_snapshot, set_random_seed
from experiments.run_multiparadigm_suite import (
    SUITE_A_OUT,
    discover_suite_a_runs,
    extract_checkpoint_arrays,
)
from experiments.run_paper_suite import calibration_selection, score_bounds
from experiments.run_prospective_suite import (
    ACI_GAMMA,
    ALPHAS,
    BOOTSTRAP_MULTIPLIERS,
    BOOTSTRAP_N_BOOT,
    BOOTSTRAP_SEED,
    DEFAULT_CELL_SPECS,
    DEFAULT_OUTPUT_ROOT as PROSP_ROOT,
    PRIMARY_ALPHA,
    SEEDS,
    _extract_split_arrays,
    _paired_bootstrap_single,
    build_run_args,
    coverage_error_bootstrap,
    run_id_for,
)

DEFAULT_OUT_ROOT = Path("results/remedy_and_cohort2/existing_remedies")
QACI_ETAS: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05)
QACI_BLK_ETAS: tuple[float, ...] = (0.15, 0.20, 0.30)
SAVED_LEARNED_METHODS: tuple[str, ...] = (
    "hopcpt",
    "rescp",
    "state",
    "patchtst_kmeans",
    "patchtst_kernel",
)


def _load_prospective_arrays(
    spec,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], Path]:
    rid = run_id_for(spec, seed)
    ckpt_dir = PROSP_ROOT / "checkpoints" / rid
    base_score_dir = PROSP_ROOT / "scores" / rid
    if not (ckpt_dir / "checkpoint.pth").is_file():
        raise FileNotFoundError(f"Missing frozen prospective checkpoint: {ckpt_dir}")

    set_random_seed(seed, strict=True)
    args = build_run_args(
        spec.dataset,
        spec.horizon,
        spec.model,
        seed,
        require_gpu=(device.type == "cuda"),
    )
    period = int(get_dataset_spec(spec.dataset)["seasonal_period"])
    cal_ds, cal_loader_raw = get_data_loader(args, "cal")
    test_ds, _ = get_data_loader(args, "test")
    test_origins = np.arange(0, len(test_ds), spec.stride, dtype=np.int64)
    test_loader_raw = DataLoader(
        Subset(test_ds, test_origins.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    cal_loader = make_gpu_window_loader(cal_ds, cal_loader_raw, device)
    test_loader = make_gpu_window_loader(test_ds, test_loader_raw, device)

    revin = RevIN(num_features=args.enc_in).to(device)
    revin.load_state_dict(torch.load(ckpt_dir / "checkpoint_revin.pth", map_location=device, weights_only=True))
    revin.eval()

    if spec.model == "dlinear":
        mdl: torch.nn.Module = DLinear(
            input_dim=args.enc_in,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            output_dim=args.c_out,
            kernel_size=args.kernel_size,
        ).to(device)
        mdl.load_state_dict(torch.load(ckpt_dir / "checkpoint.pth", map_location=device, weights_only=True))
        mdl.eval()
        modules: dict[str, torch.nn.Module] = {"model": mdl, "revin": revin}
    elif spec.model == "patchtst":
        mdl = PatchTST(
            input_dim=args.enc_in,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            patch_len=args.patch_len,
            stride=args.patch_stride,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
        ).to(device)
        mdl.load_state_dict(torch.load(ckpt_dir / "checkpoint.pth", map_location=device, weights_only=True))
        mdl.eval()
        modules = {"model": mdl, "revin": revin}
    elif spec.model == "cissn":
        enc = DisentangledStateEncoder(
            input_dim=args.enc_in,
            state_dim=args.state_dim,
            hidden_dim=args.d_model,
            dropout=args.dropout,
            seasonal_period=period,
        ).to(device)
        head = ForecastHead(
            state_dim=args.state_dim,
            output_dim=args.c_out,
            horizon=args.pred_len,
            hidden_dim=args.d_model // 2,
            dropout=args.dropout,
            use_refinement=True,
        ).to(device)
        enc.load_state_dict(torch.load(ckpt_dir / "checkpoint.pth", map_location=device, weights_only=True))
        head.load_state_dict(torch.load(ckpt_dir / "checkpoint_head.pth", map_location=device, weights_only=True))
        enc.eval()
        head.eval()
        modules = {"encoder": enc, "head": head, "revin": revin}
    else:
        raise ValueError(f"Unsupported model {spec.model!r}")

    cal_ext = _extract_split_arrays(
        spec.model, modules, cal_loader, device, args.pred_len, args.features, store_pred_true=False
    )
    test_ext = _extract_split_arrays(
        spec.model, modules, test_loader, device, args.pred_len, args.features, store_pred_true=True
    )
    cal_origins = np.arange(len(cal_ds), dtype=np.int64)
    cal_ts = cal_ds._raw_dates[cal_ds.seq_len + cal_origins]
    test_ts = test_ds._raw_dates[test_ds.seq_len + test_origins]

    del modules
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "run_id": rid,
        "source_suite": "prospective_cohort1",
        "dataset": spec.dataset,
        "horizon": int(spec.horizon),
        "model": spec.model,
        "seed": int(seed),
        "stride": int(spec.stride),
        "evidence_role": spec.evidence_role,
        "period": period,
        "cal_residuals": cal_ext["residuals"],
        "test_residuals": test_ext["residuals"],
        "test_pred": test_ext["pred"],
        "test_true": test_ext["true"],
        "test_origins": test_origins,
        "cal_ts": cal_ts,
        "test_ts": test_ts,
    }, base_score_dir


def _load_pub_arrays(run_info: dict[str, Any], device: torch.device) -> tuple[dict[str, Any], Path]:
    arr = extract_checkpoint_arrays(run_info, device)
    cfg = run_info["config"]
    ds = run_info["dataset"]
    period = int(get_dataset_spec(ds)["seasonal_period"])
    args = SimpleNamespace(
        **{
            **cfg,
            "batch_size": 128,
            "num_workers": 0,
            "no_progress": True,
            "evidence_role": "descriptive",
            "require_gpu": False,
        }
    )
    cal_ds, _ = get_data_loader(args, "cal")
    test_ds, _ = get_data_loader(args, "test")
    cal_ts = cal_ds._raw_dates[cal_ds.seq_len + arr["cal_origins"]]
    test_ts = test_ds._raw_dates[test_ds.seq_len + arr["test_origins"]]
    base_score_dir = SUITE_A_OUT / "per_origin" / run_info["run"]
    return {
        "run_id": run_info["run"],
        "source_suite": "multifamily_frozen",
        "dataset": ds,
        "horizon": int(run_info["horizon"]),
        "model": run_info["model"],
        "seed": int(run_info["seed"]),
        "stride": int(run_info["test_stride"]),
        "evidence_role": run_info["evidence_role"],
        "period": period,
        "cal_residuals": arr["cal_residuals"],
        "test_residuals": arr["test_residuals"],
        "test_pred": arr["test_pred"],
        "test_true": arr["test_true"],
        "test_origins": arr["test_origins"],
        "cal_ts": cal_ts,
        "test_ts": test_ts,
    }, base_score_dir


def score_single_run(
    bundle: dict[str, Any],
    base_score_dir: Path,
    out_root: Path,
    *,
    alphas: tuple[float, ...] = ALPHAS,
    coarse_groups: int = 5,
    aci_gamma: float = ACI_GAMMA,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rid = bundle["run_id"]
    ds = bundle["dataset"]
    horizon = bundle["horizon"]
    period = bundle["period"]
    cal_res = bundle["cal_residuals"]
    test_res = bundle["test_residuals"]
    test_pred = bundle["test_pred"]
    test_true = bundle["test_true"]
    test_origins = bundle["test_origins"]

    cal_phases = phase_from_timestamps(bundle["cal_ts"], period)
    test_phases = phase_from_timestamps(bundle["test_ts"], period)
    real_cal = has_real_calendar_timestamps(ds, period)
    cal_wkday = weekday_phase_from_timestamps(bundle["cal_ts"], period) if real_cal else None
    test_wkday = weekday_phase_from_timestamps(bundle["test_ts"], period) if real_cal else None
    cal_weekly = weekly_phase_from_timestamps(bundle["cal_ts"], period) if real_cal else None
    test_weekly = weekly_phase_from_timestamps(bundle["test_ts"], period) if real_cal else None

    cond_idx, paired_idx, _ = calibration_selection(len(cal_res), stride=1)
    r_fit = np.asarray(cal_res[cond_idx])
    r_q = np.asarray(cal_res[paired_idx])
    p_fit = cal_phases[cond_idx]
    p_q = cal_phases[paired_idx]
    wk_fit = cal_wkday[cond_idx] if cal_wkday is not None else None
    wk_q = cal_wkday[paired_idx] if cal_wkday is not None else None

    phase_map = np.arange(period, dtype=np.int64) * coarse_groups // period
    ordered_q = np.sort(r_q, axis=0)

    # Fit shared D_fit-only scales once across alphas.
    pnorm_aci = PhaseNormalizedConformal(
        alpha=PRIMARY_ALPHA, period=period, mode="aci", aci_eta=aci_gamma, aci_clip_alpha=True
    ).fit_scale(r_fit, p_fit)
    qaci_model = PhaseQACIConformal(
        alpha=PRIMARY_ALPHA, period=period, coarse_groups=coarse_groups, granularity="auto", eta_q=0.02
    ).fit_scale(r_fit, p_fit, fit_wkday_phases=wk_fit)

    score_dir = out_root / "scores" / rid
    score_dir.mkdir(parents=True, exist_ok=True)
    np.save(score_dir / "test_origins.npy", test_origins)

    rows: list[dict[str, Any]] = []
    diag: dict[str, Any] = {
        "run_id": rid,
        "source_suite": bundle["source_suite"],
        "dataset": ds,
        "horizon": horizon,
        "model": bundle["model"],
        "seed": bundle["seed"],
        "stride": bundle["stride"],
        "evidence_role": bundle["evidence_role"],
        "period": period,
        "has_real_calendar": bool(real_cal),
        "n_cal": int(len(cal_res)),
        "n_fit": int(len(cond_idx)),
        "n_q": int(len(paired_idx)),
        "n_test_origins": int(len(test_origins)),
    }

    for alpha in alphas:
        a = float(alpha)
        widths: dict[str, np.ndarray] = {}

        # Base calendar & flat controls
        fl_q = FlatConformal(a)
        fl_q.fit(r_q)
        widths["flat_paired"] = np.broadcast_to(fl_q.quantile_, test_res.shape)

        fl_f = FlatConformal(a)
        fl_f.fit(cal_res)
        widths["flat_full"] = np.broadcast_to(fl_f.quantile_, test_res.shape)

        ph_q = PhaseConformal(a, period).fit(r_q, p_q, global_quantile=fl_q.quantile_, _skip_score_validation=True)
        widths["phase"] = ph_q.half_widths(test_phases)
        widths["phase_full"] = FullCalendarConformal(a, period, coarse_groups=None).fit(
            cal_res, cal_phases
        ).half_widths(test_phases)
        widths["phase_coarse"] = PhaseConformal(a, coarse_groups).fit(
            r_q, phase_map[p_q], global_quantile=fl_q.quantile_, _skip_score_validation=True
        ).half_widths(phase_map[test_phases])
        widths["phase_coarse_full"] = FullCalendarConformal(a, period, coarse_groups=coarse_groups).fit(
            cal_res, cal_phases
        ).half_widths(test_phases)

        cs1 = CalSelectConformal(a, period, coarse_groups=coarse_groups).fit(
            cal_res, cal_phases, conditioning_indices=cond_idx, paired_indices=paired_idx
        )
        widths["calselect"] = cs1.half_widths(test_phases)

        # Upgrade 1: Multi-period calendar controls (real wall-clock sub-daily datasets only)
        if real_cal and cal_wkday is not None and test_wkday is not None and cal_weekly is not None and test_weekly is not None:
            wk_q_cal = WeekdayPhaseConformal(a, period).fit(
                r_q, wk_q, global_quantile=fl_q.quantile_, _skip_score_validation=True
            )
            widths["phase_wkday"] = wk_q_cal.half_widths(test_wkday)

            wk_f_cal = WeekdayPhaseConformal(a, period).fit(
                cal_res, cal_wkday, global_quantile=fl_f.quantile_, _skip_score_validation=True
            )
            widths["phase_wkday_full"] = wk_f_cal.half_widths(test_wkday)

            w7_f_cal = WeeklyPhaseConformal(a, period).fit(
                cal_res, cal_weekly, global_quantile=fl_f.quantile_, _skip_score_validation=True
            )
            widths["phase_weekly_full"] = w7_f_cal.half_widths(test_weekly)

            if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
                diag["wkday_q_min_bin"] = wk_q_cal.min_bin_count_
                diag["wkday_q_all_supported"] = wk_q_cal.all_bins_supported_
                diag["wkday_full_min_bin"] = wk_f_cal.min_bin_count_
                diag["wkday_full_all_supported"] = wk_f_cal.all_bins_supported_
                diag["weekly_full_min_bin"] = w7_f_cal.min_bin_count_
                diag["weekly_full_all_supported"] = w7_f_cal.all_bins_supported_

        # Upgrade 2: Drift-safe CalSelect+
        cs2 = CalSelectPlusConformal(a, period, coarse_groups=coarse_groups).fit(
            cal_res,
            cal_phases,
            full_wkday_phases=cal_wkday,
            conditioning_indices=cond_idx,
            paired_indices=paired_idx,
        )
        widths["calselect_plus"] = cs2.half_widths(test_phases, test_wkday_phases=test_wkday)

        # Online clipped ACI and clipped Phase-ACI
        aci_w, _ = adaptive_conformal_quantiles(
            ordered_q, test_res, test_origins, horizon, a, aci_gamma,
            ordered_calibration_scores=ordered_q, clip_alpha=True, return_diagnostics=True,
        )
        widths["aci"] = np.broadcast_to(aci_w, test_res.shape)
        widths["phase_aci"] = pnorm_aci.calibrate(r_q, p_q, alpha=a).half_widths(
            test_phases, test_errors=test_res, test_origins=test_origins,
            horizon=horizon, aci_eta=aci_gamma, aci_clip_alpha=True,
        )

        # Upgrade 3: Unclipped quantile-space Phase-ACI+ (reuses D_fit scales, calibrates q0 per alpha!)
        qaci_model.calibrate(r_q, p_q, cal_wkday_phases=wk_q, alpha=a)
        qaci_diags_primary: dict[str, Any] = {}
        for eta_q in QACI_ETAS:
            mname = f"phase_qaci_eta{eta_q:g}"
            widths[mname] = qaci_model.half_widths(
                test_phases,
                test_wkday_phases=test_wkday,
                test_errors=test_res,
                test_origins=test_origins,
                horizon=horizon,
                eta_q=eta_q,
                normalize_by_delay=False,
            )
            if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9) and qaci_model.last_diagnostics_ is not None:
                qaci_diags_primary[mname] = dict(qaci_model.last_diagnostics_)
        for eta_blk in QACI_BLK_ETAS:
            mname = f"phase_qaci_blk{eta_blk:g}"
            widths[mname] = qaci_model.half_widths(
                test_phases,
                test_wkday_phases=test_wkday,
                test_errors=test_res,
                test_origins=test_origins,
                horizon=horizon,
                eta_q=eta_blk,
                normalize_by_delay=True,
            )
            if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9) and qaci_model.last_diagnostics_ is not None:
                qaci_diags_primary[mname] = dict(qaci_model.last_diagnostics_)

        if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
            diag["calselect_pooled_choice"] = cs1.selected_method_
            diag["calselect_plus_choice"] = cs2.selected_method_
            diag["calselect_plus_granularity"] = cs2.selected_granularity_
            diag["calselect_plus_pooling"] = cs2.selected_pooling_
            diag["qaci_scale_granularity"] = qaci_model.selected_granularity_
            for k_eta, d_eta in qaci_diags_primary.items():
                diag[f"{k_eta}_q_min"] = float(d_eta["q_min"])
                diag[f"{k_eta}_q_max"] = float(d_eta["q_max"])
                diag[f"{k_eta}_n_neg_tracker"] = int(d_eta["n_neg_tracker"])
                diag[f"{k_eta}_n_zero_neg_atoms"] = int(d_eta["n_zero_neg_atoms"])
                diag[f"{k_eta}_tracker_cov"] = float(d_eta["tracker_cov"])
                diag[f"{k_eta}_interval_cov"] = float(d_eta["interval_cov"])

        # Score and save per-origin arrays; verify parity against saved base arrays!
        per_origin_map: dict[str, np.ndarray] = {}
        for mname, hw in widths.items():
            po, _ = score_bounds(test_pred, test_true, np.broadcast_to(hw, test_res.shape), a)
            per_origin_map[mname] = po
            np.save(score_dir / f"{mname}_alpha{a:g}.npy", po)
            cov, wid, wnk = map(float, po.mean(axis=0))
            rows.append(
                {
                    "run_id": rid,
                    "source_suite": bundle["source_suite"],
                    "dataset": ds,
                    "horizon": horizon,
                    "model": bundle["model"],
                    "seed": bundle["seed"],
                    "stride": bundle["stride"],
                    "evidence_role": bundle["evidence_role"],
                    "alpha": a,
                    "method": mname,
                    "nominal_coverage": 1.0 - a,
                    "coverage": cov,
                    "absolute_coverage_error": abs(cov - (1.0 - a)),
                    "width": wid,
                    "winkler": wnk,
                    "miss": wnk - wid,
                }
            )

        # Load saved learned comparators (hopcpt, rescp, state, patchtst_*) verbatim on identical origins!
        if base_score_dir.is_dir():
            if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
                for check_m in ("flat_paired", "phase"):
                    base_f = base_score_dir / f"{check_m}_alpha{a:g}.npy"
                    if base_f.is_file():
                        base_arr = np.load(base_f)
                        max_diff = float(np.max(np.abs(base_arr - per_origin_map[check_m])))
                        mean_diff = float(np.max(np.abs(base_arr.mean(axis=0) - per_origin_map[check_m].mean(axis=0))))
                        diag[f"parity_max_abs_{check_m}"] = max_diff
                        diag[f"parity_mean_abs_{check_m}"] = mean_diff
                        if mean_diff > 1e-4 or max_diff > 1e-2:
                            raise RuntimeError(
                                f"Parity mismatch on {rid} {check_m}: mean_diff={mean_diff:.6g}, max_abs={max_diff:.6g}"
                            )
            for lm in SAVED_LEARNED_METHODS:
                lm_file = base_score_dir / f"{lm}_alpha{a:g}.npy"
                if lm_file.is_file():
                    lm_po = np.load(lm_file)
                    if lm_po.shape[0] != len(test_origins):
                        raise RuntimeError(
                            f"Origin mismatch on {rid} {lm}: saved {lm_po.shape[0]} vs {len(test_origins)}"
                        )
                    np.save(score_dir / f"{lm}_alpha{a:g}.npy", lm_po)
                    cov, wid, wnk = map(float, lm_po.mean(axis=0))
                    rows.append(
                        {
                            "run_id": rid,
                            "source_suite": bundle["source_suite"],
                            "dataset": ds,
                            "horizon": horizon,
                            "model": bundle["model"],
                            "seed": bundle["seed"],
                            "stride": bundle["stride"],
                            "evidence_role": bundle["evidence_role"],
                            "alpha": a,
                            "method": lm,
                            "nominal_coverage": 1.0 - a,
                            "coverage": cov,
                            "absolute_coverage_error": abs(cov - (1.0 - a)),
                            "width": wid,
                            "winkler": wnk,
                            "miss": wnk - wid,
                        }
                    )

    return rows, diag


def aggregate_and_bootstrap(
    runs_df: pd.DataFrame,
    diags_df: pd.DataFrame,
    out_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate 3-seed means and compute moving-block bootstrap CIs (B=5000, seed=0, m in {1,2,4})."""
    summary = (
        runs_df.groupby(
            ["source_suite", "dataset", "horizon", "model", "evidence_role", "stride", "alpha", "method"],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            nominal_coverage=("nominal_coverage", "first"),
            coverage=("coverage", "mean"),
            absolute_coverage_error=("absolute_coverage_error", "mean"),
            width=("width", "mean"),
            winkler=("winkler", "mean"),
            miss=("miss", "mean"),
        )
        .sort_values(["dataset", "horizon", "model", "alpha", "method"])
    )
    summary.to_csv(out_root / "summary.csv", index=False)

    # Moving-block bootstrap on 3-seed averaged per-origin arrays at primary alpha=0.10.
    pairs_winkler: list[tuple[str, str]] = [
        ("hopcpt", "phase"),
        ("hopcpt", "phase_wkday"),
        ("hopcpt", "phase_wkday_full"),
        ("rescp", "phase_wkday"),
        ("state", "phase_wkday"),
        ("phase_wkday", "phase"),
        ("phase_wkday_full", "phase_full"),
        ("phase_weekly_full", "phase_wkday_full"),
        ("calselect_plus", "calselect"),
        ("calselect_plus", "flat_paired"),
        ("calselect_plus", "flat_full"),
        ("calselect_plus", "phase"),
        ("calselect_plus", "phase_full"),
        ("phase_qaci_eta0.01", "aci"),
        ("phase_qaci_eta0.01", "phase_aci"),
        ("phase_qaci_eta0.01", "phase"),
        ("phase_qaci_eta0.02", "aci"),
        ("phase_qaci_eta0.02", "phase_aci"),
        ("phase_qaci_eta0.02", "phase"),
        ("phase_qaci_eta0.02", "calselect_plus"),
        ("phase_qaci_eta0.05", "aci"),
        ("phase_qaci_eta0.05", "phase_aci"),
        ("phase_qaci_eta0.05", "phase"),
        ("phase_qaci_blk0.15", "aci"),
        ("phase_qaci_blk0.15", "phase_aci"),
        ("phase_qaci_blk0.2", "aci"),
        ("phase_qaci_blk0.2", "phase_aci"),
        ("phase_qaci_blk0.2", "phase"),
        ("phase_qaci_blk0.3", "aci"),
        ("phase_qaci_blk0.3", "phase_aci"),
        ("phase_qaci_blk0.3", "phase"),
        ("phase_qaci_blk0.3", "calselect_plus"),
    ]
    pairs_cov: list[tuple[str, str]] = [
        ("phase_qaci_eta0.01", "phase"),
        ("phase_qaci_eta0.02", "phase"),
        ("phase_qaci_eta0.05", "phase"),
        ("phase_qaci_blk0.2", "phase"),
        ("phase_qaci_blk0.3", "phase"),
        ("phase_qaci_blk0.3", "aci"),
        ("phase_qaci_blk0.3", "phase_aci"),
    ]

    unc_rows: list[dict[str, Any]] = []
    cells = diags_df.groupby(["dataset", "horizon", "model", "stride", "evidence_role"], as_index=False)
    for (ds, horizon, model, stride, role), grp in cells:
        run_ids = sorted(grp["run_id"].tolist())
        # Collect available methods present across all seeds of this cell at alpha=0.10.
        method_arrays: dict[str, np.ndarray] = {}
        first_dir = out_root / "scores" / run_ids[0]
        avail = sorted(
            p.name.replace("_alpha0.1.npy", "")
            for p in first_dir.glob("*_alpha0.1.npy")
        )
        for m in avail:
            arrs = []
            ok = True
            for rid in run_ids:
                fp = out_root / "scores" / rid / f"{m}_alpha0.1.npy"
                if not fp.is_file():
                    ok = False
                    break
                arrs.append(np.load(fp))
            if ok:
                method_arrays[m] = np.mean(np.stack(arrs, axis=0), axis=0)

        n_orig = next(iter(method_arrays.values())).shape[0]
        for mult in BOOTSTRAP_MULTIPLIERS:
            blk = max(1, int(math.ceil(mult * int(horizon) / int(stride))))
            if blk > n_orig:
                continue
            for ma, mb in pairs_winkler:
                if ma not in method_arrays or mb not in method_arrays:
                    continue
                st = _paired_bootstrap_single(
                    method_arrays[ma][:, 2],
                    method_arrays[mb][:, 2],
                    blk,
                    n_boot=BOOTSTRAP_N_BOOT,
                    seed=BOOTSTRAP_SEED,
                    confidence=0.95,
                )
                unc_rows.append(
                    {
                        "dataset": ds,
                        "horizon": int(horizon),
                        "model": model,
                        "evidence_role": role,
                        "kind": "paired_winkler",
                        "method_a": ma,
                        "method_b": mb,
                        "block_multiplier": int(mult),
                        **st,
                    }
                )
            for ma, mb in pairs_cov:
                if ma not in method_arrays or mb not in method_arrays:
                    continue
                st = coverage_error_bootstrap(
                    method_arrays[ma][:, 0],
                    method_arrays[mb][:, 0],
                    1.0 - PRIMARY_ALPHA,
                    blk,
                    n_boot=BOOTSTRAP_N_BOOT,
                    seed=BOOTSTRAP_SEED,
                    confidence=0.95,
                )
                unc_rows.append(
                    {
                        "dataset": ds,
                        "horizon": int(horizon),
                        "model": model,
                        "evidence_role": role,
                        "kind": "coverage_error",
                        "method_a": ma,
                        "method_b": mb,
                        "block_multiplier": int(mult),
                        **st,
                    }
                )

    unc_df = pd.DataFrame(unc_rows)
    unc_df.to_csv(out_root / "uncertainty.csv", index=False)
    return summary, unc_df


def update_qaci_blk_for_run(
    bundle: dict[str, Any],
    out_root: Path,
    cached: dict[str, Any],
    *,
    alphas: tuple[float, ...] = ALPHAS,
    coarse_groups: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fast incremental patch: add delay-block-normalized phase_qaci_blk* to an already-cached run."""
    rid = bundle["run_id"]
    ds = bundle["dataset"]
    horizon = bundle["horizon"]
    period = bundle["period"]
    cal_res = bundle["cal_residuals"]
    test_res = bundle["test_residuals"]
    test_pred = bundle["test_pred"]
    test_true = bundle["test_true"]
    test_origins = bundle["test_origins"]

    cal_phases = phase_from_timestamps(bundle["cal_ts"], period)
    test_phases = phase_from_timestamps(bundle["test_ts"], period)
    real_cal = has_real_calendar_timestamps(ds, period)
    cal_wkday = weekday_phase_from_timestamps(bundle["cal_ts"], period) if real_cal else None
    test_wkday = weekday_phase_from_timestamps(bundle["test_ts"], period) if real_cal else None

    cond_idx, paired_idx, _ = calibration_selection(len(cal_res), stride=1)
    r_fit, r_q = np.asarray(cal_res[cond_idx]), np.asarray(cal_res[paired_idx])
    p_fit, p_q = cal_phases[cond_idx], cal_phases[paired_idx]
    wk_fit = cal_wkday[cond_idx] if cal_wkday is not None else None
    wk_q = cal_wkday[paired_idx] if cal_wkday is not None else None

    # Reuse already-selected scale granularity stored in cached['diag'] to skip D_fit,1->D_fit,2 search!
    cached_gran = cached["diag"].get("qaci_scale_granularity", "auto")
    qaci_model = PhaseQACIConformal(
        alpha=PRIMARY_ALPHA, period=period, coarse_groups=coarse_groups, granularity=cached_gran
    ).fit_scale(r_fit, p_fit, fit_wkday_phases=wk_fit)

    score_dir = out_root / "scores" / rid
    new_names = {f"phase_qaci_blk{e:g}" for e in QACI_BLK_ETAS}
    rows = [r for r in cached["rows"] if r["method"] not in new_names]
    diag = dict(cached["diag"])

    for alpha in alphas:
        a = float(alpha)
        qaci_model.calibrate(r_q, p_q, cal_wkday_phases=wk_q, alpha=a)
        for eta_blk in QACI_BLK_ETAS:
            mname = f"phase_qaci_blk{eta_blk:g}"
            hw = qaci_model.half_widths(
                test_phases,
                test_wkday_phases=test_wkday,
                test_errors=test_res,
                test_origins=test_origins,
                horizon=horizon,
                eta_q=eta_blk,
                normalize_by_delay=True,
            )
            po, _ = score_bounds(test_pred, test_true, np.broadcast_to(hw, test_res.shape), a)
            np.save(score_dir / f"{mname}_alpha{a:g}.npy", po)
            cov, wid, wnk = map(float, po.mean(axis=0))
            rows.append(
                {
                    "run_id": rid,
                    "source_suite": bundle["source_suite"],
                    "dataset": ds,
                    "horizon": horizon,
                    "model": bundle["model"],
                    "seed": bundle["seed"],
                    "stride": bundle["stride"],
                    "evidence_role": bundle["evidence_role"],
                    "alpha": a,
                    "method": mname,
                    "nominal_coverage": 1.0 - a,
                    "coverage": cov,
                    "absolute_coverage_error": abs(cov - (1.0 - a)),
                    "width": wid,
                    "winkler": wnk,
                    "miss": wnk - wid,
                }
            )
            if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9) and qaci_model.last_diagnostics_ is not None:
                d_eta = qaci_model.last_diagnostics_
                diag[f"{mname}_delay_count"] = int(d_eta["delay_count"])
                diag[f"{mname}_q_min"] = float(d_eta["q_min"])
                diag[f"{mname}_q_max"] = float(d_eta["q_max"])
                diag[f"{mname}_n_neg_tracker"] = int(d_eta["n_neg_tracker"])
                diag[f"{mname}_n_zero_neg_atoms"] = int(d_eta["n_zero_neg_atoms"])
                diag[f"{mname}_tracker_cov"] = float(d_eta["tracker_cov"])
                diag[f"{mname}_interval_cov"] = float(d_eta["interval_cov"])
    return rows, diag


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score conformal remedies on existing frozen checkpoints.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--include-etth1", action="store_true", default=True)
    parser.add_argument("--update-qaci-only", action="store_true", default=False)
    args = parser.parse_args(argv)

    t0 = time.time()
    out_root: Path = args.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    device = select_device(require_gpu=False)
    print(f"[remedy_suite] device={device}, out_root={out_root}, update_qaci_only={args.update_qaci_only}", flush=True)

    all_rows: list[dict[str, Any]] = []
    all_diags: list[dict[str, Any]] = []

    # 1. All 45 frozen Cohort 1 prospective checkpoints (Traffic, ETTm1, ETTm2, ECL)
    for spec in DEFAULT_CELL_SPECS:
        for seed in SEEDS:
            rid = run_id_for(spec, seed)
            done_f = out_root / "scores" / rid / "_done.json"
            if done_f.is_file():
                cached = json.loads(done_f.read_text(encoding="utf-8"))
                has_blk = any(r["method"] == "phase_qaci_blk0.3" for r in cached["rows"])
                if not args.update_qaci_only or has_blk:
                    all_rows.extend(cached["rows"])
                    all_diags.append(cached["diag"])
                    print(f"  [cache] {rid}", flush=True)
                    continue
                t_run = time.time()
                bundle, _ = _load_prospective_arrays(spec, seed, device)
                rows, diag = update_qaci_blk_for_run(bundle, out_root, cached)
                done_f.write_text(json.dumps({"rows": rows, "diag": diag}), encoding="utf-8")
                all_rows.extend(rows)
                all_diags.append(diag)
                print(f"  [qaci ] {rid:26s} ({time.time()-t_run:.1f}s)", flush=True)
                del bundle
                gc.collect()
                continue
            t_run = time.time()
            bundle, base_dir = _load_prospective_arrays(spec, seed, device)
            rows, diag = score_single_run(bundle, base_dir, out_root)
            done_f.write_text(json.dumps({"rows": rows, "diag": diag}), encoding="utf-8")
            all_rows.extend(rows)
            all_diags.append(diag)
            print(
                f"  [prosp] {bundle['run_id']:26s} | cs+={diag['calselect_plus_choice']:18s} | "
                f"qaci_g={diag['qaci_scale_granularity']:12s} | "
                f"parity_fp={diag.get('parity_max_abs_flat_paired', -1):.2e} ({time.time()-t_run:.1f}s)",
                flush=True,
            )
            del bundle
            gc.collect()

    # 2. All 33 frozen Suite A publication checkpoints (Solar, Weather, ETTh2, Exchange, ETTh1)
    suite_a_runs = discover_suite_a_runs(include_etth1_diag=args.include_etth1)
    for run_info in suite_a_runs:
        rid = run_info["run"]
        done_f = out_root / "scores" / rid / "_done.json"
        if done_f.is_file():
            cached = json.loads(done_f.read_text(encoding="utf-8"))
            has_blk = any(r["method"] == "phase_qaci_blk0.3" for r in cached["rows"])
            if not args.update_qaci_only or has_blk:
                all_rows.extend(cached["rows"])
                all_diags.append(cached["diag"])
                print(f"  [cache] {rid}", flush=True)
                continue
            t_run = time.time()
            bundle, _ = _load_pub_arrays(run_info, device)
            rows, diag = update_qaci_blk_for_run(bundle, out_root, cached)
            done_f.write_text(json.dumps({"rows": rows, "diag": diag}), encoding="utf-8")
            all_rows.extend(rows)
            all_diags.append(diag)
            print(f"  [qaci ] {bundle['dataset']:13s} H={bundle['horizon']:3d} {bundle['model']:8s} s={bundle['seed']:3d} ({time.time()-t_run:.1f}s)", flush=True)
            del bundle
            gc.collect()
            continue
        t_run = time.time()
        bundle, base_dir = _load_pub_arrays(run_info, device)
        rows, diag = score_single_run(bundle, base_dir, out_root)
        done_f.write_text(json.dumps({"rows": rows, "diag": diag}), encoding="utf-8")
        all_rows.extend(rows)
        all_diags.append(diag)
        print(
            f"  [pub  ] {bundle['dataset']:13s} H={bundle['horizon']:3d} {bundle['model']:8s} s={bundle['seed']:3d} | "
            f"cs+={diag['calselect_plus_choice']:18s} | qaci_g={diag['qaci_scale_granularity']:12s} | "
            f"parity_fp={diag.get('parity_max_abs_flat_paired', -1):.2e} ({time.time()-t_run:.1f}s)",
            flush=True,
        )
        del bundle
        gc.collect()

    runs_df = pd.DataFrame(all_rows)
    diags_df = pd.DataFrame(all_diags)
    runs_df.to_csv(out_root / "runs.csv", index=False)
    diags_df.to_csv(out_root / "diagnostics.csv", index=False)

    summary, unc_df = aggregate_and_bootstrap(runs_df, diags_df, out_root)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - t0),
        "n_runs": int(len(all_diags)),
        "n_summary_rows": int(len(summary)),
        "n_uncertainty_rows": int(len(unc_df)),
        "qaci_etas": list(QACI_ETAS),
        "bootstrap": {
            "n_boot": BOOTSTRAP_N_BOOT,
            "seed": BOOTSTRAP_SEED,
            "multipliers": list(BOOTSTRAP_MULTIPLIERS),
        },
        "environment": environment_snapshot(device),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[remedy_suite] DONE: {len(all_diags)} runs in {time.time()-t0:.1f}s -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
