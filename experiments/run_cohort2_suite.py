"""Cohort 2 Prospective Confirmatory Suite (`aus_elec`, `beijing_air`).

Verifies the exact SHA-256 digest of `docs/protocol_cohort2_aus_beijing.md`
before opening any dataset split, trains all 3 RevIN forecasters (`dlinear`,
`patchtst`, `cissn`) x 3 seeds (`42, 123, 456`) across 12 cells (36 runs), scores
all matched diurnal + multi-period (`phase_wkday`, `phase_wkday_full`,
`phase_weekly_full`), `CalSelect+`, unclipped delay-block-normalized `Phase-ACI+`
(`eta_blk = 0.30`), and multi-family localized proxies (unified 5-seed ResCP
half-width averaging), verifies the deterministic tracker bound on 36/36
runs, and writes `cohort2_verdict.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from cissn.baselines.flat_conformal import FlatConformal
from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.localized import (
    CalSelectPlusConformal,
    PhaseQACIConformal,
    _mean_winkler_from_residuals,
)
from cissn.conformal.phase import (
    WeekdayPhaseConformal,
    WeeklyPhaseConformal,
    phase_from_timestamps,
    weekday_phase_from_timestamps,
    weekly_phase_from_timestamps,
)
from cissn.data.data_loader import get_data_loader, make_gpu_window_loader
from cissn.data.registry import get_dataset_spec
from cissn.evaluation.inference import _prefix_block_means
from cissn.evaluation.metrics import mean_squared_error
from cissn.evaluation.sanity import check_forecast_sanity, check_structural_validity
from cissn.utils.device import select_device
from experiments.run_benchmark import environment_snapshot, set_random_seed
from experiments.run_paper_suite import (
    calendar_diagnostic,
    calibration_selection,
    score_bounds,
)
from experiments.run_prospective_suite import (
    ACI_GAMMA,
    ALPHAS,
    BOOTSTRAP_MULTIPLIERS,
    BOOTSTRAP_N_BOOT,
    BOOTSTRAP_SEED,
    H1_LEARNED_COMPARATORS,
    PRIMARY_ALPHA,
    PROF_R_THRESHOLD,
    SEEDS,
    RunCellSpec,
    _extract_split_arrays,
    _paired_bootstrap_single,
    _train_cissn,
    _train_dlinear_or_patchtst,
    _write_json,
    build_run_args,
    compute_within_step_diagnostics,
    coverage_error_bootstrap,
    holm_step_down,
    methods_for_model as base_methods_for_model,
    run_id_for,
    score_run_all_alphas,
    verify_prespecification_lock,
)

PROTOCOL_COHORT2_PATH = Path("docs/protocol_cohort2_aus_beijing.md")
LOCKED_PROTOCOL_COHORT2_SHA256 = "624e2741ab295649fd37d788e0332c56f0097c10a1b900fe2499eb640bd27baa"
DEFAULT_COHORT2_OUTPUT_ROOT = Path("results/remedy_and_cohort2/cohort2")

FIXED_ETA_BLK: float = 0.30
QACI_SENSITIVITY_ETAS: tuple[float, ...] = (0.15, 0.20, 0.30)

COHORT2_EXTRA_COMMON_METHODS: tuple[str, ...] = (
    "phase_wkday",
    "phase_wkday_full",
    "phase_weekly_full",
    "calselect_plus",
    "aci_unclipped",
    "phase_qaci",
)

COHORT2_CELL_SPECS: tuple[RunCellSpec, ...] = (
    # Australian Electricity Demand (Monash/AEMO, 30-min, T=48, 2T=96, stride=23)
    RunCellSpec("aus_elec", 96, "dlinear", 23, "cohort2_aus_elec"),
    RunCellSpec("aus_elec", 96, "patchtst", 23, "cohort2_aus_elec"),
    RunCellSpec("aus_elec", 96, "cissn", 23, "cohort2_aus_elec"),
    RunCellSpec("aus_elec", 336, "dlinear", 23, "cohort2_aus_elec"),
    RunCellSpec("aus_elec", 336, "patchtst", 23, "cohort2_aus_elec"),
    RunCellSpec("aus_elec", 336, "cissn", 23, "cohort2_aus_elec"),
    # Beijing Multi-Site Air Quality (UCI 501, 1h, T=24, 2T=48, stride=23; H=336 excluded <25 eff blocks)
    RunCellSpec("beijing_air", 96, "dlinear", 23, "cohort2_beijing_air"),
    RunCellSpec("beijing_air", 96, "patchtst", 23, "cohort2_beijing_air"),
    RunCellSpec("beijing_air", 96, "cissn", 23, "cohort2_beijing_air"),
    RunCellSpec("beijing_air", 192, "dlinear", 23, "cohort2_beijing_air"),
    RunCellSpec("beijing_air", 192, "patchtst", 23, "cohort2_beijing_air"),
    RunCellSpec("beijing_air", 192, "cissn", 23, "cohort2_beijing_air"),
)


def cohort2_methods_for_model(model: str) -> tuple[str, ...]:
    return base_methods_for_model(model) + COHORT2_EXTRA_COMMON_METHODS


def verify_theorem3_per_cell(
    q0: np.ndarray,
    norm_test_errors: np.ndarray,
    origins: np.ndarray,
    horizon: int,
    alpha: float,
    eta_blk: float,
    *,
    gamma_floor: float = 1e-3,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Deterministically verify Theorem 3 tracker bounds & O(1/N_eff) coverage on every (h, d) cell."""
    n_test = norm_test_errors.shape[0]
    min_step = int(np.min(np.diff(origins))) if n_test > 1 else 1
    K = max(1, int(math.ceil(horizon / min_step)))
    q_step = np.maximum(q0, float(gamma_floor))
    gamma = (float(eta_blk) / float(K)) * q_step

    q_trk = q0.copy()
    q_min_cell = q0.copy()
    q_max_cell = q0.copy()
    err_trk_sum = np.zeros_like(q0, dtype=np.float64)
    err_int_sum = np.zeros_like(q0, dtype=np.float64)
    pending: deque[tuple[int, np.ndarray]] = deque()

    for j in range(n_test):
        while pending and origins[pending[0][0]] + horizon <= origins[j]:
            _, err_i = pending.popleft()
            q_trk = q_trk + gamma * (err_i - alpha)
        q_min_cell = np.minimum(q_min_cell, q_trk)
        q_max_cell = np.maximum(q_max_cell, q_trk)
        hw_j = np.maximum(0.0, q_trk)
        et = (norm_test_errors[j] > q_trk).astype(np.float64)
        ei = (norm_test_errors[j] > hw_j).astype(np.float64)
        err_trk_sum += et
        err_int_sum += ei
        pending.append((j, et))

    B_cell = norm_test_errors.max(axis=0)
    n_eff = float(n_test) / float(K)
    # Exact Theorem 3 per-cell bounds
    low_q_bound = -eta_blk * alpha * q_step
    high_q_bound = np.maximum(q0, B_cell) + eta_blk * (1.0 - alpha) * q_step
    q_low_ok = bool(np.all(q_min_cell >= low_q_bound - tol))
    q_high_ok = bool(np.all(q_max_cell <= high_q_bound + tol))

    err_trk_mean = err_trk_sum / float(n_test)
    err_int_mean = err_int_sum / float(n_test)
    cov_low_bound = -(q0 / q_step + alpha * eta_blk) / (eta_blk * n_eff)
    cov_high_bound = (np.maximum(B_cell - q0, 0.0) / q_step + (1.0 - alpha) * eta_blk) / (eta_blk * n_eff)
    cov_low_ok = bool(np.all((err_trk_mean - alpha) >= cov_low_bound - tol))
    cov_high_ok = bool(np.all((err_trk_mean - alpha) <= cov_high_bound + tol))
    int_ge_trk_ok = bool(np.all((1.0 - err_int_mean) >= (1.0 - err_trk_mean) - tol))

    all_passed = q_low_ok and q_high_ok and cov_low_ok and cov_high_ok and int_ge_trk_ok
    return {
        "theorem3_all_cells_passed": bool(all_passed),
        "n_clipped": 0,
        "delay_K": int(K),
        "n_eff": float(n_eff),
        "n_cells_checked": int(q0.size),
        "q_low_ok": q_low_ok,
        "q_high_ok": q_high_ok,
        "cov_low_ok": cov_low_ok,
        "cov_high_ok": cov_high_ok,
        "int_ge_trk_ok": int_ge_trk_ok,
        "max_q_low_violation": float(np.max(low_q_bound - q_min_cell)),
        "max_q_high_violation": float(np.max(q_max_cell - high_q_bound)),
        "max_cov_low_violation": float(np.max(cov_low_bound - (err_trk_mean - alpha))),
        "max_cov_high_violation": float(np.max((err_trk_mean - alpha) - cov_high_bound)),
    }


def _count_unique_origin_widths(widths: np.ndarray) -> int:
    """Count distinct origin-level mean half-widths (rounded to 1e-10) to detect 1-cluster collapse."""
    origin_means = np.mean(widths, axis=tuple(range(1, widths.ndim)), dtype=np.float64)
    return int(np.unique(np.round(origin_means, 10)).size)


def run_single_seed_cohort2(
    spec: RunCellSpec,
    seed: int,
    output_root: Path,
    device: torch.device,
    *,
    alphas: tuple[float, ...] = ALPHAS,
    aci_gamma: float = ACI_GAMMA,
    eta_blk: float = FIXED_ETA_BLK,
    force: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rid = run_id_for(spec, seed)
    run_dir = output_root / "runs" / rid
    score_dir = output_root / "scores" / rid
    ckpt_dir = output_root / "checkpoints" / rid
    done_marker = run_dir / "run_summary.json"

    if done_marker.is_file() and not force:
        cached = json.loads(done_marker.read_text(encoding="utf-8"))
        if cached.get("structural_passed"):
            print(f"[resume] skipping completed {rid}", flush=True)
            return cached["rows"], cached["diagnostic"]

    run_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    args = build_run_args(
        spec.dataset,
        spec.horizon,
        spec.model,
        seed,
        require_gpu=(device.type == "cuda"),
    )
    ds_spec = get_dataset_spec(spec.dataset)
    period = int(ds_spec["seasonal_period"])

    train_ds, train_loader_raw = get_data_loader(args, "train")
    val_ds, val_loader_raw = get_data_loader(args, "val")
    cal_ds, cal_loader_raw = get_data_loader(args, "cal")
    test_ds, _ = get_data_loader(args, "test")

    test_origins = np.arange(0, len(test_ds), spec.stride, dtype=np.int64)
    test_subset = Subset(test_ds, test_origins.tolist())
    test_loader_raw = DataLoader(
        test_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    train_loader = make_gpu_window_loader(train_ds, train_loader_raw, device)
    val_loader = make_gpu_window_loader(val_ds, val_loader_raw, device)
    cal_loader = make_gpu_window_loader(cal_ds, cal_loader_raw, device)
    test_loader = make_gpu_window_loader(test_ds, test_loader_raw, device)

    cal_origins = np.arange(len(cal_ds), dtype=np.int64)
    cal_ts = cal_ds._raw_dates[cal_ds.seq_len + cal_origins]
    test_ts = test_ds._raw_dates[test_ds.seq_len + test_origins]
    cal_phases = phase_from_timestamps(cal_ts, period)
    test_phases = phase_from_timestamps(test_ts, period)
    cal_wkday = weekday_phase_from_timestamps(cal_ts, period)
    test_wkday = weekday_phase_from_timestamps(test_ts, period)
    cal_weekly = weekly_phase_from_timestamps(cal_ts, period)
    test_weekly = weekly_phase_from_timestamps(test_ts, period)

    # Train with structural_passed check and single retry.
    sanity: dict[str, Any] = {"structural_passed": False}
    cal_ext: dict[str, np.ndarray] = {}
    test_ext: dict[str, np.ndarray] = {}
    history: list[dict[str, Any]] = []
    train_seconds = 0.0
    attempts = 0

    for attempt in (1, 2):
        attempts = attempt
        set_random_seed(seed, strict=True)
        attempt_ckpt = ckpt_dir if attempt == 1 else ckpt_dir / "retry2"
        if spec.model == "cissn":
            enc, head, revin, history, train_seconds = _train_cissn(
                args, period, train_loader, val_loader, attempt_ckpt, device
            )
            modules: dict[str, torch.nn.Module] = {"encoder": enc, "head": head, "revin": revin}
        else:
            mdl, revin, history, train_seconds = _train_dlinear_or_patchtst(
                args, train_loader, val_loader, attempt_ckpt, device
            )
            modules = {"model": mdl, "revin": revin}

        cal_ext = _extract_split_arrays(
            spec.model, modules, cal_loader, device, args.pred_len, args.features, store_pred_true=False
        )
        test_ext = _extract_split_arrays(
            spec.model, modules, test_loader, device, args.pred_len, args.features, store_pred_true=True
        )
        sanity = check_forecast_sanity(
            preds=test_ext["pred"],
            trues=test_ext["true"],
            history=history,
            y_train=train_ds.data_y,
            seasonal_period=period,
            horizon=args.pred_len,
            total_epochs=args.train_epochs,
        )
        del modules
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if sanity["structural_passed"]:
            break

    _write_json(run_dir / "history.json", history)
    _write_json(run_dir / "sanity.json", sanity)

    if not sanity["structural_passed"]:
        diag = {
            "run_id": rid,
            "dataset": spec.dataset,
            "horizon": int(spec.horizon),
            "model": spec.model,
            "seed": int(seed),
            "evidence_role": spec.evidence_role,
            "structural_passed": False,
            "attempts": attempts,
            "excluded_structural": True,
        }
        _write_json(done_marker, {"structural_passed": False, "rows": [], "diagnostic": diag})
        return [], diag

    np.save(score_dir / "test_origins.npy", test_origins)
    np.save(score_dir / "test_phases.npy", test_phases)
    np.save(score_dir / "test_wkday_phases.npy", test_wkday)
    np.save(score_dir / "test_true_checksum.npy", np.array([float(test_ext["true"].sum(dtype=np.float64))]))

    conditioning, paired, _ = calibration_selection(len(cal_ext["residuals"]), stride=1)
    cal_diag_diurnal = calendar_diagnostic(
        cal_ext["residuals"], cal_phases, conditioning, paired, period, groups=5, seed=0
    )
    cal_diag_2t = calendar_diagnostic(
        cal_ext["residuals"], cal_wkday, conditioning, paired, 2 * period, groups=5, seed=0
    )
    _write_json(run_dir / "calendar_diagnostic.json", {"diurnal": cal_diag_diurnal, "wkday_2T": cal_diag_2t})

    test_pred = test_ext["pred"]
    test_true = test_ext["true"]
    test_res = test_ext["residuals"]
    cal_res = cal_ext["residuals"]
    mae_val = float(np.sum(test_res, dtype=np.float64) / test_res.size)
    mse_val = float(mean_squared_error(test_true, test_pred))

    # 1. Score all base calibrators (uses unified 5-seed ResCP half-width averaging)
    widths_by_alpha, primary_meta = score_run_all_alphas(
        model_name=spec.model,
        alphas=alphas,
        period=period,
        n_clusters=5,
        seed=seed,
        aci_gamma=aci_gamma,
        horizon=args.pred_len,
        cal_x=cal_ext["x"],
        cal_revin_stats=cal_ext["revin_stats"],
        cal_residuals=cal_res,
        cal_phases=cal_phases,
        cal_states=cal_ext.get("states"),
        test_x=test_ext["x"],
        test_revin_stats=test_ext["revin_stats"],
        test_residuals=test_res,
        test_phases=test_phases,
        test_origins=test_origins,
        test_states=test_ext.get("states"),
        use_gpu=(device.type == "cuda"),
        gpu_device=device if device.type == "cuda" else None,
    )

    # 2. Score all Cohort 2 remedy calibrators on identical residuals & splits
    r_fit, r_q = cal_res[conditioning], cal_res[paired]
    p_fit, p_q = cal_phases[conditioning], cal_phases[paired]
    wk_fit, wk_q = cal_wkday[conditioning], cal_wkday[paired]
    ordered_q = np.sort(r_q, axis=0)

    qaci_model = PhaseQACIConformal(
        alpha=PRIMARY_ALPHA, period=period, coarse_groups=5, granularity="auto",
        eta_q=eta_blk, normalize_by_delay=True,
    ).fit_scale(r_fit, p_fit, fit_wkday_phases=wk_fit)

    cohort2_primary_meta: dict[str, Any] = {
        "qaci_scale_granularity": qaci_model.selected_granularity_,
        "qaci_scale_val_scores": qaci_model.granularity_val_scores_,
    }
    qaci_sens_rows: list[dict[str, Any]] = []

    for alpha in alphas:
        a = float(alpha)
        wmap = widths_by_alpha[a]

        fl_q = FlatConformal(a)
        fl_q.fit(r_q)
        fl_f = FlatConformal(a)
        fl_f.fit(cal_res)

        wk_q_cal = WeekdayPhaseConformal(a, period).fit(
            r_q, wk_q, global_quantile=fl_q.quantile_, _skip_score_validation=True
        )
        wmap["phase_wkday"] = wk_q_cal.half_widths(test_wkday)

        wk_f_cal = WeekdayPhaseConformal(a, period).fit(
            cal_res, cal_wkday, global_quantile=fl_f.quantile_, _skip_score_validation=True
        )
        wmap["phase_wkday_full"] = wk_f_cal.half_widths(test_wkday)

        w7_f_cal = WeeklyPhaseConformal(a, period).fit(
            cal_res, cal_weekly, global_quantile=fl_f.quantile_, _skip_score_validation=True
        )
        wmap["phase_weekly_full"] = w7_f_cal.half_widths(test_weekly)

        csp = CalSelectPlusConformal(a, period, coarse_groups=5).fit(
            cal_res, cal_phases, full_wkday_phases=cal_wkday,
            conditioning_indices=conditioning, paired_indices=paired,
        )
        wmap["calselect_plus"] = csp.half_widths(test_phases, test_wkday_phases=test_wkday)

        aci_u_w, aci_u_diag = adaptive_conformal_quantiles(
            ordered_q, test_res, test_origins, args.pred_len, a, aci_gamma,
            ordered_calibration_scores=ordered_q, clip_alpha=False, return_diagnostics=True,
        )
        wmap["aci_unclipped"] = np.broadcast_to(aci_u_w, test_res.shape)

        qaci_model.calibrate(r_q, p_q, cal_wkday_phases=wk_q, alpha=a)
        wmap["phase_qaci"] = qaci_model.half_widths(
            test_phases, test_wkday_phases=test_wkday, test_errors=test_res,
            test_origins=test_origins, horizon=args.pred_len, eta_q=eta_blk, normalize_by_delay=True,
        )

        if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
            cohort2_primary_meta["wkday_q_min_bin"] = wk_q_cal.min_bin_count_
            cohort2_primary_meta["wkday_q_all_supported"] = wk_q_cal.all_bins_supported_
            cohort2_primary_meta["wkday_full_min_bin"] = wk_f_cal.min_bin_count_
            cohort2_primary_meta["weekly_full_min_bin"] = w7_f_cal.min_bin_count_
            cohort2_primary_meta["calselect_plus_choice"] = csp.selected_method_
            cohort2_primary_meta["calselect_plus_granularity"] = csp.selected_granularity_
            cohort2_primary_meta["calselect_plus_pooling"] = csp.selected_pooling_
            cohort2_primary_meta["calselect_plus_val_scores"] = csp.validation_scores_
            cohort2_primary_meta["aci_unclipped_diag"] = dict(aci_u_diag)
            cohort2_primary_meta["phase_qaci_diag"] = dict(qaci_model.last_diagnostics_ or {})

            # Exact deterministic Theorem 3 verification on every (h, d) cell!
            b_test, _ = qaci_model._bin_ids(qaci_model.selected_granularity_, test_phases, test_wkday)
            assert qaci_model.scales_ is not None and qaci_model.norm_quantile_ is not None
            norm_test_e = test_res.astype(np.float64) / qaci_model.scales_[b_test]
            thm3_check = verify_theorem3_per_cell(
                qaci_model.norm_quantile_, norm_test_e, test_origins, args.pred_len, a, eta_blk
            )
            cohort2_primary_meta["theorem3_check"] = thm3_check
            _write_json(run_dir / "theorem3_verification.json", thm3_check)

            # Descriptive Phase-ACI+ eta_blk sensitivity
            for eb in QACI_SENSITIVITY_ETAS:
                hw_s = qaci_model.half_widths(
                    test_phases, test_wkday_phases=test_wkday, test_errors=test_res,
                    test_origins=test_origins, horizon=args.pred_len, eta_q=eb, normalize_by_delay=True,
                )
                po_s, _ = score_bounds(test_pred, test_true, hw_s, a)
                c_s, w_s, wk_s = map(float, po_s.mean(axis=0))
                qaci_sens_rows.append(
                    {
                        "run_id": rid,
                        "dataset": spec.dataset,
                        "horizon": int(spec.horizon),
                        "model": spec.model,
                        "seed": int(seed),
                        "evidence_role": spec.evidence_role,
                        "stride": int(spec.stride),
                        "method": "phase_qaci",
                        "alpha": a,
                        "eta": float(eb),
                        "clip_alpha": False,
                        "coverage": c_s,
                        "absolute_coverage_error": float(abs(c_s - (1.0 - a))),
                        "width": w_s,
                        "winkler": wk_s,
                        "miss": float(wk_s - w_s),
                        **dict(qaci_model.last_diagnostics_ or {}),
                    }
                )

    # Within-step residual NMI / AMI diagnostics
    if "test_state_labels" in primary_meta:
        cluster_source = "cissn_state" if spec.model == "cissn" else "patchtst_kmeans"
        lbls = np.asarray(primary_meta["test_state_labels"])
    else:
        cluster_source = "revin_kmeans"
        lbls = np.asarray(primary_meta["test_revin_labels"])
    state_diag_extra = compute_within_step_diagnostics(
        cal_res[paired], test_res, test_phases, lbls, period, n_groups=5, cluster_source=cluster_source
    )
    _write_json(run_dir / "within_step_diagnostics.json", state_diag_extra)

    # Combine ACI sensitivity (clipped/unclipped base + phase_qaci eta_blk sensitivity)
    aci_sens_rows: list[dict[str, Any]] = []
    for rec in primary_meta.get("aci_sensitivity", []):
        aci_sens_rows.append(
            {
                "run_id": rid,
                "dataset": spec.dataset,
                "horizon": int(spec.horizon),
                "model": spec.model,
                "seed": int(seed),
                "evidence_role": spec.evidence_role,
                "stride": int(spec.stride),
                **rec,
            }
        )
    aci_sens_rows.extend(qaci_sens_rows)
    _write_json(run_dir / "aci_sensitivity.json", aci_sens_rows)

    # Score all methods and record n_unique_test_widths collapse guard at primary alpha!
    expected_methods = cohort2_methods_for_model(spec.model)
    rows: list[dict[str, Any]] = []
    unique_width_counts: dict[str, int] = {}
    discrete_to_audit = {"revin_kmeans", "state", "patchtst_kmeans", "phase_coarse", "phase", "phase_wkday"}

    for alpha in alphas:
        a = float(alpha)
        widths_map = widths_by_alpha[a]
        missing = [m for m in expected_methods if m not in widths_map]
        if missing:
            raise RuntimeError(f"Missing scored methods for {rid} alpha={a}: {missing}")
        for method in expected_methods:
            w = np.broadcast_to(widths_map[method], test_pred.shape)
            sv = check_structural_validity(test_pred, test_true, test_pred - w, test_pred + w)
            if not sv["passed"]:
                raise RuntimeError(f"Method {method} failed structural validity on {rid}: {sv['failures']}")
            if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9) and method in discrete_to_audit:
                unique_width_counts[f"n_unique_widths_{method}"] = _count_unique_origin_widths(w)
            per_origin, per_horizon = score_bounds(test_pred, test_true, w, a)
            np.save(score_dir / f"{method}_alpha{a}.npy", per_origin)
            np.save(score_dir / f"{method}_alpha{a}_horizon.npy", per_horizon)
            cov_m, width_m, wink_m = map(float, per_origin.mean(axis=0))
            n_cal_used = (
                primary_meta["n_cal_total"]
                if method in (
                    "flat_full", "phase_full", "phase_coarse_full",
                    "phase_wkday_full", "phase_weekly_full", "calselect",
                )
                else (
                    primary_meta["n_cal_total"]
                    if (method == "calselect_plus" and cohort2_primary_meta.get("calselect_plus_pooling") == "full")
                    else primary_meta["n_q"]
                )
            )
            rows.append(
                {
                    "run_id": rid,
                    "dataset": spec.dataset,
                    "horizon": int(spec.horizon),
                    "model": spec.model,
                    "seed": int(seed),
                    "alpha": a,
                    "method": method,
                    "evidence_role": spec.evidence_role,
                    "stride": int(spec.stride),
                    "n_origins": int(len(test_pred)),
                    "n_calibration": int(n_cal_used),
                    "nominal_coverage": float(1.0 - a),
                    "coverage": cov_m,
                    "absolute_coverage_error": float(abs(cov_m - (1.0 - a))),
                    "width": width_m,
                    "winkler": wink_m,
                    "miss": float(wink_m - width_m),
                    "mae": mae_val,
                    "mse": mse_val,
                    "structural_passed": True,
                }
            )

    thm3 = cohort2_primary_meta["theorem3_check"]
    qdiag = cohort2_primary_meta["phase_qaci_diag"]
    diag = {
        "run_id": rid,
        "dataset": spec.dataset,
        "horizon": int(spec.horizon),
        "model": spec.model,
        "seed": int(seed),
        "evidence_role": spec.evidence_role,
        "stride": int(spec.stride),
        "n_origins": int(len(test_pred)),
        "effective_blocks": float(len(test_pred) / math.ceil(spec.horizon / spec.stride)),
        "structural_passed": True,
        "attempts": attempts,
        "quality_flag_count": len(sanity.get("warnings", [])),
        "quality_warnings": "; ".join(sanity.get("warnings", [])),
        "epochs_run": len(history),
        "best_val_loss": float(min(h["vali_loss"] for h in history)),
        "train_seconds": float(train_seconds),
        "mae": mae_val,
        "mse": mse_val,
        "profile_correlation": cal_diag_diurnal.get("profile_correlation"),
        "profile_correlation_2T": cal_diag_2t.get("profile_correlation"),
        "calselect_choice": primary_meta.get("calselect_choice"),
        "calselect_plus_choice": cohort2_primary_meta.get("calselect_plus_choice"),
        "calselect_plus_granularity": cohort2_primary_meta.get("calselect_plus_granularity"),
        "calselect_plus_pooling": cohort2_primary_meta.get("calselect_plus_pooling"),
        "qaci_scale_granularity": cohort2_primary_meta.get("qaci_scale_granularity"),
        "wkday_q_min_bin": cohort2_primary_meta.get("wkday_q_min_bin"),
        "wkday_q_all_supported": cohort2_primary_meta.get("wkday_q_all_supported"),
        "hopcpt_beta": primary_meta.get("hopcpt_beta"),
        "rescp_beta": primary_meta.get("rescp_beta"),
        "flat_scale": primary_meta.get("flat_scale"),
        "phase_qaci_q_min": qdiag.get("q_min"),
        "phase_qaci_q_max": qdiag.get("q_max"),
        "phase_qaci_n_neg_tracker": qdiag.get("n_neg_tracker"),
        "phase_qaci_n_zero_neg_atoms": qdiag.get("n_zero_neg_atoms"),
        "phase_qaci_tracker_cov": qdiag.get("tracker_cov"),
        "phase_qaci_interval_cov": qdiag.get("interval_cov"),
        "phase_qaci_delay_K": thm3["delay_K"],
        "theorem3_all_cells_passed": thm3["theorem3_all_cells_passed"],
        "theorem3_n_clipped": thm3["n_clipped"],
        **unique_width_counts,
        **state_diag_extra,
    }
    _write_json(
        done_marker,
        {"structural_passed": True, "rows": rows, "diagnostic": diag, "aci_sensitivity": aci_sens_rows},
    )

    del cal_ext, test_ext
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[done] {rid:28s} | {train_seconds:5.1f}s | mse={mse_val:.4f} | r={cal_diag_diurnal.get('profile_correlation'):.3f} | "
        f"cs+={cohort2_primary_meta.get('calselect_plus_choice'):18s} | qaci={cohort2_primary_meta.get('qaci_scale_granularity'):12s} | "
        f"thm3={thm3['theorem3_all_cells_passed']} | warn={len(sanity.get('warnings', []))}",
        flush=True,
    )
    return rows, diag


def _seed_sign_agreement(seed_scores: list[dict[str, np.ndarray]], ma: str, mb: str) -> dict[str, Any]:
    """Compute per-seed Winkler relative differences and sign agreement (neg = A beats B)."""
    rels = []
    for sc in seed_scores:
        wa = float(sc[ma][:, 2].mean())
        wb = float(sc[mb][:, 2].mean())
        rels.append((wa - wb) / wb)
    n_neg = sum(1 for x in rels if x < 0.0)
    n_pos = sum(1 for x in rels if x > 0.0)
    n_tot = len(rels)
    maj = max(n_neg, n_pos)
    return {
        "n_neg": int(n_neg),
        "n_pos": int(n_pos),
        "n_seeds": int(n_tot),
        "agreement": f"{maj}/{n_tot}",
        "per_seed_rel": [round(x, 6) for x in rels],
    }


def _holm_over_cell_list(
    items: list[dict[str, Any]],
    *,
    fwer: float = 0.05,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Run exact Holm-Bonferroni step-down across independent cells using each cell's own block length."""
    m = len(items)
    if m == 0:
        return []
    # Compute exact per-cell bootstrap p-values and store resampled relative arrays.
    boot_rels: list[np.ndarray] = []
    obs_rels: list[float] = []
    p_boots: list[float] = []
    ci95s: list[tuple[float, float]] = []
    for it in items:
        wa = np.asarray(it["vals_a"], dtype=np.float64)
        wb = np.asarray(it["vals_b"], dtype=np.float64)
        blk = int(it["block_len"])
        if it.get("kind") == "coverage_error":
            nom = float(it["nominal"])
            boot = _prefix_block_means(np.column_stack((wa, wb)), blk, n_boot, seed)
            br = np.abs(boot[:, 0] - nom) - np.abs(boot[:, 1] - nom)
            obs = float(abs(wa.mean() - nom) - abs(wb.mean() - nom))
        else:
            delta = wa - wb
            ref = float(wb.mean())
            boot_d = _prefix_block_means(delta[:, None], blk, n_boot, seed)[:, 0]
            br = boot_d / ref
            obs = float(delta.mean() / ref)
        n_le = int(np.sum(br <= 0.0))
        n_ge = int(np.sum(br >= 0.0))
        pb = min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (n_boot + 1.0))
        lo95, hi95 = np.quantile(br, [0.025, 0.975])
        boot_rels.append(br)
        obs_rels.append(obs)
        p_boots.append(pb)
        ci95s.append((float(lo95), float(hi95)))

    order = sorted(range(m), key=lambda j: (p_boots[j], -abs(obs_rels[j]), j))
    holm_p = [0.0] * m
    rmax = 0.0
    for rank, j in enumerate(order):
        rmax = max(rmax, min(1.0, (m - rank) * p_boots[j]))
        holm_p[j] = rmax

    assigned_conf = [0.0] * m
    assigned_lo = [0.0] * m
    assigned_hi = [0.0] * m
    rejected = [False] * m
    stopped_conf: Optional[float] = None
    for rank, j in enumerate(order):
        conf = stopped_conf if stopped_conf is not None else (1.0 - fwer / (m - rank))
        tail = (1.0 - conf) / 2.0
        lo, hi = np.quantile(boot_rels[j], [tail, 1.0 - tail])
        assigned_conf[j] = float(conf)
        assigned_lo[j] = float(lo)
        assigned_hi[j] = float(hi)
        if stopped_conf is None:
            if lo > 0.0 or hi < 0.0:
                rejected[j] = True
            else:
                stopped_conf = conf

    out = []
    for j, it in enumerate(items):
        out.append(
            {
                "label": it["label"],
                "rel_mean": float(obs_rels[j]),
                "rel_ci95_low": float(ci95s[j][0]),
                "rel_ci95_high": float(ci95s[j][1]),
                "p_boot": float(p_boots[j]),
                "p_holm": float(holm_p[j]),
                "assigned_confidence": float(assigned_conf[j]),
                "assigned_ci_low": float(assigned_lo[j]),
                "assigned_ci_high": float(assigned_hi[j]),
                "rejected": bool(rejected[j]),
            }
        )
    return out


def classify_multiclock_outcome(
    clock_results: list[dict[str, Any]],
    vs_flat_scaled: dict[str, Any],
    cov_diff_min: float,
) -> str:
    """Zero-gray-zone Outcome A-strong / A-weak / C / B classification against k clocks + flat_scaled."""
    any_clock_wins = any(float(c["assigned_ci_low"]) > 0.0 for c in clock_results)
    any_clock_not_beaten = any(float(c["assigned_ci_high"]) >= 0.0 for c in clock_results)
    if any_clock_not_beaten:
        return "Outcome_A_strong_clock_wins" if any_clock_wins else "Outcome_A_weak_not_separated"
    if float(vs_flat_scaled["rel_ci95_high"]) >= 0.0:
        return "Outcome_C_not_separated_from_global_scale"
    if cov_diff_min < -0.01:
        return "Outcome_B_with_lower_coverage"
    return "Outcome_B"


def evaluate_cohort2_verdicts(
    cell_scores: dict[tuple[str, int, str], dict[str, np.ndarray]],
    cell_seed_scores: dict[tuple[str, int, str], list[dict[str, np.ndarray]]],
    cell_meta: dict[tuple[str, int, str], dict[str, Any]],
    all_diags: list[dict[str, Any]],
    *,
    alpha: float = PRIMARY_ALPHA,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    multipliers: tuple[int, ...] = BOOTSTRAP_MULTIPLIERS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute exact Cohort 2 H1 through H4 verdicts and full uncertainty table."""
    nominal = 1.0 - alpha
    unc_rows: list[dict[str, Any]] = []

    def _add_unc(key, role, ma, mb, mult, stats, *, kind="paired_winkler", sign_agr=None):
        ds, h, mdl = key
        unc_rows.append(
            {
                "dataset": ds,
                "horizon": int(h),
                "model": mdl,
                "alpha": float(alpha),
                "evidence_role": role,
                "method": ma,
                "baseline": mb,
                "kind": kind,
                "block_multiplier": int(mult),
                "block_len": int(stats["block_len"]),
                "effective_blocks": float(stats["effective_blocks"]),
                "n_origins": int(stats["n_origins"]),
                "mean_diff": float(stats["mean_diff"]),
                "rel_mean": float(stats.get("rel_mean", float("nan"))),
                "rel_ci_low": float(stats.get("rel_ci_low", stats.get("ci_low", float("nan")))),
                "rel_ci_high": float(stats.get("rel_ci_high", stats.get("ci_high", float("nan")))),
                "ratio_ci_low": float(stats.get("ratio_ci_low", float("nan"))),
                "ratio_ci_high": float(stats.get("ratio_ci_high", float("nan"))),
                "confidence": float(stats.get("confidence", 0.95)),
                "seed_sign_agreement": sign_agr["agreement"] if sign_agr else "",
            }
        )

    all_keys = sorted(cell_meta.keys())
    aus_keys = [k for k in all_keys if k[0] == "aus_elec"]
    bj_keys = [k for k in all_keys if k[0] == "beijing_air"]

    # Record multi-multiplier sensitivity CIs for all key comparisons across all 12 cells.
    common_pairs = [
        ("phase_coarse", "flat_paired"),
        ("phase", "flat_paired"),
        ("phase_wkday", "phase"),
        ("phase_wkday_full", "phase_full"),
        ("phase_wkday_full", "phase_wkday"),
        ("phase_weekly_full", "phase_wkday_full"),
        ("calselect_plus", "flat_paired"),
        ("calselect_plus", "calselect"),
        ("phase_qaci", "aci"),
        ("phase_qaci", "aci_unclipped"),
        ("phase_qaci", "phase_aci"),
        ("phase_qaci", "phase"),
    ]
    for key in all_keys:
        ds, h, mdl = key
        role = cell_meta[key]["evidence_role"]
        stride = int(cell_meta[key]["stride"])
        sc = cell_scores[key]
        ssc = cell_seed_scores[key]
        for ma, mb in common_pairs:
            s_agr = _seed_sign_agreement(ssc, ma, mb)
            for mult in multipliers:
                blk = int(math.ceil(mult * h / stride))
                st = _paired_bootstrap_single(sc[ma][:, 2], sc[mb][:, 2], blk, n_boot=n_boot, seed=seed)
                _add_unc(key, role, ma, mb, mult, st, kind="paired_winkler", sign_agr=s_agr)
        for ma, mb in (("phase_qaci", "phase"), ("phase_qaci", "aci"), ("phase_qaci", "phase_aci")):
            for mult in multipliers:
                blk = int(math.ceil(mult * h / stride))
                st = coverage_error_bootstrap(sc[ma][:, 0], sc[mb][:, 0], nominal, blk, n_boot=n_boot, seed=seed)
                _add_unc(key, role, ma, mb, mult, st, kind="coverage_error")

    # ------------------------------------------------------------------
    # H1: Diurnal Prof. r >= 0.80 stability rule across all 12 cells
    # ------------------------------------------------------------------
    high_r_items, low_r_items = [], []
    h1_rows = []
    for key in all_keys:
        ds, h, mdl = key
        meta = cell_meta[key]
        sc = cell_scores[key]
        blk = int(math.ceil(h / int(meta["stride"])))
        r_diurnal = float(meta["profile_corr"])
        st95 = _paired_bootstrap_single(sc["phase_coarse"][:, 2], sc["flat_paired"][:, 2], blk, n_boot=n_boot, seed=seed)
        s_agr = _seed_sign_agreement(cell_seed_scores[key], "phase_coarse", "flat_paired")
        item = {
            "label": f"{ds}_H{h}_{mdl}",
            "key": list(key),
            "vals_a": sc["phase_coarse"][:, 2],
            "vals_b": sc["flat_paired"][:, 2],
            "block_len": blk,
        }
        rec = {
            "cell": f"{ds}_H{h}_{mdl}",
            "prof_r_diurnal": r_diurnal,
            "prof_r_2T": float(meta["profile_corr_2T"]),
            "high_r": bool(r_diurnal >= PROF_R_THRESHOLD),
            "rel_mean": st95["rel_mean"],
            "rel_ci95_low": st95["rel_ci_low"],
            "rel_ci95_high": st95["rel_ci_high"],
            "seed_sign_agreement": s_agr,
            "quality_flag_count": int(meta["quality_flag_count"]),
        }
        h1_rows.append(rec)
        if r_diurnal >= PROF_R_THRESHOLD:
            high_r_items.append(item)
        else:
            low_r_items.append(item)

    h1_high_holm = _holm_over_cell_list(high_r_items, n_boot=n_boot, seed=seed)
    h1_holm_map = {x["label"]: x for x in h1_high_holm}
    for rec in h1_rows:
        if rec["cell"] in h1_holm_map:
            rec["holm"] = h1_holm_map[rec["cell"]]

    if not high_r_items:
        h1_high_verdict = "not_triggered"
    else:
        all_neg = all(x["rel_mean"] < 0.0 for x in h1_high_holm)
        n_holm_win = sum(1 for x in h1_high_holm if x["assigned_ci_high"] < 0.0)
        h1_high_verdict = "confirmed" if (all_neg and n_holm_win >= 0.8 * len(h1_high_holm)) else "refuted"

    if not low_r_items:
        h1_low_verdict = "not_triggered"
    elif not high_r_items:
        h1_low_verdict = "not_triggered_no_high_r"
    else:
        mean_hi = float(np.mean([r["rel_mean"] for r in h1_rows if r["high_r"]]))
        mean_lo = float(np.mean([r["rel_mean"] for r in h1_rows if not r["high_r"]]))
        h1_low_verdict = "confirmed" if mean_hi < mean_lo else "refuted"

    h1_res = {
        "n_high_r": len(high_r_items),
        "n_low_r": len(low_r_items),
        "high_r_verdict": h1_high_verdict,
        "low_r_verdict": h1_low_verdict,
        "high_r_n_u95_lt_0": sum(1 for r in h1_rows if r["high_r"] and r["rel_ci95_high"] < 0.0),
        "high_r_n_uholm_lt_0": sum(1 for x in h1_high_holm if x["assigned_ci_high"] < 0.0),
        "cells": h1_rows,
    }

    # ------------------------------------------------------------------
    # H2: Multi-period calendar controls on aus_elec (6 cells, 18 pairs)
    # ------------------------------------------------------------------
    h2a_paired_items = [
        {
            "label": f"{ds}_H{h}_{mdl}",
            "vals_a": cell_scores[(ds, h, mdl)]["phase_wkday"][:, 2],
            "vals_b": cell_scores[(ds, h, mdl)]["phase"][:, 2],
            "block_len": int(math.ceil(h / int(cell_meta[(ds, h, mdl)]["stride"]))),
        }
        for (ds, h, mdl) in aus_keys
    ]
    h2a_full_items = [
        {
            "label": f"{ds}_H{h}_{mdl}",
            "vals_a": cell_scores[(ds, h, mdl)]["phase_wkday_full"][:, 2],
            "vals_b": cell_scores[(ds, h, mdl)]["phase_full"][:, 2],
            "block_len": int(math.ceil(h / int(cell_meta[(ds, h, mdl)]["stride"]))),
        }
        for (ds, h, mdl) in aus_keys
    ]
    h2a_paired_holm = _holm_over_cell_list(h2a_paired_items, n_boot=n_boot, seed=seed)
    h2a_full_holm = _holm_over_cell_list(h2a_full_items, n_boot=n_boot, seed=seed)

    # Also log per-cell 2-test Holm and seed sign agreement
    h2a_per_cell = []
    for idx_k, key in enumerate(aus_keys):
        ds, h, mdl = key
        sc = cell_scores[key]
        blk = int(math.ceil(h / int(cell_meta[key]["stride"])))
        d2 = np.column_stack((sc["phase_wkday"][:, 2] - sc["phase"][:, 2], sc["phase_wkday_full"][:, 2] - sc["phase_full"][:, 2]))
        r2 = np.array([sc["phase"][:, 2].mean(), sc["phase_full"][:, 2].mean()])
        per_cell_holm = holm_step_down(d2, r2, blk, n_boot=n_boot, seed=seed, labels=["wkday_vs_phase", "wkday_full_vs_phase_full"])
        h2a_per_cell.append(
            {
                "cell": f"{ds}_H{h}_{mdl}",
                "family6_paired": h2a_paired_holm[idx_k],
                "family6_full": h2a_full_holm[idx_k],
                "per_cell_2holm": per_cell_holm,
                "seed_sign_paired": _seed_sign_agreement(cell_seed_scores[key], "phase_wkday", "phase"),
                "seed_sign_full": _seed_sign_agreement(cell_seed_scores[key], "phase_wkday_full", "phase_full"),
            }
        )

    n_h2a_p = sum(1 for x in h2a_paired_holm if x["assigned_ci_high"] < 0.0)
    n_h2a_f = sum(1 for x in h2a_full_holm if x["assigned_ci_high"] < 0.0)

    # H2b: 18 (cell, adaptive_proxy) pairs on aus_elec
    h2b_pairs = []
    for key in aus_keys:
        ds, h, mdl = key
        sc = cell_scores[key]
        ssc = cell_seed_scores[key]
        blk = int(math.ceil(h / int(cell_meta[key]["stride"])))
        for proxy in H1_LEARNED_COMPARATORS[mdl]:
            # 3-clock Holm: {phase_coarse, phase, phase_wkday}
            d3 = np.column_stack((
                sc[proxy][:, 2] - sc["phase_coarse"][:, 2],
                sc[proxy][:, 2] - sc["phase"][:, 2],
                sc[proxy][:, 2] - sc["phase_wkday"][:, 2],
            ))
            r3 = np.array([sc["phase_coarse"][:, 2].mean(), sc["phase"][:, 2].mean(), sc["phase_wkday"][:, 2].mean()])
            h3_res = holm_step_down(d3, r3, blk, n_boot=n_boot, seed=seed, labels=["phase_coarse", "phase", "phase_wkday"])
            # 2-clock diurnal Holm: {phase_coarse, phase}
            h2_res = holm_step_down(d3[:, :2], r3[:2], blk, n_boot=n_boot, seed=seed, labels=["phase_coarse", "phase"])
            fs_res = holm_step_down(
                (sc[proxy][:, 2] - sc["flat_scaled"][:, 2])[:, None],
                np.array([sc["flat_scaled"][:, 2].mean()]),
                blk, n_boot=n_boot, seed=seed, labels=["flat_scaled"],
            )[0]
            fp_res = _paired_bootstrap_single(sc[proxy][:, 2], sc["flat_paired"][:, 2], blk, n_boot=n_boot, seed=seed)
            cov_m = float(sc[proxy][:, 0].mean())
            cov_diff_3 = min(cov_m - float(sc[c][:, 0].mean()) for c in ("phase_coarse", "phase", "phase_wkday", "flat_scaled"))
            cov_diff_2 = min(cov_m - float(sc[c][:, 0].mean()) for c in ("phase_coarse", "phase", "flat_scaled"))
            out_3 = classify_multiclock_outcome(h3_res, fs_res, cov_diff_3)
            out_2 = classify_multiclock_outcome(h2_res, fs_res, cov_diff_2)
            for c_idx, cname in enumerate(("phase_coarse", "phase", "phase_wkday")):
                s_agr = _seed_sign_agreement(ssc, proxy, cname)
                for mult in multipliers:
                    mblk = int(math.ceil(mult * h / int(cell_meta[key]["stride"])))
                    st_m = _paired_bootstrap_single(sc[proxy][:, 2], sc[cname][:, 2], mblk, n_boot=n_boot, seed=seed)
                    _add_unc(key, cell_meta[key]["evidence_role"], proxy, cname, mult, st_m, sign_agr=s_agr)
            h2b_pairs.append(
                {
                    "cell": f"{ds}_H{h}_{mdl}",
                    "proxy": proxy,
                    "outcome_3clock": out_3,
                    "outcome_2clock_diurnal": out_2,
                    "flipped_diurnal_B_to_3clock_A": bool(out_2.startswith("Outcome_B") and out_3.startswith("Outcome_A")),
                    "vs_flat_paired": fp_res,
                    "vs_3clocks_holm": h3_res,
                    "vs_2clocks_holm": h2_res,
                    "vs_flat_scaled": fs_res,
                    "seed_sign_vs_wkday": _seed_sign_agreement(ssc, proxy, "phase_wkday"),
                }
            )

    n_out_a_3 = sum(1 for p in h2b_pairs if p["outcome_3clock"].startswith("Outcome_A"))
    n_out_b_2 = sum(1 for p in h2b_pairs if p["outcome_2clock_diurnal"].startswith("Outcome_B"))
    n_flipped = sum(1 for p in h2b_pairs if p["flipped_diurnal_B_to_3clock_A"])
    h2_res = {
        "h2a_paired_verdict": "confirmed" if n_h2a_p >= 5 else "refuted",
        "h2a_paired_n_uholm_lt_0": n_h2a_p,
        "h2a_full_verdict": "confirmed" if n_h2a_f >= 5 else "refuted",
        "h2a_full_n_uholm_lt_0": n_h2a_f,
        "h2a_cells": h2a_per_cell,
        "h2b_verdict": "confirmed" if n_out_a_3 >= 15 else "refuted",
        "h2b_n_outcome_A_3clock": n_out_a_3,
        "h2b_n_total_pairs": len(h2b_pairs),
        "h2b_n_outcome_B_2clock_diurnal": n_out_b_2,
        "h2b_n_flipped_diurnal_B_to_3clock_A": n_flipped,
        "h2b_pairs": h2b_pairs,
    }

    # ------------------------------------------------------------------
    # H3: Zero-split-tax & Drift-safe CalSelect+
    # ------------------------------------------------------------------
    h3a_zst_items = [
        {
            "label": f"{ds}_H{h}_{mdl}",
            "vals_a": cell_scores[(ds, h, mdl)]["phase_wkday_full"][:, 2],
            "vals_b": cell_scores[(ds, h, mdl)]["phase_wkday"][:, 2],
            "block_len": int(math.ceil(h / int(cell_meta[(ds, h, mdl)]["stride"]))),
        }
        for (ds, h, mdl) in aus_keys
    ]
    h3a_csp_items = [
        {
            "label": f"{ds}_H{h}_{mdl}",
            "vals_a": cell_scores[(ds, h, mdl)]["calselect_plus"][:, 2],
            "vals_b": cell_scores[(ds, h, mdl)]["flat_paired"][:, 2],
            "block_len": int(math.ceil(h / int(cell_meta[(ds, h, mdl)]["stride"]))),
        }
        for (ds, h, mdl) in aus_keys
    ]
    h3a_zst_holm = _holm_over_cell_list(h3a_zst_items, n_boot=n_boot, seed=seed)
    h3a_csp_holm = _holm_over_cell_list(h3a_csp_items, n_boot=n_boot, seed=seed)
    n_h3a_zst = sum(1 for x in h3a_zst_holm if x["assigned_ci_high"] < 0.0)
    n_h3a_csp = sum(1 for x in h3a_csp_holm if x["assigned_ci_high"] < 0.0)

    # H3b: beijing_air per-cell 2-test Holm on {calselect_plus - calselect, calselect_plus - flat_paired}
    h3b_cells = []
    for key in bj_keys:
        ds, h, mdl = key
        sc = cell_scores[key]
        blk = int(math.ceil(h / int(cell_meta[key]["stride"])))
        d2 = np.column_stack((
            sc["calselect_plus"][:, 2] - sc["calselect"][:, 2],
            sc["calselect_plus"][:, 2] - sc["flat_paired"][:, 2],
        ))
        r2 = np.array([sc["calselect"][:, 2].mean(), sc["flat_paired"][:, 2].mean()])
        h2_res = holm_step_down(d2, r2, blk, n_boot=n_boot, seed=seed, labels=["vs_calselect", "vs_flat_paired"])
        h3b_cells.append(
            {
                "cell": f"{ds}_H{h}_{mdl}",
                "vs_calselect": h2_res[0],
                "vs_flat_paired": h2_res[1],
                "calselect_pooled_choices": cell_meta[key]["calselect_choices"],
                "calselect_plus_choices": cell_meta[key]["calselect_plus_choices"],
                "seed_sign_vs_calselect": _seed_sign_agreement(cell_seed_scores[key], "calselect_plus", "calselect"),
                "seed_sign_vs_flat_paired": _seed_sign_agreement(cell_seed_scores[key], "calselect_plus", "flat_paired"),
            }
        )
    h3b_deg_cs = sum(1 for c in h3b_cells if c["vs_calselect"]["assigned_ci_low"] > 0.0)
    h3b_deg_fp = sum(1 for c in h3b_cells if c["vs_flat_paired"]["assigned_ci_low"] > 0.0)
    h3b_win_any = sum(
        1 for c in h3b_cells
        if (c["vs_calselect"]["assigned_ci_high"] < 0.0 or c["vs_flat_paired"]["assigned_ci_high"] < 0.0)
    )
    h3_res = {
        "h3a_zst_verdict": "confirmed" if n_h3a_zst >= 5 else "refuted",
        "h3a_zst_n_uholm_lt_0": n_h3a_zst,
        "h3a_csp_verdict": "confirmed" if n_h3a_csp == 6 else "refuted",
        "h3a_csp_n_uholm_lt_0": n_h3a_csp,
        "h3a_combined_verdict": "confirmed" if (n_h3a_zst >= 5 and n_h3a_csp == 6) else "refuted",
        "h3a_zst_cells": h3a_zst_holm,
        "h3a_csp_cells": h3a_csp_holm,
        "h3a_calselect_plus_choices": {f"{k[0]}_H{k[1]}_{k[2]}": cell_meta[k]["calselect_plus_choices"] for k in aus_keys},
        "h3b_verdict": "confirmed" if (h3b_deg_cs == 0 and h3b_deg_fp == 0 and h3b_win_any >= 4) else "refuted",
        "h3b_n_deg_vs_calselect": h3b_deg_cs,
        "h3b_n_deg_vs_flat_paired": h3b_deg_fp,
        "h3b_n_win_vs_either": h3b_win_any,
        "h3b_cells": h3b_cells,
    }

    # ------------------------------------------------------------------
    # H4: Unclipped delay-block-normalized Phase-ACI+ (eta_blk = 0.30)
    # ------------------------------------------------------------------
    n_thm3_pass = sum(1 for d in all_diags if d.get("theorem3_all_cells_passed") and d.get("theorem3_n_clipped") == 0)
    # H4a: aus_elec 6-test Holm on phase_qaci - aci
    h4a_items = [
        {
            "label": f"{ds}_H{h}_{mdl}",
            "vals_a": cell_scores[(ds, h, mdl)]["phase_qaci"][:, 2],
            "vals_b": cell_scores[(ds, h, mdl)]["aci"][:, 2],
            "block_len": int(math.ceil(h / int(cell_meta[(ds, h, mdl)]["stride"]))),
        }
        for (ds, h, mdl) in aus_keys
    ]
    h4a_holm = _holm_over_cell_list(h4a_items, n_boot=n_boot, seed=seed)
    n_h4a_win = sum(1 for x in h4a_holm if x["assigned_ci_high"] < 0.0)
    n_h4a_deg = sum(1 for x in h4a_holm if x["assigned_ci_low"] > 0.0)
    n_h4a_u95 = sum(1 for x in h4a_holm if x["rel_ci95_high"] < 0.0)

    # H4b: beijing_air per-cell 2-test Holm on {phase_qaci - phase_aci, phase_qaci - aci}
    h4b_cells = []
    for key in bj_keys:
        ds, h, mdl = key
        sc = cell_scores[key]
        blk = int(math.ceil(h / int(cell_meta[key]["stride"])))
        d2 = np.column_stack((
            sc["phase_qaci"][:, 2] - sc["phase_aci"][:, 2],
            sc["phase_qaci"][:, 2] - sc["aci"][:, 2],
        ))
        r2 = np.array([sc["phase_aci"][:, 2].mean(), sc["aci"][:, 2].mean()])
        h2_res = holm_step_down(d2, r2, blk, n_boot=n_boot, seed=seed, labels=["vs_phase_aci", "vs_aci"])
        h4b_cells.append(
            {
                "cell": f"{ds}_H{h}_{mdl}",
                "vs_phase_aci": h2_res[0],
                "vs_aci": h2_res[1],
                "qaci_scale_granularities": cell_meta[key]["qaci_scale_granularities"],
                "seed_sign_vs_phase_aci": _seed_sign_agreement(cell_seed_scores[key], "phase_qaci", "phase_aci"),
                "seed_sign_vs_aci": _seed_sign_agreement(cell_seed_scores[key], "phase_qaci", "aci"),
            }
        )
    h4b_deg_aci = sum(1 for c in h4b_cells if c["vs_aci"]["assigned_ci_low"] > 0.0)
    h4b_deg_paci = sum(1 for c in h4b_cells if c["vs_phase_aci"]["assigned_ci_low"] > 0.0)
    h4b_win_either = sum(
        1 for c in h4b_cells
        if (c["vs_phase_aci"]["assigned_ci_high"] < 0.0 or c["vs_aci"]["assigned_ci_high"] < 0.0)
    )

    # H4c: Coverage calibration across all 12 cells (triggered where |Cov(phase) - 0.90| > 0.01)
    h4c_all = []
    h4c_trig_items = []
    for key in all_keys:
        ds, h, mdl = key
        sc = cell_scores[key]
        blk = int(math.ceil(h / int(cell_meta[key]["stride"])))
        st_cov = coverage_error_bootstrap(sc["phase_qaci"][:, 0], sc["phase"][:, 0], nominal, blk, n_boot=n_boot, seed=seed)
        triggered = bool(st_cov["abs_cov_err_b"] > 0.01)
        h4c_all.append({"cell": f"{ds}_H{h}_{mdl}", "triggered": triggered, **st_cov})
        if triggered:
            h4c_trig_items.append(
                {
                    "label": f"{ds}_H{h}_{mdl}",
                    "kind": "coverage_error",
                    "nominal": nominal,
                    "vals_a": sc["phase_qaci"][:, 0],
                    "vals_b": sc["phase"][:, 0],
                    "block_len": blk,
                }
            )
    h4c_trig_holm = _holm_over_cell_list(h4c_trig_items, n_boot=n_boot, seed=seed)
    mean_err_qaci = float(np.mean([x["abs_cov_err_a"] for x in h4c_all]))
    mean_err_phase = float(np.mean([x["abs_cov_err_b"] for x in h4c_all]))
    if not h4c_trig_items:
        h4c_verdict = "not_triggered"
    else:
        n_trig_win = sum(1 for x in h4c_trig_holm if x["assigned_ci_high"] < 0.0)
        h4c_verdict = (
            "confirmed"
            if (n_trig_win >= 0.75 * len(h4c_trig_holm) and mean_err_qaci < mean_err_phase)
            else "refuted"
        )

    h4_res = {
        "deterministic_theorem3_invariant": {
            "n_runs_passed": int(n_thm3_pass),
            "n_runs_total": int(len(all_diags)),
            "passed": bool(n_thm3_pass == len(all_diags) and len(all_diags) > 0),
        },
        "h4a_verdict": "confirmed" if (n_h4a_win >= 5 and n_h4a_deg == 0) else "refuted",
        "h4a_n_uholm_lt_0": n_h4a_win,
        "h4a_n_u95_lt_0": n_h4a_u95,
        "h4a_n_deg": n_h4a_deg,
        "h4a_cells": h4a_holm,
        "h4b_verdict": "confirmed" if (h4b_deg_aci == 0 and h4b_win_either >= 4) else "refuted",
        "h4b_n_deg_vs_aci": h4b_deg_aci,
        "h4b_n_deg_vs_phase_aci": h4b_deg_paci,
        "h4b_n_win_vs_either": h4b_win_either,
        "h4b_cells": h4b_cells,
        "h4c_verdict": h4c_verdict,
        "h4c_n_triggered": len(h4c_trig_items),
        "h4c_n_triggered_uholm_lt_0": sum(1 for x in h4c_trig_holm if x["assigned_ci_high"] < 0.0),
        "h4c_n_triggered_u95_lt_0": sum(1 for x in h4c_trig_holm if x["rel_ci95_high"] < 0.0),
        "h4c_mean_abs_cov_err_qaci": mean_err_qaci,
        "h4c_mean_abs_cov_err_phase": mean_err_phase,
        "h4c_triggered_holm": h4c_trig_holm,
        "h4c_all_cells": h4c_all,
    }

    # Collapse & quality-warning summary across all 36 runs
    collapse_audit = []
    for d in all_diags:
        for col in [c for c in d if c.startswith("n_unique_widths_")]:
            if d[col] is not None and int(d[col]) <= 1:
                collapse_audit.append({"run_id": d["run_id"], "calibrator": col.replace("n_unique_widths_", ""), "n_unique": int(d[col])})

    verdict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(PROTOCOL_COHORT2_PATH),
        "protocol_sha256": LOCKED_PROTOCOL_COHORT2_SHA256,
        "fixed_eta_blk": FIXED_ETA_BLK,
        "primary_alpha": PRIMARY_ALPHA,
        "H1": h1_res,
        "H2": h2_res,
        "H3": h3_res,
        "H4": h4_res,
        "collapse_audit_single_cluster": collapse_audit,
        "sanity_advisory_warning_runs": sum(1 for d in all_diags if int(d.get("quality_flag_count", 0)) > 0),
        "total_runs": len(all_diags),
    }
    return verdict, unc_rows


def aggregate_and_write_cohort2(
    all_rows: list[dict[str, Any]],
    all_diags: list[dict[str, Any]],
    output_root: Path,
    specs: tuple[RunCellSpec, ...],
) -> dict[str, Any]:
    runs_df = pd.DataFrame(all_rows)
    diags_df = pd.DataFrame(all_diags)
    runs_df.to_csv(output_root / "runs.csv", index=False)
    diags_df.to_csv(output_root / "diagnostics.csv", index=False)

    # Write combined aci_sensitivity.csv
    sens_all = []
    for d in all_diags:
        sf = output_root / "runs" / d["run_id"] / "aci_sensitivity.json"
        if sf.is_file():
            sens_all.extend(json.loads(sf.read_text(encoding="utf-8")))
    if sens_all:
        pd.DataFrame(sens_all).to_csv(output_root / "aci_sensitivity.csv", index=False)

    summary = (
        runs_df.groupby(
            ["dataset", "horizon", "model", "alpha", "method", "evidence_role", "stride"],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            n_origins=("n_origins", "first"),
            nominal_coverage=("nominal_coverage", "first"),
            coverage=("coverage", "mean"),
            absolute_coverage_error=("absolute_coverage_error", "mean"),
            width=("width", "mean"),
            winkler=("winkler", "mean"),
            miss=("miss", "mean"),
            mae=("mae", "mean"),
            mse=("mse", "mean"),
        )
        .sort_values(["dataset", "horizon", "model", "alpha", "method"])
    )
    summary.to_csv(output_root / "summary.csv", index=False)

    # Load per-origin score arrays per seed and verify alignment across seeds
    cell_scores: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    cell_seed_scores: dict[tuple[str, int, str], list[dict[str, np.ndarray]]] = {}
    cell_meta: dict[tuple[str, int, str], dict[str, Any]] = {}

    for spec in specs:
        key = (spec.dataset, int(spec.horizon), spec.model)
        rids = [run_id_for(spec, s) for s in SEEDS]
        methods = cohort2_methods_for_model(spec.model)
        ref_orig = np.load(output_root / "scores" / rids[0] / "test_origins.npy")
        ref_chk = np.load(output_root / "scores" / rids[0] / "test_true_checksum.npy")
        per_seed_list: list[dict[str, np.ndarray]] = []
        for rid in rids:
            o = np.load(output_root / "scores" / rid / "test_origins.npy")
            c = np.load(output_root / "scores" / rid / "test_true_checksum.npy")
            if not np.array_equal(o, ref_orig) or not np.allclose(c, ref_chk, rtol=0.0, atol=1e-4):
                raise RuntimeError(f"Seed alignment mismatch in {key}: {rid}")
            per_seed_list.append(
                {m: np.load(output_root / "scores" / rid / f"{m}_alpha{PRIMARY_ALPHA}.npy") for m in methods}
            )
        cell_seed_scores[key] = per_seed_list
        cell_scores[key] = {
            m: np.mean(np.stack([sd[m] for sd in per_seed_list], axis=0), axis=0) for m in methods
        }
        cell_diags = [d for d in all_diags if d["run_id"] in rids]
        cell_meta[key] = {
            "stride": int(spec.stride),
            "evidence_role": spec.evidence_role,
            "profile_corr": float(np.mean([d["profile_correlation"] for d in cell_diags])),
            "profile_corr_2T": float(np.mean([d["profile_correlation_2T"] for d in cell_diags])),
            "calselect_choices": [d["calselect_choice"] for d in cell_diags],
            "calselect_plus_choices": [d["calselect_plus_choice"] for d in cell_diags],
            "qaci_scale_granularities": [d["qaci_scale_granularity"] for d in cell_diags],
            "quality_flag_count": sum(int(d.get("quality_flag_count", 0)) for d in cell_diags),
        }

    verdict, unc_rows = evaluate_cohort2_verdicts(cell_scores, cell_seed_scores, cell_meta, all_diags)
    pd.DataFrame(unc_rows).to_csv(output_root / "uncertainty.csv", index=False)
    _write_json(output_root / "cohort2_verdict.json", verdict)
    return verdict


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cohort 2 Prospective Confirmatory Suite (aus_elec, beijing_air).")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_COHORT2_OUTPUT_ROOT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_COHORT2_PATH)
    parser.add_argument("--expected-sha256", type=str, default=LOCKED_PROTOCOL_COHORT2_SHA256)
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--verify-only", action="store_true", default=False)
    args = parser.parse_args(argv)

    # STRICT SHA-256 CHECK BEFORE OPENING ANY DATA SPLIT
    lock_info = verify_prespecification_lock(args.protocol, args.expected_sha256)
    print(f"[protocol OK] {lock_info['prespec_path']} sha256={lock_info['actual_sha256']}", flush=True)
    if args.verify_only:
        return 0

    t0 = time.time()
    out_root: Path = args.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    device = select_device(require_gpu=True)
    print(f"[cohort2] device={device}, out_root={out_root}, cells={len(COHORT2_CELL_SPECS)}, runs={len(COHORT2_CELL_SPECS)*len(SEEDS)}", flush=True)

    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock": lock_info,
        "fixed_eta_blk": FIXED_ETA_BLK,
        "seeds": list(SEEDS),
        "alphas": list(ALPHAS),
        "primary_alpha": PRIMARY_ALPHA,
        "bootstrap": {"n_boot": BOOTSTRAP_N_BOOT, "seed": BOOTSTRAP_SEED, "multipliers": list(BOOTSTRAP_MULTIPLIERS)},
        "cells": [
            {"dataset": s.dataset, "horizon": s.horizon, "model": s.model, "stride": s.stride, "evidence_role": s.evidence_role}
            for s in COHORT2_CELL_SPECS
        ],
        "environment": environment_snapshot(device),
    }
    _write_json(out_root / "protocol.json", protocol)

    all_rows: list[dict[str, Any]] = []
    all_diags: list[dict[str, Any]] = []
    for spec in COHORT2_CELL_SPECS:
        for seed in SEEDS:
            rows, diag = run_single_seed_cohort2(spec, seed, out_root, device, force=args.force)
            all_rows.extend(rows)
            all_diags.append(diag)

    verdict = aggregate_and_write_cohort2(all_rows, all_diags, out_root, COHORT2_CELL_SPECS)
    print(
        f"[cohort2] COMPLETE in {(time.time()-t0)/60:.1f} min | "
        f"H1={verdict['H1']['high_r_verdict']} | "
        f"H2a_p={verdict['H2']['h2a_paired_verdict']} H2a_f={verdict['H2']['h2a_full_verdict']} H2b={verdict['H2']['h2b_verdict']} ({verdict['H2']['h2b_n_outcome_A_3clock']}/18 A, {verdict['H2']['h2b_n_flipped_diurnal_B_to_3clock_A']} flipped) | "
        f"H3a={verdict['H3']['h3a_combined_verdict']} H3b={verdict['H3']['h3b_verdict']} | "
        f"Tracker={verdict['H4']['deterministic_theorem3_invariant']['n_runs_passed']}/36 | "
        f"H4a={verdict['H4']['h4a_verdict']} H4b={verdict['H4']['h4b_verdict']} H4c={verdict['H4']['h4c_verdict']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
