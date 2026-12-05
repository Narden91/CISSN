#!/usr/bin/env python
"""Generate publication-ready CSV tables from experiment artifacts.

This script scans metrics artifacts produced by:
- experiments/run_benchmark.py
- experiments/run_baseline.py
- experiments/run_multiseed.py (indirectly via metrics.json in run dirs)
- experiments/run_ablation.py (via JSON output files)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from cissn.study import load_study_manifest, validate_study_results


SETTING_BASELINE_RE = re.compile(
    r"^BASELINE_(?P<model>[^_]+)_(?P<data>[^_]+)_[^_]+_sl\d+_pl(?P<pred>\d+)_seed(?P<seed>\d+)"
)
SETTING_CISSN_RE = re.compile(
    r"^CISSN_(?P<data>[^_]+)_[^_]+_sl\d+_pl(?P<pred>\d+).*_seed(?P<seed>\d+)"
)


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _parse_setting(setting: str) -> dict[str, Any]:
    base = {"model": None, "dataset": None, "pred_len": None, "seed": None, "family": "unknown"}
    m = SETTING_BASELINE_RE.match(setting)
    if m:
        base.update(
            {
                "model": m.group("model"),
                "dataset": m.group("data"),
                "pred_len": int(m.group("pred")),
                "seed": int(m.group("seed")),
                "family": "baseline",
            }
        )
        return base
    if setting.startswith("BASELINE_"):
        base["family"] = "baseline"
    m = SETTING_CISSN_RE.match(setting)
    if m:
        base.update(
            {
                "model": "cissn",
                "dataset": m.group("data"),
                "pred_len": int(m.group("pred")),
                "seed": int(m.group("seed")),
                "family": "cissn",
            }
        )
    return base


def collect_run_metrics(results_root: Path, approved_dirs: set[Path] | None = None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metrics_path in results_root.glob("**/metrics.json"):
        if approved_dirs is not None and metrics_path.parent not in approved_dirs:
            continue
        metrics = _safe_read_json(metrics_path)
        if not metrics:
            continue
        setting = metrics.get("setting") or metrics_path.parent.name
        parsed = _parse_setting(setting)
        config = _safe_read_json(metrics_path.parent / "config.json") or {}
        protocol = _safe_read_json(metrics_path.parent / "protocol.json") or {}

        point = metrics.get("point", {})
        interval = metrics.get("interval", {})
        # Paired comparators (flat CP, cluster SCCP, state-scaled CP) are
        # written by run_benchmark.py under fixed keys regardless of which
        # mode was primary for this run -- see Experiment.test's
        # conditioning_mode/cluster_result/scaled_result. Missing keys (older
        # artifacts, or a comparator that failed to calibrate) resolve to {}.
        flat_cp = metrics.get("interval_flat_cp") or {}
        cluster_cp = metrics.get("interval_cluster_cp") or {}
        scaled_cp = metrics.get("interval_state_scaled") or {}
        cond_cov = interval.get("conditional_coverage") or {}
        row = {
            "artifact": str(metrics_path),
            "setting": setting,
            "family": parsed["family"],
            "model": _coalesce(metrics.get("model"), config.get("model"), parsed["model"]),
            "dataset": _coalesce(config.get("data"), parsed["dataset"]),
            "pred_len": _coalesce(config.get("pred_len"), parsed["pred_len"]),
            "seed": _coalesce(config.get("seed"), parsed["seed"]),
            "design_hash": protocol.get("design_hash"),
            "mse": point.get("mse"),
            "mae": point.get("mae"),
            "rmse": point.get("rmse"),
            "coverage": interval.get("coverage"),
            "coverage_primary": interval.get("coverage_primary"),
            "mpiw": interval.get("mean_width"),
            "winkler": interval.get("winkler"),
            "msis": interval.get("msis"),
            "calibration_error": interval.get("calibration_error"),
            "alpha": interval.get("alpha"),
            "coverage_scope": interval.get("coverage_scope"),
            "conditioning_mode": interval.get("conditioning_mode"),
            "interval_origin": interval.get("interval_origin"),
            "worst_slab_coverage": cond_cov.get("worst_slab_coverage"),
            "max_coverage_deviation": cond_cov.get("max_coverage_deviation"),
            "flat_winkler": flat_cp.get("winkler"),
            "flat_coverage_primary": flat_cp.get("coverage_primary"),
            "flat_mpiw": flat_cp.get("mean_width"),
            "cluster_winkler": cluster_cp.get("winkler"),
            "cluster_coverage_primary": cluster_cp.get("coverage_primary"),
            "cluster_mpiw": cluster_cp.get("mean_width"),
            "scaled_winkler": scaled_cp.get("winkler"),
            "scaled_coverage_primary": scaled_cp.get("coverage_primary"),
            "scaled_mpiw": scaled_cp.get("mean_width"),
            "sanity_passed": metrics.get("sanity_passed"),
            # Older artifacts predate the structural/quality split; their
            # sanity_passed conflated the two, so fall back to it.
            "structural_passed": _coalesce(
                metrics.get("structural_passed"), metrics.get("sanity_passed")
            ),
            "quality_flags": "; ".join(metrics.get("quality_flags") or []),
            "protocol_present": (metrics_path.parent / "protocol.json").exists(),
        }
        primary_winkler = row["winkler"]
        for prefix in ("flat", "cluster", "scaled"):
            comparator_winkler = row[f"{prefix}_winkler"]
            row[f"winkler_delta_vs_{prefix}"] = (
                primary_winkler - comparator_winkler
                if primary_winkler is not None and comparator_winkler is not None
                else None
            )
        rows.append(row)
    return pd.DataFrame(rows)


def collect_ablation_outputs(results_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in results_root.glob("**/*ablation*.json"):
        payload = _safe_read_json(path)
        if not isinstance(payload, dict):
            continue
        # run_ablation outputs a dict keyed by ablation name
        if not payload:
            continue
        if all(isinstance(v, dict) and "point" in v for v in payload.values()):
            for ablation, res in payload.items():
                point = res.get("point", {})
                interval = res.get("interval", {})
                rows.append(
                    {
                        "artifact": str(path),
                        "ablation": ablation,
                        "data": res.get("data"),
                        "pred_len": res.get("pred_len"),
                        "seed": res.get("seed"),
                        "mse": point.get("mse"),
                        "mae": point.get("mae"),
                        "coverage_primary": interval.get("coverage_primary"),
                        "mpiw": interval.get("mean_width"),
                        "winkler": interval.get("winkler"),
                        "calibration_error": interval.get("calibration_error"),
                    }
                )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metrics: list[str], extra_group_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    available = [m for m in metrics if m in df.columns]
    if df.empty or not available:
        return pd.DataFrame()
    group_cols = ["family", "model", "dataset", "pred_len", "design_hash", *extra_group_cols]
    present = [c for c in group_cols if c in df.columns]
    out = df.groupby(present, dropna=False)[available].agg(["mean", "std"]).reset_index()
    out.columns = [
        "_".join(str(x) for x in c if x).rstrip("_") if isinstance(c, tuple) else c for c in out.columns
    ]
    return out.sort_values(present).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication CSV tables.")
    parser.add_argument("--results_root", type=Path, default=Path("./results"))
    parser.add_argument("--output_dir", type=Path, default=Path("./results/publication_tables"))
    parser.add_argument("--study_manifest", type=Path,
                        help="required for locked publication tables; validates exact completed cells")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    approved_dirs = None
    if args.study_manifest is not None:
        study_manifest = load_study_manifest(args.study_manifest)
        if study_manifest["evidence_role"] != "confirmation":
            raise ValueError("Publication tables require a confirmation study manifest.")
        approved_dirs = validate_study_results(args.results_root, study_manifest)
    run_df = collect_run_metrics(args.results_root, approved_dirs)
    ablation_df = collect_ablation_outputs(args.results_root)

    run_df.to_csv(args.output_dir / "all_runs_flat.csv", index=False)
    ablation_df.to_csv(args.output_dir / "ablations_flat.csv", index=False)

    # Eligibility is structural only. A finite, well-formed but poor forecast is
    # a valid result -- often the reportable one -- so forecast quality must
    # never remove a run from the tables. Quality travels as an advisory column.
    eligible = run_df[
        (run_df["structural_passed"] == True)
        & (run_df["protocol_present"] == True)
    ] if not run_df.empty else run_df
    point_tbl = summarize(eligible, ["mse", "mae", "rmse"])
    interval_eligible = eligible[
        eligible["coverage_primary"].notna()
        & ~eligible["interval_origin"].fillna("").str.startswith("raw_")
    ] if not eligible.empty else eligible
    # Paired-half and full-calibration flat CP are different estimators; keep them in separate rows.
    interval_tbl = summarize(
        interval_eligible, ["coverage_primary", "mpiw", "winkler", "msis", "calibration_error"],
        extra_group_cols=("interval_origin",),
    )

    point_tbl.to_csv(args.output_dir / "table_point_metrics.csv", index=False)
    interval_tbl.to_csv(args.output_dir / "table_interval_metrics.csv", index=False)

    # The paper's central paired evidence: for each dataset/horizon cell, the
    # mean Winkler delta of the primary conditioning mechanism against flat
    # CP, cluster SCCP, and state-scaled CP, plus how many seeds it actually
    # won on. A favorable mean can still hide a sign that flips seed to seed
    # (see docs/methodology.md), so the win count travels alongside the mean
    # rather than being summarized away.
    paired_tbl = pd.DataFrame()
    if not interval_eligible.empty:
        group_cols = [c for c in ["dataset", "pred_len", "conditioning_mode", "design_hash"] if c in interval_eligible.columns]
        delta_cols = [c for c in interval_eligible.columns if c.startswith("winkler_delta_vs_")]
        if group_cols and delta_cols:
            agg = interval_eligible.groupby(group_cols, dropna=False)[delta_cols].agg(["mean", "std", "count"])
            win_counts = interval_eligible.groupby(group_cols, dropna=False)[delta_cols].agg(
                lambda s: int((s.dropna() < 0).sum())
            )
            win_counts.columns = [f"{c}_wins" for c in win_counts.columns]
            paired_tbl = pd.concat([agg, win_counts], axis=1).reset_index()
            paired_tbl.columns = [
                "_".join(str(x) for x in c if x).rstrip("_") if isinstance(c, tuple) else c
                for c in paired_tbl.columns
            ]
            paired_tbl = paired_tbl.sort_values(group_cols).reset_index(drop=True)
    paired_tbl.to_csv(args.output_dir / "table_paired_comparison.csv", index=False)

    if not ablation_df.empty:
        ablation_summary = (
            ablation_df.groupby(["data", "pred_len", "ablation"], dropna=False)[["mse", "mae", "coverage_primary", "mpiw", "calibration_error"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        ablation_summary.columns = [
            "_".join(str(x) for x in c if x).rstrip("_") if isinstance(c, tuple) else c
            for c in ablation_summary.columns
        ]
        ablation_summary.to_csv(args.output_dir / "table_ablation_metrics.csv", index=False)

    summary = {
        "runs_detected": int(len(run_df)),
        "primary_eligible_runs": int(len(eligible)),
        "paired_comparison_cells": int(len(paired_tbl)),
        "ablation_files_detected": int(len(ablation_df["artifact"].unique())) if not ablation_df.empty else 0,
        "output_dir": str(args.output_dir),
    }
    with (args.output_dir / "table_generation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

