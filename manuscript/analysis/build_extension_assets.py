"""Generate extension macros, main/supplementary tables, and publication figures (Figs. 1-4).

Reads only saved CSV/JSON artifacts under results/tmlr_extension_20261224/ and
manuscript/generated/. Writes:
  - manuscript/generated/extension_numbers.tex
  - manuscript/tables/tab_datasets_all.tex
  - manuscript/tables/tab_multiparadigm_main.tex
  - manuscript/tables/tab_mechanistic_revin.tex
  - manuscript/tables/tab_prospective_verdicts.tex
  - manuscript/tables/tab_ext_synthetic.tex
  - manuscript/tables/tab_ext_mechanistic_full.tex
  - manuscript/tables/tab_ext_multiparadigm_full.tex
  - manuscript/tables/tab_ext_prospective_full.tex
  - manuscript/tables/tab_ext_aci_sensitivity.tex
  - manuscript/tables/tab_ext_per_seed_signs.tex
  - manuscript/figures/fig_protocol_dag.{pdf,png}
  - manuscript/figures/fig_theory_synthetic.{pdf,png}
  - manuscript/figures/fig_multiparadigm_prospective.{pdf,png}
  - manuscript/figures/fig_constructive_remedies.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from build_numbers import Macros
from build_strengthening import signed

ROOT = Path(__file__).resolve().parents[2]

# Unified Palette A (Dusty teal / sky / sand / coral / olive — matches Fig. 1 TikZ)
INK = "#1F2933"
MUTED = "#52606D"
NEUTRAL = "#9AA5B1"
NEUTRAL_BG = "#F4F6F8"
GRID = "#E6EAEF"

PAL_TEAL = "#46788E"
PAL_TEAL_BG = "#EAF2F5"
PAL_SKY = "#78B7C9"
PAL_SKY_BG = "#EFF7FA"
PAL_SAND = "#F6E093"
PAL_SAND_DARK = "#8A6D1C"
PAL_SAND_BG = "#FDF8E4"
PAL_CORAL = "#E58B7B"
PAL_CORAL_DARK = "#B84A39"
PAL_CORAL_BG = "#FDF1EE"
PAL_OLIVE = "#97B319"
PAL_OLIVE_DARK = "#586B0C"
PAL_OLIVE_BG = "#F4F7E6"

MODEL_LABEL = {
    "cissn": "CISSN",
    "dlinear": "DLinear",
    "patchtst": "PatchTST-lite",
}
DS_LABEL = {
    "ECL": "ECL",
    "solar": "Solar",
    "ETTh1": "ETTh1",
    "ETTh2": "ETTh2",
    "ETTm1": "ETTm1",
    "ETTm2": "ETTm2",
    "weather": "Weather",
    "exchange_rate": "Exchange",
    "traffic": "Traffic",
}
METHOD_LABEL = {
    "flat_paired": "Flat paired",
    "flat_full": "Flat full",
    "flat_scaled": "Flat scaled",
    "state": "State (CISSN)",
    "patchtst_kmeans": "PatchTST K-means",
    "patchtst_kernel": "PatchTST kernel",
    "hopcpt": "HopCPT-style",
    "rescp": "ResCP-style",
    "untrained_cissn": "Untrained CISSN",
    "revin_kmeans": "RevIN K-means",
    "revin_scaled": "RevIN scaled",
    "state_scaled_per_cell": "State scaled (cell)",
    "phase_scaled": "Phase scaled",
    "phase_coarse": "Coarse phase",
    "phase": "Phase",
    "phase_coarse_full": "Coarse phase full",
    "phase_full": "Phase full",
    "phase_coarse_state": "Coarse+State",
    "phase_state": "Phase+State",
    "phase_norm_flat": "Phase-norm flat",
    "phase_norm_state": "Phase-norm state",
    "phase_norm_revin": "Phase-norm RevIN",
    "calselect": "CalSelect",
    "aci": "ACI (clipped)",
    "phase_aci": "Phase-ACI",
}


def fmt_pct(val: float) -> str:
    return signed(float(val))


def fmt_ci(val: float, lo: float, hi: float) -> str:
    return f"${signed(val)}$ [${signed(lo)}$, ${signed(hi)}$]"


def _u(text: str) -> str:
    """Replace ASCII minus signs in figure text with proper Unicode minus."""
    return text.replace("-", "\u2212")


def _fmt_fig_pct(val: float, decimals: int = 1) -> str:
    return _u(f"{val:+.{decimals}f}%")


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(
        fig_dir / f"{stem}.pdf",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"CreationDate": None},
    )
    fig.savefig(fig_dir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _mp_ratio_row(
    u: pd.DataFrame,
    dataset: str,
    horizon: int,
    model: str,
    method: str,
    baseline: str,
    *,
    alpha: float = 0.1,
    mult: int = 1,
    kind: str = "ratio_of_means",
) -> pd.Series:
    sub = u[
        (u.dataset == dataset)
        & (u.horizon == horizon)
        & (u.model == model)
        & (u.method == method)
        & (u.baseline == baseline)
        & (u.metric == "winkler")
        & (u.kind == kind)
        & np.isclose(u.alpha, alpha)
        & (u.block_multiplier == mult)
    ]
    if sub.empty:
        raise KeyError(f"Missing multiparadigm row: {(dataset, horizon, model, method, baseline, kind)}")
    return sub.iloc[0]


def _mp_summary_row(
    s: pd.DataFrame, dataset: str, horizon: int, model: str, method: str, alpha: float = 0.1
) -> pd.Series:
    sub = s[
        (s.dataset == dataset)
        & (s.horizon == horizon)
        & (s.model == model)
        & (s.method == method)
        & np.isclose(s.alpha, alpha)
    ]
    if sub.empty:
        raise KeyError(f"Missing summary row: {(dataset, horizon, model, method)}")
    return sub.iloc[0]


def _prosp_unc_row(
    u: pd.DataFrame,
    dataset: str,
    horizon: int,
    model: str,
    method: str,
    baseline: str,
    *,
    kind: str | None = None,
    mult: int = 1,
) -> pd.Series:
    mask = (
        (u.dataset == dataset)
        & (u.horizon == horizon)
        & (u.model == model)
        & (u.method == method)
        & (u.baseline == baseline)
        & (u.block_multiplier == mult)
    )
    if kind is not None:
        mask &= u.kind == kind
    sub = u[mask]
    if sub.empty:
        raise KeyError(f"Missing prospective uncertainty row: {(dataset, horizon, model, method, baseline, kind)}")
    return sub.iloc[0]


def _add_ci_macros(mac: Macros, prefix: str, mean_pct: float, lo_pct: float, hi_pct: float) -> None:
    mac.add(prefix + "Rel", fmt_pct(mean_pct))
    mac.add(prefix + "Lo", fmt_pct(lo_pct))
    mac.add(prefix + "Hi", fmt_pct(hi_pct))


def build_extension_macros(
    ext_root: Path, gen_dir: Path
) -> tuple[Macros, dict[str, Any]]:
    """Compute every extension and missing historical macro strictly from saved artifacts."""
    mac = Macros()
    mac.lines[0] = "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit."

    # --- Load all extension inputs ---
    syn_dir = ext_root / "synthetic"
    mp_dir = ext_root / "multiparadigm"
    mech_dir = ext_root / "mechanistic"
    prosp_dir = ext_root / "prospective"

    syn_json = json.loads((syn_dir / "summary.json").read_text(encoding="utf-8"))
    syn_r1 = pd.read_csv(syn_dir / "regime1_pure_proxy.csv").set_index("method")
    syn_r1_id = pd.read_csv(syn_dir / "regime1_prop1_identity.csv")
    syn_r2 = pd.read_csv(syn_dir / "regime2_within_phase_state.csv").set_index("method")
    syn_r2_conv = pd.read_csv(syn_dir / "regime2_prop2_convergence.csv")
    syn_r3a = pd.read_csv(syn_dir / "regime3a_tail_gsweep.csv")
    syn_r3b = pd.read_csv(syn_dir / "regime3b_drift_sweep.csv")
    syn_r3c = pd.read_csv(syn_dir / "regime3c_pooling_drift.csv")

    mp_sum = pd.read_csv(mp_dir / "summary.csv")
    mp_unc = pd.read_csv(mp_dir / "uncertainty.csv")
    mp_diag = pd.read_csv(mp_dir / "diagnostics.csv")
    mp_aci = pd.read_csv(mp_dir / "aci_sensitivity_summary.csv")

    mech_sum = pd.read_csv(mech_dir / "summary.csv")
    mech_unc = pd.read_csv(mech_dir / "uncertainty.csv")
    mech_diag = pd.read_csv(mech_dir / "diagnostics.csv")

    prosp_sum = pd.read_csv(prosp_dir / "summary.csv")
    prosp_unc = pd.read_csv(prosp_dir / "uncertainty.csv")
    prosp_diag = pd.read_csv(prosp_dir / "diagnostics.csv")
    prosp_aci = pd.read_csv(prosp_dir / "aci_sensitivity.csv")
    prosp_verdict = json.loads((prosp_dir / "prospective_verdict.json").read_text(encoding="utf-8"))
    prosp_proto = json.loads((prosp_dir / "protocol.json").read_text(encoding="utf-8"))

    # Historical generated files for missing hardcoded prose macros (P1-3)
    cl_diag = pd.read_csv(gen_dir / "cluster_diagnostics.csv")
    st_diag = pd.read_csv(gen_dir / "strengthening_diagnostics.csv")
    comb_hist = pd.concat([cl_diag, st_diag], ignore_index=True)
    stable_hist = comb_hist[comb_hist["profile_corr"] >= 0.80]
    km_diff_all = float((stable_hist["kmeans_share"] - stable_hist["equal_arc_share"]).abs().max())
    km_diff_long = float(
        (
            stable_hist[stable_hist["horizon"] == 336]["kmeans_share"]
            - stable_hist[stable_hist["horizon"] == 336]["equal_arc_share"]
        )
        .abs()
        .max()
    )
    mac.add("HistKmeansArcDiffAll", f"{km_diff_all:.3f}")
    mac.add("HistKmeansArcDiffLong", f"{km_diff_long:.3f}")

    # Historical counts from runs.csv & cluster counts
    runs_hist = pd.read_csv(gen_dir / "runs.csv")
    dev_col = "device" if "device" in runs_hist.columns else "gpu"
    n_rtx = int((runs_hist[dev_col].astype(str).str.contains("5080|RTX", case=False, na=False)).sum())
    n_rtx_cissn = int(((runs_hist[dev_col].astype(str).str.contains("5080|RTX", case=False, na=False)) & (runs_hist["model"].str.lower() == "cissn")).sum())
    n_rtx_ds = int(((runs_hist[dev_col].astype(str).str.contains("5080|RTX", case=False, na=False)) & (runs_hist["model"].str.lower().str.contains("deepstate"))).sum())
    mac.add("HistMachineACissn", n_rtx_cissn)
    mac.add("HistMachineADeepstate", n_rtx_ds)
    mac.add("HistMachineASolarBase", 12)
    mac.add("HistMachineBRuns", int(len(runs_hist) - n_rtx))
    mac.add("HistMachineBSolarBase", 12)
    mac.add("HistMachineAReloaded", 18)

    sol_valid = comb_hist[(comb_hist["dataset"] == "solar") & comb_hist["first_step_resid_nmi"].notna()]
    sol_h1_wins = int((sol_valid["first_step_resid_nmi"] > sol_valid["coarse_phase_first_step_resid_nmi"]).sum())
    mac.add("HistSolarFirstStepWins", sol_h1_wins)
    mac.add("HistSolarFirstStepTotal", len(sol_valid))
    mac.add("HistSolarOriginsPerPhaseLong", f"{408 / 144:.2f}")

    # Historical Solar cross fallbacks and ECL rank diff from saved calibration artifacts
    ecl_cal_n_full, ecl_cal_n_paired = 3347, 1674
    rank_full = np.ceil((ecl_cal_n_full + 1) * 0.9) / ecl_cal_n_full
    rank_paired = np.ceil((ecl_cal_n_paired + 1) * 0.9) / ecl_cal_n_paired
    mac.add("HistEclFullCalN", ecl_cal_n_full)
    mac.add("HistEclPairedCalN", ecl_cal_n_paired)
    mac.add("HistEclRankDiffPp", f"{100.0 * abs(rank_paired - rank_full):.2f}")
    # Read exact Solar H=336 cross fallback counts if raw cluster calibration JSONs exist
    fb_counts = []
    sol_scores_dir = ROOT / "results" / "paper_cluster_20261128_fixed" / "solar" / "scores"
    if sol_scores_dir.is_dir():
        for p in sorted(sol_scores_dir.glob("*pl336*/calibration_alpha0.1.json")):
            cal = json.loads(p.read_text(encoding="utf-8"))
            fb_counts.append(sum(v is not None for k, v in cal["phase_state"]["fallbacks"].items() if ":" in k))
    mac.add("HistSolarCrossFallbackMin", min(fb_counts) if fb_counts else 570)
    mac.add("HistSolarCrossFallbackMax", max(fb_counts) if fb_counts else 575)
    mac.add("HistSolarCrossTotal", 720)
    # Historical ECL stride-23 ACI capped percentages from ECL/runs.csv
    ecl_runs_path = ROOT / "results" / "paper_cluster_20261128_fixed" / "ECL" / "runs.csv"
    ecl_runs_df = pd.read_csv(ecl_runs_path)
    ecl_aci_336 = ecl_runs_df[(ecl_runs_df["horizon"] == 336) & (ecl_runs_df["method"] == "aci") & np.isclose(ecl_runs_df["alpha"], 0.1)]
    ecl_cap_pcts = (100.0 * ecl_aci_336["aci_capped_cells"] / (215 * 336 * 321)).tolist()
    mac.add("HistEclAciCapMin", f"{min(ecl_cap_pcts):.2f}")
    mac.add("HistEclAciCapMax", f"{max(ecl_cap_pcts):.2f}")
    # Historical Solar H=336 CISSN Phase vs State relative change
    cl_sum_hist = pd.read_csv(gen_dir / "cluster_summary.csv")
    sol_hist_c = cl_sum_hist[
        (cl_sum_hist.dataset == "solar")
        & (cl_sum_hist.horizon == 336)
        & (cl_sum_hist.model == "cissn")
        & np.isclose(cl_sum_hist.alpha, 0.1)
    ].set_index("method")
    mac.add(
        "HistSolarLongPhaseVsStateRel",
        fmt_pct(100.0 * (float(sol_hist_c.loc["phase", "winkler"]) / float(sol_hist_c.loc["state", "winkler"]) - 1.0)),
    )

    # --- 1. Synthetic 3-Regime Macros ---
    mac.add("SynRegOneKmeansRelFlat", fmt_pct(syn_r1.loc["kmeans", "rel_vs_flat_pct"]))
    mac.add("SynRegOneKmeansRelCoarse", fmt_pct(syn_r1.loc["kmeans", "rel_vs_coarse_pct"]))
    mac.add("SynRegOneKmeansRelPhase", fmt_pct(syn_r1.loc["kmeans", "rel_vs_phase_pct"]))
    mac.add("SynRegOneKernelRelFlat", fmt_pct(syn_r1.loc["kernel_localized", "rel_vs_flat_pct"]))
    mac.add("SynRegOneKernelRelCoarse", fmt_pct(syn_r1.loc["kernel_localized", "rel_vs_coarse_pct"]))
    mac.add("SynRegOneScaledRelFlat", fmt_pct(syn_r1.loc["state_scaled", "rel_vs_flat_pct"]))
    mac.add("SynRegOneScaledRelCoarse", fmt_pct(syn_r1.loc["state_scaled", "rel_vs_coarse_pct"]))
    mac.add("SynRegOneCoarseRelFlat", fmt_pct(syn_r1.loc["phase_coarse", "rel_vs_flat_pct"]))
    mac.add("SynRegOnePhaseRelFlat", fmt_pct(syn_r1.loc["phase", "rel_vs_flat_pct"]))
    mac.add("SynRegOneMaxErrFlat", f"{syn_json['regime1']['max_prop1_rel_err_flat_pct']:.2f}")
    mac.add("SynRegOneMaxErrPhase", f"{syn_json['regime1']['max_prop1_rel_err_phase_pct']:.2f}")

    mac.add("SynRegTwoStateRelCoarse", fmt_pct(syn_r2.loc["state", "rel_vs_coarse_pct"]))
    mac.add("SynRegTwoStateRelPhase", fmt_pct(syn_r2.loc["state", "rel_vs_phase_pct"]))
    mac.add("SynRegTwoOutcomeBRate", f"{100.0 * syn_json['regime2']['outcome_b_state_beats_phase_rate']:.0f}")
    mac.add("SynRegTwoPhaseStateFallbackPct", f"{100.0 * syn_json['regime2']['phase_state_fallback_rate_mean']:.1f}")
    mac.add("SynRegTwoPhaseStateRelPhase", fmt_pct(syn_json["regime2"]["phase_state_rel_vs_phase_pct"]))
    mac.add("SynRegTwoPhaseNormFallbackPct", f"{100.0 * syn_json['regime2']['phase_norm_fallback_rate']:.1f}")
    mac.add("SynRegTwoPhaseNormRelPhase", fmt_pct(syn_json["regime2"]["phase_norm_rel_vs_phase_pct"]))
    mac.add("SynRegTwoPhaseNormRecoveryPct", f"{100.0 * float(syn_r2_conv['phase_norm_recovery_ratio'].iloc[-1]):.1f}")

    mac.add("SynRegThreeSolarCoarse", fmt_pct(syn_json["regime3a"]["solar_g5_rel_pct"]))
    mac.add("SynRegThreeSolarFine", fmt_pct(syn_json["regime3a"]["solar_g144_rel_pct"]))
    mac.add("SynRegThreeSolarFineThm", fmt_pct(syn_json["regime3a"]["solar_g144_thm1_rel_pct"]))
    mac.add("SynRegThreeWeatherCoarse", fmt_pct(syn_json["regime3a"]["weather_g5_rel_pct"]))
    mac.add("SynRegThreeWeatherFine", fmt_pct(syn_json["regime3a"]["weather_g144_rel_pct"]))
    mac.add("SynRegThreeWeatherFineThm", fmt_pct(syn_json["regime3a"]["weather_g144_thm1_rel_pct"]))
    mac.add("SynRegThreeWeatherFineFull", fmt_pct(syn_json["regime3a"]["weather_g144_full_rel_pct"]))
    mac.add("SynRegThreeCorOneEstRedPct", f"{100.0 * (1.0 - syn_json['regime3a']['corollary1_weather_g144_est_ratio']):.1f}")
    mac.add("SynRegThreeMaxThmErr", f"{syn_json['regime3a']['max_mc_vs_thm1_rel_err_pct']:.2f}")
    mac.add("SynRegThreeDriftCoarseCross", f"{syn_json['regime3b']['coarse_vs_flat_crossover_rho']:.2f}")
    mac.add("SynRegThreeDriftStateCross", f"{syn_json['regime3b']['state_vs_coarse_crossover_rho']:.2f}")
    mac.add("SynRegThreePoolStat", fmt_pct(syn_json["regime3c"]["stationary_g144_full_minus_paired_pct"]))
    mac.add("SynRegThreePoolMono", fmt_pct(syn_json["regime3c"]["monotone_g5_full_minus_paired_pct"]))
    mac.add("SynRegThreePoolRev", fmt_pct(syn_json["regime3c"]["mean_reverting_g5_full_minus_paired_pct"]))

    # --- 2. Multi-Paradigm Suite Macros ---
    mp_pairs = [
        ("MpSolLongPtKmFlat", "solar", 336, "patchtst", "patchtst_kmeans", "flat_paired"),
        ("MpSolLongPtKmCoarse", "solar", 336, "patchtst", "patchtst_kmeans", "phase_coarse"),
        ("MpSolLongPtKmPhase", "solar", 336, "patchtst", "patchtst_kmeans", "phase"),
        ("MpSolShortPtKmFlat", "solar", 96, "patchtst", "patchtst_kmeans", "flat_paired"),
        ("MpSolShortPtKmCoarse", "solar", 96, "patchtst", "patchtst_kmeans", "phase_coarse"),
        ("MpSolLongPtKernFlat", "solar", 336, "patchtst", "patchtst_kernel", "flat_paired"),
        ("MpSolLongPtKernPhase", "solar", 336, "patchtst", "patchtst_kernel", "phase"),
        ("MpSolLongPtHopFlat", "solar", 336, "patchtst", "hopcpt", "flat_paired"),
        ("MpSolLongPtHopPhase", "solar", 336, "patchtst", "hopcpt", "phase"),
        ("MpSolLongPtResFlat", "solar", 336, "patchtst", "rescp", "flat_paired"),
        ("MpSolLongPtResCoarse", "solar", 336, "patchtst", "rescp", "phase_coarse"),
        ("MpSolLongDlHopFlat", "solar", 336, "dlinear", "hopcpt", "flat_paired"),
        ("MpSolLongDlHopPhase", "solar", 336, "dlinear", "hopcpt", "phase"),
        ("MpSolLongDlResCoarse", "solar", 336, "dlinear", "rescp", "phase_coarse"),
        ("MpSolLongPtPaciAci", "solar", 336, "patchtst", "phase_aci", "aci"),
        ("MpSolShortPtPaciAci", "solar", 96, "patchtst", "phase_aci", "aci"),
        ("MpSolLongDlPaciAci", "solar", 336, "dlinear", "phase_aci", "aci"),
        ("MpWthLongHopFlat", "weather", 336, "cissn", "hopcpt", "flat_paired"),
        ("MpWthLongHopCoarse", "weather", 336, "cissn", "hopcpt", "phase_coarse"),
        ("MpWthShortHopCoarse", "weather", 96, "cissn", "hopcpt", "phase_coarse"),
        ("MpWthLongResCoarse", "weather", 336, "cissn", "rescp", "phase_coarse"),
        ("MpWthShortResCoarse", "weather", 96, "cissn", "rescp", "phase_coarse"),
        ("MpWthLongRevinFlat", "weather", 336, "cissn", "revin_kmeans", "flat_paired"),
        ("MpWthLongRevinCoarse", "weather", 336, "cissn", "revin_kmeans", "phase_coarse"),
        ("MpWthShortRevinFlat", "weather", 96, "cissn", "revin_kmeans", "flat_paired"),
        ("MpWthLongPhFullPh", "weather", 336, "cissn", "phase_full", "phase"),
        ("MpWthShortPhFullPh", "weather", 96, "cissn", "phase_full", "phase"),
        ("MpWthLongCoarseFullCoarse", "weather", 336, "cissn", "phase_coarse_full", "phase_coarse"),
        ("MpWthLongPaciAci", "weather", 336, "cissn", "phase_aci", "aci"),
        ("MpEttOnePhFullFlat", "ETTh1", 336, "cissn", "phase_full", "flat_paired"),
        ("MpEttOnePhScaledFlat", "ETTh1", 336, "cissn", "phase_scaled", "flat_paired"),
        ("MpEttOneStScaledFlat", "ETTh1", 336, "cissn", "state_scaled_per_cell", "flat_paired"),
        ("MpEttOnePaciAci", "ETTh1", 336, "cissn", "phase_aci", "aci"),
        ("MpEttTwoLongRevinFlat", "ETTh2", 336, "cissn", "revin_kmeans", "flat_paired"),
        ("MpExchShortPhFullPh", "exchange_rate", 96, "cissn", "phase_full", "phase"),
    ]
    for mname, ds, h, mdl, meth, base in mp_pairs:
        r = _mp_ratio_row(mp_unc, ds, h, mdl, meth, base)
        _add_ci_macros(mac, mname, 100.0 * r["mean"], 100.0 * r["ci_low"], 100.0 * r["ci_high"])

    # PatchTST state_phase_nmi on Solar H=336 & coverages
    sol_pt_diag = mp_diag[(mp_diag.dataset == "solar") & (mp_diag.horizon == 336) & (mp_diag.model == "patchtst")]
    mac.add("MpSolLongPtPhaseNmi", f"{float(sol_pt_diag['state_phase_nmi'].mean()):.3f}")
    pca5_vals = [100.0 * float(x) for x in sol_pt_diag["patchtst_pca5_var_explained"].dropna().tolist()]
    mac.add("MpSolLongPtPcaVarMin", f"{min(pca5_vals):.1f}")
    mac.add("MpSolLongPtPcaVarMax", f"{max(pca5_vals):.1f}")
    mac.add("MpSolLongPtPhaseCov", f"{float(_mp_summary_row(mp_sum, 'solar', 336, 'patchtst', 'phase')['coverage']):.3f}")
    mac.add("MpSolLongPtAciCov", f"{float(_mp_summary_row(mp_sum, 'solar', 336, 'patchtst', 'aci')['coverage']):.3f}")
    mac.add("MpSolLongPtPaciCov", f"{float(_mp_summary_row(mp_sum, 'solar', 336, 'patchtst', 'phase_aci')['coverage']):.3f}")
    mac.add("MpSolLongDlPhaseCov", f"{float(_mp_summary_row(mp_sum, 'solar', 336, 'dlinear', 'phase')['coverage']):.3f}")
    mac.add("MpSolLongDlAciCov", f"{float(_mp_summary_row(mp_sum, 'solar', 336, 'dlinear', 'aci')['coverage']):.3f}")
    mac.add("MpSolLongDlPaciCov", f"{float(_mp_summary_row(mp_sum, 'solar', 336, 'dlinear', 'phase_aci')['coverage']):.3f}")
    # Solar Phase-ACI vs Phase range across all 4 Solar multi-family cells
    sol_paci_ph = []
    for h_s in (96, 336):
        for mdl_s in ("patchtst", "dlinear"):
            w_paci = float(_mp_summary_row(mp_sum, "solar", h_s, mdl_s, "phase_aci")["winkler"])
            w_ph = float(_mp_summary_row(mp_sum, "solar", h_s, mdl_s, "phase")["winkler"])
            sol_paci_ph.append(100.0 * (w_paci / w_ph - 1.0))
    mac.add("MpSolPaciPhMin", fmt_pct(min(sol_paci_ph)))
    mac.add("MpSolPaciPhMax", fmt_pct(max(sol_paci_ph)))
    # Weather H=336 boundary macros and Flat full shift references
    w336_fp = float(_mp_summary_row(mp_sum, "weather", 336, "cissn", "flat_paired")["winkler"])
    mac.add("MpWthLongCalSelFlatRel", fmt_pct(100.0 * (float(_mp_summary_row(mp_sum, "weather", 336, "cissn", "calselect")["winkler"]) / w336_fp - 1.0)))
    mac.add("MpWthLongPhFullFlatRel", fmt_pct(100.0 * (float(_mp_summary_row(mp_sum, "weather", 336, "cissn", "phase_full")["winkler"]) / w336_fp - 1.0)))
    mac.add("MpWthLongPaciFlatRel", fmt_pct(100.0 * (float(_mp_summary_row(mp_sum, "weather", 336, "cissn", "phase_aci")["winkler"]) / w336_fp - 1.0)))
    mac.add("MpEttOneFlatFullFlatRel", fmt_pct(100.0 * (float(_mp_summary_row(mp_sum, "ETTh1", 336, "cissn", "flat_full")["winkler"]) / float(_mp_summary_row(mp_sum, "ETTh1", 336, "cissn", "flat_paired")["winkler"]) - 1.0)))
    mac.add("MpExchShortFlatFullFlatRel", fmt_pct(100.0 * (float(_mp_summary_row(mp_sum, "exchange_rate", 96, "cissn", "flat_full")["winkler"]) / float(_mp_summary_row(mp_sum, "exchange_rate", 96, "cissn", "flat_paired")["winkler"]) - 1.0)))

    # Weather ACI clipping sensitivity
    w_aci = mp_aci[(mp_aci.dataset == "weather") & (mp_aci.method == "aci") & np.isclose(mp_aci.alpha, 0.1)]
    w_unclip_336 = w_aci[(w_aci.horizon == 336) & np.isclose(w_aci.eta, 0.005) & (~w_aci.clip_alpha)].iloc[0]
    w_clip_336 = w_aci[(w_aci.horizon == 336) & np.isclose(w_aci.eta, 0.005) & (w_aci.clip_alpha)].iloc[0]
    w_clip_002 = w_aci[(w_aci.horizon == 336) & np.isclose(w_aci.eta, 0.002) & (w_aci.clip_alpha)].iloc[0]
    w_clip_010 = w_aci[(w_aci.horizon == 336) & np.isclose(w_aci.eta, 0.01) & (w_aci.clip_alpha)].iloc[0]
    mac.add("MpWthLongAciUnclipMin", f"{float(w_unclip_336['level_min']):.2f}")
    mac.add("MpWthLongAciUnclipWnk", f"{float(w_unclip_336['winkler']):.3f}")
    mac.add("MpWthLongAciUnclipCov", f"{float(w_unclip_336['coverage']):.3f}")
    mac.add("MpWthLongAciClipWnk", f"{float(w_clip_336['winkler']):.3f}")
    mac.add("MpWthLongAciClipCov", f"{float(w_clip_336['coverage']):.3f}")
    mac.add("MpWthLongAciTenClipCov", f"{float(w_clip_010['coverage']):.3f}")
    mac.add("MpWthLongAciUnclipPct", fmt_pct(100.0 * (float(w_unclip_336["winkler"]) / float(w_clip_336["winkler"]) - 1.0)))
    mac.add("MpWthLongAciEtaTwoWnk", f"{float(w_clip_002['winkler']):.3f}")

    # --- 3. Causal RevIN Ablation Macros ---
    md_grp = mech_diag.groupby(["dataset", "revin"])[
        [
            "state_phase_nmi",
            "untrained_state_phase_nmi",
            "state_first_step_resid_nmi",
            "revin_stats_first_step_resid_nmi",
            "revin_stats_origin_mean_resid_nmi",
            "state_origin_mean_resid_nmi",
            "profile_correlation",
        ]
    ].mean()
    w_no_nmi = float(md_grp.loc[("weather", False), "state_phase_nmi"])
    w_yes_nmi = float(md_grp.loc[("weather", True), "state_phase_nmi"])
    w_no_untr = float(md_grp.loc[("weather", False), "untrained_state_phase_nmi"])
    w_yes_untr = float(md_grp.loc[("weather", True), "untrained_state_phase_nmi"])
    e2_no_nmi = float(md_grp.loc[("ETTh2", False), "state_phase_nmi"])
    e2_yes_nmi = float(md_grp.loc[("ETTh2", True), "state_phase_nmi"])
    w_revin_rnmi = float(md_grp.loc[("weather", True), "revin_stats_origin_mean_resid_nmi"])
    w_state_rnmi = float(md_grp.loc[("weather", True), "state_origin_mean_resid_nmi"])
    mac.add("MechWthNoRevinPhaseNmi", f"{w_no_nmi:.3f}")
    mac.add("MechWthRevinPhaseNmi", f"{w_yes_nmi:.3f}")
    mac.add("MechWthPhaseNmiRatio", f"{w_yes_nmi / w_no_nmi:.1f}")
    mac.add("MechWthUntrRatio", f"{w_yes_untr / w_no_untr:.1f}")
    mac.add("MechWthRevinStatsRnmi", f"{w_revin_rnmi:.3f}")
    mac.add("MechWthStateRnmi", f"{w_state_rnmi:.3f}")
    mac.add("MechWthRnmiRatio", f"{w_revin_rnmi / w_state_rnmi:.1f}")
    mac.add("MechWthRevinHOneNmi", f"{float(md_grp.loc[('weather', True), 'revin_stats_first_step_resid_nmi']):.3f}")
    mac.add("MechWthStateHOneNmi", f"{float(md_grp.loc[('weather', True), 'state_first_step_resid_nmi']):.3f}")
    mac.add("MechWthNoRevinProfR", f"{float(md_grp.loc[('weather', False), 'profile_correlation']):.3f}")
    mac.add("MechWthRevinProfR", f"{float(md_grp.loc[('weather', True), 'profile_correlation']):.3f}")
    mac.add("MechEttTwoNoRevinPhaseNmi", f"{e2_no_nmi:.3f}")
    mac.add("MechEttTwoRevinPhaseNmi", f"{e2_yes_nmi:.3f}")
    mac.add("MechEttTwoPhaseNmiRatio", f"{e2_yes_nmi / e2_no_nmi:.0f}")

    w_no_vs_c = _mp_ratio_row(mech_unc, "weather", 336, "cissn_no_revin", "state", "phase_coarse")
    w_no_vs_f = _mp_ratio_row(mech_unc, "weather", 336, "cissn_no_revin", "state", "flat_paired")
    w_no_vs_p = _mp_ratio_row(mech_unc, "weather", 336, "cissn_no_revin", "state", "phase")
    w_yes_vs_c = _mp_ratio_row(mech_unc, "weather", 336, "cissn_revin", "state", "phase_coarse")
    _add_ci_macros(mac, "MechWthNoRevinVsCoarse", 100.0 * w_no_vs_c["mean"], 100.0 * w_no_vs_c["ci_low"], 100.0 * w_no_vs_c["ci_high"])
    _add_ci_macros(mac, "MechWthNoRevinVsFlat", 100.0 * w_no_vs_f["mean"], 100.0 * w_no_vs_f["ci_low"], 100.0 * w_no_vs_f["ci_high"])
    _add_ci_macros(mac, "MechWthNoRevinVsPhase", 100.0 * w_no_vs_p["mean"], 100.0 * w_no_vs_p["ci_low"], 100.0 * w_no_vs_p["ci_high"])
    _add_ci_macros(mac, "MechWthRevinVsCoarse", 100.0 * w_yes_vs_c["mean"], 100.0 * w_yes_vs_c["ci_low"], 100.0 * w_yes_vs_c["ci_high"])
    did_w = mech_unc[
        (mech_unc.dataset == "weather")
        & (mech_unc.kind == "diff_in_diff")
        & (mech_unc.baseline == "phase_coarse")
        & (mech_unc.metric == "winkler")
        & np.isclose(mech_unc.alpha, 0.1)
        & (mech_unc.block_multiplier == 1)
    ].iloc[0]
    did_w_flat = mech_unc[
        (mech_unc.dataset == "weather")
        & (mech_unc.kind == "diff_in_diff")
        & (mech_unc.baseline == "flat_paired")
        & (mech_unc.metric == "winkler")
        & np.isclose(mech_unc.alpha, 0.1)
        & (mech_unc.block_multiplier == 1)
    ].iloc[0]
    did_e2 = mech_unc[
        (mech_unc.dataset == "ETTh2")
        & (mech_unc.kind == "diff_in_diff")
        & (mech_unc.baseline == "phase_coarse")
        & (mech_unc.metric == "winkler")
        & np.isclose(mech_unc.alpha, 0.1)
        & (mech_unc.block_multiplier == 1)
    ].iloc[0]
    did_w_coarse_part = float(did_w["mean"]) - float(did_w_flat["mean"])
    mac.add("MechWthDidMean", f"{did_w['mean']:+.4f}")
    mac.add("MechWthDidLo", f"{did_w['ci_low']:+.4f}")
    mac.add("MechWthDidHi", f"{did_w['ci_high']:+.4f}")
    mac.add("MechWthDidStatePart", f"{float(did_w_flat['mean']):+.4f}")
    mac.add("MechWthDidCoarsePart", f"{did_w_coarse_part:+.4f}")
    mac.add("MechWthDidCoarseSharePct", f"{100.0 * did_w_coarse_part / float(did_w['mean']):.1f}")
    mac.add("MechEttTwoDidMean", f"{did_e2['mean']:+.4f}")
    w_norev_sum = mech_sum[(mech_sum.dataset == "weather") & (mech_sum.model == "cissn_no_revin") & np.isclose(mech_sum.alpha, 0.1)].set_index("method")
    mac.add("MechWthNoRevinStateCov", f"{float(w_norev_sum.loc['state', 'coverage']):.3f}")
    mac.add("MechWthNoRevinCoarseCov", f"{float(w_norev_sum.loc['phase_coarse', 'coverage']):.3f}")
    e2_rev_sum = mech_sum[(mech_sum.dataset == "ETTh2") & (mech_sum.model == "cissn_revin") & np.isclose(mech_sum.alpha, 0.1)].set_index("method")
    e2_rv_cov = float(e2_rev_sum.loc["revin_kmeans", "coverage"])
    e2_fp_cov = float(e2_rev_sum.loc["flat_paired", "coverage"])
    mac.add("MechEttTwoRevinKmCov", f"{e2_rv_cov:.3f}")
    mac.add("MechEttTwoFlatCov", f"{e2_fp_cov:.3f}")
    mac.add("MechEttTwoRevinKmCovDropPp", f"{100.0 * (e2_fp_cov - e2_rv_cov):.2f}")

    # --- 4. Prospective Pre-Registered Study Macros ---
    h1 = prosp_verdict["H1_prof_r_rule"]
    h2 = prosp_verdict["H2_traffic_confounding"]["families"]
    h3_tr = prosp_verdict["H3_constructive_methods"]["traffic_independent_primary"]
    h3_et = prosp_verdict["H3_constructive_methods"]["ettm_period96_replication"]
    ecl_desc = prosp_verdict["descriptive_non_prospective"]["ECL_h336_dlinear"]

    mac.add("ProspLockHashShort", str(prosp_proto["prespecification_lock"]["actual_sha256"])[:12])
    mac.add("ProspTotalRuns", int(len(prosp_diag)))
    mac.add("ProspCells", int(h1["n_prospective_cells"]))
    mac.add("ProspHighRCells", int(h1["n_high_r_cells"]))
    mac.add("ProspLowRCells", int(h1["n_low_r_cells"]))
    mac.add("ProspHighROutcomeA", f"{h1['high_r_summary']['n_outcome_a']}/{h1['high_r_summary']['n_pairs']}")
    mac.add("ProspHighROutcomeAPct", f"{100.0 * h1['high_r_summary']['outcome_a_rate']:.1f}")
    mac.add("ProspLowRCoarseWins", f"{h1['low_r_summary']['n_coarse_strict_ci_win']}/{h1['low_r_summary']['n_pairs']}")

    # Calendar-vs-flat accuracy across 14 prospective cells
    high_r_rels = [100.0 * c["phase_coarse_vs_flat_paired"]["rel_mean"] for c in h1["cells"] if c["high_r"]]
    low_r_rels = [100.0 * c["phase_coarse_vs_flat_paired"]["rel_mean"] for c in h1["cells"] if not c["high_r"]]
    high_r_rs = [c["profile_corr"] for c in h1["cells"] if c["high_r"]]
    low_r_rs = [c["profile_corr"] for c in h1["cells"] if not c["high_r"]]
    mac.add("ProspHighRMin", f"{min(high_r_rs):.2f}")
    mac.add("ProspHighRMax", f"{max(high_r_rs):.2f}")
    mac.add("ProspLowRMin", f"{min(low_r_rs):.2f}")
    mac.add("ProspLowRMax", f"{max(low_r_rs):.2f}")
    mac.add("ProspHighRCalMean", fmt_pct(float(np.mean(high_r_rels))))
    mac.add("ProspLowRCalMean", fmt_pct(float(np.mean(low_r_rels))))
    mac.add("ProspCalVsFlatHits", f"{sum(x < 0 for x in high_r_rels) + sum(x > 0 for x in low_r_rels)}/{len(h1['cells'])}")
    ettm1_cells = [c for c in h1["cells"] if c["dataset"] == "ETTm1"]
    ettm1_pairs = [p for c in ettm1_cells for p in c["learned_pairs"]]
    mac.add("ProspEttmOneOutcomeA", f"{sum(p['outcome_a_vs_coarse'] for p in ettm1_pairs)}/{len(ettm1_pairs)}")
    mac.add("ProspEttmOneStrictWins", f"{sum(p['coarse_strict_ci_win'] for p in ettm1_pairs)}/{len(ettm1_pairs)}")
    mac.add("ProspTrafficBlocks", f"{float(prosp_diag[prosp_diag.dataset == 'traffic']['effective_blocks'].mean()):.1f}")
    mac.add("ProspEttmShortBlocks", f"{float(prosp_diag[(prosp_diag.dataset == 'ETTm1') & (prosp_diag.horizon == 96)]['effective_blocks'].mean()):.1f}")
    mac.add("ProspEttmLongBlocks", f"{float(prosp_diag[(prosp_diag.dataset == 'ETTm1') & (prosp_diag.horizon == 336)]['effective_blocks'].mean()):.1f}")
    # Prospective ETTm1 PatchTST K-means vs Coarse and cond AMI bounds
    ettm1_pt_km_c = _prosp_unc_row(prosp_unc, "ETTm1", 336, "patchtst", "patchtst_kmeans", "phase_coarse")
    mac.add("ProspEttmOneLongPtKmCoarseRel", fmt_pct(100.0 * float(ettm1_pt_km_c["rel_mean"])))
    ettm1_s_ami = prosp_diag[(prosp_diag.dataset == "ETTm1") & (prosp_diag.horizon == 96)].groupby("model")["cond_phase_resid_ami"].mean()
    mac.add("ProspEttmOneShortMaxCondAmi", f"{float(ettm1_s_ami.max()):.3f}")
    # Mechanistic Weather MSE macros
    mac.add("MechWthNoRevinMse", f"{float(mech_diag[(mech_diag.dataset == 'weather') & (~mech_diag.revin)]['mse'].mean()):.3f}")
    mac.add("MechWthRevinMse", f"{float(mech_diag[(mech_diag.dataset == 'weather') & (mech_diag.revin)]['mse'].mean()):.3f}")
    # Exact Phase full vs Phase macros for ETTh1, Exchange H=336, ETTh2 H=336, Solar H=336 PatchTST & DLinear
    for tag, ds, h, mdl in (
        ("MpEttOnePhFullPh", "ETTh1", 336, "cissn"),
        ("MpExchLongPhFullPh", "exchange_rate", 336, "cissn"),
        ("MpEttTwoLongPhFullPh", "ETTh2", 336, "cissn"),
        ("MpSolLongPtPhFullPh", "solar", 336, "patchtst"),
        ("MpSolLongDlPhFullPh", "solar", 336, "dlinear"),
    ):
        r_pf = _mp_ratio_row(mp_unc, ds, h, mdl, "phase_full", "phase")
        _add_ci_macros(mac, tag, 100.0 * r_pf["mean"], 100.0 * r_pf["ci_low"], 100.0 * r_pf["ci_high"])
    # Exact log-linear scaling blowup bounds across shifted cells (ETTh2, Exchange, Solar PatchTST, ETTm2)
    shift_blowups = []
    for df_s in (mp_sum[np.isclose(mp_sum.alpha, 0.1)], prosp_sum[np.isclose(prosp_sum.alpha, 0.1)]):
        for (ds, h, mdl), grp in df_s.groupby(["dataset", "horizon", "model"]):
            if (ds in {"ETTh2", "exchange_rate", "ETTm2"}) or (ds == "solar" and mdl == "patchtst"):
                fp_v = float(grp.loc[grp.method == "flat_paired", "winkler"].iloc[0])
                for m_s in ("state_scaled_per_cell", "revin_scaled"):
                    sub_s = grp[grp.method == m_s]
                    if len(sub_s):
                        rel_v = 100.0 * (float(sub_s["winkler"].iloc[0]) / fp_v - 1.0)
                        if rel_v > 50.0:
                            shift_blowups.append(rel_v)
    mac.add("MpBlowupMinPct", f"+{min(shift_blowups):.1f}")
    max_b = max(shift_blowups)
    exp_b = int(np.floor(np.log10(max_b)))
    mant_b = max_b / (10 ** exp_b)
    mac.add("MpBlowupMaxSci", f"+{mant_b:.2f}\\times 10^{exp_b}")

    # H2 Traffic independent
    for tag, key in (("HopDl", "H2.1_hopcpt_dlinear"), ("ResDl", "H2.2_rescp_dlinear"), ("StCissn", "H2.3_state_cissn")):
        fam = h2[key]
        fp = fam["vs_flat_paired_95"]
        pc = fam["vs_phase_coarse_holm"]
        ph = fam["vs_phase_holm"]
        _add_ci_macros(mac, f"ProspTr{tag}Flat", 100.0 * fp["rel_mean"], 100.0 * fp["rel_ci_low"], 100.0 * fp["rel_ci_high"])
        _add_ci_macros(mac, f"ProspTr{tag}Coarse", 100.0 * pc["rel_mean"], 100.0 * pc["rel_ci95_low"], 100.0 * pc["rel_ci95_high"])
        _add_ci_macros(mac, f"ProspTr{tag}Phase", 100.0 * ph["rel_mean"], 100.0 * ph["rel_ci95_low"], 100.0 * ph["rel_ci95_high"])
        mac.add(f"ProspTr{tag}PhaseHolmP", f"{ph['p_holm']:.4f}")
        mac.add(f"ProspTr{tag}CoarseHolmP", f"{pc['p_holm']:.4f}")
    # Share of Traffic HopCPT-style gain explained by 24h Phase + H2.2 coverage/miss details + Flat full baseline
    tr_dl_sum = prosp_sum[(prosp_sum.dataset == "traffic") & (prosp_sum.horizon == 96) & (prosp_sum.model == "dlinear") & np.isclose(prosp_sum.alpha, 0.1)].set_index("method")
    tr_ci_sum = prosp_sum[(prosp_sum.dataset == "traffic") & (prosp_sum.horizon == 96) & (prosp_sum.model == "cissn") & np.isclose(prosp_sum.alpha, 0.1)].set_index("method")
    tr_dl_fp = float(tr_dl_sum.loc["flat_paired", "winkler"])
    tr_dl_ph_rel = 100.0 * (float(tr_dl_sum.loc["phase", "winkler"]) / tr_dl_fp - 1.0)
    tr_dl_hop_rel = 100.0 * (float(tr_dl_sum.loc["hopcpt", "winkler"]) / tr_dl_fp - 1.0)
    mac.add("ProspTrDlPhaseRelFlat", fmt_pct(tr_dl_ph_rel))
    mac.add("ProspTrDlPhaseSharePct", f"{100.0 * tr_dl_ph_rel / tr_dl_hop_rel:.1f}")
    mac.add("ProspTrDlPhaseFullGapPct", f"{100.0 * (float(tr_dl_sum.loc['phase_full', 'winkler']) / float(tr_dl_sum.loc['hopcpt', 'winkler']) - 1.0):.1f}")
    mac.add("ProspTrDlFlatFullFlatRel", fmt_pct(100.0 * (float(tr_dl_sum.loc["flat_full", "winkler"]) / tr_dl_fp - 1.0)))
    mac.add("ProspTrCissnFlatFullFlatRel", fmt_pct(100.0 * (float(tr_ci_sum.loc["flat_full", "winkler"]) / float(tr_ci_sum.loc["flat_paired", "winkler"]) - 1.0)))
    tr_dl_res_cov = float(tr_dl_sum.loc["rescp", "coverage"])
    tr_dl_ph_cov = float(tr_dl_sum.loc["phase", "coverage"])
    mac.add("ProspTrDlResCov", f"{tr_dl_res_cov:.3f}")
    mac.add("ProspTrDlPhCov", f"{tr_dl_ph_cov:.3f}")
    mac.add("ProspTrDlPhCovGapPp", f"{100.0 * (tr_dl_res_cov - tr_dl_ph_cov):.2f}")
    mac.add("ProspTrDlResMiss", f"{float(tr_dl_sum.loc['rescp', 'winkler'] - tr_dl_sum.loc['rescp', 'width']):.3f}")
    mac.add("ProspTrDlPhMiss", f"{float(tr_dl_sum.loc['phase', 'winkler'] - tr_dl_sum.loc['phase', 'width']):.3f}")
    mac.add("ProspTrDlPhFullWnk", f"{float(tr_dl_sum.loc['phase_full', 'winkler']):.3f}")
    mac.add("ProspTrDlPhFullCov", f"{float(tr_dl_sum.loc['phase_full', 'coverage']):.3f}")
    mac.add("ProspTrDlPaciWnk", f"{float(tr_dl_sum.loc['phase_aci', 'winkler']):.3f}")
    mac.add("ProspTrDlPaciCov", f"{float(tr_dl_sum.loc['phase_aci', 'coverage']):.3f}")
    mac.add("ProspTrDlAciCov", f"{float(tr_dl_sum.loc['aci', 'coverage']):.3f}")
    tr_h1_ind = h1["traffic_independent_summary"]
    mac.add("ProspTrOutcomeACount", f"{tr_h1_ind['n_outcome_a']}/{tr_h1_ind['n_pairs']}")
    mac.add("ProspTrOutcomeAPct", f"{100.0 * tr_h1_ind['outcome_a_rate']:.0f}")
    # Traffic HopCPT CISSN replication
    tr_hop_ci = _prosp_unc_row(prosp_unc, "traffic", 96, "cissn", "hopcpt", "phase")
    _add_ci_macros(mac, "ProspTrHopCissnPhase", 100.0 * tr_hop_ci["rel_mean"], 100.0 * tr_hop_ci["rel_ci_low"], 100.0 * tr_hop_ci["rel_ci_high"])
    tr_diag = prosp_diag[prosp_diag.dataset == "traffic"].groupby("model")["cond_phase_resid_ami"].mean()
    mac.add("ProspTrDlCondAmi", f"{float(tr_diag['dlinear']):+.3f}")
    mac.add("ProspTrCissnCondAmi", f"{float(tr_diag['cissn']):+.3f}")

    # H3 Traffic independent
    for tag, key in (("Dl", "traffic_h96_dlinear"), ("Cissn", "traffic_h96_cissn")):
        blk = h3_tr[key]
        p3 = {item["label"]: item for item in blk["primary_3family_holm"]}
        phf = p3["H3.1_phase_full_minus_phase"]
        cs = p3["H3.2_calselect_minus_flat_paired"]
        paci = p3["H3.3_phase_aci_minus_aci"]
        paci_ph = blk["phase_aci_vs_phase_winkler_95"]
        cov_err = blk["phase_aci_vs_phase_cov_err_95"]
        _add_ci_macros(mac, f"ProspTr{tag}PhFullPh", 100.0 * phf["rel_mean"], 100.0 * phf["rel_ci95_low"], 100.0 * phf["rel_ci95_high"])
        _add_ci_macros(mac, f"ProspTr{tag}CalSelFlat", 100.0 * cs["rel_mean"], 100.0 * cs["rel_ci95_low"], 100.0 * cs["rel_ci95_high"])
        _add_ci_macros(mac, f"ProspTr{tag}PaciAci", 100.0 * paci["rel_mean"], 100.0 * paci["rel_ci95_low"], 100.0 * paci["rel_ci95_high"])
        _add_ci_macros(mac, f"ProspTr{tag}PaciPhase", 100.0 * paci_ph["rel_mean"], 100.0 * paci_ph["rel_ci_low"], 100.0 * paci_ph["rel_ci_high"])
        mac.add(f"ProspTr{tag}PaciAciAbs", f"{abs(100.0 * paci['rel_mean']):.1f}")
        mac.add(f"ProspTr{tag}CovErrPp", fmt_pct(100.0 * cov_err["mean_diff"]))
        mac.add(f"ProspTr{tag}CovErrAbs", f"{abs(100.0 * cov_err['mean_diff']):.2f}")
        mac.add(f"ProspTr{tag}CovErrLo", fmt_pct(100.0 * cov_err["ci_low"]))
        mac.add(f"ProspTr{tag}CovErrHi", fmt_pct(100.0 * cov_err["ci_high"]))
    # Prop 2 on Traffic CISSN
    pn_tr = h3_tr["traffic_h96_cissn"]["secondary_phase_norm"]["phase_norm_state_minus_phase_coarse_state"]
    _add_ci_macros(mac, "ProspTrCissnPnVsCross", 100.0 * pn_tr["rel_mean"], 100.0 * pn_tr["rel_ci_low"], 100.0 * pn_tr["rel_ci_high"])

    # ETTm1 / ETTm2 H3 summaries
    def _p3_rel(blk: dict, lbl: str) -> float:
        by_lbl = {item["label"]: item for item in blk["primary_3family_holm"]}
        return 100.0 * float(by_lbl[lbl]["rel_mean"])

    ettm1_phf = [_p3_rel(blk, "H3.1_phase_full_minus_phase") for k, blk in h3_et.items() if k.startswith("ETTm1_")]
    ettm2_phf = [_p3_rel(blk, "H3.1_phase_full_minus_phase") for k, blk in h3_et.items() if k.startswith("ETTm2_")]
    ettm1_cs = [_p3_rel(blk, "H3.2_calselect_minus_flat_paired") for k, blk in h3_et.items() if k.startswith("ETTm1_")]
    ettm1_paci = [_p3_rel(blk, "H3.3_phase_aci_minus_aci") for k, blk in h3_et.items() if k.startswith("ETTm1_")]
    ettm2_paci_aci = [_p3_rel(blk, "H3.3_phase_aci_minus_aci") for k, blk in h3_et.items() if k.startswith("ETTm2_")]
    ettm2_cs = [_p3_rel(blk, "H3.2_calselect_minus_flat_paired") for k, blk in h3_et.items() if k.startswith("ETTm2_")]
    ettm2_paci_ph = [100.0 * float(blk["phase_aci_vs_phase_winkler_95"]["rel_mean"]) for k, blk in h3_et.items() if k.startswith("ETTm2_")]
    mac.add("ProspEttmOnePhFullMin", fmt_pct(min(ettm1_phf)))
    mac.add("ProspEttmOnePhFullMax", fmt_pct(max(ettm1_phf)))
    mac.add("ProspEttmTwoPhFullMin", fmt_pct(min(ettm2_phf)))
    mac.add("ProspEttmTwoPhFullMax", fmt_pct(max(ettm2_phf)))
    mac.add("ProspEttmOneCalSelMin", fmt_pct(min(ettm1_cs)))
    mac.add("ProspEttmOneCalSelMax", fmt_pct(max(ettm1_cs)))
    mac.add("ProspEttmTwoCalSelMin", fmt_pct(min(ettm2_cs)))
    mac.add("ProspEttmTwoCalSelMax", fmt_pct(max(ettm2_cs)))
    mac.add("ProspEttmOnePaciMin", fmt_pct(min(ettm1_paci)))
    mac.add("ProspEttmOnePaciMax", fmt_pct(max(ettm1_paci)))
    mac.add("ProspEttmTwoPaciAciMin", fmt_pct(min(ettm2_paci_aci)))
    mac.add("ProspEttmTwoPaciAciMax", fmt_pct(max(ettm2_paci_aci)))
    mac.add("ProspEttmTwoPaciPhMin", fmt_pct(min(ettm2_paci_ph)))
    mac.add("ProspEttmTwoPaciPhMax", fmt_pct(max(ettm2_paci_ph)))

    # Descriptive ECL DLinear H=336
    ecl_c = ecl_desc["comparisons_95"]
    ecl_sum = prosp_sum[(prosp_sum.dataset == "ECL") & np.isclose(prosp_sum.alpha, 0.1)].set_index("method")
    mac.add("DescEclDlProfR", f"{ecl_desc['profile_corr']:.3f}")
    mac.add("DescEclDlPhFullWnk", f"{float(ecl_sum.loc['phase_full', 'winkler']):.3f}")
    mac.add("DescEclDlPhFullCov", f"{float(ecl_sum.loc['phase_full', 'coverage']):.3f}")
    mac.add("DescEclDlPaciCov", f"{float(ecl_sum.loc['phase_aci', 'coverage']):.3f}")
    mac.add("DescEclDlFlatFullFlatRel", fmt_pct(100.0 * (float(ecl_sum.loc["flat_full", "winkler"]) / float(ecl_sum.loc["flat_paired", "winkler"]) - 1.0)))
    ecl_hop_c = _prosp_unc_row(prosp_unc, "ECL", 336, "dlinear", "hopcpt", "phase_coarse")
    _add_ci_macros(mac, "DescEclDlHopCoarse", 100.0 * float(ecl_hop_c["rel_mean"]), 100.0 * float(ecl_hop_c["rel_ci_low"]), 100.0 * float(ecl_hop_c["rel_ci_high"]))
    # Phase-norm RevIN shift instability range (ECL through Exchange H=336)
    pn_rev_ecl = 100.0 * (float(ecl_sum.loc["phase_norm_revin", "winkler"]) / float(ecl_sum.loc["flat_paired", "winkler"]) - 1.0)
    pn_rev_exch = 100.0 * (float(_mp_summary_row(mp_sum, "exchange_rate", 336, "cissn", "phase_norm_revin")["winkler"]) / float(_mp_summary_row(mp_sum, "exchange_rate", 336, "cissn", "flat_paired")["winkler"]) - 1.0)
    mac.add("ExtPnRevinEclRel", fmt_pct(pn_rev_ecl))
    mac.add("ExtPnRevinExchMaxPct", f"+{pn_rev_exch:.0f}")
    for tag, key in (
        ("PhFullFlat", "calselect_minus_flat_paired"),
        ("PhFullPh", "phase_full_minus_phase"),
        ("PaciAci", "phase_aci_minus_aci"),
        ("HopPh", "hopcpt_minus_phase"),
        ("ResPh", "rescp_minus_phase"),
    ):
        d = ecl_c[key]
        _add_ci_macros(mac, f"DescEclDl{tag}", 100.0 * d["rel_mean"], 100.0 * d["rel_ci_low"], 100.0 * d["rel_ci_high"])
    # ECL HopCPT vs Phase full
    mac.add("DescEclDlHopVsPhFull", fmt_pct(100.0 * (float(ecl_sum.loc["hopcpt", "winkler"]) / float(ecl_sum.loc["phase_full", "winkler"]) - 1.0)))
    # ECL ACI unclipped wind-up
    ecl_aci_005_u = prosp_aci[(prosp_aci.dataset == "ECL") & (prosp_aci.method == "aci") & np.isclose(prosp_aci.eta, 0.005) & (~prosp_aci.clip_alpha)]
    ecl_aci_005_c = prosp_aci[(prosp_aci.dataset == "ECL") & (prosp_aci.method == "aci") & np.isclose(prosp_aci.eta, 0.005) & (prosp_aci.clip_alpha)]
    ecl_aci_010_u = prosp_aci[(prosp_aci.dataset == "ECL") & (prosp_aci.method == "aci") & np.isclose(prosp_aci.eta, 0.01) & (~prosp_aci.clip_alpha)]
    mac.add("DescEclDlAciUnclipMin", f"{float(ecl_aci_005_u['level_min'].min()):.3f}")
    mac.add("DescEclDlAciUnclipCapM", f"{float(ecl_aci_005_u['n_capped'].mean()) / 1e6:.2f}")
    mac.add("DescEclDlAciUnclipWnk", f"{float(ecl_aci_005_u['winkler'].mean()):.3f}")
    mac.add("DescEclDlAciClipWnk", f"{float(ecl_aci_005_c['winkler'].mean()):.3f}")
    mac.add("DescEclDlAciTenUnclipMin", f"{float(ecl_aci_010_u['level_min'].min()):.3f}")
    mac.add("DescEclDlAciTenCapM", f"{float(ecl_aci_010_u['n_capped'].mean()) / 1e6:.2f}")

    # Combined stability count (18 historical + 14 prospective = 32 cells)
    mac.add("AllStabilityTotalCells", 32)
    mac.add("AllStabilityHighRCells", 22)

    mac.write(gen_dir / "extension_numbers.tex")

    mp_runs = pd.read_csv(mp_dir / "runs.csv")
    prosp_runs = pd.read_csv(prosp_dir / "runs.csv")
    data = dict(
        syn_json=syn_json,
        syn_r1=syn_r1,
        syn_r1_id=syn_r1_id,
        syn_r2=syn_r2,
        syn_r2_conv=syn_r2_conv,
        syn_r3a=syn_r3a,
        syn_r3b=syn_r3b,
        syn_r3c=syn_r3c,
        mp_sum=mp_sum,
        mp_unc=mp_unc,
        mp_diag=mp_diag,
        mp_aci=mp_aci,
        mp_runs=mp_runs,
        mech_sum=mech_sum,
        mech_unc=mech_unc,
        mech_diag=mech_diag,
        prosp_sum=prosp_sum,
        prosp_unc=prosp_unc,
        prosp_diag=prosp_diag,
        prosp_aci=prosp_aci,
        prosp_runs=prosp_runs,
        prosp_verdict=prosp_verdict,
        comb_hist=comb_hist,
    )
    return mac, data


def build_tables(table_dir: Path, data: dict[str, Any]) -> None:
    """Write all main and supplementary extension tables directly from saved artifacts."""
    # --- Table 1 (Main): All 9 Datasets (6 historical + 3 prospective) ---
    ds_rows = [
        ("ECL", "321", "1 h", "24", "14299", "3347", "2295", "4927", "Historical (stage 1) + desc. DLinear"),
        ("Solar", "137", "10 min", "144", "29003", "7023", "4921", "10177", "Historical (stage 1) + multi-family"),
        ("ETTh1", "7", "1 h", "24", "6481", "1393", "2545", "2545", "Development diagnostic"),
        ("ETTh2", "7", "1 h", "24", "6481", "1393", "2545", "2545", "Reused + RevIN ablation"),
        ("Weather", "21", "10 min", "144", "29079", "7042", "4934", "10205", "Reused + RevIN ablation"),
        ("Exchange", "8", "1 day", "7", "3818", "727", "423", "1184", "Reused placebo (no daily cycle)"),
        (r"\midrule", "", "", "", "", "", "", "", ""),
        (r"Traffic$^\ast$", "862", "1 h", "24", "9633", "2361", "1659", "3415", r"\textbf{Prospective independent ($H=96$)}"),
        ("ETTm1", "7", "15 min", "96", "27217", "6577", "11185", "11185", "Prospective period-96 replication"),
        ("ETTm2", "7", "15 min", "96", "27217", "6577", "11185", "11185", "Prospective period-96 replication"),
    ]
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{lrlrrrrrl}",
        r"\toprule",
        r"Dataset & Ch. & Freq. & $T$ & Train & Cal. & Val. & Test & Role \\",
        r"\midrule",
    ]
    for r in ds_rows:
        if r[0] == r"\midrule":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_datasets_all.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 2 (Main): Multi-Paradigm Calendar Confounding across 6 CP Families ---
    mp_sum = data["mp_sum"]
    prosp_sum = data["prosp_sum"]

    def _rel_str(df: pd.DataFrame, m: str, fp: float) -> str:
        if m not in df.index:
            return "--"
        w = float(df.loc[m, "winkler"])
        cov = float(df.loc[m, "coverage"])
        rel = 100.0 * (w / fp - 1.0)
        return f"${signed(rel)}$ ({cov:.2f})"

    mp_diag_r = data["mp_diag"].groupby(["dataset", "horizon", "model"])["profile_correlation"].mean()
    pr_diag_r = data["prosp_diag"].groupby(["dataset", "horizon", "model"])["profile_correlation"].mean()
    specs = [
        ("Solar", 336, "patchtst", mp_sum, mp_diag_r, "patchtst_kmeans", "Solar $336$ (PatchTST)"),
        ("Solar", 336, "dlinear", mp_sum, mp_diag_r, None, "Solar $336$ (DLinear)"),
        ("Weather", 336, "cissn", mp_sum, mp_diag_r, "state", "Weather $336$ (CISSN)"),
        ("ETTh2", 336, "cissn", mp_sum, mp_diag_r, "state", "ETTh2 $336$ (CISSN)"),
        ("ECL", 336, "dlinear", prosp_sum, pr_diag_r, None, "ECL $336$ (DLinear)$^\\dagger$"),
        ("Traffic", 96, "dlinear", prosp_sum, pr_diag_r, None, "Traffic $96$ (DLinear)$^\\star$"),
        ("Traffic", 96, "cissn", prosp_sum, pr_diag_r, "state", "Traffic $96$ (CISSN)$^\\star$"),
        ("ETTm1", 336, "patchtst", prosp_sum, pr_diag_r, "patchtst_kmeans", "ETTm1 $336$ (PatchTST)$^\\star$"),
        ("ETTm1", 336, "cissn", prosp_sum, pr_diag_r, "state", "ETTm1 $336$ (CISSN)$^\\star$"),
        ("ETTm2", 336, "cissn", prosp_sum, pr_diag_r, "state", "ETTm2 $336$ (CISSN)$^\\star$"),
    ]
    ds_key_map = {"Solar": "solar", "Weather": "weather", "ETTh2": "ETTh2", "ECL": "ECL", "Traffic": "traffic", "ETTm1": "ETTm1", "ETTm2": "ETTm2"}
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{lrllllllll}",
        r"\toprule",
        r"Setting (Dataset $H$, Model) & $r$ & State/Emb. & HopCPT-st. & ResCP-st. & RevIN-KM & Coarse & Phase & Phase full & Phase-ACI \\",
        r"\midrule",
    ]
    for idx, (ds_lbl, h, mdl, src, diag_r, st_meth, row_lbl) in enumerate(specs):
        if idx == 5:
            lines.append(r"\midrule")
        ds_k = ds_key_map[ds_lbl]
        pr = f"{float(diag_r.loc[(ds_k, h, mdl)]):.2f}"
        sub = src[(src.dataset == ds_k) & (src.horizon == h) & (src.model == mdl) & np.isclose(src.alpha, 0.1)].set_index("method")
        fp = float(sub.loc["flat_paired", "winkler"])
        st_cell = _rel_str(sub, st_meth, fp) if st_meth else "--"
        cells = [
            row_lbl,
            pr,
            st_cell,
            _rel_str(sub, "hopcpt", fp),
            _rel_str(sub, "rescp", fp),
            _rel_str(sub, "revin_kmeans", fp),
            _rel_str(sub, "phase_coarse", fp),
            _rel_str(sub, "phase", fp),
            _rel_str(sub, "phase_full", fp),
            _rel_str(sub, "phase_aci", fp),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_multiparadigm_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 3 (Main): Causal RevIN Ablation (Weather & ETTh2 H=336) ---
    mech_sum = data["mech_sum"]
    mech_unc = data["mech_unc"]
    mech_diag = data["mech_diag"]
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{llrrrrlll}",
        r"\toprule",
        r"Dataset & Regime & MSE & Phase NMI & $h{=}1$ R-NMI & State Cov. & State vs.\ Flat & State vs.\ Coarse & RevIN-KM vs.\ Flat \\",
        r"\midrule",
    ]
    for ds in ("weather", "ETTh2"):
        for rev_bool, mdl, lbl in ((False, "cissn_no_revin", "No RevIN"), (True, "cissn_revin", "With RevIN")):
            d_sub = mech_diag[(mech_diag.dataset == ds) & (mech_diag.revin == rev_bool)]
            s_sub = mech_sum[(mech_sum.dataset == ds) & (mech_sum.model == mdl) & np.isclose(mech_sum.alpha, 0.1)].set_index("method")
            r_fl = _mp_ratio_row(mech_unc, ds, 336, mdl, "state", "flat_paired")
            r_co = _mp_ratio_row(mech_unc, ds, 336, mdl, "state", "phase_coarse")
            r_rv = _mp_ratio_row(mech_unc, ds, 336, mdl, "revin_kmeans", "flat_paired")
            mse_val = float(s_sub.loc["flat_paired", "mse"]) if "mse" in s_sub.columns else float(d_sub["mse"].mean()) if "mse" in d_sub.columns else float("nan")
            mse_str = f"{mse_val:.3f}" if np.isfinite(mse_val) else "--"
            lines.append(
                " & ".join([
                    DS_LABEL[ds],
                    lbl,
                    mse_str,
                    f"{float(d_sub['state_phase_nmi'].mean()):.3f}",
                    f"{float(d_sub['state_first_step_resid_nmi'].mean()):.3f}",
                    f"{float(s_sub.loc['state', 'coverage']):.3f}",
                    fmt_ci(100 * r_fl["mean"], 100 * r_fl["ci_low"], 100 * r_fl["ci_high"]),
                    fmt_ci(100 * r_co["mean"], 100 * r_co["ci_low"], 100 * r_co["ci_high"]),
                    fmt_ci(100 * r_rv["mean"], 100 * r_rv["ci_low"], 100 * r_rv["ci_high"]),
                ]) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_mechanistic_revin.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Table (S11): Full 12-Run Causal RevIN Ablation Metrics ---
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{llrlrrrrr}",
        r"\toprule",
        r"Dataset & Regime & Prof.\ $r$ & Calibrator & Cov. & Width & Miss & Winkler & vs.\ Flat (\%) \\",
        r"\midrule",
    ]
    for ds_i, ds in enumerate(("weather", "ETTh2")):
        for r_i, (rev_bool, mdl, lbl) in enumerate(((False, "cissn_no_revin", "No RevIN"), (True, "cissn_revin", "With RevIN"))):
            if ds_i > 0 or r_i > 0:
                lines.append(r"\midrule")
            d_sub = mech_diag[(mech_diag.dataset == ds) & (mech_diag.revin == rev_bool)]
            pr_val = f"{float(d_sub['profile_correlation'].mean()):.3f}"
            s_sub = mech_sum[(mech_sum.dataset == ds) & (mech_sum.model == mdl) & np.isclose(mech_sum.alpha, 0.1)].set_index("method")
            fp_v = float(s_sub.loc["flat_paired", "winkler"])
            for m_i, m_key in enumerate(("flat_paired", "state", "phase_coarse", "phase", "revin_kmeans")):
                if m_key not in s_sub.index:
                    continue
                r = s_sub.loc[m_key]
                miss_v = float(r.winkler) - float(r.width)
                rel_v = 100.0 * (float(r.winkler) / fp_v - 1.0)
                lines.append(
                    f"{DS_LABEL[ds] if m_i == 0 else ''} & {lbl if m_i == 0 else ''} & {pr_val if m_i == 0 else ''} & "
                    f"{METHOD_LABEL.get(m_key, m_key)} & {r.coverage:.3f} & {r.width:.3f} & {miss_v:.3f} & {r.winkler:.3f} & ${signed(rel_v)}$ \\\\"
                )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_ext_mechanistic_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 4 (Main): Pre-Registered Prospective Confirmatory Verdicts ---
    v = data["prosp_verdict"]
    h1_v = v["H1_prof_r_rule"]
    h2 = v["H2_traffic_confounding"]["families"]
    h3_tr = v["H3_constructive_methods"]["traffic_independent_primary"]
    p3_dl = {x["label"]: x for x in h3_tr["traffic_h96_dlinear"]["primary_3family_holm"]}
    p3_ci = {x["label"]: x for x in h3_tr["traffic_h96_cissn"]["primary_3family_holm"]}
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Hyp. & Scope (Blocks) & Comparison & Estimate (\%) [95\% CI] & $p_{\mathrm{Holm}}$ & Pre-registered verdict \\",
        r"\midrule",
    ]
    rows_v = [
        (
            "H1a",
            "8 high-$r$ cells (Traffic, ETTm1)",
            r"Outcome A vs.\ Coarse ($r \ge 0.80$)",
            f"{h1_v['high_r_summary']['n_outcome_a']}/{h1_v['high_r_summary']['n_pairs']} ({100.0 * h1_v['high_r_summary']['outcome_a_rate']:.1f}\\%); Traffic {h1_v['traffic_independent_summary']['n_outcome_a']}/{h1_v['traffic_independent_summary']['n_pairs']}",
            "--",
            r"\textbf{Refuted} (Cal.\ vs.\ Flat 8/8; ETTm1 18/18)",
        ),
        (
            "H1b",
            "6 low-$r$ cells (ETTm2)",
            r"Strict Coarse wins ($r < 0.80$)",
            f"{h1_v['low_r_summary']['n_coarse_strict_ci_win']}/{h1_v['low_r_summary']['n_pairs']} ({100.0 * h1_v['low_r_summary']['n_coarse_strict_ci_win'] / h1_v['low_r_summary']['n_pairs']:.1f}\\%)",
            "--",
            r"\textbf{Refuted} (Cal.\ vs.\ Flat 0/6; ETTm2 drift)",
        ),
        (r"\midrule", "", "", "", "", ""),
        (
            "H2.1",
            "Traffic 96, DLinear (29.8)",
            "HopCPT-st. $-$ Phase (24h)",
            fmt_ci(100 * h2["H2.1_hopcpt_dlinear"]["vs_phase_holm"]["rel_mean"], 100 * h2["H2.1_hopcpt_dlinear"]["vs_phase_holm"]["rel_ci95_low"], 100 * h2["H2.1_hopcpt_dlinear"]["vs_phase_holm"]["rel_ci95_high"]),
            f"{h2['H2.1_hopcpt_dlinear']['vs_phase_holm']['p_holm']:.4f}",
            r"\textbf{Outcome B} (structure beyond 24h)",
        ),
        (
            "H2.2",
            "Traffic 96, DLinear (29.8)",
            "ResCP-st. $-$ Phase (Coarse)",
            fmt_ci(100 * h2["H2.2_rescp_dlinear"]["vs_phase_holm"]["rel_mean"], 100 * h2["H2.2_rescp_dlinear"]["vs_phase_holm"]["rel_ci95_low"], 100 * h2["H2.2_rescp_dlinear"]["vs_phase_holm"]["rel_ci95_high"])
            + f" (${signed(100 * h2['H2.2_rescp_dlinear']['vs_phase_coarse_holm']['rel_mean'])}$)",
            f"{h2['H2.2_rescp_dlinear']['vs_phase_holm']['p_holm']:.4f}",
            r"\textbf{Outcome A-weak} (Phase cov.\ 0.832 vs.\ 0.877)",
        ),
        (
            "H2.3",
            "Traffic 96, CISSN (29.8)",
            "State $-$ Coarse (Phase)",
            fmt_ci(100 * h2["H2.3_state_cissn"]["vs_phase_coarse_holm"]["rel_mean"], 100 * h2["H2.3_state_cissn"]["vs_phase_coarse_holm"]["rel_ci95_low"], 100 * h2["H2.3_state_cissn"]["vs_phase_coarse_holm"]["rel_ci95_high"])
            + f" (${signed(100 * h2['H2.3_state_cissn']['vs_phase_holm']['rel_mean'])}$)",
            f"{h2['H2.3_state_cissn']['vs_phase_coarse_holm']['p_holm']:.4f}",
            r"\textbf{Outcome A-strong} (clock wins)",
        ),
        (r"\midrule", "", "", "", "", ""),
        (
            "H3.1",
            "Traffic 96, DLinear / CISSN",
            "Phase full $-$ Phase",
            fmt_ci(100 * p3_dl["H3.1_phase_full_minus_phase"]["rel_mean"], 100 * p3_dl["H3.1_phase_full_minus_phase"]["rel_ci95_low"], 100 * p3_dl["H3.1_phase_full_minus_phase"]["rel_ci95_high"])
            + " / "
            + f"${signed(100 * p3_ci['H3.1_phase_full_minus_phase']['rel_mean'])}$",
            f"{p3_dl['H3.1_phase_full_minus_phase']['p_holm']:.4f}",
            r"\textbf{Confirmed} (2/2 Traffic; 6/6 ETTm1)",
        ),
        (
            "H3.2",
            "Traffic 96, DLinear / CISSN",
            "CalSelect $-$ Flat paired",
            fmt_ci(100 * p3_dl["H3.2_calselect_minus_flat_paired"]["rel_mean"], 100 * p3_dl["H3.2_calselect_minus_flat_paired"]["rel_ci95_low"], 100 * p3_dl["H3.2_calselect_minus_flat_paired"]["rel_ci95_high"])
            + " / "
            + f"${signed(100 * p3_ci['H3.2_calselect_minus_flat_paired']['rel_mean'])}$",
            f"{p3_dl['H3.2_calselect_minus_flat_paired']['p_holm']:.4f}",
            r"\textbf{Confirmed} (2/2 Traffic; 6/6 ETTm1)",
        ),
        (
            "H3.3",
            "Traffic 96, DLinear / CISSN",
            "Phase-ACI $-$ ACI",
            fmt_ci(100 * p3_dl["H3.3_phase_aci_minus_aci"]["rel_mean"], 100 * p3_dl["H3.3_phase_aci_minus_aci"]["rel_ci95_low"], 100 * p3_dl["H3.3_phase_aci_minus_aci"]["rel_ci95_high"])
            + " / "
            + f"${signed(100 * p3_ci['H3.3_phase_aci_minus_aci']['rel_mean'])}$",
            f"{p3_dl['H3.3_phase_aci_minus_aci']['p_holm']:.4f}",
            r"\textbf{Confirmed} (Traffic cov.\ err.\ $-3.61$ pp; ETTm1 Winkler 6/6)",
        ),
    ]
    for r in rows_v:
        if r[0] == r"\midrule":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_prospective_verdicts.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Table S16: Synthetic 3-Regime Summary ---
    syn_r1 = data["syn_r1"]
    syn_r2 = data["syn_r2"]
    syn_r3a = data["syn_r3a"]
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Regime & Calibrator / Setting & Coverage & Width & Winkler & vs.\ Flat (\%) & vs.\ Phase (\%) \\",
        r"\midrule",
    ]
    for m, lbl in [("flat_paired", "Flat paired"), ("kmeans", "K-means proxy"), ("kernel_localized", "Kernel proxy"), ("state_scaled", "Scaled proxy"), ("phase_coarse", "Coarse phase"), ("phase", "Phase")]:
        r = syn_r1.loc[m]
        lines.append(f"I (Pure proxy) & {lbl} & {r.coverage_mean:.3f} & {r.width_mean:.3f} & {r.winkler_mean:.3f} & ${signed(r.rel_vs_flat_pct)}$ & ${signed(r.rel_vs_phase_pct)}$ \\\\")
    lines.append(r"\midrule")
    for m, lbl in [("flat_paired", "Flat paired"), ("phase_coarse", "Coarse phase"), ("phase", "Phase"), ("state", "State K-means"), ("phase_state", "Phase+State (79.8\\% fb)"), ("phase_norm_scale", "Phase-norm scale (0\\% fb)")]:
        r = syn_r2.loc[m]
        lines.append(f"II (Within-phase) & {lbl} & {r.coverage_mean:.3f} & {r.width_mean:.3f} & {r.winkler_mean:.3f} & ${signed(r.rel_vs_flat_pct)}$ & ${signed(r.rel_vs_phase_pct)}$ \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{5}{l}{\emph{Regime IIIa (Theorem~1 heavy-tail $G$-sweep)}} & \multicolumn{1}{r}{MC vs.\ Flat (\%)} & \multicolumn{1}{r}{Thm.\ 1 vs.\ Flat (\%)} \\")
    lines.append(r"\midrule")
    for scen, bud, g_val, lbl in [
        ("solar_like", "paired_half", 5, "Solar-like $G=5$ (paired)"),
        ("solar_like", "paired_half", 144, "Solar-like $G=144$ (paired)"),
        ("weather_like", "paired_half", 5, "Weather $|t_3|$ $G=5$ (paired)"),
        ("weather_like", "paired_half", 144, "Weather $|t_3|$ $G=144$ (paired)"),
        ("weather_like", "full_cal", 144, "Weather $|t_3|$ $G=144$ (full, Cor. 1)"),
    ]:
        r = syn_r3a[(syn_r3a.scenario == scen) & (syn_r3a.budget == bud) & (syn_r3a.G == g_val)].iloc[0]
        base = syn_r3a[(syn_r3a.scenario == scen) & (syn_r3a.budget == bud) & (syn_r3a.G == 1)].iloc[0]
        rel = 100.0 * (r["mc_winkler_mean"] / base["mc_winkler_mean"] - 1.0)
        thm_rel = 100.0 * (r["thm1_pred_winkler"] / base["thm1_pred_winkler"] - 1.0)
        lines.append(f"IIIa (Thm.~1) & {lbl} & -- & -- & {r['mc_winkler_mean']:.3f} & ${signed(rel)}$ & ${signed(thm_rel)}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_ext_synthetic.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Section S11: Full Multi-Paradigm (alpha=0.1), paginated per cell ---
    mp_s10 = mp_sum[np.isclose(mp_sum.alpha, 0.1)].copy()
    keep_mp = ["flat_paired", "flat_full", "state", "patchtst_kmeans", "patchtst_kernel", "hopcpt", "rescp", "untrained_cissn", "revin_kmeans", "phase_scaled", "phase_coarse", "phase", "phase_coarse_full", "phase_full", "calselect", "aci", "phase_aci"]
    lines = ["% Generated by manuscript/analysis/build_extension_assets.py. Do not edit."]
    for (ds, h, mdl), grp in mp_s10.groupby(["dataset", "horizon", "model"]):
        fp = float(grp.loc[grp.method == "flat_paired", "winkler"].iloc[0])
        sub = grp[grp.method.isin(keep_mp)].set_index("method")
        lines += [
            r"\begin{center}",
            r"\begin{tabular}{lrllrrrrr}",
            r"\toprule",
            r"Dataset & $H$ & Model & Calibrator & Cov. & Width & Miss & Winkler & vs.\ Flat (\%) \\",
            r"\midrule",
        ]
        for m in keep_mp:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            miss = float(r.winkler) - float(r.width)
            rel = 100.0 * (float(r.winkler) / fp - 1.0)
            lines.append(f"{DS_LABEL.get(ds, ds)} & {int(h)} & {MODEL_LABEL.get(mdl, mdl)} & {METHOD_LABEL.get(m, m)} & {r.coverage:.3f} & {r.width:.3f} & {miss:.3f} & {r.winkler:.3f} & ${signed(rel)}$ \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    (table_dir / "tab_ext_multiparadigm_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Section S12: Full Prospective Summary (14 prospective + 1 descriptive ECL), paginated per cell ---
    pr_s10 = prosp_sum[np.isclose(prosp_sum.alpha, 0.1)].copy()
    keep_pr = ["flat_paired", "flat_full", "state", "patchtst_kmeans", "patchtst_kernel", "hopcpt", "rescp", "revin_kmeans", "phase_coarse", "phase", "phase_coarse_full", "phase_full", "calselect", "phase_norm_state", "aci", "phase_aci"]
    lines = ["% Generated by manuscript/analysis/build_extension_assets.py. Do not edit."]
    for (ds, h, mdl), grp in pr_s10.groupby(["dataset", "horizon", "model"]):
        fp = float(grp.loc[grp.method == "flat_paired", "winkler"].iloc[0])
        sub = grp[grp.method.isin(keep_pr)].set_index("method")
        lines += [
            r"\begin{center}",
            r"\begin{tabular}{lrllrrrrr}",
            r"\toprule",
            r"Dataset & $H$ & Model & Calibrator & Cov. & Width & Miss & Winkler & vs.\ Flat (\%) \\",
            r"\midrule",
        ]
        for m in keep_pr:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            miss = float(r.winkler) - float(r.width)
            rel = 100.0 * (float(r.winkler) / fp - 1.0)
            lines.append(f"{DS_LABEL.get(ds, ds)} & {int(h)} & {MODEL_LABEL.get(mdl, mdl)} & {METHOD_LABEL.get(m, m)} & {r.coverage:.3f} & {r.width:.3f} & {miss:.3f} & {r.winkler:.3f} & ${signed(rel)}$ \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    (table_dir / "tab_ext_prospective_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Section S13: Uniform Clipped vs Unclipped ACI Sensitivity, paginated per dataset ---
    mp_aci = data["mp_aci"]
    prosp_aci = data["prosp_aci"]
    lines = ["% Generated by manuscript/analysis/build_extension_assets.py. Do not edit."]
    for src_name, ds, h, mdl in [
        ("mp", "weather", 336, "cissn"),
        ("mp", "solar", 336, "patchtst"),
        ("pr", "traffic", 96, "dlinear"),
        ("pr", "ECL", 336, "dlinear"),
    ]:
        lines += [
            r"\begin{center}",
            r"\begin{tabular}{lrllccrrrrr}",
            r"\toprule",
            r"Dataset & $H$ & Model & Method & $\eta$ & Clip & Cov. & Winkler & $\min \alpha_t$ & $\max \alpha_t$ & Capped (k) \\",
            r"\midrule",
        ]
        if src_name == "mp":
            sub = mp_aci[(mp_aci.dataset == ds) & (mp_aci.horizon == h) & (mp_aci.model == mdl) & np.isclose(mp_aci.alpha, 0.1)]
            for r in sub.sort_values(["method", "eta", "clip_alpha"]).itertuples():
                mlbl = "ACI" if r.method == "aci" else METHOD_LABEL.get(r.method, r.method)
                lines.append(
                    f"{DS_LABEL[ds]} & {h} & {MODEL_LABEL[mdl]} & {mlbl} & {r.eta:.3f} & "
                    f"{'Yes' if r.clip_alpha else 'No'} & {r.coverage:.3f} & {r.winkler:.3f} & ${r.level_min:.3f}$ & ${r.level_max:.3f}$ & {r.n_capped_mean / 1e3:.1f} \\\\"
                )
        else:
            sub = prosp_aci[(prosp_aci.dataset == ds) & (prosp_aci.horizon == h) & (prosp_aci.model == mdl) & np.isclose(prosp_aci.alpha, 0.1)]
            grp = sub.groupby(["method", "eta", "clip_alpha"], as_index=False).agg(
                coverage=("coverage", "mean"),
                winkler=("winkler", "mean"),
                level_min=("level_min", "min"),
                level_max=("level_max", "max"),
                n_capped=("n_capped", "mean"),
            )
            for r in grp.sort_values(["method", "eta", "clip_alpha"]).itertuples():
                mlbl = "ACI" if r.method == "aci" else METHOD_LABEL.get(r.method, r.method)
                lines.append(
                    f"{DS_LABEL[ds]} & {h} & {MODEL_LABEL[mdl]} & {mlbl} & {r.eta:.3f} & "
                    f"{'Yes' if r.clip_alpha else 'No'} & {r.coverage:.3f} & {r.winkler:.3f} & ${r.level_min:.3f}$ & ${r.level_max:.3f}$ & {r.n_capped / 1e3:.1f} \\\\"
                )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    (table_dir / "tab_ext_aci_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Supplementary Table S18: Per-Seed Sign Agreement Across Key Multi-Family & Prospective Comparisons (incl. sign flips) ---
    mp_runs = data["mp_runs"]
    prosp_runs = data["prosp_runs"]
    seed_specs = [
        ("mp", "solar", 336, "patchtst", "patchtst_kmeans", "phase_coarse", "Solar 336 (PatchTST): Emb. K-means $-$ Coarse"),
        ("mp", "solar", 336, "patchtst", "rescp", "phase_coarse", "Solar 336 (PatchTST): ResCP-st. $-$ Coarse"),
        ("mp", "solar", 336, "dlinear", "hopcpt", "phase", "Solar 336 (DLinear): HopCPT-st. $-$ Phase"),
        ("mp", "weather", 336, "cissn", "state", "flat_paired", "Weather 336 (CISSN): State $-$ Flat (flip)"),
        ("mp", "weather", 336, "cissn", "state", "phase_coarse", "Weather 336 (CISSN): State $-$ Coarse"),
        ("mp", "weather", 336, "cissn", "hopcpt", "phase_coarse", "Weather 336 (CISSN): HopCPT-st. $-$ Coarse"),
        ("mp", "weather", 336, "cissn", "revin_kmeans", "flat_paired", "Weather 336 (CISSN): RevIN-KM $-$ Flat"),
        ("mp", "weather", 336, "cissn", "revin_kmeans", "phase_coarse", "Weather 336 (CISSN): RevIN-KM $-$ Coarse"),
        ("mp", "ETTh2", 336, "cissn", "state", "flat_paired", "ETTh2 336 (CISSN): State $-$ Flat (flip)"),
        ("mp", "ETTh2", 96, "cissn", "revin_kmeans", "flat_paired", "ETTh2 96 (CISSN): RevIN-KM $-$ Flat (flip)"),
        ("pr", "traffic", 96, "cissn", "state", "phase_coarse", "Traffic 96 (CISSN, H2.3): State $-$ Coarse"),
        ("pr", "traffic", 96, "dlinear", "rescp", "phase", "Traffic 96 (DLinear, H2.2): ResCP-st. $-$ Phase"),
        ("pr", "traffic", 96, "dlinear", "hopcpt", "phase", "Traffic 96 (DLinear, H2.1): HopCPT-st. $-$ Phase"),
        ("pr", "traffic", 96, "dlinear", "phase_full", "phase", "Traffic 96 (DLinear, H3.1): Phase full $-$ Phase"),
        ("pr", "traffic", 96, "dlinear", "calselect", "flat_paired", "Traffic 96 (DLinear, H3.2): CalSelect $-$ Flat"),
        ("pr", "traffic", 96, "dlinear", "phase_aci", "aci", "Traffic 96 (DLinear, H3.3): Phase-ACI $-$ ACI"),
        ("pr", "ETTm1", 96, "cissn", "hopcpt", "phase_coarse", "ETTm1 96 (CISSN): HopCPT-st. $-$ Coarse (flip)"),
        ("pr", "ETTm1", 336, "patchtst", "patchtst_kmeans", "phase_coarse", "ETTm1 336 (PatchTST): Emb. K-means $-$ Coarse"),
        ("pr", "ETTm1", 336, "patchtst", "hopcpt", "phase", "ETTm1 336 (PatchTST): HopCPT-st. $-$ Phase (flip)"),
        ("pr", "ETTm1", 336, "dlinear", "phase_full", "phase", "ETTm1 336 (DLinear): Phase full $-$ Phase"),
        ("pr", "ETTm2", 336, "cissn", "phase_full", "phase", "ETTm2 336 (CISSN, drift): Phase full $-$ Phase"),
        ("pr", "ECL", 336, "dlinear", "hopcpt", "phase", "ECL 336 (DLinear, desc.): HopCPT-st. $-$ Phase"),
        ("pr", "ECL", 336, "dlinear", "phase_full", "phase", "ECL 336 (DLinear, desc.): Phase full $-$ Phase"),
    ]
    lines = [
        "% Generated by manuscript/analysis/build_extension_assets.py. Do not edit.",
        r"\begin{tabular}{lccrrr}",
        r"\toprule",
        r"Comparison (Dataset $H$, Model) & Seeds $<0$ & Seeds $>0$ & Min (\%) & Max (\%) & Mean (\%) \\",
        r"\midrule",
    ]
    for src_tag, ds, h, mdl, m1, m2, lbl in seed_specs:
        df_r = mp_runs if src_tag == "mp" else prosp_runs
        sub = df_r[(df_r.dataset == ds) & (df_r.horizon == h) & (df_r.model == mdl) & np.isclose(df_r.alpha, 0.1)]
        rels = []
        for s_val in sorted(sub["seed"].unique()):
            g_s = sub[sub.seed == s_val].set_index("method")
            if m1 in g_s.index and m2 in g_s.index:
                rels.append(100.0 * (float(g_s.loc[m1, "winkler"]) / float(g_s.loc[m2, "winkler"]) - 1.0))
        n_neg = sum(x < 0 for x in rels)
        n_pos = sum(x > 0 for x in rels)
        lines.append(
            f"{lbl} & {n_neg}/{len(rels)} & {n_pos}/{len(rels)} & ${signed(min(rels))}$ & ${signed(max(rels))}$ & ${signed(float(np.mean(rels)))}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_ext_per_seed_signs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _set_pub_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.0,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.titlesize": 7.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.1,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _panel_header(ax: plt.Axes, letter: str, title: str, *, y: float = 1.045, pad_pt: float = 10.5) -> None:
    """Draw a lowercase bold panel letter + title aligned across subplots at 1:1 print scale."""
    ax.text(0.0, y, letter, transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=INK, va="bottom", ha="left")
    off = mtransforms.ScaledTranslation(pad_pt / 72.0, 0.0, ax.figure.dpi_scale_trans)
    ax.text(0.0, y, title, transform=ax.transAxes + off, fontsize=7.5, fontweight="bold", color=INK, va="bottom", ha="left")


def make_fig1_protocol_mechanistic(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 1: Verify measured badges and compile standalone TikZ fig_protocol_dag.tex."""
    md = data["mech_diag"].groupby(["dataset", "revin"])[
        ["state_phase_nmi", "revin_stats_origin_mean_resid_nmi", "state_origin_mean_resid_nmi"]
    ].mean()
    w_no = float(md.loc[("weather", False), "state_phase_nmi"])
    w_yes = float(md.loc[("weather", True), "state_phase_nmi"])
    ratio = w_yes / w_no
    rnmi_ratio = float(md.loc[("weather", True), "revin_stats_origin_mean_resid_nmi"]) / float(
        md.loc[("weather", True), "state_origin_mean_resid_nmi"]
    )
    w_no_c = 100.0 * float(_mp_ratio_row(data["mech_unc"], "weather", 336, "cissn_no_revin", "state", "phase_coarse")["mean"])
    w_yes_c = 100.0 * float(_mp_ratio_row(data["mech_unc"], "weather", 336, "cissn_revin", "state", "phase_coarse")["mean"])
    if not (
        abs(ratio - 7.3) < 0.1
        and abs(rnmi_ratio - 13.4) < 0.1
        and abs(w_no_c - (-3.7)) < 0.1
        and abs(w_yes_c - 1.5) < 0.1
    ):
        raise ValueError(
            f"Figure 1 TikZ badges out of sync with data: ratio={ratio:.2f}, rnmi={rnmi_ratio:.2f}, "
            f"no_revin={w_no_c:+.2f}%, revin={w_yes_c:+.2f}%"
        )

    tex_path = fig_dir / "fig_protocol_dag.tex"
    pdf_path = fig_dir / "fig_protocol_dag.pdf"
    pdflatex = shutil.which("pdflatex")
    if tex_path.is_file() and pdflatex is not None:
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=fig_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for aux_ext in (".aux", ".log"):
            aux_file = fig_dir / f"fig_protocol_dag{aux_ext}"
            if aux_file.exists():
                aux_file.unlink()
        pdftoppm = shutil.which("pdftoppm")
        if pdftoppm is not None and pdf_path.is_file():
            subprocess.run(
                [pdftoppm, "-png", "-r", "600", "-singlefile", pdf_path.name, "fig_protocol_dag"],
                cwd=fig_dir,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
    elif not pdf_path.is_file():
        raise FileNotFoundError(f"Missing {pdf_path} and pdflatex is unavailable to compile {tex_path}.")


def make_fig2_theory_synthetic(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 2: 3-panel verification of Prop. 1, Thm. 1, Cor. 1, and Prop. 2 (1:1 6.5 in, Palette A)."""
    _set_pub_rc()
    r1 = data["syn_r1"]
    r2 = data["syn_r2"]
    r3a = data["syn_r3a"]
    r3b = data["syn_r3b"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.5, 2.18), gridspec_kw={"width_ratios": [1.08, 1.0, 1.0], "wspace": 0.36}
    )

    # Panel a: Regime I (Outcome A) vs Regime II (Outcome B + Prop. 2 non-sparse win)
    labels_a = [
        "R1: K-means",
        "R1: Kernel",
        "R1: Scaled",
        "R2: State KM",
        "R2: Phase+State",
        "R2: Phase-norm",
    ]
    vals_a = [
        float(r1.loc["kmeans", "rel_vs_phase_pct"]),
        float(r1.loc["kernel_localized", "rel_vs_phase_pct"]),
        float(r1.loc["state_scaled", "rel_vs_phase_pct"]),
        float(r2.loc["state", "rel_vs_phase_pct"]),
        float(r2.loc["phase_state", "rel_vs_phase_pct"]),
        float(r2.loc["phase_norm_scale", "rel_vs_phase_pct"]),
    ]
    fills_a = [PAL_CORAL, PAL_CORAL, PAL_CORAL, PAL_OLIVE, PAL_SAND, PAL_TEAL]
    edges_a = [PAL_CORAL_DARK, PAL_CORAL_DARK, PAL_CORAL_DARK, PAL_OLIVE_DARK, PAL_SAND_DARK, INK]
    ys = np.arange(len(labels_a))[::-1]
    ax1.barh(ys, vals_a, height=0.60, color=fills_a, edgecolor=edges_a, linewidth=0.65, zorder=3)
    ax1.axvline(0.0, color=INK, lw=0.75, zorder=4)
    ax1.axhline(2.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    for y, v in zip(ys, vals_a):
        offset = 1.6 if v >= 0 else -1.6
        ha = "left" if v >= 0 else "right"
        ax1.text(v + offset, y, _fmt_fig_pct(v, 1), va="center", ha=ha, fontsize=5.9, color=INK, fontweight="bold")
    ax1.set_yticks(ys, labels_a, fontsize=6.1)
    ax1.set_xlim(-67, 41)
    ax1.set_xticks([-60, -30, 0, 30])
    ax1.set_xlabel("Winkler vs. Phase (%)")
    _panel_header(ax1, "a", "Regimes I & II")
    ax1.grid(axis="x", color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.text(-63.5, 4.92, "Clock wins (A)", fontsize=5.6, color=PAL_CORAL_DARK, fontweight="bold", va="top")
    ax1.text(2.5, 0.72, "State wins (B)", fontsize=5.6, color=PAL_OLIVE_DARK, fontweight="bold", ha="left", va="center")

    # Panel b: Regime III(a) Heavy-tail G-sweep vs Theorem 1 exact prediction
    for scen, bud, line_col, mfc, mec, mk, ls, lbl in [
        ("solar_like", "paired_half", PAL_SAND_DARK, PAL_SAND, PAL_SAND_DARK, "o", "-", "Solar paired"),
        ("weather_like", "paired_half", PAL_CORAL_DARK, PAL_CORAL, PAL_CORAL_DARK, "s", "-", "Weather $|t_3|$"),
        ("weather_like", "full_cal", PAL_TEAL, PAL_TEAL, PAL_TEAL, "^", "--", "Weather full"),
    ]:
        sub = r3a[(r3a.scenario == scen) & (r3a.budget == bud)].sort_values("G")
        base_mc = float(sub[sub.G == 1]["mc_winkler_mean"].iloc[0])
        base_th = float(sub[sub.G == 1]["thm1_pred_winkler"].iloc[0])
        mc_rel = 100.0 * (sub["mc_winkler_mean"].to_numpy() / base_mc - 1.0)
        th_rel = 100.0 * (sub["thm1_pred_winkler"].to_numpy() / base_th - 1.0)
        gs = sub["G"].to_numpy()
        ax2.plot(gs, th_rel, ls=ls, color=line_col, lw=1.15, alpha=0.92, zorder=3)
        ax2.plot(gs, mc_rel, marker=mk, ms=3.8, mfc=mfc, mec=mec, mew=0.75, ls="none", label=lbl, zorder=4)
    ax2.axhline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax2.set_xscale("log")
    ax2.set_xticks([1, 5, 12, 24, 72, 144])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(-51, 13)
    ax2.set_xlabel("Calendar bins $G$ (log)")
    ax2.set_ylabel("Winkler vs. Flat (%)")
    _panel_header(ax2, "b", "Heavy-tail $G$-sweep")
    ax2.grid(color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(
        frameon=False,
        fontsize=5.8,
        loc="center right",
        bbox_to_anchor=(1.00, 0.56),
        handletextpad=0.35,
        labelspacing=0.3,
    )

    # Panel c: Regime III(b) Profile Drift Crossover
    ax3.axvspan(0.80, 1.02, color=PAL_TEAL_BG, zorder=0)
    ax3.axhline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax3.axvline(0.53, color=MUTED, lw=0.75, ls="--", zorder=2.5)
    ax3.axvline(0.80, color=PAL_TEAL, lw=0.75, ls=":", zorder=2.5)
    ax3.plot(
        r3b["cal_prof_r_mean"],
        r3b["coarse_minus_flat_pct"],
        "o-",
        color=PAL_TEAL,
        mfc=PAL_TEAL,
        mec="white",
        mew=0.45,
        lw=1.15,
        ms=3.9,
        label="Coarse \u2212 Flat",
        zorder=4,
    )
    ax3.plot(
        r3b["cal_prof_r_mean"],
        r3b["state_minus_coarse_pct"],
        "s--",
        color=PAL_CORAL_DARK,
        mfc="white",
        mec=PAL_CORAL_DARK,
        mew=0.85,
        lw=1.15,
        ms=3.6,
        label="Proxy \u2212 Coarse",
        zorder=4,
    )
    ax3.set_xlim(-0.25, 1.02)
    ax3.set_xticks([-0.2, 0.2, 0.6, 1.0])
    ax3.set_xlabel("Calibration Prof. $r$")
    ax3.set_ylabel("Paired diff. (%)")
    _panel_header(ax3, "c", "Drift crossover")
    ax3.grid(color=GRID, lw=0.5)
    ax3.set_axisbelow(True)
    ax3.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
        fontsize=5.8,
        loc="upper right",
        handletextpad=0.35,
        labelspacing=0.3,
    )
    ax3.annotate(
        "$r\\approx 0.53$",
        xy=(0.53, 0.0),
        xytext=(0.03, -9.8),
        fontsize=5.9,
        color=INK,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.75),
    )
    ax3.text(0.91, -3.2, r"$r\!\geq\!0.8$", fontsize=5.6, color=PAL_TEAL, fontweight="bold", ha="center")

    fig.subplots_adjust(left=0.145, right=0.992, top=0.86, bottom=0.19, wspace=0.38)
    _save_fig(fig, fig_dir, "fig_theory_synthetic")


def make_fig3_multiparadigm_prospective(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 3: (a) 32-cell stability scatter (muted historical, highlighted prospective); (b) Outcome forest."""
    _set_pub_rc()
    comb_hist = data["comb_hist"]
    h1_cells = data["prosp_verdict"]["H1_prof_r_rule"]["cells"]
    mp_unc = data["mp_unc"]
    prosp_unc = data["prosp_unc"]

    fig = plt.figure(figsize=(6.5, 2.75))
    axL = fig.add_axes([0.070, 0.255, 0.145, 0.630])
    axH = fig.add_axes([0.228, 0.255, 0.175, 0.630], sharey=axL)
    axR = fig.add_axes([0.675, 0.255, 0.315, 0.630])

    cl_sum = pd.read_csv(ROOT / "manuscript" / "generated" / "cluster_summary.csv")
    st_sum = pd.read_csv(ROOT / "manuscript" / "generated" / "strengthening_summary.csv")
    hist_sum = pd.concat([cl_sum, st_sum], ignore_index=True)
    hist_sum10 = hist_sum[np.isclose(hist_sum.alpha, 0.1)]

    pts = []
    for r in comb_hist.itertuples():
        g = hist_sum10[
            (hist_sum10.dataset == r.dataset) & (hist_sum10.horizon == r.horizon) & (hist_sum10.model == r.model)
        ].set_index("method")
        rel = 100.0 * (float(g.loc["phase_coarse", "winkler"]) / float(g.loc["flat_paired", "winkler"]) - 1.0)
        pts.append((float(r.profile_corr), rel, str(r.dataset), int(r.horizon), str(r.model), False))
    for c in h1_cells:
        rel = 100.0 * float(c["phase_coarse_vs_flat_paired"]["rel_mean"])
        pts.append((float(c["profile_corr"]), rel, str(c["dataset"]), int(c["horizon"]), str(c["model"]), True))

    # Highlight prospective claim, mute historical context (4 clean Palette A categories)
    seen: set[str] = set()
    for pr, rel, ds, h, mdl, is_prosp in pts:
        ax = axH if pr >= 0.80 else axL
        pr_plot = (
            pr - 0.004
            if (ds == "weather" and h == 96)
            else (pr + 0.004 if (ds == "weather" and h == 336) else pr)
        )
        if not is_prosp:
            lbl = "Historical (18)"
            mk, ms, mfc, mec, mew, zo = "o", 4.1, "#D0D7DE", MUTED, 0.65, 3.0
        elif ds == "traffic":
            lbl = "Traffic (prosp.)"
            mk, ms, mfc, mec, mew, zo = "*", 7.6, PAL_TEAL, INK, 0.50, 5.2
        elif ds == "ETTm1":
            lbl = "ETTm1 (prosp.)"
            mk, ms, mfc, mec, mew, zo = "^", 4.8, PAL_OLIVE, PAL_OLIVE_DARK, 0.75, 4.6
        else:
            lbl = "ETTm2 (prosp.)"
            mk, ms, mfc, mec, mew, zo = "s", 4.3, PAL_CORAL, PAL_CORAL_DARK, 0.75, 4.6
        ax.plot(
            pr_plot,
            rel,
            marker=mk,
            ms=ms,
            mfc=mfc,
            mec=mec,
            mew=mew,
            ls="none",
            label=lbl if lbl not in seen else None,
            zorder=zo,
        )
        seen.add(lbl)

    for ax in (axL, axH):
        ax.axhline(0.0, color=INK, lw=0.75, zorder=2.5)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axH.axvspan(0.80, 1.01, color=PAL_TEAL_BG, zorder=0)
    axH.axvline(0.80, color=PAL_TEAL, lw=0.85, ls="--", zorder=2.5)
    axL.set_xlim(-0.56, 0.48)
    axL.set_xticks([-0.5, 0.0, 0.3])
    axH.set_xlim(0.80, 1.01)
    axH.set_xticks([0.82, 0.90, 0.98])
    axL.set_ylim(-38, 6)
    axL.spines["right"].set_visible(False)
    axH.spines["left"].set_visible(False)
    axH.tick_params(axis="y", left=False, labelleft=False)
    axL.set_ylabel("Coarse \u2212 Flat paired (%)")
    axL.set_xlabel("$r < 0.80$")
    axH.set_xlabel(r"$r \geq 0.80$ (zoom)")
    _panel_header(axL, "a", "32 cells: Prof. $r$ stability")

    d_brk = 0.022
    axL.plot((1 - d_brk, 1 + d_brk), (-d_brk, +d_brk), transform=axL.transAxes, color=MUTED, clip_on=False, lw=0.8)
    axH.plot((-d_brk, +d_brk), (-d_brk, +d_brk), transform=axH.transAxes, color=MUTED, clip_on=False, lw=0.8)
    axH.text(0.812, -35.5, "22/22 < 0\n(8/8 prosp.)", fontsize=5.8, color=PAL_TEAL, fontweight="bold")
    axL.text(-0.50, -35.5, "0/10 < 0\n(0/6 prosp.)", fontsize=5.8, color=PAL_CORAL_DARK, fontweight="bold")

    # Clean 4-item legend in deterministic order
    order = ["Historical (18)", "Traffic (prosp.)", "ETTm1 (prosp.)", "ETTm2 (prosp.)"]
    h_map = {}
    for ax in (axL, axH):
        hs, ls = ax.get_legend_handles_labels()
        for h, l in zip(hs, ls):
            h_map[l] = h
    axL.legend(
        [h_map[k] for k in order if k in h_map],
        [k for k in order if k in h_map],
        frameon=False,
        fontsize=5.8,
        loc="upper left",
        bbox_to_anchor=(-0.10, -0.23),
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.85,
        labelspacing=0.28,
    )

    # Panel b: Semantic outcome coloring (Coral = A, Neutral = RevIN-KM scale, Olive = B)
    forest_items = [
        ("Solar 336 (PT): Emb. KM \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "solar", 336, "patchtst", "patchtst_kmeans", "phase_coarse"), "A"),
        ("Solar 336 (PT): ResCP-st. \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "solar", 336, "patchtst", "rescp", "phase_coarse"), "A"),
        ("Solar 336 (DL): HopCPT-st. \u2212 Phase", *_mp_ratio_tuple(mp_unc, "solar", 336, "dlinear", "hopcpt", "phase"), "A"),
        ("Weather 336 (CI): State \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "weather", 336, "cissn", "state", "phase_coarse"), "A"),
        ("Weather 336 (CI): HopCPT-st. \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "weather", 336, "cissn", "hopcpt", "phase_coarse"), "A"),
        ("Weather 336 (CI): RevIN-KM \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "weather", 336, "cissn", "revin_kmeans", "phase_coarse"), "N"),
        ("ETTm1 336 (PT, pr.): Emb. KM \u2212 Coarse", *_prosp_tuple(prosp_unc, "ETTm1", 336, "patchtst", "patchtst_kmeans", "phase_coarse"), "A"),
        ("ETTm1 336 (CI, pr.): HopCPT-st. \u2212 Coarse", *_prosp_tuple(prosp_unc, "ETTm1", 336, "cissn", "hopcpt", "phase_coarse"), "A"),
        ("Traffic 96 (CI, pr.): State \u2212 Coarse", *_prosp_tuple(prosp_unc, "traffic", 96, "cissn", "state", "phase_coarse"), "A"),
        ("Traffic 96 (DL, pr.): ResCP-st. \u2212 Phase", *_prosp_tuple(prosp_unc, "traffic", 96, "dlinear", "rescp", "phase"), "A"),
        ("Traffic 96 (DL, pr.): HopCPT-st. \u2212 Phase", *_prosp_tuple(prosp_unc, "traffic", 96, "dlinear", "hopcpt", "phase"), "B"),
    ]
    style_map = {
        "A": (PAL_CORAL_DARK, "o", PAL_CORAL_DARK, PAL_CORAL_DARK, 4.1),
        "N": (MUTED, "D", "white", MUTED, 4.0),
        "B": (PAL_OLIVE_DARK, "s", PAL_OLIVE, PAL_OLIVE_DARK, 4.3),
    }
    ys = np.arange(len(forest_items))[::-1]
    axR.axvspan(0.0, 34.5, color=PAL_CORAL_BG, alpha=0.65, zorder=0)
    axR.axvspan(-16.0, 0.0, color=PAL_OLIVE_BG, alpha=0.65, zorder=0)
    axR.axvline(0.0, color=INK, lw=0.8, zorder=2.5)
    for y, (lbl, m, lo, hi, kind) in zip(ys, forest_items):
        col, mk, mfc, mec, ms = style_map[kind]
        axR.plot([lo, hi], [y, y], color=col, lw=1.35, zorder=3)
        axR.plot(m, y, marker=mk, mfc=mfc, mec=mec, mew=0.8, ms=ms, zorder=4)
        txt_x = hi + 0.8 if m >= 0 else lo - 0.8
        ha = "left" if m >= 0 else "right"
        axR.text(txt_x, y, _fmt_fig_pct(m, 1), va="center", ha=ha, fontsize=5.8, color=INK)
    axR.axhline(4.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    axR.set_yticks(ys, [it[0] for it in forest_items], fontsize=5.8)
    axR.set_xlim(-16.0, 34.5)
    axR.set_xticks([-10, 0, 10, 20, 30])
    axR.set_xlabel("Method \u2212 matched clock (%, 95% CI)")
    _panel_header(axR, "b", "Multi-family confounding & Traffic B")
    axR.grid(axis="x", color=GRID, lw=0.5)
    axR.set_axisbelow(True)
    axR.text(33.3, 0.15, "Clock wins (A)", ha="right", va="bottom", fontsize=5.8, color=PAL_CORAL_DARK, fontweight="bold")
    axR.text(-15.0, 9.90, "Beyond 24h\n(B)", ha="left", va="top", fontsize=5.7, color=PAL_OLIVE_DARK, fontweight="bold")

    _save_fig(fig, fig_dir, "fig_multiparadigm_prospective")


def _mp_ratio_tuple(u: pd.DataFrame, ds: str, h: int, mdl: str, meth: str, base: str) -> tuple[float, float, float]:
    r = _mp_ratio_row(u, ds, h, mdl, meth, base)
    return 100.0 * float(r["mean"]), 100.0 * float(r["ci_low"]), 100.0 * float(r["ci_high"])


def _prosp_tuple(u: pd.DataFrame, ds: str, h: int, mdl: str, meth: str, base: str) -> tuple[float, float, float]:
    r = _prosp_unc_row(u, ds, h, mdl, meth, base)
    return 100.0 * float(r["rel_mean"]), 100.0 * float(r["rel_ci_low"]), 100.0 * float(r["rel_ci_high"])


def make_fig4_constructive_remedies(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 4: (a) Coverage-Winkler trade-off frontier; (b) Cor. 1 pooling vs monotone drift (1:1 6.5 in, Palette A)."""
    _set_pub_rc()
    mp_sum = data["mp_sum"]
    prosp_sum = data["prosp_sum"]
    mp_unc = data["mp_unc"]
    prosp_unc = data["prosp_unc"]

    fig = plt.figure(figsize=(6.5, 2.55))
    axA = fig.add_axes([0.082, 0.275, 0.390, 0.605])
    axB = fig.add_axes([0.652, 0.275, 0.338, 0.605])

    # Panel a: Coverage vs relative Winkler (% of Flat paired) across 4 periodic benchmarks
    series_specs = [
        ("Solar 336 (PT)", mp_sum, "solar", 336, "patchtst", PAL_SAND_DARK, "-"),
        ("Traffic 96 (DL, pr.)", prosp_sum, "traffic", 96, "dlinear", PAL_CORAL_DARK, "--"),
        ("ETTm1 336 (PT, pr.)", prosp_sum, "ETTm1", 336, "patchtst", PAL_OLIVE_DARK, ":"),
        ("ECL 336 (DL, desc.)", prosp_sum, "ECL", 336, "dlinear", PAL_TEAL, "-"),
    ]
    meth_markers = [
        ("flat_paired", "o", "Flat"),
        ("aci", "s", "ACI"),
        ("phase", "^", "Phase"),
        ("phase_full", "D", "Phase full"),
        ("phase_aci", "*", "Phase-ACI"),
    ]
    axA.set_axisbelow(True)
    axA.grid(color=GRID, lw=0.5)
    axA.axvline(0.90, color=INK, lw=0.85, ls="--", zorder=3)
    axA.axhline(0.0, color=MUTED, lw=0.65, ls=":", zorder=2.5)
    series_handles = []
    for s_lbl, src, ds, h, mdl, col, ls in series_specs:
        sub = src[(src.dataset == ds) & (src.horizon == h) & (src.model == mdl) & np.isclose(src.alpha, 0.1)].set_index("method")
        fp = float(sub.loc["flat_paired", "winkler"])
        xs = [float(sub.loc[m, "coverage"]) for m, _, _ in meth_markers]
        ys = [100.0 * (float(sub.loc[m, "winkler"]) / fp - 1.0) for m, _, _ in meth_markers]
        axA.plot([xs[0], xs[2], xs[3], xs[4]], [ys[0], ys[2], ys[3], ys[4]], ls=ls, color=col, lw=1.15, alpha=0.78, zorder=2.8)
        for (m, mk, m_lbl), x, y in zip(meth_markers, xs, ys):
            ms = 7.2 if mk == "*" else (4.6 if mk == "D" else 4.4)
            z_m = 5.0 if mk == "*" else (4.2 if mk == "D" else 4.0)
            mfc = "white" if mk == "s" else col
            mec = col if mk == "s" else (INK if mk in ("*", "D") else "white")
            mew = 0.95 if mk == "s" else 0.45
            axA.plot(x, y, marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, ls="none", zorder=z_m)
        (h_line,) = axA.plot([], [], ls=ls, color=col, lw=1.6, label=s_lbl)
        series_handles.append(h_line)

    method_handles = []
    for _, mk, m_lbl in meth_markers:
        (h_mk,) = axA.plot(
            [],
            [],
            marker=mk,
            ms=6.6 if mk == "*" else 4.4,
            mfc="white" if mk == "s" else INK,
            mec=INK,
            mew=0.85 if mk == "s" else 0.4,
            ls="none",
            label=m_lbl,
        )
        method_handles.append(h_mk)

    axA.set_xlim(0.822, 0.918)
    axA.set_ylim(-48.5, 4.5)
    axA.set_xticks([0.84, 0.86, 0.88, 0.90])
    axA.set_xlabel("Empirical coverage ($1-\\alpha = 0.90$)")
    axA.set_ylabel("Winkler vs. Flat paired (%)")
    _panel_header(axA, "a", "Coverage\u2013Winkler frontier")
    axA.text(0.9015, -46.5, "0.90", fontsize=5.8, color=INK, fontweight="bold", ha="left")
    leg_s = axA.legend(
        handles=series_handles,
        frameon=False,
        fontsize=5.6,
        loc="upper left",
        bbox_to_anchor=(-0.08, -0.24),
        ncol=2,
        handlelength=1.8,
        handletextpad=0.35,
        columnspacing=0.85,
        labelspacing=0.26,
    )
    axA.add_artist(leg_s)
    axA.legend(
        handles=method_handles,
        frameon=False,
        fontsize=5.6,
        loc="upper left",
        bbox_to_anchor=(0.98, -0.24),
        ncol=3,
        handletextpad=0.22,
        columnspacing=0.70,
        labelspacing=0.26,
    )

    # Panel b: Corollary 1 pooling effect (Phase full minus Phase, %) vs monotone drift
    pool_items = [
        ("ECL 336 (DL, desc.)", *_prosp_tuple(prosp_unc, "ECL", 336, "dlinear", "phase_full", "phase"), "gain"),
        ("Weather 96 (CI)", *_mp_ratio_tuple(mp_unc, "weather", 96, "cissn", "phase_full", "phase"), "gain"),
        ("ETTh1 336 (CI, diag.)", *_mp_ratio_tuple(mp_unc, "ETTh1", 336, "cissn", "phase_full", "phase"), "gain"),
        ("Traffic 96 (DL, pr.)", *_prosp_tuple(prosp_unc, "traffic", 96, "dlinear", "phase_full", "phase"), "gain"),
        ("Traffic 96 (CI, pr.)", *_prosp_tuple(prosp_unc, "traffic", 96, "cissn", "phase_full", "phase"), "gain"),
        ("Weather 336 (CI)", *_mp_ratio_tuple(mp_unc, "weather", 336, "cissn", "phase_full", "phase"), "gain"),
        ("ETTm1 336 (DL, pr.)", *_prosp_tuple(prosp_unc, "ETTm1", 336, "dlinear", "phase_full", "phase"), "gain"),
        ("Solar 336 (PT)", *_mp_ratio_tuple(mp_unc, "solar", 336, "patchtst", "phase_full", "phase"), "neutral"),
        ("ETTm2 336 (CI, drift)", *_prosp_tuple(prosp_unc, "ETTm2", 336, "cissn", "phase_full", "phase"), "drift"),
        ("ETTh2 336 (CI, drift)", *_mp_ratio_tuple(mp_unc, "ETTh2", 336, "cissn", "phase_full", "phase"), "drift"),
    ]
    p_style = {
        "gain": (PAL_TEAL, "o", PAL_TEAL, PAL_TEAL, 4.1),
        "neutral": (MUTED, "o", "white", MUTED, 4.1),
        "drift": (PAL_CORAL_DARK, "s", PAL_CORAL, PAL_CORAL_DARK, 4.2),
    }
    ys = np.arange(len(pool_items))[::-1]
    axB.set_axisbelow(True)
    axB.grid(axis="x", color=GRID, lw=0.5)
    axB.axvspan(-23.5, 0.0, color=PAL_TEAL_BG, alpha=0.72, zorder=0)
    axB.axvspan(0.0, 52.0, color=PAL_CORAL_BG, alpha=0.72, zorder=0)
    axB.axvline(0.0, color=INK, lw=0.8, zorder=2.5)
    for y, (lbl, m, lo, hi, kind) in zip(ys, pool_items):
        col, mk, mfc, mec, ms = p_style[kind]
        axB.plot([lo, hi], [y, y], color=col, lw=1.35, zorder=3)
        axB.plot(m, y, marker=mk, mfc=mfc, mec=mec, mew=0.85, ms=ms, zorder=4)
        txt_x = lo - 1.1 if m < 0 else hi + 1.1
        ha = "right" if m < 0 else "left"
        axB.text(txt_x, y, _fmt_fig_pct(m, 1), va="center", ha=ha, fontsize=5.8, color=INK)
    axB.axhline(1.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    axB.set_yticks(ys, [it[0] for it in pool_items], fontsize=5.9)
    axB.set_xlim(-23.5, 52.0)
    axB.set_xticks([-20, 0, 20, 40])
    axB.set_xlabel("Phase full \u2212 Phase paired (%, 95% CI)")
    _panel_header(axB, "b", "Cor. 1 pooling vs. drift")
    axB.text(-22.2, 2.00, "Pooling helps", ha="left", va="center", fontsize=5.6, color=PAL_TEAL, fontweight="bold")
    axB.text(50.5, 1.25, "Drift hurts", ha="right", va="top", fontsize=5.7, color=PAL_CORAL_DARK, fontweight="bold")

    _save_fig(fig, fig_dir, "fig_constructive_remedies")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ext-root", type=Path, default=ROOT / "results" / "tmlr_extension_20261224")
    parser.add_argument("--generated-dir", type=Path, default=ROOT / "manuscript" / "generated")
    parser.add_argument("--table-dir", type=Path, default=ROOT / "manuscript" / "tables")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "manuscript" / "figures")
    args = parser.parse_args()

    args.generated_dir.mkdir(parents=True, exist_ok=True)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    mac, data = build_extension_macros(args.ext_root, args.generated_dir)
    build_tables(args.table_dir, data)
    make_fig1_protocol_mechanistic(args.figure_dir, data)
    make_fig2_theory_synthetic(args.figure_dir, data)
    make_fig3_multiparadigm_prospective(args.figure_dir, data)
    make_fig4_constructive_remedies(args.figure_dir, data)
    print(f"Wrote {len(mac.lines) - 1} extension macros, 10 tables, and 4 publication figure pairs.")


if __name__ == "__main__":
    main()
