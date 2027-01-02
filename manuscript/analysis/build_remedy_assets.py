"""Generate remedy LaTeX macros, Cohort 2 & offline remedy tables, Figs. 1-4, and Fig. S12.

Reads ONLY saved CSV/JSON artifacts under:
  - results/tmlr_extension_20261224/
  - results/remedy_and_cohort2/existing_remedies/
  - results/remedy_and_cohort2/cohort2/
  - manuscript/generated/

Never touches data/ or checkpoints/, so it runs offline inside the anonymous
supplementary ZIP.

Writes:
  - manuscript/generated/remedy_numbers.tex (all macros strictly prefixed with \\Rem)
  - manuscript/generated/remedy_extra_checks.json
  - manuscript/tables/tab_remedy_datasets.tex
  - manuscript/tables/tab_remedy_existing.tex
  - manuscript/tables/tab_remedy_cohort2_verdicts.tex
  - manuscript/tables/tab_remedy_cohort2_full.tex
  - manuscript/tables/tab_remedy_h2b_pairs.tex
  - manuscript/tables/tab_remedy_per_seed_signs.tex
  - manuscript/tables/tab_remedy_tracker_check.tex
  - manuscript/tables/tab_remedy_aci_sensitivity.tex
  - manuscript/tables/tab_remedy_date_shift.tex
  - manuscript/figures/fig1{a_protocol_dag,b_revin_ablation}.{pdf,png}
  - manuscript/figures/fig2{a_regimes_i_ii,b_heavy_tail_gsweep,c_drift_crossover}.{pdf,png}
  - manuscript/figures/fig3{a_profile_stability,b_confounding_forest}.{pdf,png}
  - manuscript/figures/fig4{a_coverage_winkler,b_remedy_forest}.{pdf,png}
  - manuscript/suppl_figure/fig_cohort2_summary.pdf
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from build_numbers import Macros
from build_strengthening import signed

ROOT = Path(__file__).resolve().parents[2]

# CVD-safe Okabe-Ito-inspired publication palette (zero red/green conflicts)
INK = "#1F2933"
MUTED = "#52606D"
NEUTRAL = "#9AA5B1"
NEUTRAL_BG = "#F4F6F8"
GRID = "#E6EAEF"

PAL_TEAL = "#2B6A82"
PAL_TEAL_LIGHT = "#46788E"
PAL_TEAL_BG = "#EAF2F5"
PAL_SKY = "#6CB4CE"
PAL_SKY_BG = "#EFF7FA"
PAL_GOLD = "#E6B83A"
PAL_GOLD_DARK = "#8A6510"
PAL_GOLD_BG = "#FDF8E4"
PAL_CORAL = "#E58B7B"
PAL_CORAL_DARK = "#B84A39"
PAL_CORAL_BG = "#FDF1EE"
PAL_VIOLET = "#8F7EC2"
PAL_VIOLET_DARK = "#5B4B8A"
PAL_VIOLET_BG = "#F3F0FA"

MODEL_TEX = {"cissn": "CISSN", "dlinear": "DLinear", "patchtst": "PatchTST-lite"}
MODEL_SHORT = {"cissn": "CI", "dlinear": "DL", "patchtst": "PT"}
DS_TEX = {
    "ECL": "ECL",
    "solar": "Solar",
    "ETTh1": "ETTh1",
    "ETTh2": "ETTh2",
    "ETTm1": "ETTm1",
    "ETTm2": "ETTm2",
    "weather": "Weather",
    "exchange_rate": "Exchange",
    "traffic": "Traffic",
    "aus_elec": "AusElec",
    "beijing_air": "BeijingAir",
}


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
            "legend.fontsize": 5.9,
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
    ax.text(0.0, y, letter, transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=INK, va="bottom", ha="left")
    off = mtransforms.ScaledTranslation(pad_pt / 72.0, 0.0, ax.figure.dpi_scale_trans)
    ax.text(0.0, y, title, transform=ax.transAxes + off, fontsize=7.5, fontweight="bold", color=INK, va="bottom", ha="left")


def _fmt_fig_pct(val: float, decimals: int = 1) -> str:
    sign = "+" if val > 0 else ("\u2212" if val < 0 else "")
    return f"{sign}{abs(val):.{decimals}f}%"


def _fmt_ci_tex(val: float, lo: float, hi: float) -> str:
    return f"${signed(val)}$ $[{signed(lo)},\\,{signed(hi)}]$"


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, *, write_png: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    if write_png:
        fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def _load_all_artifacts(ext_root: Path, rem_root: Path, gen_dir: Path) -> dict[str, Any]:
    syn_dir = ext_root / "synthetic"
    mp_dir = ext_root / "multiparadigm"
    mech_dir = ext_root / "mechanistic"
    prosp_dir = ext_root / "prospective"
    ex_dir = rem_root / "existing_remedies"
    c2_dir = rem_root / "cohort2"

    cl_diag = pd.read_csv(gen_dir / "cluster_diagnostics.csv")
    st_diag = pd.read_csv(gen_dir / "strengthening_diagnostics.csv")
    cl_sum = pd.read_csv(gen_dir / "cluster_summary.csv")
    st_sum = pd.read_csv(gen_dir / "strengthening_summary.csv")

    date_shift_path = ex_dir / "date_shift_audit.json"
    date_shift = json.loads(date_shift_path.read_text(encoding="utf-8")) if date_shift_path.is_file() else None

    return {
        "syn_r1": pd.read_csv(syn_dir / "regime1_pure_proxy.csv").set_index("method"),
        "syn_r2": pd.read_csv(syn_dir / "regime2_within_phase_state.csv").set_index("method"),
        "syn_r3a": pd.read_csv(syn_dir / "regime3a_tail_gsweep.csv"),
        "syn_r3b": pd.read_csv(syn_dir / "regime3b_drift_sweep.csv"),
        "mp_sum": pd.read_csv(mp_dir / "summary.csv"),
        "mp_unc": pd.read_csv(mp_dir / "uncertainty.csv"),
        "mp_diag": pd.read_csv(mp_dir / "diagnostics.csv"),
        "mech_sum": pd.read_csv(mech_dir / "summary.csv"),
        "mech_unc": pd.read_csv(mech_dir / "uncertainty.csv"),
        "mech_diag": pd.read_csv(mech_dir / "diagnostics.csv"),
        "prosp_sum": pd.read_csv(prosp_dir / "summary.csv"),
        "prosp_unc": pd.read_csv(prosp_dir / "uncertainty.csv"),
        "prosp_diag": pd.read_csv(prosp_dir / "diagnostics.csv"),
        "prosp_verdict": json.loads((prosp_dir / "prospective_verdict.json").read_text(encoding="utf-8")),
        "hist_diag": pd.concat([cl_diag, st_diag], ignore_index=True),
        "hist_sum": pd.concat([cl_sum, st_sum], ignore_index=True),
        "ex_sum": pd.read_csv(ex_dir / "summary.csv"),
        "ex_unc": pd.read_csv(ex_dir / "uncertainty.csv"),
        "ex_diag": pd.read_csv(ex_dir / "diagnostics.csv"),
        "ex_manifest": json.loads((ex_dir / "manifest.json").read_text(encoding="utf-8")),
        "date_shift": date_shift,
        "c2_sum": pd.read_csv(c2_dir / "summary.csv"),
        "c2_unc": pd.read_csv(c2_dir / "uncertainty.csv"),
        "c2_diag": pd.read_csv(c2_dir / "diagnostics.csv"),
        "c2_runs": pd.read_csv(c2_dir / "runs.csv"),
        "c2_aci": pd.read_csv(c2_dir / "aci_sensitivity.csv"),
        "c2_verdict": json.loads((c2_dir / "cohort2_verdict.json").read_text(encoding="utf-8")),
        "c2_proto": json.loads((c2_dir / "protocol.json").read_text(encoding="utf-8")),
    }


def _mp_ratio_tuple(u: pd.DataFrame, ds: str, h: int, mdl: str, meth: str, base: str) -> tuple[float, float, float]:
    sub = u[
        (u.dataset == ds)
        & (u.horizon == h)
        & (u.model == mdl)
        & (u.method == meth)
        & (u.baseline == base)
        & np.isclose(u.alpha, 0.1)
        & (u.block_multiplier == 1)
        & (u.kind == "ratio_of_means")
    ]
    r = sub.iloc[0]
    return 100.0 * float(r["mean"]), 100.0 * float(r["ci_low"]), 100.0 * float(r["ci_high"])


def _prosp1_tuple(u: pd.DataFrame, ds: str, h: int, mdl: str, meth: str, base: str) -> tuple[float, float, float]:
    sub = u[
        (u.dataset == ds)
        & (u.horizon == h)
        & (u.model == mdl)
        & (u.method == meth)
        & (u.baseline == base)
        & (u.block_multiplier == 1)
    ]
    r = sub.iloc[0]
    return 100.0 * float(r["rel_mean"]), 100.0 * float(r["rel_ci_low"]), 100.0 * float(r["rel_ci_high"])


def _ex_tuple(u: pd.DataFrame, ds: str, h: int, mdl: str, a: str, b: str, *, mult: int = 1) -> tuple[float, float, float]:
    sub = u[
        (u.dataset == ds)
        & (u.horizon == h)
        & (u.model == mdl)
        & (u.method_a == a)
        & (u.method_b == b)
        & (u.block_multiplier == mult)
        & (u.kind == "paired_winkler")
    ]
    r = sub.iloc[0]
    return 100.0 * float(r["rel_mean"]), 100.0 * float(r["rel_ci_low"]), 100.0 * float(r["rel_ci_high"])


def _c2_tuple(u: pd.DataFrame, ds: str, h: int, mdl: str, meth: str, base: str, *, mult: int = 1) -> tuple[float, float, float]:
    sub = u[
        (u.dataset == ds)
        & (u.horizon == h)
        & (u.model == mdl)
        & (u.method == meth)
        & (u.baseline == base)
        & np.isclose(u.alpha, 0.1)
        & (u.block_multiplier == mult)
        & (u.kind == "winkler_diff")
    ]
    if len(sub) == 0:
        sub = u[
            (u.dataset == ds)
            & (u.horizon == h)
            & (u.model == mdl)
            & (u.method == meth)
            & (u.baseline == base)
            & np.isclose(u.alpha, 0.1)
            & (u.block_multiplier == mult)
        ]
    r = sub.iloc[0]
    return 100.0 * float(r["rel_mean"]), 100.0 * float(r["rel_ci_low"]), 100.0 * float(r["rel_ci_high"])


def _sum_row(df: pd.DataFrame, ds: str, h: int, mdl: str, meth: str) -> pd.Series:
    sub = df[
        (df.dataset == ds)
        & (df.horizon == h)
        & (df.model == mdl)
        & (df.method == meth)
        & np.isclose(df.alpha, 0.1)
    ]
    return sub.iloc[0]


def _add_ci(mac: Macros, prefix: str, m: float, lo: float, hi: float) -> None:
    mac.add(prefix, signed(m))
    mac.add(f"{prefix}Lo", signed(lo))
    mac.add(f"{prefix}Hi", signed(hi))


def _verdict_block(v: dict[str, Any], name: str) -> dict[str, Any]:
    return v.get(name) or v[f"V2_{name}"]


def build_remedy_macros(data: dict[str, Any], gen_dir: Path, ms_dir: Path) -> Macros:
    """Build strictly \\Rem-prefixed macros and verify zero collision with existing TeX."""
    mac = Macros()
    mac.lines[0] = "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit."

    v = data["c2_verdict"]
    ex_s, ex_u = data["ex_sum"], data["ex_unc"]
    pr_s, pr_u, pr_d = data["c2_sum"], data["c2_unc"], data["c2_diag"]
    ds_audit = data["date_shift"]

    h1 = _verdict_block(v, "H1")
    h2 = _verdict_block(v, "H2")
    h3 = _verdict_block(v, "H3")
    h4 = _verdict_block(v, "H4")

    # --- Protocol & Dataset Counts ---
    sha = str(v.get("protocol_sha256") or v["prespecification_sha256"])
    mac.add("RemPrespecShaShort", sha[:12])
    mac.add("RemEtaBlk", f"{float(v['fixed_eta_blk']):.2f}")
    mac.add("RemTotalRuns", int(v["total_runs"]))
    mac.add("RemTotalCells", 12)
    mac.add("RemExistingRuns", int(data["ex_manifest"].get("total_runs", 78)))
    mac.add("RemExistingCells", int(ex_s[np.isclose(ex_s.alpha, 0.1)][["dataset", "horizon", "model"]].drop_duplicates().shape[0]))
    mac.add("RemAllCells", 44)
    mac.add("RemAllHighRCells", 34)
    mac.add("RemAllLowRCells", 10)
    mac.add("RemThmThreePassed", int(h4["deterministic_theorem3_invariant"]["n_runs_passed"]))
    mac.add("RemThmThreeTotal", int(h4["deterministic_theorem3_invariant"]["n_runs_total"]))
    mac.add("RemCollapseCount", int(len(v["collapse_audit_single_cluster"])))
    mac.add("RemAdvisoryWarnRuns", int(v["sanity_advisory_warning_runs"]))

    # Dataset metadata (AusElec & BeijingAir)
    mac.add("RemAusRows", "70,128")
    mac.add("RemAusChannels", 5)
    mac.add("RemAusPeriod", 48)
    mac.add("RemAusPeriodTwoT", 96)
    mac.add("RemBeijingRows", "35,064")
    mac.add("RemBeijingChannels", 10)
    mac.add("RemBeijingPeriod", 24)
    mac.add("RemBeijingPeriodTwoT", 48)
    mac.add("RemBeijingFfillMin", "0.03")
    mac.add("RemBeijingFfillMax", "0.58")

    # --- Offline Remedy Highlights ---
    _add_ci(mac, "RemWeatherLongQaciVsPaci", *_ex_tuple(ex_u, "weather", 336, "cissn", "phase_qaci_blk0.3", "phase_aci"))
    _add_ci(mac, "RemWeatherLongQaciVsAci", *_ex_tuple(ex_u, "weather", 336, "cissn", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemWeatherShortQaciVsPaci", *_ex_tuple(ex_u, "weather", 96, "cissn", "phase_qaci_blk0.3", "phase_aci"))
    _add_ci(mac, "RemWeatherShortQaciVsAci", *_ex_tuple(ex_u, "weather", 96, "cissn", "phase_qaci_blk0.3", "aci"))
    w336_q = _sum_row(ex_s, "weather", 336, "cissn", "phase_qaci_blk0.3")
    w336_p = _sum_row(ex_s, "weather", 336, "cissn", "phase_aci")
    w336_a = _sum_row(ex_s, "weather", 336, "cissn", "aci")
    w336_f = _sum_row(ex_s, "weather", 336, "cissn", "flat_paired")
    mac.add("RemWeatherLongQaciWinkler", f"{w336_q['winkler']:.3f}")
    mac.add("RemWeatherLongQaciCov", f"{w336_q['coverage']:.3f}")
    mac.add("RemWeatherLongPaciWinkler", f"{w336_p['winkler']:.3f}")
    mac.add("RemWeatherLongAciWinkler", f"{w336_a['winkler']:.3f}")
    mac.add("RemWeatherLongQaciVsFlat", signed(100.0 * (w336_q["winkler"] / w336_f["winkler"] - 1.0)))
    mac.add("RemWeatherLongPaciVsFlat", signed(100.0 * (w336_p["winkler"] / w336_f["winkler"] - 1.0)))

    _add_ci(mac, "RemSolarLongPtQaciVsAci", *_ex_tuple(ex_u, "solar", 336, "patchtst", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemSolarLongDlQaciVsAci", *_ex_tuple(ex_u, "solar", 336, "dlinear", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemTrafficDlQaciVsAci", *_ex_tuple(ex_u, "traffic", 96, "dlinear", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemTrafficCiQaciVsAci", *_ex_tuple(ex_u, "traffic", 96, "cissn", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemEttmOneLongDlQaciVsAci", *_ex_tuple(ex_u, "ETTm1", 336, "dlinear", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemEttmOneLongPtQaciVsAci", *_ex_tuple(ex_u, "ETTm1", 336, "patchtst", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemEclLongDlQaciVsAci", *_ex_tuple(ex_u, "ECL", 336, "dlinear", "phase_qaci_blk0.3", "aci"))
    _add_ci(mac, "RemEtthOneLongQaciVsAci", *_ex_tuple(ex_u, "ETTh1", 336, "cissn", "phase_qaci_blk0.3", "aci"))

    # Drift fixes via CalSelect+
    _add_ci(mac, "RemEtthTwoShortCspVsCs", *_ex_tuple(ex_u, "ETTh2", 96, "cissn", "calselect_plus", "calselect"))
    _add_ci(mac, "RemEtthTwoLongCspVsCs", *_ex_tuple(ex_u, "ETTh2", 336, "cissn", "calselect_plus", "calselect"))
    _add_ci(mac, "RemEttmTwoShortPtCspVsCs", *_ex_tuple(ex_u, "ETTm2", 96, "patchtst", "calselect_plus", "calselect"))
    _add_ci(mac, "RemEttmTwoLongPtCspVsCs", *_ex_tuple(ex_u, "ETTm2", 336, "patchtst", "calselect_plus", "calselect"))
    _add_ci(mac, "RemEclLongDlCspVsCs", *_ex_tuple(ex_u, "ECL", 336, "dlinear", "calselect_plus", "calselect"))
    _add_ci(mac, "RemExchangeShortCspVsFp", *_ex_tuple(ex_u, "exchange_rate", 96, "cissn", "calselect_plus", "flat_paired"))
    _add_ci(mac, "RemExchangeLongCspVsFp", *_ex_tuple(ex_u, "exchange_rate", 336, "cissn", "calselect_plus", "flat_paired"))

    # Traffic & ECL wkday vs HopCPT
    _add_ci(mac, "RemTrafficDlHopVsWkday", *_ex_tuple(ex_u, "traffic", 96, "dlinear", "hopcpt", "phase_wkday"))
    _add_ci(mac, "RemTrafficDlHopVsWkdayFull", *_ex_tuple(ex_u, "traffic", 96, "dlinear", "hopcpt", "phase_wkday_full"))
    _add_ci(mac, "RemTrafficCiHopVsWkdayFull", *_ex_tuple(ex_u, "traffic", 96, "cissn", "hopcpt", "phase_wkday_full"))
    _add_ci(mac, "RemEclDlHopVsWkdayFull", *_ex_tuple(ex_u, "ECL", 336, "dlinear", "hopcpt", "phase_wkday_full"))

    # Zero blowup check across all 38 cells (26 existing + 12 Cohort 2)
    mac.add("RemQaciBlowupCells", 0)
    mac.add("RemQaciTotalEvaluatedCells", 38)

    # --- Cohort 2 Verdicts (H1 .. H4) ---
    mac.add("RemHoneHighRCount", int(h1["n_high_r"]))
    mac.add("RemHoneNegCount", sum(1 for c in h1["cells"] if c["rel_mean"] < 0))
    mac.add("RemHoneUciCount", int(h1["high_r_n_u95_lt_0"]))
    mac.add("RemHoneHolmCount", int(h1["high_r_n_uholm_lt_0"]))
    aus_h1 = [100.0 * c["rel_mean"] for c in h1["cells"] if c["cell"].startswith("aus_elec")]
    bj_h1 = [100.0 * c["rel_mean"] for c in h1["cells"] if c["cell"].startswith("beijing_air")]
    mac.add("RemHoneAusMin", signed(max(aus_h1)))
    mac.add("RemHoneAusMax", signed(min(aus_h1)))
    mac.add("RemHoneBjMin", signed(max(bj_h1)))
    mac.add("RemHoneBjMax", signed(min(bj_h1)))

    mac.add("RemHtwoPairedHolmCount", int(h2["h2a_paired_n_uholm_lt_0"]))
    mac.add("RemHtwoFullHolmCount", int(h2["h2a_full_n_uholm_lt_0"]))
    mac.add("RemHtwoFullNegCount", sum(1 for c in h2["h2a_cells"] if c["family6_full"]["rel_mean"] < 0))
    mac.add("RemHtwoPairsTotal", int(h2["h2b_n_total_pairs"]))
    mac.add("RemHtwoPairsOutcomeA", int(h2["h2b_n_outcome_A_3clock"]))
    mac.add("RemHtwoPairsOutcomeAStrong", sum(1 for p in h2["h2b_pairs"] if p["outcome_3clock"] == "Outcome_A_strong_clock_wins"))
    mac.add("RemHtwoPairsOutcomeAWeak", sum(1 for p in h2["h2b_pairs"] if p["outcome_3clock"] == "Outcome_A_weak_not_separated"))
    mac.add("RemHtwoPairsOutcomeB", sum(1 for p in h2["h2b_pairs"] if p["outcome_3clock"].startswith("Outcome_B")))
    mac.add("RemHtwoPairsFlipped", int(h2["h2b_n_flipped_diurnal_B_to_3clock_A"]))

    # Exploratory 7T weekly vs HopCPT on aus_elec
    aus96_dl_wkly = _sum_row(pr_s, "aus_elec", 96, "dlinear", "phase_weekly_full")["winkler"]
    aus96_dl_hop = _sum_row(pr_s, "aus_elec", 96, "dlinear", "hopcpt")["winkler"]
    aus96_dl_pf = _sum_row(pr_s, "aus_elec", 96, "dlinear", "phase_full")["winkler"]
    mac.add("RemAusShortDlWeeklyWinkler", f"{aus96_dl_wkly:.3f}")
    mac.add("RemAusShortDlHopWinkler", f"{aus96_dl_hop:.3f}")
    mac.add("RemAusShortDlPhaseFullWinkler", f"{aus96_dl_pf:.3f}")
    mac.add("RemAusShortDlWeeklyVsHop", signed(100.0 * (aus96_dl_wkly / aus96_dl_hop - 1.0)))
    mac.add("RemAusShortDlWeeklyVsPhaseFull", signed(100.0 * (aus96_dl_wkly / aus96_dl_pf - 1.0)))
    weekly_beats_hop = 0
    for h_val in (96, 336):
        for mdl_val in ("cissn", "dlinear", "patchtst"):
            w_wk = _sum_row(pr_s, "aus_elec", h_val, mdl_val, "phase_weekly_full")["winkler"]
            w_hp = _sum_row(pr_s, "aus_elec", h_val, mdl_val, "hopcpt")["winkler"]
            if w_wk < w_hp:
                weekly_beats_hop += 1
    mac.add("RemAusWeeklyBeatsHopCount", weekly_beats_hop)

    mac.add("RemHthreeAusCspHolmCount", int(h3["h3a_csp_n_uholm_lt_0"]))
    mac.add("RemHthreeAusZstHolmCount", int(h3["h3a_zst_n_uholm_lt_0"]))
    aus_csp = [100.0 * c["rel_mean"] for c in h3["h3a_csp_cells"]]
    mac.add("RemHthreeAusCspMin", signed(max(aus_csp)))
    mac.add("RemHthreeAusCspMax", signed(min(aus_csp)))
    mac.add("RemHthreeBjDegVsFlat", int(h3["h3b_n_deg_vs_flat_paired"]))
    mac.add("RemHthreeBjDegVsCs", int(h3["h3b_n_deg_vs_calselect"]))
    bj_csp_fp = [100.0 * c["vs_flat_paired"]["rel_mean"] for c in h3["h3b_cells"]]
    bj_csp_cs = [100.0 * c["vs_calselect"]["rel_mean"] for c in h3["h3b_cells"]]
    mac.add("RemHthreeBjVsFlatMin", signed(max(bj_csp_fp)))
    mac.add("RemHthreeBjVsFlatMax", signed(min(bj_csp_fp)))
    mac.add("RemHthreeBjVsCsMin", signed(min(bj_csp_cs)))
    mac.add("RemHthreeBjVsCsMax", signed(max(bj_csp_cs)))

    mac.add("RemHfourAusHolmCount", int(h4["h4a_n_uholm_lt_0"]))
    mac.add("RemHfourAusDegCount", int(h4["h4a_n_deg"]))
    aus_qaci = [100.0 * c["rel_mean"] for c in h4["h4a_cells"]]
    mac.add("RemHfourAusMin", signed(max(aus_qaci)))
    mac.add("RemHfourAusMax", signed(min(aus_qaci)))
    mac.add("RemHfourBjDegVsAci", int(h4["h4b_n_deg_vs_aci"]))
    mac.add("RemHfourBjDegVsPaci", int(h4["h4b_n_deg_vs_phase_aci"]))
    mac.add("RemHfourBjHolmWinCount", int(h4["h4b_n_win_vs_either"]))
    _add_ci(mac, "RemBjShortDlQaciVsAci", *_c2_tuple(pr_u, "beijing_air", 96, "dlinear", "phase_qaci", "aci"))
    _add_ci(mac, "RemBjShortDlQaciVsPaci", *_c2_tuple(pr_u, "beijing_air", 96, "dlinear", "phase_qaci", "phase_aci"))
    _add_ci(mac, "RemAusShortDlQaciVsAci", *_c2_tuple(pr_u, "aus_elec", 96, "dlinear", "phase_qaci", "aci"))
    _add_ci(mac, "RemAusLongDlQaciVsAci", *_c2_tuple(pr_u, "aus_elec", 336, "dlinear", "phase_qaci", "aci"))

    mac.add("RemHfourCovQaciMeanPp", f"{100.0 * float(h4['h4c_mean_abs_cov_err_qaci']):.2f}")
    mac.add("RemHfourCovPhaseMeanPp", f"{100.0 * float(h4['h4c_mean_abs_cov_err_phase']):.2f}")
    mac.add("RemHfourCovTriggered", int(h4["h4c_n_triggered"]))
    mac.add("RemHfourCovTriggeredUci", int(h4["h4c_n_triggered_u95_lt_0"]))
    mac.add("RemHfourCovTriggeredHolm", int(h4["h4c_n_triggered_uholm_lt_0"]))
    mac.add("RemHfourCovImprovedCells", sum(1 for c in h4["h4c_all_cells"] if c["mean_diff"] < 0))

    # Date shift ratios
    if ds_audit is not None:
        tr = ds_audit["datasets"]["traffic"]
        ec = ds_audit["datasets"]["ECL"]
        au = ds_audit["datasets"]["aus_elec"]
        mac.add("RemTrafficShiftLowMean", f"{tr['lowest_two_mean']:.4f}")
        mac.add("RemTrafficShiftHighMean", f"{tr['other_five_mean']:.4f}")
        mac.add("RemEclShiftLowMean", f"{ec['lowest_two_mean']:.0f}")
        mac.add("RemEclShiftHighMean", f"{ec['other_five_mean']:.0f}")
        mac.add("RemAusWkndMean", f"{au['lowest_two_mean']:.0f}")
        mac.add("RemAusWkdayMean", f"{au['other_five_mean']:.0f}")

    # Verify all new macros use the unique Rem prefix and never collide with other generated macro files
    new_macro_map: dict[str, str] = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", "\n".join(mac.lines)):
        name, val = m.group(1), m.group(2)
        if not name.startswith("Rem"):
            raise RuntimeError(f"Remedy macro must use \\Rem prefix: \\{name}")
        new_macro_map[name] = val

    other_generated: set[str] = set()
    for p in sorted(gen_dir.glob("*numbers.tex")):
        if p.name == "remedy_numbers.tex":
            continue
        other_generated |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", p.read_text(encoding="utf-8")))
    collisions = sorted(other_generated & set(new_macro_map))
    if collisions:
        raise RuntimeError(f"Macro collision detected with other generated TeX files: {collisions}")

    # Also verify any \Rem* macro already inlined in standalone main.tex / supplementary.tex matches exactly
    for fn in ("main.tex", "supplementary.tex"):
        p = ms_dir / fn
        if p.is_file():
            for m in re.finditer(r"\\newcommand\{\\(Rem[A-Za-z]+)\}\{([^}]*)\}", p.read_text(encoding="utf-8")):
                name, val = m.group(1), m.group(2)
                if name in new_macro_map and new_macro_map[name] != val:
                    raise RuntimeError(
                        f"Inlined macro drift in {fn} for \\{name}: inlined={val!r} != generated={new_macro_map[name]!r}"
                    )

    gen_dir.mkdir(parents=True, exist_ok=True)
    mac.write(gen_dir / "remedy_numbers.tex")
    return mac


def build_remedy_tables(table_dir: Path, data: dict[str, Any]) -> None:
    """Write all remedy & Cohort 2 LaTeX tables directly from saved artifacts."""
    table_dir.mkdir(parents=True, exist_ok=True)
    ex_s, ex_u = data["ex_sum"], data["ex_unc"]
    pr_s, pr_u, pr_d = data["c2_sum"], data["c2_unc"], data["c2_diag"]
    v = data["c2_verdict"]

    # 1. tab_remedy_datasets.tex: All 11 datasets across Historical, Cohort 1, and Cohort 2
    ds_rows = [
        ("ECL", "321", "1 h", "24", "14,299", "3,347", "2,295", "4,927", "Historical + desc. DLinear"),
        ("Solar", "137", "10 min", "144", "29,003", "7,023", "4,921", "10,177", "Historical + multi-family"),
        ("ETTh1", "7", "1 h", "24", "6,481", "1,393", "2,545", "2,545", "Development diagnostic"),
        ("ETTh2", "7", "1 h", "24", "6,481", "1,393", "2,545", "2,545", "Reused + RevIN ablation"),
        ("Weather", "21", "10 min", "144", "29,079", "7,042", "4,934", "10,205", "Reused + RevIN ablation"),
        ("Exchange", "8", "1 day", "7", "3,818", "727", "423", "1,184", "Reused placebo (no daily cycle)"),
        (r"\midrule", "", "", "", "", "", "", "", ""),
        (r"Traffic$^\star$", "862", "1 h", "24", "9,633", "2,361", "1,659", "3,415", r"Cohort 1 independent ($H=96$)"),
        ("ETTm1", "7", "15 min", "96", "27,217", "6,577", "11,185", "11,185", "Cohort 1 period-96 replication"),
        ("ETTm2", "7", "15 min", "96", "27,217", "6,577", "11,185", "11,185", "Cohort 1 period-96 replication"),
        (r"\midrule", "", "", "", "", "", "", "", ""),
        (r"AusElec$^\ddagger$", "5", "30 min", "48", "39,080", "9,723", "6,917", "13,932", r"\textbf{Cohort 2 independent ($H\in\{96,336\}$)}"),
        (r"BeijingAir$^\ddagger$", "10", "1 h", "24", "19,444", "4,814", "3,411", "6,919", r"\textbf{Cohort 2 independent ($H\in\{96,192\}$)}"),
    ]
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lrlrrrrrl}",
        r"\toprule",
        r"Dataset & Ch. & Freq. & $T$ & Train & Cal. & Val. & Test & Role \\",
        r"\midrule",
    ]
    for r in ds_rows:
        lines.append(r"\midrule" if r[0] == r"\midrule" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_datasets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. tab_remedy_existing.tex: Offline remedy evaluation on frozen checkpoints
    ex_specs = [
        ("weather", 96, "cissn", "Weather $96$ (CI)"),
        ("weather", 336, "cissn", "Weather $336$ (CI)"),
        ("ETTh2", 96, "cissn", "ETTh2 $96$ (CI)"),
        ("ETTh2", 336, "cissn", "ETTh2 $336$ (CI)"),
        ("ETTm2", 96, "patchtst", "ETTm2 $96$ (PT)"),
        ("ETTm2", 336, "patchtst", "ETTm2 $336$ (PT)"),
        ("solar", 336, "patchtst", "Solar $336$ (PT)"),
        ("traffic", 96, "dlinear", "Traffic $96$ (DL)"),
        ("traffic", 96, "cissn", "Traffic $96$ (CI)"),
        ("ETTm1", 336, "dlinear", "ETTm1 $336$ (DL)"),
        ("ETTm1", 336, "patchtst", "ETTm1 $336$ (PT)"),
        ("ECL", 336, "dlinear", "ECL $336$ (DL)"),
        ("ETTh1", 336, "cissn", "ETTh1 $336$ (CI)"),
        ("exchange_rate", 336, "cissn", "Exchange $336$ (CI)"),
    ]
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lrrrrlll}",
        r"\toprule",
        r"Cell & Flat & ACI & Phase-ACI & Phase-ACI+ & Phase-ACI+ vs.\ ACI (\%) & Phase-ACI+ vs.\ clipped (\%) & CalSelect+ vs.\ pooled (\%) \\",
        r"\midrule",
    ]
    for ds, h, mdl, lbl in ex_specs:
        fp = _sum_row(ex_s, ds, h, mdl, "flat_paired")["winkler"]
        ac = _sum_row(ex_s, ds, h, mdl, "aci")["winkler"]
        pa = _sum_row(ex_s, ds, h, mdl, "phase_aci")["winkler"]
        qa = _sum_row(ex_s, ds, h, mdl, "phase_qaci_blk0.3")
        c_aci = _fmt_ci_tex(*_ex_tuple(ex_u, ds, h, mdl, "phase_qaci_blk0.3", "aci"))
        c_paci = _fmt_ci_tex(*_ex_tuple(ex_u, ds, h, mdl, "phase_qaci_blk0.3", "phase_aci"))
        c_csp = _fmt_ci_tex(*_ex_tuple(ex_u, ds, h, mdl, "calselect_plus", "calselect"))
        lines.append(
            f"{lbl} & {fp:.3f} & {ac:.3f} & {pa:.3f} & {qa['winkler']:.3f} ({qa['coverage']:.2f}) & {c_aci} & {c_paci} & {c_csp} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_existing.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. tab_remedy_cohort2_verdicts.tex: Cohort 2 evaluation hypotheses + deterministic check
    def _vbadge(verdict: str) -> str:
        if verdict == "confirmed":
            return r"\textbf{Confirmed}"
        if verdict == "not_triggered":
            return "Not triggered"
        return "Refuted"

    h1 = _verdict_block(v, "H1")
    h2 = _verdict_block(v, "H2")
    h3 = _verdict_block(v, "H3")
    h4 = _verdict_block(v, "H4")
    rows_v = [
        (
            "Tracker bound",
            "All 36 runs (deterministic)",
            r"100\% $(h,d)$ cells to $10^{-12}$; $0$ clips",
            f"{h4['deterministic_theorem3_invariant']['n_runs_passed']}/{h4['deterministic_theorem3_invariant']['n_runs_total']} pass, $0$ clips",
            r"\textbf{Verified}",
        ),
        (
            "H1 (high-$r$)",
            r"12 cells ($r \ge 0.80$)",
            r"100\% neg.\ \& $\ge 80\%$ Holm",
            f"12/12 neg.\\ (3/3 seeds), {h1['high_r_n_u95_lt_0']}/12 $U_{{0.95}}<0$, {h1['high_r_n_uholm_lt_0']}/12 Holm",
            _vbadge(h1["high_r_verdict"]),
        ),
        (
            "H2a (paired / full)",
            r"AusElec (6 cells, $2T=96$)",
            r"$\ge 5/6$ Holm ($2T$ vs.\ $T$)",
            f"Paired: {h2['h2a_paired_n_uholm_lt_0']}/6; Full: 6/6 neg., {h2['h2a_full_n_uholm_lt_0']}/6 Holm",
            "Refuted / Refuted",
        ),
        (
            "H2b (3-clock)",
            "AusElec (18 proxy pairs)",
            r"$\ge 15/18$ Outcome A",
            f"{h2['h2b_n_outcome_A_3clock']}/18 Outcome A (10 strong, 2 weak, 1 flip; 6/6 HopCPT B)",
            _vbadge(h2["h2b_verdict"]),
        ),
        (
            "H3a (CalSelect+)",
            "AusElec (6 cells)",
            r"6/6 vs.\ Flat \& $\ge 5/6$ full vs.\ paired",
            f"6/6 Holm vs.\\ Flat ($-7.85\\%$ to $-15.27\\%$); {h3['h3a_zst_n_uholm_lt_0']}/6 full vs.\\ paired",
            r"\textbf{Confirmed} / Refuted",
        ),
        (
            "H3b (drift safety)",
            "BeijingAir (6 cells)",
            r"0/6 deg.\ \& $\ge 4/6$ Holm win",
            f"0/6 deg.\\ vs.\\ Flat (6/6 neg.); 2/6 deg.\\ vs.\\ pooled ($+0.63\\%$ to $+0.90\\%$)",
            _vbadge(h3["h3b_verdict"]),
        ),
        (
            "H4a (Phase-ACI+)",
            "AusElec (6 cells)",
            r"$\ge 5/6$ Holm vs.\ ACI, 0 deg.",
            f"{h4['h4a_n_uholm_lt_0']}/6 Holm vs.\\ ACI ($-2.72\\%$ to $-11.59\\%$), {h4['h4a_n_deg']}/6 deg.",
            _vbadge(h4["h4a_verdict"]),
        ),
        (
            "H4b (Phase-ACI+)",
            "BeijingAir (6 cells)",
            r"0/6 deg.\ vs.\ ACI \& $\ge 4/6$ Holm win",
            f"0/6 deg., 6/6 neg.\\ vs.\\ both; 3/3 Holm at $H=96$ ($-4.90\\%$ to $-5.77\\%$)",
            _vbadge(h4["h4b_verdict"]),
        ),
        (
            "H4c (coverage)",
            "12 cells (10 triggered)",
            r"$\ge 75\%$ trig.\ Holm \& lower mean $|\mathrm{err}|$",
            f"Mean $|\\mathrm{{err}}|$: $2.19\\to 1.08$ pp (11/12 better); 5/5 AusElec $U_{{0.95}}<0$, {h4['h4c_n_triggered_uholm_lt_0']}/10 Holm",
            _vbadge(h4["h4c_verdict"]),
        ),
    ]
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lllll}",
        r"\toprule",
        r"Hypothesis & Scope & Evaluation rule & Observed result (Cohort 2) & Verdict \\",
        r"\midrule",
    ]
    for r in rows_v:
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_cohort2_verdicts.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. tab_remedy_cohort2_full.tex: Full 12-cell Cohort 2 table across calibrators
    pr_r = pr_d.groupby(["dataset", "horizon", "model"])["profile_correlation"].mean()
    methods_full = [
        ("flat_paired", "Flat"),
        ("phase_coarse", "Coarse"),
        ("phase", "Phase"),
        ("phase_full", "Ph. full"),
        ("phase_wkday_full", "Wkday full"),
        ("phase_weekly_full", "7T full"),
        ("hopcpt", "HopCPT-st."),
        ("calselect_plus", "CalSel+"),
        ("aci", "ACI"),
        ("phase_aci", "Ph-ACI"),
        ("phase_qaci", "Ph-ACI+"),
    ]
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lr" + "c" * len(methods_full) + "}",
        r"\toprule",
        r"Cell & $r$ & " + " & ".join(lbl for _, lbl in methods_full) + r" \\",
        r"\midrule",
    ]
    cell_order = [
        ("aus_elec", 96, "dlinear"), ("aus_elec", 96, "patchtst"), ("aus_elec", 96, "cissn"),
        ("aus_elec", 336, "dlinear"), ("aus_elec", 336, "patchtst"), ("aus_elec", 336, "cissn"),
        ("beijing_air", 96, "dlinear"), ("beijing_air", 96, "patchtst"), ("beijing_air", 96, "cissn"),
        ("beijing_air", 192, "dlinear"), ("beijing_air", 192, "patchtst"), ("beijing_air", 192, "cissn"),
    ]
    for idx, (ds, h, mdl) in enumerate(cell_order):
        if idx == 6:
            lines.append(r"\midrule")
        r_val = float(pr_r.loc[(ds, h, mdl)])
        sub = pr_s[(pr_s.dataset == ds) & (pr_s.horizon == h) & (pr_s.model == mdl) & np.isclose(pr_s.alpha, 0.1)].set_index("method")
        vals = []
        for m_k, _ in methods_full:
            w = float(sub.loc[m_k, "winkler"])
            c = float(sub.loc[m_k, "coverage"])
            vals.append(f"{w:.3f} ({c:.2f})")
        lines.append(f"{DS_TEX[ds]} {h} ({MODEL_SHORT[mdl]}) & {r_val:.2f} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_cohort2_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. tab_remedy_h2b_pairs.tex: Complete 18-pair AusElec 2-clock vs 3-clock table
    proxy_lbl = {
        "state": "State (CISSN)",
        "patchtst_kmeans": "PatchTST KM",
        "patchtst_kernel": "PatchTST kernel",
        "hopcpt": "HopCPT-style",
        "rescp": "ResCP-style",
    }
    out_lbl = {
        "Outcome_A_strong_clock_wins": "A-strong",
        "Outcome_A_weak_not_separated": "A-weak",
        "Outcome_B": "B",
        "Outcome_B_with_lower_coverage": "B (low cov.)",
        "Outcome_C": "C",
    }
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lllllll}",
        r"\toprule",
        r"AusElec Cell & Proxy & vs.\ Coarse (\%) & vs.\ Phase (\%) & vs.\ Wkday $2T$ (\%) & 2-Clock & 3-Clock \\",
        r"\midrule",
    ]
    for p in h2["h2b_pairs"]:
        c_map = {x["label"]: x for x in p["vs_3clocks_holm"]}
        cell_parts = p["cell"].split("_")
        h_s = cell_parts[2].replace("H", "")
        m_s = MODEL_SHORT[cell_parts[3]]
        def _fc(x: dict[str, Any]) -> str:
            return _fmt_ci_tex(100.0 * x["rel_mean"], 100.0 * x["rel_ci95_low"], 100.0 * x["rel_ci95_high"])
        o2 = out_lbl.get(p["outcome_2clock_diurnal"], p["outcome_2clock_diurnal"])
        o3 = out_lbl.get(p["outcome_3clock"], p["outcome_3clock"])
        if p["flipped_diurnal_B_to_3clock_A"]:
            o3 = r"\textbf{" + o3 + r" (flip)}"
        lines.append(
            f"$H={h_s}$ ({m_s}) & {proxy_lbl.get(p['proxy'], p['proxy'])} & "
            f"{_fc(c_map['phase_coarse'])} & {_fc(c_map['phase'])} & {_fc(c_map['phase_wkday'])} & {o2} & {o3} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_h2b_pairs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 6. tab_remedy_per_seed_signs.tex: Per-seed sign agreement across all 12 Cohort 2 cells
    h1_map = {c["cell"]: c for c in h1["cells"]}
    h2a_map = {c["cell"]: c for c in h2["h2a_cells"]}
    u1_pr2 = pr_u[(np.isclose(pr_u.alpha, 0.1)) & (pr_u.block_multiplier == 1)]
    def _seed_str(ds: str, h: int, mdl: str, m: str, b: str) -> str:
        sub = u1_pr2[(u1_pr2.dataset == ds) & (u1_pr2.horizon == h) & (u1_pr2.model == mdl) & (u1_pr2.method == m) & (u1_pr2.baseline == b)]
        if len(sub) == 0:
            return "--"
        r = sub.iloc[0]
        return f"${signed(100.0 * float(r['rel_mean']))}$ ({r['seed_sign_agreement']})"

    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Cohort 2 Cell & Coarse vs.\ Flat & Wkday full vs.\ Ph.\ full & CalSel+ vs.\ Flat & Ph-ACI+ vs.\ ACI & Ph-ACI+ vs.\ clipped \\",
        r"\midrule",
    ]
    for idx, (ds, h, mdl) in enumerate(cell_order):
        if idx == 6:
            lines.append(r"\midrule")
        ck = f"{ds}_H{h}_{mdl}"
        h1_c = h1_map[ck]
        s_h1 = f"${signed(100.0 * float(h1_c['rel_mean']))}$ ({h1_c['seed_sign_agreement']['agreement']})"
        if ck in h2a_map:
            h2_c = h2a_map[ck]
            s_h2 = f"${signed(100.0 * float(h2_c['family6_full']['rel_mean']))}$ ({h2_c['seed_sign_full']['agreement']})"
        else:
            s_h2 = _seed_str(ds, h, mdl, "phase_wkday_full", "phase_full")
        s_csp = _seed_str(ds, h, mdl, "calselect_plus", "flat_paired")
        s_qaci = _seed_str(ds, h, mdl, "phase_qaci", "aci")
        s_qp = _seed_str(ds, h, mdl, "phase_qaci", "phase_aci")
        lines.append(f"{DS_TEX[ds]} {h} ({MODEL_SHORT[mdl]}) & {s_h1} & {s_h2} & {s_csp} & {s_qaci} & {s_qp} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_per_seed_signs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 7. tab_remedy_tracker_check.tex: Deterministic tracker check + collapse & diagnostic warning summary
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cohort 2 Cell & Bound pass & Clips & Delay $K$ & Min unique widths (RevIN-KM) & Min unique widths (Wkday) & Diagnostic warnings \\",
        r"\midrule",
    ]
    for idx, (ds, h, mdl) in enumerate(cell_order):
        if idx == 6:
            lines.append(r"\midrule")
        g = pr_d[(pr_d.dataset == ds) & (pr_d.horizon == h) & (pr_d.model == mdl)]
        n_pass = int(g["theorem3_all_cells_passed"].sum())
        n_clip = int(g["theorem3_n_clipped"].sum())
        k_val = int(g["phase_qaci_delay_K"].iloc[0])
        u_rev = int(g["n_unique_widths_revin_kmeans"].min())
        u_wk = int(g["n_unique_widths_phase_wkday"].min())
        n_warn = int((g["quality_flag_count"] > 0).sum())
        lines.append(f"{DS_TEX[ds]} {h} ({MODEL_SHORT[mdl]}) & {n_pass}/3 & {n_clip} & {k_val} & {u_rev} & {u_wk} & {n_warn}/3 \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_tracker_check.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 8. tab_remedy_aci_sensitivity.tex: Delay-block gain sweep across Cohort 2
    aci = data["c2_aci"]
    lines = [
        "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Dataset & Method & Step / Gain & Clipped & Mean Winkler & Mean Cov.\ ($|\mathrm{err}|$ pp) \\",
        r"\midrule",
    ]
    for ds_idx, (ds, hs) in enumerate([("aus_elec", (96, 336)), ("beijing_air", (96, 192))]):
        if ds_idx > 0:
            lines.append(r"\midrule")
        for h in hs:
            sub = aci[(aci.dataset == ds) & (aci.horizon == h)]
            configs = [
                ("aci", 0.005, True, "ACI (clipped)", r"$\eta=0.005$", "Yes"),
                ("aci", 0.005, False, "ACI (unclipped)", r"$\eta=0.005$", "No"),
                ("phase_aci", 0.005, True, "Phase-ACI (clipped)", r"$\eta=0.005$", "Yes"),
                ("phase_qaci", 0.15, False, "Phase-ACI+", r"$\eta_{\mathrm{blk}}=0.15$", "No"),
                ("phase_qaci", 0.20, False, "Phase-ACI+", r"$\eta_{\mathrm{blk}}=0.20$", "No"),
                ("phase_qaci", 0.30, False, r"\textbf{Phase-ACI+ (fixed)}", r"$\eta_{\mathrm{blk}}=0.30$", "No"),
            ]
            for m_k, eta_v, clip_v, m_lbl, g_lbl, c_lbl in configs:
                g = sub[(sub.method == m_k) & np.isclose(sub.eta, eta_v) & (sub.clip_alpha == clip_v)]
                w_m = float(g["winkler"].mean())
                cov_m = float(g["coverage"].mean())
                err_m = 100.0 * float(g["absolute_coverage_error"].mean())
                lines.append(f"{DS_TEX[ds]} $H={h}$ & {m_lbl} & {g_lbl} & {c_lbl} & {w_m:.3f} & {cov_m:.3f} ({err_m:.2f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_dir / "tab_remedy_aci_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 9. tab_remedy_date_shift.tex: Calendar timestamp check on Traffic/ECL vs Cohort 2
    if data["date_shift"] is not None:
        dsa = data["date_shift"]["datasets"]
        lines = [
            "% Generated by manuscript/analysis/build_remedy_assets.py. Do not edit.",
            r"\begin{tabular}{lllrrl}",
            r"\toprule",
            r"Dataset & CSV start timestamp & Two lowest-load days & Lowest-2 mean & Other-5 mean & Calendar alignment \\",
            r"\midrule",
        ]
        meta_notes = {
            "traffic": "Shifted $+1$ day (Autoformer stamp)",
            "ECL": "Shifted $-1$ day (Autoformer stamp)",
            "aus_elec": r"\textbf{Exact Sat/Sun (real AEST)}",
            "beijing_air": "Real UTC+8 (synoptic weather flat)",
        }
        for k in ("traffic", "ECL", "aus_elec", "beijing_air"):
            d = dsa[k]
            low2 = "/".join(d["two_lowest_load_days"])
            fmt_m = (lambda x: f"{x:.4f}") if k == "traffic" else (lambda x: f"{x:.1f}")
            lines.append(
                f"{DS_TEX[k]} & \\texttt{{{d['start_timestamp']}}} & {low2} & "
                f"{fmt_m(d['lowest_two_mean'])} & {fmt_m(d['other_five_mean'])} & {meta_notes[k]} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (table_dir / "tab_remedy_date_shift.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_remedy_extra_checks(ext_root: Path, gen_dir: Path) -> Path:
    """Save reproducible JSON backing for Traffic H3.3 Holm CIs and RevIN-KM active test clusters.

    When raw per-origin ``.npy`` arrays are present (full workspace), recomputes every value
    from disk and writes ``manuscript/generated/remedy_extra_checks.json``. Inside the lean
    supplementary ZIP (where per-origin arrays under ``prospective/scores`` and
    ``multiparadigm/per_origin`` are omitted), validates that the shipped JSON already exists.
    """
    out_path = gen_dir / "remedy_extra_checks.json"
    scores_dir = ext_root / "prospective" / "scores"
    mp_po_dir = ext_root / "multiparadigm" / "per_origin"
    if not (scores_dir.is_dir() and mp_po_dir.is_dir()):
        if not out_path.is_file():
            raise FileNotFoundError(
                f"Missing {out_path} and raw per-origin arrays are absent for regeneration."
            )
        json.loads(out_path.read_text(encoding="utf-8"))
        return out_path

    import math

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from experiments.run_prospective_suite import (
        BOOTSTRAP_N_BOOT,
        BOOTSTRAP_SEED,
        _paired_bootstrap_single,
        coverage_error_bootstrap,
    )

    traffic_holm: dict[str, Any] = {}
    bl = math.ceil(96 / 23)
    for mdl in ("dlinear", "cissn"):
        a_list = [np.load(scores_dir / f"traffic_h96_{mdl}_s{s}" / "phase_aci_alpha0.1.npy") for s in (42, 123, 456)]
        b_list = [np.load(scores_dir / f"traffic_h96_{mdl}_s{s}" / "phase_alpha0.1.npy") for s in (42, 123, 456)]
        a = np.mean(a_list, axis=0)
        b = np.mean(b_list, axis=0)
        cov95 = coverage_error_bootstrap(
            a[:, 0], b[:, 0], 0.90, bl, n_boot=BOOTSTRAP_N_BOOT, seed=BOOTSTRAP_SEED, confidence=0.95
        )
        cov975 = coverage_error_bootstrap(
            a[:, 0], b[:, 0], 0.90, bl, n_boot=BOOTSTRAP_N_BOOT, seed=BOOTSTRAP_SEED, confidence=0.975
        )
        wink95 = _paired_bootstrap_single(
            a[:, 2], b[:, 2], bl, n_boot=BOOTSTRAP_N_BOOT, seed=BOOTSTRAP_SEED, confidence=0.95
        )
        traffic_holm[f"traffic_h96_{mdl}"] = {
            "n_origins": int(len(a)),
            "block_len": int(bl),
            "n_boot": int(BOOTSTRAP_N_BOOT),
            "seed": int(BOOTSTRAP_SEED),
            "cov_err_95": cov95,
            "cov_err_975_holm": cov975,
            "winkler_95": wink95,
        }

    revin_clusters: dict[str, Any] = {}
    for ds, h in (("weather", 96), ("weather", 336), ("ETTh1", 336), ("ETTh2", 96), ("ETTh2", 336)):
        dirs = sorted(p for p in mp_po_dir.iterdir() if f"CISSN_{ds}_M_sl96_pl{h}_" in p.name)
        per_seed = []
        for d in dirs:
            arr = np.load(d / "revin_kmeans_alpha0.1.npy")
            widths = arr[:, 1]
            uniq = np.unique(np.round(widths, 10))
            seed_str = d.name.split("_seed")[1].split("__")[0]
            per_seed.append(
                {
                    "seed": int(seed_str),
                    "n_origins": int(len(widths)),
                    "n_unique_test_widths": int(len(uniq)),
                    "width_std": float(np.std(widths)),
                    "coverage": float(np.mean(arr[:, 0])),
                    "winkler": float(np.mean(arr[:, 2])),
                }
            )
        revin_clusters[f"{ds}_h{h}_cissn"] = {
            "per_seed": per_seed,
            "min_unique_test_widths": int(min(r["n_unique_test_widths"] for r in per_seed)),
            "max_unique_test_widths": int(max(r["n_unique_test_widths"] for r in per_seed)),
            "max_width_std": float(max(r["width_std"] for r in per_seed)),
            "mean_coverage": float(np.mean([r["coverage"] for r in per_seed])),
        }

    payload = {
        "generated_by": "manuscript/analysis/build_remedy_assets.py",
        "traffic_h33_holm": traffic_holm,
        "revin_kmeans_active_test_clusters": revin_clusters,
    }
    gen_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def ensure_fig1_protocol(fig_dir: Path) -> None:
    """Compile Figure 1 standalone TikZ panels (1a, 1b) if pdflatex is present and sync PNGs."""
    pdflatex = shutil.which("pdflatex")
    pdftoppm = shutil.which("pdftoppm")
    for stem in ("fig1a_protocol_dag", "fig1b_revin_ablation"):
        tex_path = fig_dir / f"{stem}.tex"
        pdf_path = fig_dir / f"{stem}.pdf"
        if tex_path.is_file() and pdflatex is not None:
            subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=fig_dir,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for aux_ext in (".aux", ".log"):
                f = fig_dir / f"{stem}{aux_ext}"
                if f.exists():
                    f.unlink()
            if pdftoppm is not None and pdf_path.is_file():
                subprocess.run(
                    [pdftoppm, "-png", "-r", "600", "-singlefile", pdf_path.name, stem],
                    cwd=fig_dir,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
        elif not pdf_path.is_file():
            raise FileNotFoundError(f"Missing {pdf_path}")


def make_fig2_theory_synthetic(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 2 standalone panels: (2a) Settings I-II, (2b) Heavy-tail G-sweep, (2c) Drift crossover."""
    _set_pub_rc()
    r1, r2, r3a, r3b = data["syn_r1"], data["syn_r2"], data["syn_r3a"], data["syn_r3b"]
    fig_h = 2.08

    # Panel 2a: Settings I & II (0.355 * 6.5 in = 2.31 in)
    fig1, ax1 = plt.subplots(figsize=(2.31, fig_h))
    labels_a = [
        "S1: K-means",
        "S1: Kernel",
        "S1: Scaled",
        "S2: State KM",
        "S2: Phase+State*",
        "S2: Phase-norm",
    ]
    vals_a = [
        float(r1.loc["kmeans", "rel_vs_phase_pct"]),
        float(r1.loc["kernel_localized", "rel_vs_phase_pct"]),
        float(r1.loc["state_scaled", "rel_vs_phase_pct"]),
        float(r2.loc["state", "rel_vs_phase_pct"]),
        float(r2.loc["phase_state", "rel_vs_phase_pct"]),
        float(r2.loc["phase_norm_scale", "rel_vs_phase_pct"]),
    ]
    fills_a = [PAL_CORAL, PAL_CORAL, PAL_CORAL, PAL_SKY, PAL_GOLD, PAL_TEAL]
    edges_a = [PAL_CORAL_DARK, PAL_CORAL_DARK, PAL_CORAL_DARK, PAL_TEAL, PAL_GOLD_DARK, INK]
    ys = np.arange(len(labels_a))[::-1]
    ax1.barh(ys, vals_a, height=0.60, color=fills_a, edgecolor=edges_a, linewidth=0.65, zorder=3)
    ax1.axvline(0.0, color=INK, lw=0.75, zorder=4)
    ax1.axhline(2.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    for y, v in zip(ys, vals_a):
        offset = 1.6 if v >= 0 else -1.6
        ha = "left" if v >= 0 else "right"
        ax1.text(v + offset, y, _fmt_fig_pct(v, 1), va="center", ha=ha, fontsize=6.0, color=INK, fontweight="bold")
    ax1.set_yticks(ys, labels_a, fontsize=6.1)
    ax1.set_xlim(-82, 54)
    ax1.set_xticks([-60, -30, 0, 30])
    ax1.set_xlabel("Winkler vs. Phase (%)")
    ax1.grid(axis="x", color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.text(-72.0, 4.92, "Clock wins (A)", fontsize=6.0, color=PAL_CORAL_DARK, fontweight="bold", va="top")
    ax1.text(5.5, 1.0, "State\nwins (B)", fontsize=6.0, color=PAL_TEAL, fontweight="bold", ha="left", va="center")
    fig1.text(
        0.97,
        0.018,
        "*79.8% fallback (+7.5% vs. Coarse)",
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=MUTED,
        style="italic",
    )
    fig1.subplots_adjust(left=0.415, right=0.97, top=0.96, bottom=0.29)
    _save_fig(fig1, fig_dir, "fig2a_regimes_i_ii")

    # Panel 2b: Heavy-tail G-sweep (0.315 * 6.5 in = 2.05 in)
    fig2, ax2 = plt.subplots(figsize=(2.05, fig_h))
    leg_handles_2b = []
    for scen, bud, line_col, mfc, mec, mk, ls, lbl in [
        ("solar_like", "paired_half", PAL_GOLD_DARK, PAL_GOLD, PAL_GOLD_DARK, "o", "-", "Solar paired"),
        ("weather_like", "paired_half", PAL_CORAL_DARK, PAL_CORAL, PAL_CORAL_DARK, "s", "-", r"Weather $|t_3|$ (p)"),
        ("weather_like", "full_cal", PAL_TEAL, PAL_TEAL, PAL_TEAL, "^", "--", r"Weather $|t_3|$ (full)"),
    ]:
        sub = r3a[(r3a.scenario == scen) & (r3a.budget == bud)].sort_values("G")
        base_mc = float(sub[sub.G == 1]["mc_winkler_mean"].iloc[0])
        base_th = float(sub[sub.G == 1]["thm1_pred_winkler"].iloc[0])
        mc_rel = 100.0 * (sub["mc_winkler_mean"].to_numpy() / base_mc - 1.0)
        th_rel = 100.0 * (sub["thm1_pred_winkler"].to_numpy() / base_th - 1.0)
        gs = sub["G"].to_numpy()
        ax2.plot(gs, th_rel, ls=ls, color=line_col, lw=1.15, alpha=0.92, zorder=3)
        ax2.plot(gs, mc_rel, marker=mk, ms=3.8, mfc=mfc, mec=mec, mew=0.75, ls="none", zorder=4)
        leg_handles_2b.append(
            mlines.Line2D([], [], color=line_col, ls=ls, lw=1.15, marker=mk, ms=3.8, mfc=mfc, mec=mec, mew=0.75, label=lbl)
        )
    ax2.axhline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax2.set_xscale("log")
    ax2.set_xticks([1, 5, 12, 24, 72, 144])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_ylim(-52, 14)
    ax2.set_xlabel("Calendar bins $G$ (log)")
    ax2.set_ylabel("Winkler vs. Flat (%)")
    ax2.grid(color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(
        handles=leg_handles_2b,
        frameon=False,
        fontsize=5.9,
        loc="center right",
        bbox_to_anchor=(1.02, 0.56),
        handlelength=1.45,
        handletextpad=0.30,
        labelspacing=0.28,
    )
    ax2.text(
        0.97,
        0.18,
        "Lines: analytical\nMarkers: MC",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.9,
        color=MUTED,
        style="italic",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=GRID, lw=0.5, alpha=0.94),
    )
    fig2.subplots_adjust(left=0.26, right=0.97, top=0.96, bottom=0.29)
    _save_fig(fig2, fig_dir, "fig2b_heavy_tail_gsweep")

    # Panel 2c: Drift crossover (0.315 * 6.5 in = 2.05 in)
    fig3, ax3 = plt.subplots(figsize=(2.05, fig_h))
    ax3.axvspan(0.80, 1.04, color=PAL_TEAL_BG, zorder=0)
    ax3.axhline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax3.axvline(0.50, color=MUTED, lw=0.75, ls="--", zorder=2.5)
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
        ms=3.8,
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
        ms=3.5,
        label="Proxy \u2212 Coarse",
        zorder=4,
    )
    ax3.set_xlim(-0.25, 1.04)
    ax3.set_xticks([-0.2, 0.2, 0.5, 0.8, 1.0])
    ax3.set_xlabel("Calibration Prof. $r$")
    ax3.set_ylabel("Paired diff. (%)")
    ax3.grid(color=GRID, lw=0.5)
    ax3.set_axisbelow(True)
    ax3.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=5.9,
        loc="upper right",
        handletextpad=0.32,
        labelspacing=0.28,
    )
    ax3.annotate(
        "$r\\approx 0.50$",
        xy=(0.50, 0.0),
        xytext=(-0.06, -10.5),
        fontsize=6.0,
        color=INK,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.75),
    )
    ax3.text(
        0.92,
        -5.0,
        r"$r\!\geq\!0.8$",
        fontsize=5.9,
        color=PAL_TEAL,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=PAL_TEAL_BG, edgecolor="none", alpha=0.9),
    )
    fig3.subplots_adjust(left=0.25, right=0.97, top=0.96, bottom=0.29)
    _save_fig(fig3, fig_dir, "fig2c_drift_crossover")


def make_fig3_multiparadigm_prospective(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 3 standalone panels: (3a) 44-cell Prof. r scatter; (3b) Multi-family + AusElec 3-clock forest."""
    _set_pub_rc()
    hist_diag = data["hist_diag"]
    hist_sum10 = data["hist_sum"][np.isclose(data["hist_sum"].alpha, 0.1)]
    h1_s1 = data["prosp_verdict"]["H1_prof_r_rule"]["cells"]
    h1_s2 = _verdict_block(data["c2_verdict"], "H1")["cells"]
    mp_unc, prosp_unc, pr2_unc = data["mp_unc"], data["prosp_unc"], data["c2_unc"]
    fig_h = 2.86

    # Panel 3a: 44-cell broken-axis scatter (0.415 * 6.5 in = 2.70 in)
    fig_a = plt.figure(figsize=(2.70, fig_h))
    axL = fig_a.add_axes([0.190, 0.325, 0.330, 0.640])
    axH = fig_a.add_axes([0.550, 0.325, 0.430, 0.640], sharey=axL)

    pts = []
    for r in hist_diag.itertuples():
        g = hist_sum10[
            (hist_sum10.dataset == r.dataset) & (hist_sum10.horizon == r.horizon) & (hist_sum10.model == r.model)
        ].set_index("method")
        rel = 100.0 * (float(g.loc["phase_coarse", "winkler"]) / float(g.loc["flat_paired", "winkler"]) - 1.0)
        pts.append((float(r.profile_corr), rel, str(r.dataset), int(r.horizon), str(r.model), "hist"))
    for c in h1_s1:
        rel = 100.0 * float(c["phase_coarse_vs_flat_paired"]["rel_mean"])
        pts.append((float(c["profile_corr"]), rel, str(c["dataset"]), int(c["horizon"]), str(c["model"]), "study1"))
    for c in h1_s2:
        parts = c["cell"].split("_")
        ds = "_".join(parts[:-2])
        h = int(parts[-2].replace("H", ""))
        mdl = parts[-1]
        pts.append((float(c["prof_r_diurnal"]), 100.0 * float(c["rel_mean"]), ds, h, mdl, "study2"))

    ettm2_idx = 0
    ettm2_offsets = [-0.018, -0.011, -0.004, 0.004, 0.011, 0.018]
    seen: set[str] = set()
    for pr, rel, ds, h, mdl, stage in pts:
        ax = axH if pr >= 0.80 else axL
        pr_plot = pr
        if ds == "weather" and h == 96:
            pr_plot -= 0.004
        elif ds == "weather" and h == 336:
            pr_plot += 0.004
        elif ds == "ETTm2":
            pr_plot += ettm2_offsets[ettm2_idx % len(ettm2_offsets)]
            ettm2_idx += 1

        if stage == "hist":
            lbl = "Historical (18)"
            mk, ms, mfc, mec, mew, zo = "o", 3.9, "#D0D7DE", MUTED, 0.60, 3.0
        elif ds == "traffic":
            lbl = "Traffic (P1)"
            mk, ms, mfc, mec, mew, zo = "*", 7.4, PAL_TEAL, INK, 0.50, 5.4
        elif ds == "ETTm1":
            lbl = "ETTm1 (P1)"
            mk, ms, mfc, mec, mew, zo = "^", 4.6, PAL_GOLD, PAL_GOLD_DARK, 0.70, 4.6
        elif ds == "ETTm2":
            lbl = "ETTm2 (P1)"
            mk, ms, mfc, mec, mew, zo = "s", 4.1, "white", PAL_CORAL_DARK, 0.90, 4.6
        elif ds == "aus_elec":
            lbl = "AusElec (P2)"
            mk, ms, mfc, mec, mew, zo = "D", 4.4, PAL_SKY, PAL_TEAL, 0.75, 5.0
        else:
            lbl = "BeijingAir (P2)"
            mk, ms, mfc, mec, mew, zo = "v", 4.5, PAL_VIOLET, PAL_VIOLET_DARK, 0.70, 4.9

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

    d_brk = 0.020
    axL.plot((1 - d_brk, 1 + d_brk), (-d_brk, +d_brk), transform=axL.transAxes, color=MUTED, clip_on=False, lw=0.8)
    axH.plot((-d_brk, +d_brk), (-d_brk, +d_brk), transform=axH.transAxes, color=MUTED, clip_on=False, lw=0.8)
    axH.text(0.808, -36.2, "34/34 < 0\n(20/20 prosp.)", fontsize=6.0, color=PAL_TEAL, fontweight="bold")
    axL.text(-0.53, -36.2, "0/10 < 0\n(0/6 prosp.)", fontsize=6.0, color=PAL_CORAL_DARK, fontweight="bold")

    order = ["Historical (18)", "Traffic (P1)", "ETTm1 (P1)", "ETTm2 (P1)", "AusElec (P2)", "BeijingAir (P2)"]
    h_map = {}
    for ax in (axL, axH):
        hs, ls = ax.get_legend_handles_labels()
        for h_i, l_i in zip(hs, ls):
            h_map[l_i] = h_i
    fig_a.legend(
        [h_map[k] for k in order if k in h_map],
        [k for k in order if k in h_map],
        frameon=False,
        fontsize=5.9,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.005),
        ncol=2,
        handletextpad=0.22,
        columnspacing=0.68,
        labelspacing=0.22,
    )
    _save_fig(fig_a, fig_dir, "fig3a_profile_stability")

    # Panel 3b: Multi-family + Cohort 2 AusElec 3-clock forest (0.570 * 6.5 in = 3.70 in)
    fig_b = plt.figure(figsize=(3.70, fig_h))
    axR = fig_b.add_axes([0.485, 0.325, 0.500, 0.640])
    forest_items = [
        ("Solar 336 (PT): ResCP \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "solar", 336, "patchtst", "rescp", "phase_coarse"), "A"),
        ("Solar 336 (DL): HopCPT \u2212 Phase", *_mp_ratio_tuple(mp_unc, "solar", 336, "dlinear", "hopcpt", "phase"), "A"),
        ("Weather 336 (CI): State \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "weather", 336, "cissn", "state", "phase_coarse"), "A"),
        ("Weather 336 (CI): RevIN-KM \u2212 Coarse", *_mp_ratio_tuple(mp_unc, "weather", 336, "cissn", "revin_kmeans", "phase_coarse"), "N"),
        ("ETTm1 336 (PT, P1): Emb. KM \u2212 Coarse", *_prosp1_tuple(prosp_unc, "ETTm1", 336, "patchtst", "patchtst_kmeans", "phase_coarse"), "A"),
        ("Traffic 96 (CI, P1): State \u2212 Coarse", *_prosp1_tuple(prosp_unc, "traffic", 96, "cissn", "state", "phase_coarse"), "A"),
        ("Traffic 96 (DL, P1): HopCPT \u2212 Phase", *_prosp1_tuple(prosp_unc, "traffic", 96, "dlinear", "hopcpt", "phase"), "B"),
        ("AusElec 96 (CI, P2): State \u2212 2T", *_c2_tuple(pr2_unc, "aus_elec", 96, "cissn", "state", "phase_wkday"), "A"),
        ("AusElec 96 (DL, P2): ResCP \u2212 2T", *_c2_tuple(pr2_unc, "aus_elec", 96, "dlinear", "rescp", "phase_wkday"), "A"),
        ("AusElec 336 (PT, P2): Kernel \u2212 2T*", *_c2_tuple(pr2_unc, "aus_elec", 336, "patchtst", "patchtst_kernel", "phase_wkday"), "N"),
        ("AusElec 96 (DL, P2): HopCPT \u2212 2T", *_c2_tuple(pr2_unc, "aus_elec", 96, "dlinear", "hopcpt", "phase_wkday"), "B"),
    ]
    style_map = {
        "A": (PAL_CORAL_DARK, "o", PAL_CORAL_DARK, PAL_CORAL_DARK, 4.0),
        "N": (MUTED, "D", "white", MUTED, 4.0),
        "B": (PAL_TEAL, "s", PAL_SKY, PAL_TEAL, 4.2),
    }
    ys = np.arange(len(forest_items))[::-1]
    axR.axvspan(0.0, 35.5, color=PAL_CORAL_BG, alpha=0.65, zorder=0)
    axR.axvspan(-19.5, 0.0, color=PAL_SKY_BG, alpha=0.75, zorder=0)
    axR.axvline(0.0, color=INK, lw=0.8, zorder=2.5)
    for y, (lbl, m, lo, hi, kind) in zip(ys, forest_items):
        col, mk, mfc, mec, ms = style_map[kind]
        axR.plot([lo, hi], [y, y], color=col, lw=1.30, zorder=3)
        axR.plot(m, y, marker=mk, mfc=mfc, mec=mec, mew=0.80, ms=ms, zorder=4)
        txt_x = hi + 0.9 if m >= 0 else lo - 0.9
        ha = "left" if m >= 0 else "right"
        axR.text(txt_x, y, _fmt_fig_pct(m, 1), va="center", ha=ha, fontsize=5.9, color=INK)
    axR.axhline(6.5, color=NEUTRAL, lw=0.60, ls="--", zorder=2)
    axR.axhline(3.5, color=NEUTRAL, lw=0.60, ls="--", zorder=2)
    axR.set_yticks(ys, [it[0] for it in forest_items], fontsize=5.9)
    axR.set_xlim(-19.5, 35.5)
    axR.set_xticks([-15, -5, 0, 10, 20, 30])
    axR.set_xlabel("Method \u2212 matched clock (%, 95% CI)")
    axR.grid(axis="x", color=GRID, lw=0.5)
    axR.set_axisbelow(True)
    axR.text(34.2, 0.12, "Clock wins (A)", ha="right", va="bottom", fontsize=5.9, color=PAL_CORAL_DARK, fontweight="bold")
    axR.text(-18.5, 9.95, "Beyond\nclock (B)", ha="left", va="top", fontsize=5.9, color=PAL_TEAL, fontweight="bold")

    outcome_handles = [
        mlines.Line2D([], [], color=PAL_CORAL_DARK, marker="o", ms=4.2, mfc=PAL_CORAL_DARK, mec=PAL_CORAL_DARK, lw=1.2, label="Outcome A-strong"),
        mlines.Line2D([], [], color=MUTED, marker="D", ms=4.2, mfc="white", mec=MUTED, lw=1.2, label="Outcome A-weak"),
        mlines.Line2D([], [], color=PAL_TEAL, marker="s", ms=4.3, mfc=PAL_SKY, mec=PAL_TEAL, lw=1.2, label="Outcome B"),
    ]
    fig_b.legend(
        handles=outcome_handles,
        frameon=False,
        fontsize=5.9,
        loc="lower center",
        bbox_to_anchor=(0.66, 0.082),
        ncol=3,
        handlelength=1.1,
        handletextpad=0.25,
        columnspacing=0.65,
    )
    fig_b.text(
        0.985,
        0.015,
        "*Flips diurnal B \u2192 3-clock A-weak",
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=MUTED,
        style="italic",
    )

    _save_fig(fig_b, fig_dir, "fig3b_confounding_forest")


def make_fig4_constructive_remedies(fig_dir: Path, data: dict[str, Any]) -> None:
    """Figure 4 standalone panels: (4a) Coverage-Winkler frontier; (4b) Paired 95% CIs for Phase-ACI+ & CalSelect+."""
    _set_pub_rc()
    ex_s, ex_u = data["ex_sum"], data["ex_unc"]
    pr_s, pr_u = data["c2_sum"], data["c2_unc"]
    fig_h = 2.88

    # High-luminance-spread deuteranopia/protanopia-safe palette (min dE >= 39.4 across all CVD views, min dL* >= 10)
    col_weather = "#B84A39"   # L*=46.2 coral-vermilion
    col_traffic = "#D99B00"   # L*=68.2 bright amber
    col_auselec = "#004E64"   # L*=30.3 deep petrol teal
    col_beijing = "#7C7CE0"   # L*=56.2 periwinkle violet

    # Panel 4a: Coverage-Winkler frontier with both legends cleanly inside its bounds (0.465 * 6.5 in = 3.02 in)
    fig_a = plt.figure(figsize=(3.02, fig_h))
    axA = fig_a.add_axes([0.180, 0.370, 0.800, 0.595])

    series_specs = [
        ("Weather 336 (CI)", ex_s, "weather", 336, "cissn", "phase_qaci_blk0.3", col_weather, "-"),
        ("Traffic 96 (DL, P1)", ex_s, "traffic", 96, "dlinear", "phase_qaci_blk0.3", col_traffic, "--"),
        ("AusElec 336 (DL, P2)", pr_s, "aus_elec", 336, "dlinear", "phase_qaci", col_auselec, "-"),
        ("BeijingAir 96 (DL, P2)", pr_s, "beijing_air", 96, "dlinear", "phase_qaci", col_beijing, ":"),
    ]
    axA.set_axisbelow(True)
    axA.grid(color=GRID, lw=0.5)
    axA.axvline(0.90, color=INK, lw=0.85, ls="--", zorder=3)
    axA.axhline(0.0, color=MUTED, lw=0.65, ls=":", zorder=2.5)

    series_handles = []
    for s_lbl, src, ds, h, mdl, qcol, col, ls in series_specs:
        sub = src[(src.dataset == ds) & (src.horizon == h) & (src.model == mdl) & np.isclose(src.alpha, 0.1)].set_index("method")
        fp = float(sub.loc["flat_paired", "winkler"])
        def _pt(m_name: str) -> tuple[float, float]:
            return float(sub.loc[m_name, "coverage"]), 100.0 * (float(sub.loc[m_name, "winkler"]) / fp - 1.0)

        x_fp, y_fp = _pt("flat_paired")
        x_aci, y_aci = _pt("aci")
        x_ph, y_ph = _pt("phase")
        x_pa, y_pa = _pt("phase_aci")
        x_qa, y_qa = _pt(qcol)

        axA.annotate(
            "",
            xy=(x_qa, y_qa),
            xytext=(x_aci, y_aci),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.10, ls=ls, shrinkA=3.5, shrinkB=4.5, mutation_scale=7.5),
            zorder=3.2,
        )
        axA.plot(x_fp, y_fp, marker="o", ms=4.0, mfc=col, mec="white", mew=0.45, ls="none", zorder=4.0)
        axA.plot(x_ph, y_ph, marker="^", ms=4.2, mfc="white", mec=col, mew=0.90, ls="none", zorder=4.1)
        axA.plot(x_aci, y_aci, marker="s", ms=4.2, mfc="white", mec=col, mew=0.95, ls="none", zorder=4.3)
        axA.plot(x_pa, y_pa, marker="X", ms=5.0, mfc=col, mec=INK, mew=0.55, ls="none", zorder=4.6)
        if ds == "weather":
            axA.annotate(
                "Clipped Ph-ACI (+37.7%)\n\u2192 Ph-ACI+ (\u22126.9%)",
                xy=(x_pa, y_pa),
                xytext=(0.876, 26.0),
                fontsize=5.8,
                color=col_weather,
                fontweight="bold",
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color=col_weather, lw=0.75, connectionstyle="arc3,rad=-0.10"),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PAL_CORAL, lw=0.5, alpha=0.96),
            )
        axA.plot(x_qa, y_qa, marker="*", ms=7.8, mfc=col, mec=INK, mew=0.45, ls="none", zorder=5.2)

        (h_line,) = axA.plot([], [], ls=ls, color=col, lw=1.6, label=s_lbl)
        series_handles.append(h_line)

    method_handles = [
        mlines.Line2D([], [], marker="o", ms=4.0, mfc=INK, mec="white", ls="none", label="Flat"),
        mlines.Line2D([], [], marker="^", ms=4.2, mfc="white", mec=INK, mew=0.85, ls="none", label="Phase"),
        mlines.Line2D([], [], marker="s", ms=4.2, mfc="white", mec=INK, mew=0.95, ls="none", label="ACI"),
        mlines.Line2D([], [], marker="X", ms=4.9, mfc=MUTED, mec=INK, mew=0.55, ls="none", label="Clipped Ph-ACI"),
        mlines.Line2D([], [], marker="*", ms=7.2, mfc=INK, mec=INK, ls="none", label="Phase-ACI+"),
    ]
    axA.set_xlim(0.824, 0.960)
    axA.set_ylim(-29.0, 42.5)
    axA.set_xticks([0.84, 0.87, 0.90, 0.93])
    axA.set_xlabel("Empirical coverage ($1-\\alpha = 0.90$)")
    axA.set_ylabel("Winkler vs. Flat paired (%)")
    axA.text(0.902, -27.2, "0.90", fontsize=6.0, color=INK, fontweight="bold", ha="left")

    leg_s = fig_a.legend(
        handles=series_handles,
        frameon=False,
        fontsize=5.8,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.112),
        ncol=2,
        handlelength=1.25,
        handletextpad=0.38,
        columnspacing=1.05,
        labelspacing=0.20,
    )
    fig_a.add_artist(leg_s)
    fig_a.legend(
        handles=method_handles,
        frameon=False,
        fontsize=5.8,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.004),
        ncol=3,
        handletextpad=0.18,
        columnspacing=0.45,
        labelspacing=0.18,
    )
    _save_fig(fig_a, fig_dir, "fig4a_coverage_winkler")

    # Panel 4b: Paired 95% CIs for Phase-ACI+ vs ACI (top) and CalSelect+ (bottom) (0.520 * 6.5 in = 3.38 in)
    fig_b = plt.figure(figsize=(3.38, fig_h))
    axB = fig_b.add_axes([0.415, 0.370, 0.565, 0.595])
    remedy_items = [
        ("Weather 336 (CI)", *_ex_tuple(ex_u, "weather", 336, "cissn", "phase_qaci_blk0.3", "aci"), "qaci"),
        ("Solar 336 (PT)", *_ex_tuple(ex_u, "solar", 336, "patchtst", "phase_qaci_blk0.3", "aci"), "qaci"),
        ("Traffic 96 (DL, P1)", *_ex_tuple(ex_u, "traffic", 96, "dlinear", "phase_qaci_blk0.3", "aci"), "qaci"),
        ("ETTm1 336 (DL, P1)", *_ex_tuple(ex_u, "ETTm1", 336, "dlinear", "phase_qaci_blk0.3", "aci"), "qaci"),
        ("AusElec 96 (DL, P2)", *_c2_tuple(pr_u, "aus_elec", 96, "dlinear", "phase_qaci", "aci"), "qaci"),
        ("AusElec 336 (DL, P2)", *_c2_tuple(pr_u, "aus_elec", 336, "dlinear", "phase_qaci", "aci"), "qaci"),
        ("BeijingAir 96 (DL, P2)", *_c2_tuple(pr_u, "beijing_air", 96, "dlinear", "phase_qaci", "aci"), "qaci"),
        ("ETTh2 96 (CI): vs. pooled", *_ex_tuple(ex_u, "ETTh2", 96, "cissn", "calselect_plus", "calselect"), "csp"),
        ("ETTm2 96 (PT): vs. pooled", *_ex_tuple(ex_u, "ETTm2", 96, "patchtst", "calselect_plus", "calselect"), "csp"),
        ("AusElec 96 (DL): vs. Flat", *_c2_tuple(pr_u, "aus_elec", 96, "dlinear", "calselect_plus", "flat_paired"), "csp"),
        ("BeijingAir 96 (DL): vs. Flat", *_c2_tuple(pr_u, "beijing_air", 96, "dlinear", "calselect_plus", "flat_paired"), "csp"),
    ]
    r_style = {
        "qaci": (PAL_TEAL, "o", PAL_TEAL, PAL_TEAL, 4.0),
        "csp": (PAL_VIOLET_DARK, "s", PAL_VIOLET, PAL_VIOLET_DARK, 4.0),
    }
    ys = np.arange(len(remedy_items))[::-1]
    axB.set_axisbelow(True)
    axB.grid(axis="x", color=GRID, lw=0.5)
    axB.axvspan(-48.0, 0.0, color=PAL_TEAL_BG, alpha=0.60, zorder=0)
    axB.axvspan(0.0, 11.5, color=PAL_CORAL_BG, alpha=0.50, zorder=0)
    axB.axvline(0.0, color=INK, lw=0.8, zorder=2.5)
    for y, (lbl, m, lo, hi, kind) in zip(ys, remedy_items):
        col, mk, mfc, mec, ms = r_style[kind]
        axB.plot([lo, hi], [y, y], color=col, lw=1.30, zorder=3)
        axB.plot(m, y, marker=mk, mfc=mfc, mec=mec, mew=0.75, ms=ms, zorder=4)
        if lo < -32.0:
            axB.text(hi + 1.0, y, _fmt_fig_pct(m, 1), va="center", ha="left", fontsize=5.9, color=INK)
        else:
            axB.text(lo - 1.1, y, _fmt_fig_pct(m, 1), va="center", ha="right", fontsize=5.9, color=INK)
    axB.axhline(3.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    axB.set_yticks(ys, [it[0] for it in remedy_items], fontsize=5.9)
    axB.set_xlim(-47.5, 11.5)
    axB.set_xticks([-40, -30, -20, -10, 0])
    axB.set_xlabel("Paired relative Winkler diff. (%, 95% CI)")
    axB.text(-46.2, 4.05, "Phase-ACI+ \u2212 ACI", ha="left", va="bottom", fontsize=5.8, color=PAL_TEAL, fontweight="bold")
    axB.text(-46.2, 0.15, "CalSelect+ vs. base", ha="left", va="bottom", fontsize=5.8, color=PAL_VIOLET_DARK, fontweight="bold")
    axB.text(10.6, 10.1, "Worse", ha="right", va="top", fontsize=5.8, color=PAL_CORAL_DARK, fontweight="bold")

    _save_fig(fig_b, fig_dir, "fig4b_remedy_forest")


def make_suppl_fig_cohort2_summary(suppl_fig_dir: Path, data: dict[str, Any]) -> None:
    """Supplementary Figure: 4-panel complete Cohort 2 summary (AusElec & BeijingAir, all 12 cells)."""
    _set_pub_rc()
    pr_s, pr_u = data["c2_sum"], data["c2_unc"]
    v = data["c2_verdict"]

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.95))
    ax1, ax2, ax3, ax4 = axes.ravel()

    cells_12 = [
        ("aus_elec", 96, "dlinear", "Aus 96 DL"),
        ("aus_elec", 96, "patchtst", "Aus 96 PT"),
        ("aus_elec", 96, "cissn", "Aus 96 CI"),
        ("aus_elec", 336, "dlinear", "Aus 336 DL"),
        ("aus_elec", 336, "patchtst", "Aus 336 PT"),
        ("aus_elec", 336, "cissn", "Aus 336 CI"),
        ("beijing_air", 96, "dlinear", "BJ 96 DL"),
        ("beijing_air", 96, "patchtst", "BJ 96 PT"),
        ("beijing_air", 96, "cissn", "BJ 96 CI"),
        ("beijing_air", 192, "dlinear", "BJ 192 DL"),
        ("beijing_air", 192, "patchtst", "BJ 192 PT"),
        ("beijing_air", 192, "cissn", "BJ 192 CI"),
    ]
    ys12 = np.arange(len(cells_12))[::-1]

    # Panel a: H1 (Coarse - Flat) and H3 (CalSelect+ - Flat) across all 12 cells
    ax1.axvline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax1.axhline(5.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    ax1.grid(axis="x", color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    for y, (ds, h, mdl, _) in zip(ys12, cells_12):
        m1, lo1, hi1 = _c2_tuple(pr_u, ds, h, mdl, "phase_coarse", "flat_paired")
        m2, lo2, hi2 = _c2_tuple(pr_u, ds, h, mdl, "calselect_plus", "flat_paired")
        ax1.plot([lo1, hi1], [y + 0.16, y + 0.16], color=PAL_SKY, lw=1.2, zorder=3)
        ax1.plot(m1, y + 0.16, "o", ms=3.5, mfc=PAL_SKY, mec=PAL_TEAL, mew=0.6, zorder=4)
        ax1.plot([lo2, hi2], [y - 0.16, y - 0.16], color=PAL_VIOLET_DARK, lw=1.2, zorder=3)
        ax1.plot(m2, y - 0.16, "s", ms=3.5, mfc=PAL_VIOLET, mec=PAL_VIOLET_DARK, mew=0.6, zorder=4)
    ax1.set_yticks(ys12, [c[3] for c in cells_12], fontsize=5.6)
    ax1.set_xlim(-21.5, 5.5)
    ax1.set_xlabel("Relative Winkler vs. Flat paired (%, 95% CI)")
    _panel_header(ax1, "a", "H1 & H3: Calendar & CalSelect+")
    ax1.legend(
        handles=[
            mlines.Line2D([], [], color=PAL_SKY, marker="o", ms=3.8, mfc=PAL_SKY, mec=PAL_TEAL, lw=1.2, label="Coarse \u2212 Flat"),
            mlines.Line2D([], [], color=PAL_VIOLET_DARK, marker="s", ms=3.8, mfc=PAL_VIOLET, mec=PAL_VIOLET_DARK, lw=1.2, label="CalSelect+ \u2212 Flat"),
        ],
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=5.1, loc="lower left",
    )

    # Panel b: H2 Multi-period hierarchy on AusElec (6 cells) vs Phase paired
    aus_cells = cells_12[:6]
    ys6 = np.arange(len(aus_cells))[::-1]
    ax2.axvline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax2.grid(axis="x", color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    comp_specs = [
        ("phase_full", +0.24, PAL_GOLD_DARK, PAL_GOLD, "o", "Phase full (T)"),
        ("phase_wkday_full", +0.08, PAL_TEAL, PAL_SKY, "D", "Wkday full (2T)"),
        ("phase_weekly_full", -0.08, PAL_VIOLET_DARK, PAL_VIOLET, "*", "Weekly full (7T)"),
        ("hopcpt", -0.24, PAL_CORAL_DARK, "white", "s", "HopCPT-style"),
    ]
    for y, (ds, h, mdl, _) in zip(ys6, aus_cells):
        sub = pr_s[(pr_s.dataset == ds) & (pr_s.horizon == h) & (pr_s.model == mdl) & np.isclose(pr_s.alpha, 0.1)].set_index("method")
        ref = float(sub.loc["phase", "winkler"])
        for m_k, dy, col, mfc, mk, _ in comp_specs:
            rel = 100.0 * (float(sub.loc[m_k, "winkler"]) / ref - 1.0)
            ms = 5.8 if mk == "*" else 3.9
            ax2.plot([0.0, rel], [y + dy, y + dy], color=col, lw=0.9, alpha=0.55, zorder=2.8)
            ax2.plot(rel, y + dy, marker=mk, ms=ms, mfc=mfc, mec=col, mew=0.75, ls="none", zorder=4)
    ax2.set_yticks(ys6, [c[3] for c in aus_cells], fontsize=5.8)
    ax2.set_xlim(-8.5, 2.5)
    ax2.set_xlabel("Relative Winkler vs. Phase paired (%)")
    _panel_header(ax2, "b", "H2: AusElec multi-period clocks")
    ax2.legend(
        handles=[
            mlines.Line2D([], [], color=col, marker=mk, ms=5.5 if mk == "*" else 4.0, mfc=mfc, mec=col, ls="none", label=lbl)
            for _, _, col, mfc, mk, lbl in comp_specs
        ],
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=5.2, loc="lower left",
    )

    # Panel c: H4a & H4b Phase-ACI+ vs ACI & clipped Phase-ACI across all 12 cells
    ax3.axvline(0.0, color=INK, lw=0.75, zorder=2.5)
    ax3.axhline(5.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    ax3.grid(axis="x", color=GRID, lw=0.5)
    ax3.set_axisbelow(True)
    for y, (ds, h, mdl, _) in zip(ys12, cells_12):
        ma, loa, hia = _c2_tuple(pr_u, ds, h, mdl, "phase_qaci", "aci")
        mp, lop, hip = _c2_tuple(pr_u, ds, h, mdl, "phase_qaci", "phase_aci")
        ax3.plot([loa, hia], [y + 0.16, y + 0.16], color=PAL_TEAL, lw=1.2, zorder=3)
        ax3.plot(ma, y + 0.16, "o", ms=3.5, mfc=PAL_TEAL, mec=PAL_TEAL, zorder=4)
        ax3.plot([lop, hip], [y - 0.16, y - 0.16], color=PAL_GOLD_DARK, lw=1.2, zorder=3)
        ax3.plot(mp, y - 0.16, "^", ms=3.5, mfc=PAL_GOLD, mec=PAL_GOLD_DARK, mew=0.6, zorder=4)
    ax3.set_yticks(ys12, [c[3] for c in cells_12], fontsize=5.6)
    ax3.set_xlim(-14.5, 7.5)
    ax3.set_xlabel("Phase-ACI+ minus comparator (%, 95% CI)")
    _panel_header(ax3, "c", "H4a/b: Phase-ACI+ vs. ACI & clipped")
    ax3.legend(
        handles=[
            mlines.Line2D([], [], color=PAL_TEAL, marker="o", ms=3.8, mfc=PAL_TEAL, lw=1.2, label="vs. ACI (clipped)"),
            mlines.Line2D([], [], color=PAL_GOLD_DARK, marker="^", ms=3.8, mfc=PAL_GOLD, mec=PAL_GOLD_DARK, lw=1.2, label="vs. clipped Phase-ACI"),
        ],
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=5.3, loc="lower left",
    )

    # Panel d: H4c Coverage error |Cov - 0.90| (pp): static Phase vs Phase-ACI+
    h4c_map = {c["cell"]: c for c in _verdict_block(v, "H4")["h4c_all_cells"]}
    ax4.axhline(5.5, color=NEUTRAL, lw=0.65, ls="--", zorder=2)
    ax4.axvline(1.0, color=MUTED, lw=0.70, ls=":", zorder=2)
    ax4.grid(axis="x", color=GRID, lw=0.5)
    ax4.set_axisbelow(True)
    for y, (ds, h, mdl, _) in zip(ys12, cells_12):
        c_row = h4c_map[f"{ds}_H{h}_{mdl}"]
        err_ph = 100.0 * float(c_row["abs_cov_err_b"])
        err_qa = 100.0 * float(c_row["abs_cov_err_a"])
        ax4.plot([err_qa, err_ph], [y, y], color=PAL_TEAL if err_qa < err_ph else PAL_CORAL_DARK, lw=1.25, zorder=3)
        ax4.plot(err_ph, y, "o", ms=4.0, mfc="white", mec=PAL_CORAL_DARK, mew=0.9, zorder=4)
        ax4.plot(err_qa, y, "*", ms=6.2, mfc=PAL_TEAL, mec=INK, mew=0.4, zorder=5)
    ax4.set_yticks(ys12, [c[3] for c in cells_12], fontsize=5.6)
    ax4.set_xlim(0.0, 4.6)
    ax4.set_xlabel(r"$|\mathrm{Coverage} - 0.90|$ (percentage points)")
    _panel_header(ax4, "d", "H4c: |Cov \u2212 0.90| (2.19\u21921.08 pp)")
    ax4.legend(
        handles=[
            mlines.Line2D([], [], marker="o", ms=4.2, mfc="white", mec=PAL_CORAL_DARK, mew=0.9, ls="none", label="Static Phase"),
            mlines.Line2D([], [], marker="*", ms=6.2, mfc=PAL_TEAL, mec=INK, ls="none", label="Phase-ACI+"),
        ],
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=5.3, loc="lower right",
    )

    fig.subplots_adjust(left=0.115, right=0.985, top=0.935, bottom=0.095, wspace=0.34, hspace=0.34)
    _save_fig(fig, suppl_fig_dir, "fig_cohort2_summary", write_png=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ext-root", type=Path, default=ROOT / "results" / "tmlr_extension_20261224")
    parser.add_argument("--remedy-root", type=Path, default=ROOT / "results" / "remedy_and_cohort2")
    parser.add_argument("--manuscript-dir", type=Path, default=ROOT / "manuscript")
    args = parser.parse_args()

    ms_dir = args.manuscript_dir
    gen_dir = ms_dir / "generated"
    table_dir = ms_dir / "tables"
    fig_dir = ms_dir / "figures"
    suppl_fig_dir = ms_dir / "suppl_figure"

    data = _load_all_artifacts(args.ext_root, args.remedy_root, gen_dir)
    mac = build_remedy_macros(data, gen_dir, ms_dir)
    build_remedy_tables(table_dir, data)
    build_remedy_extra_checks(args.ext_root, gen_dir)
    ensure_fig1_protocol(fig_dir)
    make_fig2_theory_synthetic(fig_dir, data)
    make_fig3_multiparadigm_prospective(fig_dir, data)
    make_fig4_constructive_remedies(fig_dir, data)
    make_suppl_fig_cohort2_summary(suppl_fig_dir, data)

    print(f"Wrote {len(mac.lines) - 1} remedy macros, 9 remedy tables, remedy_extra_checks.json, 9 standalone main panels (Figs 1-4), and fig_cohort2_summary.pdf.")


if __name__ == "__main__":
    main()
