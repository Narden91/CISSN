"""Tables and figures from the separate frozen-checkpoint comparison suite."""
from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

LABEL = {"flat_paired": "Flat paired", "flat_full": "Flat full", "phase": "Phase", "state": "State",
         "phase_state": "Phase+State", "aci": "ACI", "phase_coarse": "Coarse phase",
         "phase_coarse_state": "Coarse phase+State", "flat_scaled": "Flat scaled"}
METHODS = list(LABEL)
COLORS = ["#555555", "#111111", "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#56b4e9", "#e69f00", "#999933"]
# Each suite gets its own macro prefix: main.tex inputs both macro files, and \newcommand rejects duplicates.
TAG = {"strengthening": "Followup", "cluster": "Cluster"}
NAME = {"ECL": "ECL", "solar": "Solar", "ETTh2": "ETTh2", "weather": "Weather", "exchange_rate": "Exchange",
        "cissn": "CISSN", "dlinear": "DLinear", "patchtst": "PatchTST-lite"}
# TeX macro names hold letters only.
MACRO = {"ECL": "Ecl", "solar": "Solar", "ETTh2": "EttTwo", "weather": "Weather", "exchange_rate": "Exchange",
         96: "Short", 336: "Long", "cissn": "", "dlinear": "Dlinear", "patchtst": "Patchtst"}
CALENDAR = ("phase", "phase_coarse")


def tex(value):
    return str(value).replace("_", r"\_")


def signed(value):
    return f"{value:+.2f}" if abs(value) < 10 else f"{value:+.1f}"


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def camel(method):
    return "".join(part.capitalize() for part in method.split("_"))


def reading_outcome(intervals):
    """Follow-up reading rule of docs/prespecification_solar.md.

    ``intervals`` maps a control to the (low, high) limits of State minus control.
    """
    if any(intervals[control][1] >= 0 for control in CALENDAR):
        return "A"
    return "C" if intervals["flat_scaled"][1] >= 0 else "B"


def table(path, headers, rows, columns, long=False):
    # Separate dataset/horizon blocks allow page breaks between tables.
    groups = [list(group) for _, group in groupby(rows, key=lambda row: (row[0], row[1]))] if long else [rows]
    lines = []
    for group in groups:
        if long:
            lines.append(r"\begin{center}")
        lines += [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
        lines += [" & ".join(map(str, row)) + r" \\" for row in group]
        lines += [r"\bottomrule", r"\end{tabular}"]
        if long:
            lines.append(r"\end{center}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def score_path(results, run, filename):
    """Support standalone suites and merged suites with dataset subdirectories."""
    candidates = [results / "scores" / run["run"] / filename,
                  results / run["dataset"] / "scores" / run["run"] / filename]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Missing score artifact; checked: " + ", ".join(map(str, candidates)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/paper_strengthening_followup"))
    parser.add_argument("--prefix", choices=("strengthening", "cluster"), default="strengthening")
    parser.add_argument("--generated-dir", type=Path)
    parser.add_argument("--table-dir", type=Path)
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    prefix = args.prefix
    root = Path(__file__).resolve().parents[1]
    gen, figdir = args.generated_dir or root / "generated", args.figure_dir or root / "suppl_figure"
    tables = args.table_dir or args.generated_dir or root / "tables"
    gen.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.results / "summary.csv")
    methods = [method for method in METHODS if method in set(frame.method)]
    frame["miss"] = frame.winkler - frame.width
    uncertainty = pd.read_csv(args.results / "uncertainty.csv")
    phases = pd.read_csv(args.results / "phase_effects.csv")
    inventory = json.loads((args.results / "inventory.json").read_text())
    runs_by_name = {run["run"]: run for run in inventory}
    completed_by_cell: dict[tuple, list[dict]] = {}
    score_dirs: dict[str, Path] = {}
    for run in inventory:
        if run.get("status") == "completed":
            completed_by_cell.setdefault((run["dataset"], run["horizon"], run["model"]), []).append(run)
        for candidate in (args.results / "scores" / run["run"], args.results / run["dataset"] / "scores" / run["run"]):
            if candidate.is_dir():
                score_dirs[run["run"]] = candidate
                break
    ordered_score_dirs = sorted(score_dirs.items(), key=lambda item: str(item[1]))
    main_rows, alpha_rows, strong_rows = [], [], []
    for (dataset, horizon, model), group in frame.groupby(["dataset", "horizon", "model"]):
        at_alpha = group[np.isclose(group.alpha, 0.1)].set_index("method")
        ds_label, mdl_label = NAME.get(dataset, tex(dataset)), NAME.get(model, tex(model))
        for method in methods:
            main_rows.append([ds_label, horizon, mdl_label, LABEL[method],
                              *[f"{at_alpha.loc[method, metric]:.4f}" for metric in ("coverage", "width", "winkler", "miss")]])
        for row in group.itertuples():
            alpha_rows.append([ds_label, horizon, mdl_label, LABEL[row.method], f"{row.alpha:.2f}", f"{row.coverage:.4f}",
                               f"{row.absolute_coverage_error:.4f}", f"{row.width:.4f}", f"{row.winkler:.4f}"])
        if model != "cissn":
            for row in at_alpha.itertuples():
                strong_rows.append([ds_label, horizon, mdl_label, LABEL[row.Index], f"{row.mae:.4f}", f"{row.mse:.4f}",
                                    f"{row.coverage:.4f}", f"{row.width:.4f}", f"{row.winkler:.4f}"])
    table(tables / f"tab_{prefix}_main.tex", ["Dataset", "$H$", "Model", "Method", "Coverage", "Width", "Winkler", "Miss cost"],
          main_rows, "lrllrrrr", long=True)
    horizon_rows = []
    for key, group in frame.groupby(["dataset", "horizon", "model", "alpha", "method"]):
        dataset, horizon, model, alpha, method = key
        runs = completed_by_cell.get((dataset, horizon, model), [])
        paths = []
        for r in runs:
            sdir = score_dirs.get(r["run"])
            if sdir is not None:
                p = sdir / f"{method}_alpha{alpha}_horizon.npy"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing score artifact: {p}")
                paths.append(p)
            else:
                paths.append(score_path(args.results, r, f"{method}_alpha{alpha}_horizon.npy"))
        if paths:
            coverage_steps = np.mean([np.load(path)[:, 0] for path in paths], axis=0)
            horizon_rows.append([NAME.get(dataset, tex(dataset)), horizon, NAME.get(model, tex(model)), LABEL[method], f"{alpha:.2f}",
                                 *[f"{value:.4f}" for value in np.quantile(coverage_steps, [0, 0.05, 0.5])]])
    table(tables / f"tab_{prefix}_horizon_coverage.tex", ["Dataset", "$H$", "Model", "Method", r"$\alpha$",
          "Minimum", "5th percentile", "Median"], horizon_rows, "lrllrrrr", long=True)
    table(tables / f"tab_{prefix}_alpha.tex", ["Dataset", "$H$", "Model", "Method", r"$\alpha$", "Coverage", "Error", "Width", "Winkler"], alpha_rows, "lrllrrrrr", long=True)
    if strong_rows:
        # Format side-by-side (ECL | Solar) when both datasets are present so all 36 rows fit in one float.
        by_ds = {}
        for row in strong_rows:
            by_ds.setdefault(row[0], []).append(row)
        if set(by_ds.keys()) == {"ECL", "Solar"} and len(by_ds["ECL"]) == len(by_ds["Solar"]):
            wide_lines = [
                r"\begin{tabular}{rllrrrr@{\hspace{10pt}}rrrr}",
                r"\toprule",
                r" &  &  & \multicolumn{4}{c}{ECL (stride 23)} & \multicolumn{4}{c}{Solar (stride 25)} \\",
                r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
                r"$H$ & Model & Method & MSE & Cov. & Width & Winkler & MSE & Cov. & Width & Winkler \\",
                r"\midrule",
            ]
            for idx_r, (er, sr) in enumerate(zip(by_ds["ECL"], by_ds["Solar"])):
                if idx_r > 0 and (er[1], er[2]) != (by_ds["ECL"][idx_r - 1][1], by_ds["ECL"][idx_r - 1][2]):
                    wide_lines.append(r"\midrule")
                wide_lines.append(" & ".join([
                    str(er[1]), str(er[2]), str(er[3]),
                    str(er[5]), str(er[6]), str(er[7]), str(er[8]),
                    str(sr[5]), str(sr[6]), str(sr[7]), str(sr[8]),
                ]) + r" \\")
            wide_lines += [r"\bottomrule", r"\end{tabular}"]
            (tables / f"tab_{prefix}_strong.tex").write_text("\n".join(wide_lines) + "\n", encoding="utf-8")
        else:
            table(tables / f"tab_{prefix}_strong.tex", ["Dataset", "$H$", "Model", "Method", "MAE", "MSE", "Coverage", "Width", "Winkler"], strong_rows, "lrllrrrrr", long=False)
    else:
        (tables / f"tab_{prefix}_strong.tex").write_text(
            "No matched strong-forecaster comparison was run: the DLinear and PatchTST-lite publication weights are absent.\n", encoding="utf-8")
    # Keep the complete numerical evidence beside the manuscript.
    for name in ("summary.csv", "uncertainty.csv", "phase_effects.csv"):
        (gen / f"{prefix}_{name}").write_bytes((args.results / name).read_bytes())
    block = uncertainty[(uncertainty.block_multiplier == 1) & uncertainty.kind.isna() & np.isclose(uncertainty.alpha, 0.1)]
    ci_rows = []
    for row in block.itertuples():
        ci_rows.append([NAME.get(row.dataset, tex(row.dataset)), row.horizon, NAME.get(row.model, tex(row.model)), LABEL[row.baseline], row.metric,
                        f"{row.mean:.4f}", f"[{row.ci_low:.4f}, {row.ci_high:.4f}]", f"{row.n_origins / row.block_len:.1f}"])
    table(tables / f"tab_{prefix}_ci.tex", ["Dataset", "$H$", "Model", "Baseline", "Metric", r"$\Delta$", r"95\% CI", "Blocks"], ci_rows, "lrlllrlr", long=True)
    extra_rows = []
    extra = uncertainty[(uncertainty.block_multiplier == 1) & uncertainty.kind.isin(["nested", "ratio_of_means"])
                        & np.isclose(uncertainty.alpha, 0.1)]
    for row in extra.itertuples():
        comparison = ("Coarse phase+State minus Coarse phase" if row.kind == "nested"
                      else "State/Flat paired minus 1")
        extra_rows.append([NAME.get(row.dataset, tex(row.dataset)), row.horizon, NAME.get(row.model, tex(row.model)), comparison, row.metric,
                           f"{row.mean:.4f}", f"[{row.ci_low:.4f}, {row.ci_high:.4f}]"])
    table(tables / f"tab_{prefix}_additional_ci.tex", ["Dataset", "$H$", "Model", "Comparison", "Metric",
          r"$\Delta$", r"95\% CI"], extra_rows, "lrlllrl", long=True)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    line_styles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-"]

    def _plot_cov_width(subset_cells, stem: str) -> None:
        fig, axes = plt.subplots((len(subset_cells) + 1) // 2, 2, figsize=(8, 2.7 * ((len(subset_cells) + 1) // 2)), squeeze=False)
        for ax, ((dataset, horizon, model), group) in zip(axes.flat, subset_cells):
            for idx_m, method in enumerate(methods):
                color = COLORS[METHODS.index(method)]
                ls = line_styles[idx_m % len(line_styles)]
                rows = group[group.method == method].sort_values("alpha")
                ax.plot(rows.coverage, rows.width, ls=ls, label=LABEL[method], color=color, lw=1.15)
                for row in rows.itertuples():
                    ax.plot(row.coverage, row.width, marker={0.05: "^", 0.1: "o", 0.2: "s"}[row.alpha], color=color, ms=4)
            ax.set(title=f"{dataset}, H={horizon}, {model}", xlabel="Empirical cellwise coverage", ylabel="Width (training SD units)")
        for ax in list(axes.flat)[len(subset_cells):]:
            ax.set_visible(False)
        axes[0, 0].legend(ncol=2, fontsize=7.5)
        fig.legend(handles=[Line2D([], [], color="#333333", marker=m, linestyle="none", label=f"alpha={a}")
                            for a, m in ((0.05, "^"), (0.10, "o"), (0.20, "s"))], loc="upper center", ncol=3)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        save(fig, figdir, stem)

    cells = list(frame.groupby(["dataset", "horizon", "model"]))
    _plot_cov_width(cells, f"{prefix}_coverage_width")
    if prefix == "cluster":
        for ds_tag in ("ECL", "solar"):
            sub_cells = [c for c in cells if c[0][0] == ds_tag]
            if sub_cells:
                _plot_cov_width(sub_cells, f"{prefix}_coverage_width_{ds_tag}")

    # Plot available phase results; do not label another dataset as ECL.
    def _plot_phase_eff(subset_cells, stem: str) -> None:
        fig, axes = plt.subplots((len(subset_cells) + 1) // 2, 2, figsize=(8, 2.5 * ((len(subset_cells) + 1) // 2)), squeeze=False)
        for ax, ((dataset, horizon, model), group) in zip(axes.flat, subset_cells):
            group = group.sort_values("phase")
            ax.plot(group.phase, group.state_minus_baseline, "o-", ms=3)
            ax.axhline(0, color="#777777", lw=0.7)
            ax.set(title=f"{dataset}, H={horizon}, {model}", xlabel="Phase of first target", ylabel="State minus Flat Winkler")
        fig.tight_layout()
        for ax in list(axes.flat)[len(subset_cells):]:
            ax.set_visible(False)
        save(fig, figdir, stem)

    select = phases[(phases.baseline == "flat_paired") & (phases.metric == "winkler") & np.isclose(phases.alpha, 0.1)]
    cells_phase = list(select.groupby(["dataset", "horizon", "model"]))
    _plot_phase_eff(cells_phase, f"{prefix}_phase_effects")
    if prefix == "cluster":
        for ds_tag in ("ECL", "solar"):
            sub_phase = [c for c in cells_phase if c[0][0] == ds_tag]
            if sub_phase:
                _plot_phase_eff(sub_phase, f"{prefix}_phase_effects_{ds_tag}")

    diagnostics = []
    for run_name, sdir in ordered_score_dirs:
        path = sdir / "diagnostics.json"
        if path.is_file():
            run = runs_by_name[run_name]
            diagnostics.append((path, run, json.loads(path.read_text())))
    # One seed per cell, selected by seed number before seeing diagnostic values.
    chosen = {}
    for path, run, data in diagnostics:
        key = (run["dataset"], run["horizon"])
        if key not in chosen or run["seed"] < chosen[key][1]["seed"]:
            chosen[key] = (path, run, data)
    fig, axes = plt.subplots(max(1, (len(chosen) + 1) // 2), 2, figsize=(8, 2.5 * max(1, (len(chosen) + 1) // 2)), squeeze=False)
    for ax, (key, (_, run, data)) in zip(axes.flat, sorted(chosen.items())):
        counts = np.asarray(data["cluster_phase_counts"], dtype=float)
        proportions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        im = ax.pcolormesh(proportions, cmap="Blues", shading="flat", edgecolors="none")
        ax.set_yticks(np.arange(proportions.shape[0]) + 0.5, [str(i) for i in range(proportions.shape[0])])
        ax.set(title=f"{key[0]}, H={key[1]}, seed {run['seed']}: NMI={data['cluster_phase_nmi']:.3f}",
               xlabel="Phase of first target", ylabel="State cluster")
        cbar = fig.colorbar(im, ax=ax, label="Phase fraction within cluster")
        cbar.solids.set_rasterized(False)
    fig.tight_layout()
    for ax in list(axes.flat)[len(chosen):]:
        ax.set_visible(False)
    save(fig, figdir, f"{prefix}_cluster_phase")

    def _plot_paired_ci(sub_plot: pd.DataFrame, stem: str) -> None:
        fig, ax = plt.subplots(figsize=(6.5, max(3, 0.22 * len(sub_plot))))
        if not sub_plot.empty:
            ys = np.arange(len(sub_plot))
            ax.hlines(ys, sub_plot.ci_low.to_numpy(), sub_plot.ci_high.to_numpy(), colors="#0072b2")
            solid = (sub_plot.n_origins / sub_plot.block_len >= 10).to_numpy()
            means_arr = sub_plot["mean"].to_numpy()
            if np.any(solid):
                ax.plot(means_arr[solid], ys[solid], "o", color="#d55e00", ms=4, mfc="#d55e00", ls="none")
            if np.any(~solid):
                ax.plot(means_arr[~solid], ys[~solid], "o", color="#d55e00", ms=4, mfc="white", ls="none")
        ax.set_yticks(range(len(sub_plot)), [f"{r.dataset} H={r.horizon}, {r.model}, {LABEL[r.baseline]}" for r in sub_plot.itertuples()])
        ax.axvline(0, color="#777777", lw=0.7)
        ax.set(xlabel="State minus baseline Winkler (95% moving-block CI)")
        fig.tight_layout()
        save(fig, figdir, stem)

    plot = block[(block.metric == "winkler") & block.baseline.isin(["flat_paired", "flat_full", "phase", "phase_coarse", "flat_scaled", "aci"])]
    _plot_paired_ci(plot, f"{prefix}_paired_ci")
    if prefix == "cluster":
        for ds_tag in ("ECL", "solar"):
            sub_ci = plot[plot.dataset == ds_tag]
            if not sub_ci.empty:
                _plot_paired_ci(sub_ci, f"{prefix}_paired_ci_{ds_tag}")
    completed = sum(r["status"] == "completed" for r in inventory)
    blocked = sum(r["status"] == "blocked" for r in inventory)
    (gen / f"{prefix}_status.tex").write_text(
        f"The follow-up completed {completed} frozen-checkpoint runs and {len(frame)} method--alpha cell summaries. "
        f"It recorded {blocked} selected runs as blocked by missing weights. Every test split in it was scored before.\n", encoding="utf-8")
    tag = TAG[prefix]
    current = frame[np.isclose(frame.alpha, 0.1)]
    phase_scores = current.pivot(index=["dataset", "horizon", "model"], columns="method", values="winkler")
    coverage = current.pivot(index=["dataset", "horizon", "model"], columns="method", values="coverage")
    loss = 100 * (coverage["phase"] - coverage["state"])
    exchange = phase_scores.loc[("exchange_rate", 96, "cissn")] if ("exchange_rate", 96, "cissn") in phase_scores.index else None
    macros = {"Runs": completed, "Cells": len(phase_scores),
              "PhaseWins": int((phase_scores.state < phase_scores.phase).sum()),
              "CoverageLossMin": f"{loss.min():.2f}", "CoverageLossMax": f"{loss.max():.2f}"}
    if exchange is not None:
        macros["ExchangeFullLoss"] = f"{100 * (exchange.state / exchange.flat_full - 1):.2f}"
    count_groups = {}
    for run_name, sdir in ordered_score_dirs:
        path = sdir / "calibration_alpha0.1.json"
        if path.is_file():
            run = runs_by_name[run_name]
            count_groups.setdefault((run["dataset"], run["horizon"], run["model"]), []).append(json.loads(path.read_text()))
    count_rows = []
    for (dataset, horizon, model), values in sorted(count_groups.items()):
        phase_counts = [n for value in values for n in value["phase"]["counts"].values()]
        cross_fallbacks = [sum(v is not None for k, v in value["phase_state"]["fallbacks"].items() if ":" in k) for value in values]
        count_rows.append([NAME.get(dataset, tex(dataset)), horizon, NAME.get(model, tex(model)), len(values[0]["paired_indices"]), values[0]["n_full"],
                           len(values[0]["phase"]["counts"]), f"{min(phase_counts)}--{max(phase_counts)}",
                           f"{min(cross_fallbacks)}--{max(cross_fallbacks)}"])
    table(tables / f"tab_{prefix}_counts.tex", ["Dataset", "$H$", "Model", "Paired", "Full", "Phase bins", "Counts/bin", "Cross fallbacks"], count_rows, "lrllrrrr")

    # Paired differences at alpha 0.1, relative to the comparator's mean score (fixed denominator).
    scores = current.set_index(["dataset", "horizon", "model", "method"])
    pairs = uncertainty[(uncertainty.block_multiplier == 1) & np.isclose(uncertainty.alpha, 0.1)
                        & (uncertainty.kind.isna() | (uncertainty.kind == "nested"))].copy()
    pairs["pair"] = np.where(pairs.kind == "nested", "nested", pairs.baseline)
    pairs = pairs.set_index(["dataset", "horizon", "model", "pair", "metric"])

    def relative(cell, pair):
        row = pairs.loc[(*cell, pair, "winkler")]
        base = scores.loc[(*cell, "phase_coarse" if pair == "nested" else pair), "winkler"]
        return [100 * row[key] / base for key in ("mean", "ci_low", "ci_high")]

    def interval(cell, pair):
        mean, low, high = relative(cell, pair)
        return f"${signed(mean)}$ [${signed(low)}$, ${signed(high)}$]"

    def label(cell):
        return [NAME.get(cell[0], tex(cell[0])), cell[1], NAME.get(cell[2], tex(cell[2]))]

    controls = [m for m in ("flat_paired", "flat_scaled", "phase", "phase_coarse") if m in methods]
    others = [m for m in ("flat_full", "aci") if m in methods] + (["nested"] if "phase_coarse_state" in methods else [])
    cell_keys = list(phase_scores.index)
    blocks = {cell: pairs.loc[(*cell, "flat_paired", "winkler"), "effective_blocks"] for cell in cell_keys}
    table(tables / f"tab_{prefix}_relative.tex",
          ["Dataset", "$H$", "Forecaster", "Blocks", *[LABEL[m] for m in controls]],
          [[*label(cell), f"{blocks[cell]:.1f}" + (r"$^\ast$" if blocks[cell] < 10 else ""),
            *[interval(cell, m) for m in controls]] for cell in cell_keys], "lrlr" + "l" * len(controls))
    table(tables / f"tab_{prefix}_relative_other.tex",
          ["Dataset", "$H$", "Forecaster", *[("Coarse phase+State minus Coarse phase" if m == "nested" else LABEL[m]) for m in others]],
          [[*label(cell), *[interval(cell, m) for m in others]] for cell in cell_keys], "lrl" + "l" * len(others))
    longest = int(frame.horizon.max())
    score_rows = []
    for cell in cell_keys:
        if cell[1] == longest and cell[2] == "cissn":
            flat = scores.loc[(*cell, "flat_paired")]
            for method in methods:
                row = scores.loc[(*cell, method)]
                score_rows.append([NAME.get(cell[0], tex(cell[0])), LABEL[method], f"{row.coverage:.3f}", f"{row.width:.3f}",
                                   f"{row.winkler:.3f}", f"{row.miss:.3f}", f"${signed(100 * (row.winkler / flat.winkler - 1))}$"])
    table(tables / f"tab_{prefix}_scores.tex", ["Dataset", "Calibrator", "Coverage", "Width", "Winkler", "Miss cost",
          r"Winkler vs.\ Flat paired (\%)"], score_rows, "llrrrrr")

    # Calibration-only calendar diagnostic, state-phase/residual NMI (origin-mean + step-wise), and per-origin gain correlation.
    calendar, nmi, resid_nmi, gain_corr = {}, {}, {}, {}
    first_step_nmi, mean_step_nmi, phase_h1_nmi, coarse_h1_nmi, cond_coarse_ami, cond_phase_ami = {}, {}, {}, {}, {}, {}
    for run_name, sdir in ordered_score_dirs:
        path = sdir / "calendar_diagnostic.json"
        if path.is_file():
            run = runs_by_name[run_name]
            calendar.setdefault((run["dataset"], run["horizon"], run["model"]), []).append(json.loads(path.read_text()))
        st_p = sdir / "state_alpha0.1.npy"
        fl_p = sdir / "flat_paired_alpha0.1.npy"
        ph_p = sdir / "phase_alpha0.1.npy"
        if st_p.is_file() and fl_p.is_file() and ph_p.is_file():
            run = runs_by_name[run_name]
            st_w = np.load(st_p)[:, 2]
            fl_w = np.load(fl_p)[:, 2]
            ph_w = np.load(ph_p)[:, 2]
            if np.std(st_w - fl_w) > 0 and np.std(ph_w - fl_w) > 0:
                corr_val = float(np.corrcoef(st_w - fl_w, ph_w - fl_w)[0, 1])
                gain_corr.setdefault((run["dataset"], run["horizon"], run["model"]), []).append(corr_val)
    for _, run, data in diagnostics:
        key = (run["dataset"], run["horizon"], run["model"])
        nmi.setdefault(key, []).append(data["cluster_phase_nmi"])
        if "cluster_residual_regime_nmi" in data:
            resid_nmi.setdefault(key, []).append(data["cluster_residual_regime_nmi"])
        if "first_step_resid_nmi" in data:
            first_step_nmi.setdefault(key, []).append(data["first_step_resid_nmi"])
        if "mean_step_resid_nmi" in data:
            mean_step_nmi.setdefault(key, []).append(data["mean_step_resid_nmi"])
        if "phase_first_step_resid_nmi" in data:
            phase_h1_nmi.setdefault(key, []).append(data["phase_first_step_resid_nmi"])
        if "coarse_phase_first_step_resid_nmi" in data:
            coarse_h1_nmi.setdefault(key, []).append(data["coarse_phase_first_step_resid_nmi"])
        if "cond_coarse_phase_resid_ami" in data:
            cond_coarse_ami.setdefault(key, []).append(data["cond_coarse_phase_resid_ami"])
        if "cond_phase_resid_ami" in data:
            cond_phase_ami.setdefault(key, []).append(data["cond_phase_resid_ami"])
    scale = {cell: [value["flat_scale"] for value in values if "flat_scale" in value] for cell, values in count_groups.items()}
    calendar_rows = []
    diag_export_rows = []
    for cell in cell_keys:
        values = [value for value in calendar.get(cell, []) if "profile_correlation" in value]
        if values and scale.get(cell):
            pcorr_mean = float(np.mean([v["profile_correlation"] for v in values]))
            arc_mean = float(np.mean([v["equal_arc_share"] for v in values]))
            km_vals = [v["kmeans_share"] for v in values if "kmeans_share" in v]
            rl_vals = [v["ranked_level_share"] for v in values if "ranked_level_share" in v]
            km_mean = float(np.mean(km_vals)) if km_vals else float("nan")
            rl_mean = float(np.mean(rl_vals)) if rl_vals else float("nan")
            pnmi_mean = float(np.mean(nmi[cell])) if cell in nmi else float("nan")
            rnmi_mean = float(np.mean(resid_nmi[cell])) if cell in resid_nmi else float("nan")
            h1nmi_mean = float(np.mean(first_step_nmi[cell])) if cell in first_step_nmi else float("nan")
            stepnmi_mean = float(np.mean(mean_step_nmi[cell])) if cell in mean_step_nmi else float("nan")
            ph1nmi_mean = float(np.mean(phase_h1_nmi[cell])) if cell in phase_h1_nmi else float("nan")
            ch1nmi_mean = float(np.mean(coarse_h1_nmi[cell])) if cell in coarse_h1_nmi else float("nan")
            ccami_mean = float(np.mean(cond_coarse_ami[cell])) if cell in cond_coarse_ami else float("nan")
            cpami_mean = float(np.mean(cond_phase_ami[cell])) if cell in cond_phase_ami else float("nan")
            gc_mean = float(np.mean(gain_corr[cell])) if cell in gain_corr else float("nan")
            calendar_rows.append([
                *label(cell), values[0]["period"],
                f"{pcorr_mean:.2f}",
                f"{arc_mean:.3f}",
                f"{km_mean:.3f}" if np.isfinite(km_mean) else "--",
                f"{rl_mean:.3f}" if np.isfinite(rl_mean) else "--",
                f"{values[0]['random_group_reference']:.2f}",
                f"{pnmi_mean:.3f}" if np.isfinite(pnmi_mean) else "--",
                f"{rnmi_mean:.3f}" if np.isfinite(rnmi_mean) else "--",
                f"{h1nmi_mean:.3f}" if np.isfinite(h1nmi_mean) else "--",
                f"{stepnmi_mean:.3f}" if np.isfinite(stepnmi_mean) else "--",
                f"{ccami_mean:+.3f}" if np.isfinite(ccami_mean) else "--",
                f"{gc_mean:+.3f}" if np.isfinite(gc_mean) else "--",
                f"{min(scale[cell]):.2f}--{max(scale[cell]):.2f}",
            ])
            row_dict = {
                "suite": prefix,
                "dataset": cell[0],
                "horizon": cell[1],
                "model": cell[2],
                "blocks": float(blocks[cell]),
                "profile_corr": pcorr_mean,
                "equal_arc_share": arc_mean,
                "kmeans_share": km_mean,
                "ranked_level_share": rl_mean,
                "phase_nmi": pnmi_mean,
                "resid_nmi": rnmi_mean,
                "first_step_resid_nmi": h1nmi_mean,
                "mean_step_resid_nmi": stepnmi_mean,
                "phase_first_step_resid_nmi": ph1nmi_mean,
                "coarse_phase_first_step_resid_nmi": ch1nmi_mean,
                "cond_coarse_resid_ami": ccami_mean,
                "cond_phase_resid_ami": cpami_mean,
                "gain_corr": gc_mean,
            }
            for m in controls:
                m_mean, m_lo, m_hi = relative(cell, m)
                row_dict[f"{m}_rel"] = m_mean
                row_dict[f"{m}_lo"] = m_lo
                row_dict[f"{m}_hi"] = m_hi
                row_dict[f"{m}_tex"] = interval(cell, m)
            diag_export_rows.append(row_dict)
    table(tables / f"tab_{prefix}_calendar.tex",
          ["Dataset", "$H$", "Forecaster", "Per.", "Prof.\\ $r$", "Eq.-arc", "K-means", "Level-rank",
           "Chance", "Phase NMI", "Orig.\\ R-NMI", "$h=1$ R-NMI", "Step R-NMI", "Cond.\\ AMI", "Gain $r$", "Flat $\\rho$"],
          calendar_rows, "lrlrrrrrrrrrrrrl")
    if diag_export_rows:
        pd.DataFrame(diag_export_rows).to_csv(gen / f"{prefix}_diagnostics.csv", index=False)

    # One macro per reported number, named <suite><dataset><horizon><forecaster><quantity>.
    runs = pd.read_csv(args.results / "runs.csv")
    for cell in cell_keys:
        if cell[0] not in MACRO or cell[1] not in MACRO or cell[2] not in MACRO:
            continue
        name = MACRO[cell[0]] + MACRO[cell[1]] + MACRO[cell[2]]
        # The intervals cover origin sampling only, so the per-seed sign is reported beside them.
        seeds = runs[(runs.dataset == cell[0]) & (runs.horizon == cell[1]) & (runs.model == cell[2])
                     & np.isclose(runs.alpha, 0.1)].pivot(index="seed", columns="method", values="winkler")
        flat = scores.loc[(*cell, "flat_paired")]
        macros[name + "Origins"] = int(flat.n_origins)
        macros[name + "Blocks"] = f"{blocks[cell]:.1f}"
        macros[name + "Mse"] = f"{flat.mse:.3f}"
        for method in methods:
            row = scores.loc[(*cell, method)]
            macros.update({name + camel(method) + "Cov": f"{row.coverage:.3f}", name + camel(method) + "Width": f"{row.width:.3f}",
                           name + camel(method) + "Winkler": f"{row.winkler:.3f}", name + camel(method) + "Miss": f"{row.miss:.3f}",
                           name + camel(method) + "RelFlat": signed(100 * (row.winkler / flat.winkler - 1)),
                           name + camel(method) + "WidthRelFlat": signed(100 * (row.width / flat.width - 1))})
        for pair in [m for m in methods if m != "state"] + (["nested"] if "phase_coarse_state" in methods else []):
            stem = name + ("Nested" if pair == "nested" else "Vs" + camel(pair))
            base = "phase_coarse" if pair == "nested" else pair
            macros.update(zip((stem + "Rel", stem + "Lo", stem + "Hi"), map(signed, relative(cell, pair))))
            macros[stem + "CovPp"] = signed(100 * pairs.loc[(*cell, pair, "coverage"), "mean"])
            macros[stem + "WidthRel"] = signed(100 * pairs.loc[(*cell, pair, "width"), "mean"] / scores.loc[(*cell, base), "width"])
            if pair != "nested":
                macros[stem + "SeedsHigher"] = f"{int((seeds.state > seeds[pair]).sum())}/{len(seeds)}"
        # Reading outcome for ECL and Solar at the long horizon across all forecasters.
        if cell[0] in ("ECL", "solar") and cell[1] == longest and "flat_scaled" in methods:
            macros[name + "Outcome"] = reading_outcome({control: (pairs.loc[(*cell, control, "winkler"), "ci_low"],
                                                                  pairs.loc[(*cell, control, "winkler"), "ci_high"])
                                                        for control in (*CALENDAR, "flat_scaled")})
        values = [value for value in calendar.get(cell, []) if "profile_correlation" in value]
        if values and scale.get(cell):
            macros.update({name + "ProfileCorr": f"{np.mean([v['profile_correlation'] for v in values]):.2f}",
                           name + "ArcShare": f"{np.mean([v['equal_arc_share'] for v in values]):.2f}",
                           name + "ArcShareThree": f"{np.mean([v['equal_arc_share'] for v in values]):.3f}",
                           name + "ClusterPhaseNmi": f"{np.mean(nmi[cell]):.2f}",
                           name + "ClusterPhaseNmiThree": f"{np.mean(nmi[cell]):.3f}",
                           name + "ScaleRange": " to ".join(sorted({f"{min(scale[cell]):.2f}", f"{max(scale[cell]):.2f}"}))})
            km_vals = [v["kmeans_share"] for v in values if "kmeans_share" in v]
            rl_vals = [v["ranked_level_share"] for v in values if "ranked_level_share" in v]
            if km_vals:
                macros[name + "KmeansShare"] = f"{np.mean(km_vals):.3f}"
            if rl_vals:
                macros[name + "LevelRankShare"] = f"{np.mean(rl_vals):.3f}"
        if cell in resid_nmi:
            rn = float(np.mean(resid_nmi[cell]))
            macros[name + "ClusterResidNmi"] = f"{rn:.3f}"
            if cell in nmi and rn > 0:
                macros[name + "PhaseOverResidRatio"] = f"{np.mean(nmi[cell]) / rn:.0f}"
                macros[name + "PhaseOverResidRatioOne"] = f"{np.mean(nmi[cell]) / rn:.1f}"
        if cell in first_step_nmi:
            h1n = float(np.mean(first_step_nmi[cell]))
            macros[name + "FirstStepResidNmi"] = f"{h1n:.3f}"
            if cell in nmi and h1n > 0:
                macros[name + "PhaseOverFirstStepRatio"] = f"{np.mean(nmi[cell]) / h1n:.1f}"
        if cell in mean_step_nmi:
            msn = float(np.mean(mean_step_nmi[cell]))
            macros[name + "MeanStepResidNmi"] = f"{msn:.3f}"
            if cell in nmi and msn > 0:
                macros[name + "PhaseOverMeanStepRatio"] = f"{np.mean(nmi[cell]) / msn:.1f}"
        if cell in phase_h1_nmi:
            macros[name + "PhaseFirstStepResidNmi"] = f"{float(np.mean(phase_h1_nmi[cell])):.3f}"
        if cell in coarse_h1_nmi:
            macros[name + "CoarsePhaseFirstStepResidNmi"] = f"{float(np.mean(coarse_h1_nmi[cell])):.3f}"
        if cell in cond_coarse_ami:
            macros[name + "CondCoarseResidAmi"] = f"{float(np.mean(cond_coarse_ami[cell])):.3f}"
        if cell in cond_phase_ami:
            macros[name + "CondPhaseResidAmi"] = f"{float(np.mean(cond_phase_ami[cell])):.3f}"
        if cell in gain_corr:
            macros[name + "GainCorr"] = f"{np.mean(gain_corr[cell]):+.3f}"
        # Multi-alpha (alpha=0.05) coverage-matched check macros when available.
        at_05 = frame[(frame.dataset == cell[0]) & (frame.horizon == cell[1]) & (frame.model == cell[2])
                      & np.isclose(frame.alpha, 0.05)].set_index("method")
        if not at_05.empty:
            for method in methods:
                if method in at_05.index:
                    r05 = at_05.loc[method]
                    macros[name + camel(method) + "AlphaZeroFiveCov"] = f"{r05.coverage:.3f}"
                    macros[name + camel(method) + "AlphaZeroFiveWidth"] = f"{r05.width:.3f}"
                    macros[name + camel(method) + "AlphaZeroFiveWinkler"] = f"{r05.winkler:.3f}"
        # Block-multiplier m=4 sensitivity for State minus Flat paired when present.
        m4_fixed = uncertainty[(uncertainty.dataset == cell[0]) & (uncertainty.horizon == cell[1])
                               & (uncertainty.model == cell[2]) & (uncertainty.baseline == "flat_paired")
                               & (uncertainty.metric == "winkler") & np.isclose(uncertainty.alpha, 0.1)
                               & (uncertainty.block_multiplier == 4) & uncertainty.kind.isna()]
        if not m4_fixed.empty:
            r4 = m4_fixed.iloc[0]
            base_w = float(flat.winkler)
            if np.isfinite(r4.ci_low) and np.isfinite(r4.ci_high):
                macros[name + "MFourBlocks"] = f"{r4.effective_blocks:.1f}"
                macros[name + "MFourLo"] = signed(100 * r4.ci_low / base_w)
                macros[name + "MFourHi"] = signed(100 * r4.ci_high / base_w)
        m4_ratio = uncertainty[(uncertainty.dataset == cell[0]) & (uncertainty.horizon == cell[1])
                               & (uncertainty.model == cell[2]) & (uncertainty.baseline == "flat_paired")
                               & (uncertainty.metric == "winkler") & np.isclose(uncertainty.alpha, 0.1)
                               & (uncertainty.block_multiplier == 4) & (uncertainty.kind == "ratio_of_means")]
        if not m4_ratio.empty:
            r4r = m4_ratio.iloc[0]
            if np.isfinite(r4r.ci_low) and np.isfinite(r4r.ci_high):
                macros[name + "MFourRatioLo"] = signed(100 * r4r.ci_low)
                macros[name + "MFourRatioHi"] = signed(100 * r4r.ci_high)
    all_scales = [c for values in scale.values() for c in values]
    macros["ScaleRuns"] = len(all_scales)
    macros["ScaleAtLimit"] = int(sum(np.isclose(c, 0.8) or np.isclose(c, 1.2) for c in all_scales))
    macros["CalendarFallbacks"] = sum(v is not None for values in count_groups.values() for value in values
                                      for control in CALENDAR if control in value and "fallbacks" in value[control]
                                      for v in value[control]["fallbacks"].values())
    # Frozen reloads against the stored State and paired Flat per-origin scores.
    reports = [(runs_by_name[run_name], json.loads(path.read_text()))
               for run_name, sdir in ordered_score_dirs
               for path in sorted(sdir.glob("reproduction_*.json"))]
    if reports and all("metrics" in report for _, report in reports):
        macros["ReproScoreDrift"] = sci(max(report["metrics"][m]["max_relative_drift"] for _, report in reports for m in ("width", "winkler")))
        macros["ReproCoverageDrift"] = sci(max(report["metrics"]["coverage"]["max_relative_drift"] for _, report in reports))
        for run, report in reports:
            if run["dataset"] in MACRO and run["horizon"] in MACRO:
                macros[MACRO[run["dataset"]] + MACRO[run["horizon"]] + "ReproOrigins"] = report["n_common_origins"]
    (gen / f"{prefix}_numbers.tex").write_text(
        "".join(rf"\newcommand{{\{tag}{key}}}{{{value}}}" + "\n" for key, value in macros.items()), encoding="utf-8")
    print(f"Wrote tables and four figure pairs from {len(frame)} measured summaries.")


if __name__ == "__main__":
    main()
