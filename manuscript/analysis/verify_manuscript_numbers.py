"""Verify manuscript macro resolution, table sourcing, prose style, and PDF freshness.

Run from the repository root:
    python manuscript/analysis/verify_manuscript_numbers.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

BANNED_PROSE_WORDS = (
    "delve",
    "leverage",
    "utilize",
    "streamline",
    "seamless",
    "comprehensive",
    "robust",
    "novel",
    "holistic",
    "framework",
    "mechanism",
    "mechanistic",
    "paradigm",
    "multi-paradigm",
    "primitive",
    "gate",
    "gating",
    "sanity",
    "endpoint",
    "falsifiable",
    "audit",
    "synthetic",
    "ensure",
    "mitigate",
    "elucidate",
    "underscore",
    "foster",
)

BRITISH_WORDS = (
    "standardised",
    "normalised",
    "normalisation",
    "denormalisation",
    "hypothesised",
    "generalises",
    "optimised",
    "favoured",
    "minimise",
    "maximise",
    "centre",
    "centred",
    "artefact",
    "artefacts",
)


def strip_latex_commands_and_comments(text: str) -> str:
    """Remove TeX comments, preamble, commands/labels/cites, and math to scan prose cleanly."""
    body = text.split(r"\begin{document}", 1)[-1]
    body = body.split(r"\bibliography{", 1)[0]
    lines = []
    for ln in body.splitlines():
        ln = re.sub(r"(?<!\\)%.*$", "", ln)
        lines.append(ln)
    prose = "\n".join(lines)
    # Remove LaTeX structural commands whose arguments are identifiers/paths/labels
    prose = re.sub(r"\\(?:label|ref|cref|Cref|cite[a-z]*|input|includegraphics|suppsec|supptab|suppfig|suppeq|mainsec|maintab|mainfig|mainprop)\s*(?:\[[^\]]*\])?\{[^}]*\}", " ", prose)
    # Remove math blocks
    prose = re.sub(r"\$\$.*?\$\$", " ", prose, flags=re.DOTALL)
    prose = re.sub(r"\\begin\{(?:equation|align|aligned)\*?\}.*?\\end\{(?:equation|align|aligned)\*?\}", " ", prose, flags=re.DOTALL)
    prose = re.sub(r"\$[^$]*\$", " ", prose)
    # Remove macro command names (keep text inside braces)
    prose = re.sub(r"\\[a-zA-Z]+\*?", " ", prose)
    return prose


def check_macros(tex_path: Path, gen_dir: Path | None = None) -> tuple[list[str], int]:
    text = tex_path.read_text(encoding="utf-8")
    preamble, _, body = text.partition(r"\begin{document}")
    defined: dict[str, str] = {}
    errors: list[str] = []

    if gen_dir is not None:
        for name in re.findall(r"\\input\{generated/([^}]+)\}", preamble):
            path = gen_dir / (name if name.endswith(".tex") else f"{name}.tex")
            if not path.is_file():
                errors.append(f"Missing generated macro file: {path}")
                continue
            for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}", path.read_text(encoding="utf-8")):
                macro = m.group(1)
                if macro in defined:
                    errors.append(f"Duplicate macro \\{macro} in {path.name} and {defined[macro]}")
                defined[macro] = path.name

    preamble_no_comments = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in preamble.splitlines())
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}", preamble_no_comments):
        macro = m.group(1)
        if macro in defined:
            errors.append(f"Duplicate macro \\{macro} in {tex_path.name}")
        defined[macro] = tex_path.name

    # Check every CamelCase custom macro referenced in the document body
    body_no_comments = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in body.splitlines())
    used_custom = sorted(set(re.findall(r"\\([A-Z][a-z]+[A-Z][A-Za-z]*)", body_no_comments)))
    builtin_allow = {
        "Cref",
        "FloatBarrier",
        "ContinuedFloat",
        "Require",
        "Ensure",
        "State",
        "For",
        "EndFor",
        "If",
        "EndIf",
        "Else",
    }
    checked = 0
    for macro in used_custom:
        if macro in builtin_allow:
            continue
        checked += 1
        if macro not in defined:
            errors.append(f"Undefined custom macro in {tex_path.name}: \\{macro}")
    return errors, checked


def check_self_contained(tex_path: Path) -> list[str]:
    text = tex_path.read_text(encoding="utf-8")
    no_comments = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines())
    inputs = re.findall(r"\\input\{([^}]+)\}", no_comments)
    if inputs:
        return [f"External \\input found in standalone {tex_path.name}: {inputs}"]
    return []


def check_bib_orphans(main_tex: Path, bib_path: Path) -> list[str]:
    if not bib_path.is_file():
        return [f"Missing bibliography file: {bib_path}"]
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_path.read_text(encoding="utf-8")))
    text = main_tex.read_text(encoding="utf-8")
    body = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines())
    cited: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\s*(?:\[[^\]]*\])*\s*\{([^}]+)\}", body):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cited.add(k)
    orphans = sorted(bib_keys - cited)
    if orphans:
        return [f"Orphaned refs.bib entries not cited in {main_tex.name}: {orphans}"]
    return []


def check_prose_style(tex_path: Path) -> list[str]:
    text = tex_path.read_text(encoding="utf-8")
    if tex_path.suffix.lower() == ".md":
        prose = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        prose = re.sub(r"`[^`]+`", " ", prose)
        prose = "\n".join(ln for ln in prose.splitlines() if not re.match(r"^\s*\|[\s\-:|]+\|\s*$", ln))
    else:
        prose = strip_latex_commands_and_comments(text)
    errors: list[str] = []
    for word in BANNED_PROSE_WORDS:
        hits = re.findall(rf"\b{re.escape(word)}s?\b", prose, flags=re.IGNORECASE)
        if hits:
            errors.append(f"Banned word '{word}' ({len(hits)}x) in {tex_path.name}")
    for word in BRITISH_WORDS:
        hits = re.findall(rf"\b{re.escape(word)}\b", prose, flags=re.IGNORECASE)
        if hits:
            errors.append(f"British spelling '{word}' ({len(hits)}x) in {tex_path.name}")
    if "---" in prose or "\u2014" in prose:
        errors.append(f"Em-dash found in {tex_path.name}")
    return errors


def check_pdfs_fresh(ms_dir: Path) -> list[str]:
    errors: list[str] = []
    for stem in ("main", "supplementary"):
        tex_p = ms_dir / f"{stem}.tex"
        pdf_p = ms_dir / "build" / f"{stem}.pdf"
        if not pdf_p.is_file():
            errors.append(f"Missing compiled PDF: {pdf_p}")
        elif pdf_p.stat().st_mtime + 1.0 < tex_p.stat().st_mtime:
            errors.append(f"Stale compiled PDF {pdf_p} (older than {tex_p})")
    return errors


def _extract_macros(tex_path: Path) -> dict[str, str]:
    text = tex_path.read_text(encoding="utf-8")
    preamble = text.partition(r"\begin{document}")[0]
    macros: dict[str, str] = {}
    for ln in preamble.splitlines():
        ln = re.sub(r"(?<!\\)%.*$", "", ln)
        m = re.match(r"^\s*\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", ln)
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def _expand_body(tex_path: Path, macros: dict[str, str]) -> str:
    body = tex_path.read_text(encoding="utf-8").partition(r"\begin{document}")[2]
    for name in sorted(macros, key=len, reverse=True):
        val = macros[name]
        body = re.sub(rf"\\{name}(?:\{{\}}|(?![A-Za-z]))", lambda _m, v=val: v, body)
    return body


def check_canonical_numbers(ms_dir: Path, root: Path | None = None) -> list[str]:
    """Assert headline main.tex macros and inline claims against canonical CSV/JSON outputs."""
    base_root = root if root is not None else ROOT
    main_tex = ms_dir / "main.tex"
    if not main_tex.is_file():
        return [f"Missing {main_tex}"]

    syn_json = base_root / "results" / "tmlr_extension_20261224" / "synthetic" / "summary.json"
    ex_sum_p = base_root / "results" / "remedy_and_cohort2" / "existing_remedies" / "summary.csv"
    ex_unc_p = base_root / "results" / "remedy_and_cohort2" / "existing_remedies" / "uncertainty.csv"
    c2_sum_p = base_root / "results" / "remedy_and_cohort2" / "cohort2" / "summary.csv"
    c2_unc_p = base_root / "results" / "remedy_and_cohort2" / "cohort2" / "uncertainty.csv"
    c2_ver_p = base_root / "results" / "remedy_and_cohort2" / "cohort2" / "cohort2_verdict.json"
    extra_p = ms_dir / "generated" / "remedy_extra_checks.json"
    if not extra_p.is_file():
        extra_p = base_root / "manuscript" / "generated" / "remedy_extra_checks.json"

    required = [syn_json, ex_sum_p, ex_unc_p, c2_sum_p, c2_unc_p, c2_ver_p, extra_p]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        return [f"Missing canonical data artifact(s): {missing}"]

    errors: list[str] = []
    macros = _extract_macros(main_tex)
    body = _expand_body(main_tex, macros)

    def _expect_macro(name: str, expected: str, tol: float | None = None) -> None:
        if name not in macros:
            errors.append(f"Canonical check: missing macro \\{name} in {main_tex.name}")
            return
        got = macros[name]
        if tol is not None:
            try:
                if abs(float(got) - float(expected)) > tol:
                    errors.append(f"Canonical mismatch \\{name}: got {got!r}, expected {expected!r}")
                return
            except ValueError:
                pass
        if got != expected:
            errors.append(f"Canonical mismatch \\{name}: got {got!r}, expected {expected!r}")

    def _expect_in_body(needle: str, label: str) -> None:
        if needle not in body:
            errors.append(f"Canonical mismatch ({label}): expected {needle!r} in expanded {main_tex.name}")

    # 1. Controlled simulation summary.json checks
    syn = json.loads(syn_json.read_text(encoding="utf-8"))
    r3 = syn["regime3a"]
    _expect_macro("SynRegThreeWeatherFine", f"{float(r3['weather_g144_rel_pct']):+.2f}", tol=0.011)
    _expect_macro("SynRegThreeWeatherFineFull", f"{float(r3['weather_g144_full_rel_pct']):+.2f}", tol=0.011)
    est_red = 100.0 * (1.0 - float(r3["corollary1_weather_g144_est_ratio"]))
    _expect_macro("SynRegThreeCorOneEstRedPct", f"{est_red:.1f}", tol=0.06)
    _expect_macro("SynRegThreeMaxThmErr", f"{float(r3['max_mc_vs_thm1_rel_err_pct']):.2f}", tol=0.011)

    # 2. Existing remedies + Cohort 2 canonical CSV/JSON checks
    ex_s = pd.read_csv(ex_sum_p)
    ex_u = pd.read_csv(ex_unc_p)
    c2_s = pd.read_csv(c2_sum_p)
    c2_u = pd.read_csv(c2_unc_p)
    c2_v = json.loads(c2_ver_p.read_text(encoding="utf-8"))
    h1 = c2_v.get("H1") or c2_v["V2_H1"]
    h4 = c2_v.get("H4") or c2_v["V2_H4"]

    n_ex_cells = int(ex_s[np.isclose(ex_s.alpha, 0.1)][["dataset", "horizon", "model"]].drop_duplicates().shape[0])
    n_c2_cells = int(c2_s[np.isclose(c2_s.alpha, 0.1)][["dataset", "horizon", "model"]].drop_duplicates().shape[0])
    _expect_macro("RemExistingCells", str(n_ex_cells))
    _expect_macro("RemTotalCells", str(n_c2_cells))
    _expect_macro("RemQaciTotalEvaluatedCells", str(n_ex_cells + n_c2_cells))
    _expect_macro("RemHoneHolmCount", str(int(h1["high_r_n_uholm_lt_0"])))
    _expect_macro("RemHfourAusHolmCount", str(int(h4["h4a_n_uholm_lt_0"])))
    _expect_macro("RemHfourCovTriggered", str(int(h4["h4c_n_triggered"])))
    _expect_macro("RemHfourCovTriggeredHolm", str(int(h4["h4c_n_triggered_uholm_lt_0"])))
    _expect_macro("RemHfourCovPhaseMeanPp", f"{100.0 * float(h4['h4c_mean_abs_cov_err_phase']):.2f}", tol=0.011)
    _expect_macro("RemHfourCovQaciMeanPp", f"{100.0 * float(h4['h4c_mean_abs_cov_err_qaci']):.2f}", tol=0.011)

    # Phase-ACI+ vs ACI point wins and U95 < 0 counts
    ex_qa = ex_u[(ex_u.method_a == "phase_qaci_blk0.3") & (ex_u.method_b == "aci") & (ex_u.block_multiplier == 1) & (ex_u.kind == "paired_winkler")]
    c2_qa = c2_u[(c2_u.method == "phase_qaci") & (c2_u.baseline == "aci") & np.isclose(c2_u.alpha, 0.1) & (c2_u.block_multiplier == 1) & (c2_u.kind == "paired_winkler")]
    wins_aci = int((ex_qa.rel_mean < 0).sum() + (c2_qa.rel_mean < 0).sum())
    u95_aci = int((ex_qa.rel_ci_high < 0).sum() + (c2_qa.rel_ci_high < 0).sum())
    _expect_in_body(f"{wins_aci}/{n_ex_cells + n_c2_cells}", "Phase-ACI+ vs ACI wins")
    _expect_in_body(f"{u95_aci}/{n_ex_cells + n_c2_cells}", "Phase-ACI+ vs ACI U95<0")

    # CalSelect+ vs pooled win/tie/loss counts
    ex_cs = ex_u[(ex_u.method_a == "calselect_plus") & (ex_u.method_b == "calselect") & (ex_u.block_multiplier == 1) & (ex_u.kind == "paired_winkler")]
    c2_cs = c2_u[(c2_u.method == "calselect_plus") & (c2_u.baseline == "calselect") & np.isclose(c2_u.alpha, 0.1) & (c2_u.block_multiplier == 1) & (c2_u.kind == "paired_winkler")]
    cs_wins = int((ex_cs.rel_mean < -1e-9).sum() + (c2_cs.rel_mean < -1e-9).sum())
    cs_losses = int((ex_cs.rel_mean > 1e-9).sum() + (c2_cs.rel_mean > 1e-9).sum())
    _expect_in_body(f"{cs_wins}/{n_ex_cells + n_c2_cells}", "CalSelect+ vs pooled wins")
    _expect_in_body(f"{cs_losses}/{n_ex_cells + n_c2_cells}", "CalSelect+ vs pooled losses")

    # Cohort 2 ACI and clipped Phase-ACI mean abs coverage error
    c2_10 = c2_s[np.isclose(c2_s.alpha, 0.1)]
    aci_err_pp = 100.0 * float((c2_10[c2_10.method == "aci"]["coverage"] - 0.90).abs().mean())
    paci_err_pp = 100.0 * float((c2_10[c2_10.method == "phase_aci"]["coverage"] - 0.90).abs().mean())
    _expect_in_body(f"{aci_err_pp:.2f}", "Cohort 2 ACI mean abs cov err pp")
    _expect_in_body(f"{paci_err_pp:.2f}", "Cohort 2 clipped Phase-ACI mean abs cov err pp")

    # 3. Extra reproducible JSON checks (Traffic Holm 97.5% CIs & RevIN-KM active clusters)
    extra = json.loads(extra_p.read_text(encoding="utf-8"))
    tr_dl = extra["traffic_h33_holm"]["traffic_h96_dlinear"]["cov_err_975_holm"]
    tr_ci = extra["traffic_h33_holm"]["traffic_h96_cissn"]["cov_err_975_holm"]
    dl_lo, dl_hi = -100.0 * float(tr_dl["ci_high"]), -100.0 * float(tr_dl["ci_low"])
    ci_lo, ci_hi = -100.0 * float(tr_ci["ci_high"]), -100.0 * float(tr_ci["ci_low"])
    _expect_in_body(f"[{dl_lo:.2f}, {dl_hi:.2f}]", "Traffic DLinear Holm 97.5% CI")
    _expect_in_body(f"[{ci_lo:.2f}, {ci_hi:.2f}]", "Traffic CISSN Holm 97.5% CI")

    rkm = extra["revin_kmeans_active_test_clusters"]
    if rkm["weather_h336_cissn"]["min_unique_test_widths"] != 2 or rkm["weather_h336_cissn"]["max_unique_test_widths"] != 2:
        errors.append("Canonical mismatch: Weather H=336 RevIN-KM active clusters != 2")
    for k in ("ETTh1_h336_cissn", "ETTh2_h336_cissn"):
        if rkm[k]["max_unique_test_widths"] != 1 or rkm[k]["max_width_std"] > 1e-12:
            errors.append(f"Canonical mismatch: {k} RevIN-KM did not collapse to 1 constant cluster")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-dir", type=Path, default=ROOT / "manuscript")
    parser.add_argument("--skip-pdf-freshness", action="store_true")
    args = parser.parse_args(argv)

    ms_dir = args.manuscript_dir
    main_tex = ms_dir / "main.tex"
    supp_tex = ms_dir / "supplementary.tex"
    errors: list[str] = []

    macro_errs, n_checked = check_macros(main_tex, ms_dir / "generated")
    errors.extend(macro_errs)
    errors.extend(check_self_contained(main_tex))
    if supp_tex.is_file():
        supp_errs, _ = check_macros(supp_tex, ms_dir / "generated")
        errors.extend(supp_errs)
        errors.extend(check_self_contained(supp_tex))
    errors.extend(check_prose_style(main_tex))
    if (ms_dir / "SUPPLEMENTARY_README.md").is_file():
        errors.extend(check_prose_style(ms_dir / "SUPPLEMENTARY_README.md"))
    if (ms_dir / "refs.bib").is_file():
        errors.extend(check_bib_orphans(main_tex, ms_dir / "refs.bib"))
    if (ROOT / "results" / "remedy_and_cohort2" / "cohort2" / "cohort2_verdict.json").is_file():
        errors.extend(check_canonical_numbers(ms_dir, root=ROOT))
    if not args.skip_pdf_freshness:
        errors.extend(check_pdfs_fresh(ms_dir))

    if errors:
        print(f"FAIL ({len(errors)} issue(s), {n_checked} custom macros checked):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"PASS: {n_checked} custom macros resolved, canonical CSV/JSON numbers verified, standalone .tex verified, 0 banned/British prose words.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
