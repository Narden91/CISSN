"""Tests for manuscript macro resolution, table sourcing, and prose hygiene checks."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_manuscript_numbers",
        ROOT / "manuscript" / "analysis" / "verify_manuscript_numbers.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_main_manuscript_passes_verification() -> None:
    mod = _load_verifier()
    rc = mod.main(["--manuscript-dir", str(ROOT / "manuscript"), "--skip-pdf-freshness"])
    assert rc == 0


def test_verifier_catches_tampered_macros_external_inputs_and_banned_words(tmp_path: Path) -> None:
    mod = _load_verifier()

    bad_tex = tmp_path / "main.tex"
    bad_tex.write_text(
        "\\documentclass{article}\n"
        "\\newcommand{\\KnownVal}{1.0}\n"
        "\\newcommand{\\KnownVal}{2.0}\n"
        "\\input{tables/external_tab}\n"
        "\\begin{document}\n"
        "This novel mechanistic framework uses \\KnownVal{} and \\UnknownMacro{} --- standardised artefacts.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    macro_errs, checked = mod.check_macros(bad_tex)
    assert checked >= 2
    assert any("UnknownMacro" in e for e in macro_errs)
    assert any("Duplicate macro" in e for e in macro_errs)

    sc_errs = mod.check_self_contained(bad_tex)
    assert any("external_tab" in e for e in sc_errs)

    prose_errs = mod.check_prose_style(bad_tex)
    assert any("novel" in e for e in prose_errs)
    assert any("mechanistic" in e for e in prose_errs)
    assert any("framework" in e for e in prose_errs)
    assert any("standardised" in e for e in prose_errs)
    assert any("artefacts" in e for e in prose_errs)
    assert any("Em-dash" in e for e in prose_errs)

    bib_p = tmp_path / "refs.bib"
    bib_p.write_text("@article{cited2024, title={A}}\n@article{orphan2024, title={B}}\n", encoding="utf-8")
    cite_tex = tmp_path / "cite_main.tex"
    cite_tex.write_text("\\begin{document}\\citep{cited2024}\\end{document}\n", encoding="utf-8")
    bib_errs = mod.check_bib_orphans(cite_tex, bib_p)
    assert any("orphan2024" in e for e in bib_errs)


def test_verifier_catches_tampered_canonical_numbers(tmp_path: Path) -> None:
    mod = _load_verifier()
    src = (ROOT / "manuscript" / "main.tex").read_text(encoding="utf-8")
    tampered = src.replace(
        r"\newcommand{\RemHfourCovQaciMeanPp}{1.08}",
        r"\newcommand{\RemHfourCovQaciMeanPp}{0.55}",
        1,
    ).replace("[2.60, 4.64]", "[1.10, 4.64]", 1)
    assert tampered != src
    (tmp_path / "main.tex").write_text(tampered, encoding="utf-8")

    errs = mod.check_canonical_numbers(tmp_path, root=ROOT)
    assert any("RemHfourCovQaciMeanPp" in e for e in errs)
    assert any("Traffic DLinear Holm 97.5% CI" in e for e in errs)
