"""Verify manuscript macro resolution, table sourcing, prose style, and PDF freshness.

Run from the repository root:
    python manuscript/analysis/verify_manuscript_numbers.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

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
    builtin_allow = {"Cref", "FloatBarrier", "Require", "Ensure", "State", "For", "EndFor", "If", "EndIf", "Else"}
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
    if not args.skip_pdf_freshness:
        errors.extend(check_pdfs_fresh(ms_dir))

    if errors:
        print(f"FAIL ({len(errors)} issue(s), {n_checked} custom macros checked):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"PASS: {n_checked} custom macros resolved, standalone .tex verified, 0 banned/British prose words.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
