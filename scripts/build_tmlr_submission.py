"""Build and verify the anonymised TMLR submission bundle.

Creates two deliverables under ``submission/`` (without modifying any tracked
repository file in place):

1. ``submission/tmlr_manuscript.pdf`` (copied from ``manuscript/build/main.pdf``)
2. ``submission/supplementary_material.zip`` (deterministic DEFLATE level 6
   archive under 100 MB, with staged-only PII sanitisation and full offline
   regeneration support)

Run from the repository root:
    python scripts/build_tmlr_submission.py
    python scripts/build_tmlr_submission.py --smoke-test-repro
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DETERMINISTIC_ZIP_TIME = (2026, 11, 28, 0, 0, 0)

ALLOWED_DOCS = (
    "prespecification.md",
    "prespecification_solar.md",
    "prespecification_prospective_20261224.md",
    "protocol_cohort2_aus_beijing.md",
    "architecture.md",
    "datasets.md",
    "flow.md",
    "methodology.md",
)

EXCLUDED_TEST_FILES = {
    "test_slurm_scripts.py",
    "test_paper_jobs.py",
}

EXCLUDED_SCRIPT_FILES = {
    "build_tmlr_submission.py",
}

EXCLUDED_MANUSCRIPT_ROOT_FILES = {
    "submission_metadata.md",
    "SUPPLEMENTARY_README.md",
    "README.md",
    "main.pdf",
    "main.aux",
    "main.bbl",
    "main.blg",
    "main.fdb_latexmk",
    "main.fls",
    "main.log",
    "main.out",
    "main.synctex.gz",
    "supplementary.pdf",
    "supplementary.aux",
    "supplementary.bbl",
    "supplementary.blg",
    "supplementary.fdb_latexmk",
    "supplementary.fls",
    "supplementary.log",
    "supplementary.out",
    "supplementary.synctex.gz",
    "tmlr_all_in_one.tex",
    "tmlr_all_in_one.pdf",
    "tmlr_all_in_one.aux",
    "tmlr_all_in_one.bbl",
    "tmlr_all_in_one.blg",
    "tmlr_all_in_one.fdb_latexmk",
    "tmlr_all_in_one.fls",
    "tmlr_all_in_one.log",
    "tmlr_all_in_one.out",
    "tmlr_all_in_one.synctex.gz",
}

TEXT_EXTENSIONS = {
    ".py", ".tex", ".bib", ".md", ".txt", ".json", ".yaml", ".yml",
    ".csv", ".toml", ".cfg", ".ini", ".sty", ".bst", ".sh", ".ps1",
    ".latexmkrc", "",
}

# Patterns checked across all staged archive text files and compiled PDFs.
# Note: this script itself is explicitly excluded from the ZIP archive.
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "author_name": re.compile(r"\b(?:emanuele|nardone|enardone|eminik)\b", re.IGNORECASE),
    "email_domain": re.compile(r"unicas\.it|\bunicas\b|uef\.fi|gmail\.com", re.IGNORECASE),
    "affiliation": re.compile(
        r"\bcassino\b|southern\s+lazio|eastern\s+finland|\buef\b|\bjoensuu\b|\bfinland\b",
        re.IGNORECASE,
    ),
    "windows_user_path": re.compile(
        r"\bemanu\b|C:[\\/]+Users[\\/]+|\\\\Users\\\\|/Users/|/home/[\w.-]+|progetti_python",
        re.IGNORECASE,
    ),
    "hpc_cluster": re.compile(
        r"\bcineca\b|\bleonardo\b|\bpitagora\b|pitagora_scratch|userexternal"
        r"|dcgp_fua_prod|dcgp_usr_prod|boost_usr_prod|\blrdn\d+\b|hpc\.cineca",
        re.IGNORECASE,
    ),
    "github_handle_or_repo": re.compile(
        r"\bnarden91\b|\bbssnn\b|orcid\.org|25541283|submission_ecml_pkdd",
        re.IGNORECASE,
    ),
}

FORBIDDEN_ZIP_EXACT_NAMES = {
    "submission_metadata.md",
    "test_slurm_scripts.py",
    "test_paper_jobs.py",
    "build_tmlr_submission.py",
    "pred.npy",
    "true.npy",
    "lower.npy",
    "upper.npy",
    "residuals.npy",
    "states.npy",
    "hpc_inventory.csv",
    "small_manifest.csv",
}

FORBIDDEN_ZIP_PATH_PARTS = {
    ".git",
    ".venv",
    ".claude",
    ".ruff_cache",
    ".pytest_cache",
    ".uv-cache",
    "__pycache__",
    "cissn.egg-info",
    "graft",
    "slurm",
    "checkpoints",
    "cache",
    "logs",
}

FORBIDDEN_ZIP_TOP_DIRS = {
    "data",
    "checkpoints",
    "logs",
    "slurm",
    "submission",
}

FORBIDDEN_ZIP_SUFFIXES = {".pth", ".pt", ".pyc", ".gz", ".tar", ".png"}


def _should_skip_parts(rel_parts: tuple[str, ...]) -> bool:
    return any(
        part in {"__pycache__", "graft", ".ruff_cache", ".pytest_cache", ".git", "build"}
        or part.startswith("_pytest")
        for part in rel_parts
    )


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _sanitize_pyproject(text: str) -> str:
    """Replace author identity block with an anonymous entry."""
    pattern = re.compile(r"(?ms)^authors\s*=\s*\[.*?^\]")
    replacement = 'authors = [\n    { name = "Anonymous Authors" }\n]'
    updated, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise ValueError("Could not locate 'authors = [...]' block in pyproject.toml for sanitisation.")
    return updated


def _sanitize_path_string(value: str) -> str:
    """Strip local or cluster absolute prefixes before CISSN/ or experiments/."""
    # Match Windows or POSIX absolute paths pointing into the repository.
    m = re.search(
        r"(?:[A-Za-z]:[\\/]+|/)[^\"'\s]*?[\\/]CISSN[\\/](.+)$",
        value,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).replace("\\", "/")
    m_exp = re.search(r"(?:[A-Za-z]:[\\/]+|/)[^\"'\s]*?[\\/](experiments[\\/].+)$", value)
    if m_exp:
        return m_exp.group(1).replace("\\", "/")
    m_usr = re.search(
        r"(?:[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+|/(?:Users|home)/[^/\s\"']+)[\\/](.+)$",
        value,
        flags=re.IGNORECASE,
    )
    if m_usr:
        return f"<redacted_path>/{Path(m_usr.group(1).replace(chr(92), '/')).name}"
    return value


def _write_sanitized_text(src: Path, dst: Path) -> None:
    lines = src.read_text(encoding="utf-8").splitlines()
    out_lines = [
        re.sub(
            r"(?:[A-Za-z]:[\\/]+|/(?:Users|home)/)[^\s\"']+",
            lambda m: _sanitize_path_string(m.group(0)),
            ln,
        )
        for ln in lines
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


COMMIT_KEY_NAMES = {"git_commit", "training_commit", "commit"}
HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$", re.IGNORECASE)


def _collect_commit_prefixes(obj, found: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in COMMIT_KEY_NAMES and isinstance(v, str) and HEX_SHA_RE.match(v.strip()):
                found.add(v.strip()[:7].lower())
            else:
                _collect_commit_prefixes(v, found)
    elif isinstance(obj, list):
        for item in obj:
            _collect_commit_prefixes(item, found)


def _build_commit_map(root: Path, json_paths: list[Path], runs_csv_path: Path | None) -> dict[str, str]:
    """Build a deterministic 7-char opaque commit map preserving commit equality/inequality."""
    found: set[str] = set()
    for jp in json_paths:
        if jp.is_file():
            try:
                _collect_commit_prefixes(json.loads(jp.read_text(encoding="utf-8")), found)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    if runs_csv_path is not None and runs_csv_path.is_file():
        with runs_csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                val = (row.get("commit") or "").strip()
                if HEX_SHA_RE.match(val):
                    found.add(val[:7].lower())
    return {prefix: f"anon{idx:03d}" for idx, prefix in enumerate(sorted(found), start=1)}


def _map_commit(val: str, commit_map: dict[str, str]) -> str:
    s = val.strip()
    if HEX_SHA_RE.match(s):
        return commit_map.get(s[:7].lower(), "anon000")
    return s


def _sanitize_json_obj(obj, *, commit_map: dict[str, str] | None = None):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            clean_k = _sanitize_path_string(k) if isinstance(k, str) else k
            if clean_k == "git_status":
                out[clean_k] = ""
            elif clean_k in COMMIT_KEY_NAMES and isinstance(v, str) and commit_map is not None:
                out[clean_k] = _map_commit(v, commit_map)
            else:
                out[clean_k] = _sanitize_json_obj(v, commit_map=commit_map)
        return out
    if isinstance(obj, list):
        return [_sanitize_json_obj(v, commit_map=commit_map) for v in obj]
    if isinstance(obj, str):
        return _sanitize_path_string(obj)
    return obj


def _write_sanitized_json(src: Path, dst: Path, *, commit_map: dict[str, str] | None = None) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    cleaned = _sanitize_json_obj(data, commit_map=commit_map)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")


def _write_sanitized_runs_csv(src: Path, dst: Path, *, commit_map: dict[str, str]) -> None:
    with src.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    for row in rows:
        if "commit" in row and row["commit"]:
            row["commit"] = _map_commit(row["commit"], commit_map)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(buf.getvalue().encode("utf-8"))


def _stage_tree(
    src_dir: Path,
    dst_dir: Path,
    *,
    exclude_names: set[str] | None = None,
    allowed_suffixes: set[str] | None = None,
    exclude_suffixes: set[str] | None = None,
) -> int:
    count = 0
    exclude_names = exclude_names or set()
    exclude_suffixes = exclude_suffixes or set()
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src_dir)
        if _should_skip_parts(rel.parts):
            continue
        if p.name in exclude_names:
            continue
        suf = p.suffix.lower()
        if suf in exclude_suffixes or suf == ".pyc":
            continue
        if allowed_suffixes is not None and suf not in allowed_suffixes:
            continue
        _copy_file(p, dst_dir / rel)
        count += 1
    return count


def stage_supplementary_archive(
    root: Path,
    stage: Path,
    *,
    supp_pdf: Path,
    cluster_results: Path,
    strengthening_results: Path,
    solar_scores: Path,
) -> dict[str, int]:
    """Populate ``stage`` with the anonymised Lean-Complete supplementary tree."""
    counts: dict[str, int] = {}

    # Pre-scan staged JSONs and runs.csv to build a deterministic anonymous commit map
    candidate_jsons: list[Path] = []
    for scan_dir in (
        root / "results" / "publication",
        root / "results" / "selection",
        root / "results" / "validation",
        root / "results" / "phase6_statistics",
        cluster_results,
        strengthening_results,
        root / "results" / "tmlr_extension_20261224",
        root / "results" / "remedy_and_cohort2",
    ):
        if scan_dir.is_dir():
            for jp in sorted(scan_dir.rglob("*.json")):
                if not _should_skip_parts(jp.relative_to(root).parts) and "cache" not in jp.parts:
                    candidate_jsons.append(jp)
    if solar_scores.is_file():
        candidate_jsons.append(solar_scores)
    runs_csv_src = root / "manuscript" / "generated" / "runs.csv"
    commit_map = _build_commit_map(root, candidate_jsons, runs_csv_src)

    # 1. Archive root files
    supp_readme = root / "manuscript" / "SUPPLEMENTARY_README.md"
    if not supp_readme.is_file():
        raise FileNotFoundError(f"Missing supplementary README: {supp_readme}")
    _copy_file(supp_readme, stage / "README.md")

    if not supp_pdf.is_file():
        raise FileNotFoundError(
            f"Missing compiled supplementary PDF: {supp_pdf}. "
            "Compile manuscript/supplementary.tex first."
        )
    _copy_file(supp_pdf, stage / "supplementary_material.pdf")

    if (root / "LICENSE").is_file():
        _copy_file(root / "LICENSE", stage / "LICENSE")

    pyproject_raw = (root / "pyproject.toml").read_text(encoding="utf-8")
    (stage / "pyproject.toml").write_text(_sanitize_pyproject(pyproject_raw), encoding="utf-8")
    counts["root_files"] = 4

    # 2. Source code & configs
    counts["cissn"] = _stage_tree(root / "cissn", stage / "cissn")
    counts["experiments"] = _stage_tree(root / "experiments", stage / "experiments")
    counts["scripts"] = _stage_tree(
        root / "scripts",
        stage / "scripts",
        exclude_names=EXCLUDED_SCRIPT_FILES,
    )
    counts["config_examples"] = _stage_tree(root / "config_examples", stage / "config_examples")

    # 3. Clean unit tests (excluding slurm-dependent tests)
    counts["tests"] = _stage_tree(
        root / "tests",
        stage / "tests",
        exclude_names=EXCLUDED_TEST_FILES,
    )

    # 4. Anonymised documentation
    doc_count = 0
    for name in ALLOWED_DOCS:
        src = root / "docs" / name
        if src.is_file():
            _copy_file(src, stage / "docs" / name)
            doc_count += 1
    counts["docs"] = doc_count

    # 5. Manuscript sources, tables, generated macros/CSVs, PDF figures, forecast rank
    ms_src = root / "manuscript"
    ms_dst = stage / "manuscript"
    ms_count = 0
    for p in sorted(ms_src.iterdir()):
        if p.is_file():
            if p.name in EXCLUDED_MANUSCRIPT_ROOT_FILES:
                continue
            _copy_file(p, ms_dst / p.name)
            ms_count += 1
    for sub in ("analysis", "generated", "tables"):
        if (ms_src / sub).is_dir():
            ms_count += _stage_tree(ms_src / sub, ms_dst / sub)
    staged_runs_csv = ms_dst / "generated" / "runs.csv"
    if runs_csv_src.is_file() and staged_runs_csv.is_file():
        _write_sanitized_runs_csv(runs_csv_src, staged_runs_csv, commit_map=commit_map)
    staged_numbers_tex = ms_dst / "generated" / "numbers.tex"
    if staged_numbers_tex.is_file():
        txt_num = staged_numbers_tex.read_text(encoding="utf-8")
        for pref, anon in commit_map.items():
            txt_num = re.sub(
                rf"(\\newcommand\{{\\Commit[A-Za-z]+\}}\{{){re.escape(pref)}(\}})",
                rf"\g<1>{anon}\g<2>",
                txt_num,
                flags=re.IGNORECASE,
            )
        staged_numbers_tex.write_bytes(txt_num.replace("\r\n", "\n").encode("utf-8"))
    for sub in ("figures", "suppl_figure"):
        if (ms_src / sub).is_dir():
            allowed = {".pdf", ".tex"} if sub == "figures" else {".pdf"}
            ms_count += _stage_tree(
                ms_src / sub,
                ms_dst / sub,
                allowed_suffixes=allowed,
            )
    rank_json = ms_src / "hpc" / "ecl_forecast_rank.json"
    if rank_json.is_file():
        _copy_file(rank_json, ms_dst / "hpc" / "ecl_forecast_rank.json")
        ms_count += 1
    counts["manuscript"] = ms_count

    # 6. results/publication (metadata JSON/CSV/MD/YAML + CISSN per_origin_*.npy + test_origin_indices.npy)
    pub_src = root / "results" / "publication"
    pub_dst = stage / "results" / "publication"
    pub_count = 0
    for p in sorted(pub_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pub_src)
        if _should_skip_parts(rel.parts):
            continue
        suf = p.suffix.lower()
        include = False
        if suf in {".json", ".csv", ".md", ".yaml", ".yml"}:
            include = True
        elif p.name == "test_origin_indices.npy":
            include = True
        elif (
            len(rel.parts) == 2
            and rel.parts[0].startswith("CISSN_")
            and p.name.startswith("per_origin_")
            and suf == ".npy"
        ):
            include = True
        if include:
            if suf == ".json":
                _write_sanitized_json(p, pub_dst / rel, commit_map=commit_map)
            else:
                _copy_file(p, pub_dst / rel)
            pub_count += 1
    counts["results_publication"] = pub_count

    # 7. results/selection, results/validation (JSON only), results/phase6_statistics, solar audit JSON
    small_count = 0
    for sub, exts in (
        ("results/selection", {".json", ".csv", ".yaml", ".yml"}),
        ("results/validation", {".json"}),
        ("results/phase6_statistics", {".json"}),
    ):
        src_sub = root / sub
        if src_sub.is_dir():
            for p in sorted(src_sub.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(src_sub)
                if _should_skip_parts(rel.parts) or p.suffix.lower() not in exts:
                    continue
                if p.suffix.lower() == ".json":
                    _write_sanitized_json(p, stage / sub / rel, commit_map=commit_map)
                else:
                    _copy_file(p, stage / sub / rel)
                small_count += 1
    if not solar_scores.is_file():
        raise FileNotFoundError(f"Missing Solar saved-score audit JSON: {solar_scores}")
    _write_sanitized_json(solar_scores, stage / solar_scores.relative_to(root), commit_map=commit_map)
    small_count += 1
    counts["results_aux"] = small_count

    # 8. Cluster follow-up results (JSON/CSV/YAML + *_horizon.npy + per-origin .npy; no .tar.gz or cache/)
    if not cluster_results.is_dir():
        raise FileNotFoundError(f"Missing cluster follow-up results dir: {cluster_results}")
    cluster_rel = cluster_results.relative_to(root)
    cluster_dst = stage / cluster_rel
    cluster_count = 0
    for p in sorted(cluster_results.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(cluster_results)
        if _should_skip_parts(rel.parts) or "cache" in rel.parts:
            continue
        suf = p.suffix.lower()
        if suf in {".json", ".csv", ".yaml", ".yml", ".npy"}:
            dst_file = cluster_dst / rel
            if suf == ".json":
                _write_sanitized_json(p, dst_file, commit_map=commit_map)
            elif p.name == "protocol.yaml":
                _write_sanitized_text(p, dst_file)
            else:
                _copy_file(p, dst_file)
            cluster_count += 1
    counts["results_cluster"] = cluster_count

    # 9. Exposed follow-up results (JSON/CSV/YAML + *_horizon.npy + alpha=0.1 gain-corr .npy; no cache/)
    if not strengthening_results.is_dir():
        raise FileNotFoundError(f"Missing strengthening follow-up results dir: {strengthening_results}")
    stren_rel = strengthening_results.relative_to(root)
    stren_dst = stage / stren_rel
    stren_count = 0
    keep_stren_npy = {"state_alpha0.1.npy", "flat_paired_alpha0.1.npy", "phase_alpha0.1.npy"}
    for p in sorted(strengthening_results.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(strengthening_results)
        if _should_skip_parts(rel.parts) or "cache" in rel.parts:
            continue
        suf = p.suffix.lower()
        include = (
            suf in {".json", ".csv", ".yaml", ".yml"}
            or (suf == ".npy" and (p.name.endswith("_horizon.npy") or p.name in keep_stren_npy))
        )
        if include:
            dst_file = stren_dst / rel
            if suf == ".json":
                _write_sanitized_json(p, dst_file, commit_map=commit_map)
            elif p.name == "protocol.yaml":
                _write_sanitized_text(p, dst_file)
            else:
                _copy_file(p, dst_file)
            stren_count += 1
    counts["results_strengthening"] = stren_count

    # 10. TMLR extension summary artifacts (top-level CSV/JSON under synthetic, multiparadigm, mechanistic, prospective)
    ext_root = root / "results" / "tmlr_extension_20261224"
    ext_count = 0
    if ext_root.is_dir():
        for sub_name in ("synthetic", "multiparadigm", "mechanistic", "prospective"):
            sub_src = ext_root / sub_name
            if not sub_src.is_dir():
                continue
            for p in sorted(sub_src.iterdir()):
                if not p.is_file():
                    continue
                suf = p.suffix.lower()
                if suf not in {".csv", ".json", ".yaml", ".yml"}:
                    continue
                dst_file = stage / "results" / "tmlr_extension_20261224" / sub_name / p.name
                if suf == ".json":
                    _write_sanitized_json(p, dst_file, commit_map=commit_map)
                else:
                    _write_sanitized_text(p, dst_file)
                ext_count += 1
    counts["results_extension"] = ext_count

    # 11. Remedy and Cohort 2 summary artifacts (top-level CSV/JSON/YAML under existing_remedies and cohort2)
    rem_root = root / "results" / "remedy_and_cohort2"
    rem_count = 0
    if rem_root.is_dir():
        for sub_name in ("existing_remedies", "cohort2"):
            sub_src = rem_root / sub_name
            if not sub_src.is_dir():
                continue
            for p in sorted(sub_src.iterdir()):
                if not p.is_file():
                    continue
                suf = p.suffix.lower()
                if suf not in {".csv", ".json", ".yaml", ".yml"}:
                    continue
                dst_file = stage / "results" / "remedy_and_cohort2" / sub_name / p.name
                if suf == ".json":
                    _write_sanitized_json(p, dst_file, commit_map=commit_map)
                else:
                    _write_sanitized_text(p, dst_file)
                rem_count += 1
    counts["results_remedies"] = rem_count

    return counts


def write_deterministic_zip(stage: Path, zip_path: Path, *, compresslevel: int = 6) -> tuple[int, int]:
    """Write a deterministic DEFLATE ZIP archive from ``stage``."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in stage.rglob("*") if p.is_file()), key=lambda p: p.relative_to(stage).as_posix())
    total_raw = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
        for fp in files:
            arcname = fp.relative_to(stage).as_posix()
            data = fp.read_bytes()
            total_raw += len(data)
            info = zipfile.ZipInfo(filename=arcname, date_time=DETERMINISTIC_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if fp.suffix == ".sh" else 0o644
            info.external_attr = (0o100000 | mode) << 16
            zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=compresslevel)
    return len(files), total_raw


def _extract_pdf_pages_text(pdf_path: Path) -> list[str]:
    """Extract per-page text using pdftotext, falling back to pypdf/PyPDF2/fitz."""
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        out = subprocess.check_output([pdftotext, "-layout", str(pdf_path), "-"]).decode(
            "utf-8", errors="replace"
        )
        pages = out.split("\f")
        return pages[:-1] if pages and pages[-1] == "" else pages

    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(pdf_path))
            return [page.extract_text() or "" for page in reader.pages]
        except ImportError:
            continue

    try:
        import fitz  # type: ignore

        with fitz.open(str(pdf_path)) as doc:
            return [page.get_text("text") for page in doc]
    except ImportError as exc:
        raise RuntimeError(
            "No PDF text extractor available (need pdftotext on PATH or pypdf/PyPDF2/fitz)."
        ) from exc


def _extract_pdf_metadata(pdf_path: Path) -> str:
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        return subprocess.check_output([pdfinfo, str(pdf_path)]).decode("utf-8", errors="replace")
    raw = pdf_path.read_bytes()
    fields = re.findall(
        rb"/(?:Author|Creator|Producer|Title|Subject|Keywords|PTEX\.Fullbanner)\s*\([^)]*\)",
        raw,
    )
    return "\n".join(f.decode("latin-1", errors="replace") for f in fields)


def _scan_text_for_pii(text: str) -> list[tuple[str, list[str]]]:
    findings: list[tuple[str, list[str]]] = []
    for category, pat in PII_PATTERNS.items():
        matches = sorted({m.group(0) for m in pat.finditer(text)})
        if matches:
            findings.append((category, matches[:5]))
    return findings


def verify_pdf_anonymity(pdf_path: Path, label: str) -> tuple[int, list[str]]:
    """Verify zero PII in PDF metadata, extracted text, and raw PDF bytes."""
    errors: list[str] = []
    meta = _extract_pdf_metadata(pdf_path)
    meta_hits = _scan_text_for_pii(meta)
    if meta_hits:
        errors.append(f"{label} metadata PII: {meta_hits}")

    pages = _extract_pdf_pages_text(pdf_path)
    full_text = "\n".join(pages)
    text_hits = _scan_text_for_pii(full_text)
    if text_hits:
        errors.append(f"{label} extracted text PII: {text_hits}")

    raw_text = pdf_path.read_bytes().decode("latin-1", errors="ignore")
    raw_hits = _scan_text_for_pii(raw_text)
    if raw_hits:
        errors.append(f"{label} raw PDF stream PII: {raw_hits}")

    return len(pages), errors


def verify_main_page_budget(pdf_path: Path, max_main_pages: int = 12) -> tuple[int, int, str]:
    """Check that main content ends within ``max_main_pages`` before References."""
    pages = _extract_pdf_pages_text(pdf_path)
    ref_page = None
    ref_at_top = False
    for idx, pg in enumerate(pages, 1):
        body_lines = [
            ln.strip()
            for ln in pg.splitlines()
            if ln.strip()
            and "Under review as submission to TMLR" not in ln
            and not re.fullmatch(r"\d+", ln.strip())
        ]
        for pos, ln in enumerate(body_lines):
            if re.fullmatch(r"References", ln):
                ref_page = idx
                ref_at_top = pos == 0
                break
        if ref_page is not None:
            break

    if ref_page is None:
        raise AssertionError(f"Could not find 'References' heading in {pdf_path}.")

    if ref_page <= max_main_pages:
        status = f"PASS (References start on page {ref_page}/{len(pages)}; main content <= {ref_page} pages)"
    elif ref_page == max_main_pages + 1 and ref_at_top:
        status = (
            f"PASS (References start at top of page {ref_page}/{len(pages)}; "
            f"main content ends on page {max_main_pages})"
        )
    else:
        raise AssertionError(
            f"Main-content page budget exceeded: References start on page {ref_page} "
            f"(at_top={ref_at_top}), exceeding limit of {max_main_pages} pages."
        )

    # Strict two-file separation: verify no Appendix section exists after References in main PDF.
    for idx in range(ref_page - 1, len(pages)):
        for ln in pages[idx].splitlines():
            if re.match(r"^\s*(?:Appendix\b|[A-Z]\s+[A-Z])", ln):
                if re.match(r"^\s*Appendix\b", ln):
                    raise AssertionError(
                        f"Main PDF violates strict two-file separation: found '{ln.strip()}' on page {idx + 1}."
                    )
    return ref_page, len(pages), status


def _parse_aux_numbers(aux_path: Path) -> dict[str, set[str]]:
    """Extract compiled section, table, figure, equation, and proposition numbers from a LaTeX .aux file."""
    text = aux_path.read_text(encoding="utf-8", errors="replace")
    label_num: dict[str, str] = {}
    label_type: dict[str, str] = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{[^}]*\}", text):
        key, val = m.group(1), m.group(2)
        if key.endswith("@cref"):
            base = key[:-5]
            tm = re.match(r"\[([a-zA-Z]+)\]", val)
            if tm:
                label_type[base] = tm.group(1)
        else:
            label_num[key] = val
    by_type: dict[str, set[str]] = {
        "section": set(),
        "table": set(),
        "figure": set(),
        "equation": set(),
        "proposition": set(),
    }
    for key, num_str in label_num.items():
        typ = label_type.get(key, "")
        if typ in ("section", "subsection", "subsubsection", "appendix"):
            by_type["section"].add(num_str)
        elif typ in by_type:
            by_type[typ].add(num_str)
    return by_type


def verify_cross_doc_parity(root: Path) -> list[str]:
    """Verify every cross-document semantic macro matches compiled .aux numbering in the partner PDF."""
    errors: list[str] = []
    main_aux = root / "manuscript" / "build" / "main.aux"
    supp_aux = root / "manuscript" / "build" / "supplementary.aux"
    if not main_aux.is_file() or not supp_aux.is_file():
        return [f"Missing .aux file(s) for cross-document parity check: {main_aux}, {supp_aux}"]

    main_nums = _parse_aux_numbers(main_aux)
    supp_nums = _parse_aux_numbers(supp_aux)

    main_sources = [root / "manuscript" / "main.tex"]
    supp_sources = [root / "manuscript" / "supplementary.tex"]

    main_macros = (
        (r"\\suppsec\{([^}]+)\}", "section", supp_nums),
        (r"\\supptab\{([^}]+)\}", "table", supp_nums),
        (r"\\suppfig\{([^}]+)\}", "figure", supp_nums),
        (r"\\suppeq\{([^}]+)\}", "equation", supp_nums),
    )
    supp_macros = (
        (r"\\mainsec\{([^}]+)\}", "section", main_nums),
        (r"\\maintab\{([^}]+)\}", "table", main_nums),
        (r"\\mainfig\{([^}]+)\}", "figure", main_nums),
        (r"\\mainprop\{([^}]+)\}", "proposition", main_nums),
    )

    checked = 0
    for src in main_sources:
        body = src.read_text(encoding="utf-8")
        # Strip macro definition lines in main.tex preamble
        body_clean = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith(r"\newcommand"))
        for pattern, typ, target_map in main_macros:
            for m in re.finditer(pattern, body_clean):
                ref = m.group(1).strip()
                checked += 1
                if ref not in target_map[typ]:
                    errors.append(
                        f"Broken cross-ref in {src.name}: {m.group(0)} not in compiled supplementary {typ}s {sorted(target_map[typ])}"
                    )
    for src in supp_sources:
        body = src.read_text(encoding="utf-8")
        body_clean = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith(r"\newcommand"))
        for pattern, typ, target_map in supp_macros:
            for m in re.finditer(pattern, body_clean):
                ref = m.group(1).strip()
                checked += 1
                if ref not in target_map[typ]:
                    errors.append(
                        f"Broken cross-ref in {src.name}: {m.group(0)} not in compiled main {typ}s {sorted(target_map[typ])}"
                    )

    if not errors:
        print(f"[verify] cross-document .aux parity: PASS ({checked} semantic cross-references verified)")
    return errors


def verify_zip_archive(zip_path: Path, max_zip_mb: float) -> list[str]:
    """Verify ZIP size, forbidden files, text PII, and embedded supplementary PDF."""
    errors: list[str] = []
    size_bytes = zip_path.stat().st_size
    size_mb = size_bytes / 1_000_000.0
    if size_mb > max_zip_mb:
        errors.append(f"ZIP exceeds {max_zip_mb:.1f} MB cap: {size_mb:.2f} MB")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if "README.md" not in names:
            errors.append("ZIP missing root README.md")
        if "supplementary_material.pdf" not in names:
            errors.append("ZIP missing root supplementary_material.pdf")

        for arcname in names:
            p = Path(arcname)
            if p.name in FORBIDDEN_ZIP_EXACT_NAMES:
                errors.append(f"Forbidden file inside ZIP: {arcname}")
            bad_parts = set(p.parts) & FORBIDDEN_ZIP_PATH_PARTS
            if bad_parts:
                errors.append(f"Forbidden path component {sorted(bad_parts)} in ZIP: {arcname}")
            if p.parts and p.parts[0] in FORBIDDEN_ZIP_TOP_DIRS:
                errors.append(f"Forbidden top-level directory {p.parts[0]!r} in ZIP: {arcname}")
            if p.suffix.lower() in FORBIDDEN_ZIP_SUFFIXES:
                errors.append(f"Forbidden file suffix inside ZIP: {arcname}")

            if p.suffix.lower() in TEXT_EXTENSIONS:
                text = zf.read(arcname).decode("utf-8", errors="ignore")
                hits = _scan_text_for_pii(text)
                if hits:
                    errors.append(f"PII match in ZIP entry {arcname}: {hits}")

        pdf_entries = [n for n in names if n.lower().endswith(".pdf")]
        if pdf_entries:
            with tempfile.TemporaryDirectory() as tmp:
                scanned_figs = 0
                for arcname in pdf_entries:
                    extracted = Path(tmp) / Path(arcname).name
                    extracted.write_bytes(zf.read(arcname))
                    pgs, pdf_errs = verify_pdf_anonymity(extracted, arcname)
                    errors.extend(pdf_errs)
                    if arcname == "supplementary_material.pdf":
                        print(f"[verify] supplementary_material.pdf: {pgs} pages, metadata/text scanned")
                    else:
                        scanned_figs += 1
                print(f"[verify] scanned {scanned_figs} figure/supplementary PDF(s) inside ZIP for PII")

    return errors


def smoke_test_repro(
    zip_path: Path,
    *,
    cluster_rel: str,
    strengthening_rel: str,
    solar_scores_rel: str,
) -> None:
    """Extract ZIP into a fresh temp directory and run all 8 regeneration scripts."""
    commands: list[list[str]] = [
        [sys.executable, "manuscript/analysis/build_numbers.py"],
        [sys.executable, "manuscript/analysis/build_phase6.py"],
        [sys.executable, "manuscript/analysis/make_figures.py"],
        [
            sys.executable,
            "manuscript/analysis/build_strengthening.py",
            "--results",
            cluster_rel,
            "--prefix",
            "cluster",
        ],
        [
            sys.executable,
            "manuscript/analysis/build_strengthening.py",
            "--results",
            strengthening_rel,
        ],
        [
            sys.executable,
            "manuscript/analysis/build_solar_baselines.py",
            "--scores",
            solar_scores_rel,
        ],
        [sys.executable, "manuscript/analysis/plot_origin_difference.py"],
        [sys.executable, "manuscript/analysis/build_main_assets.py"],
        [sys.executable, "manuscript/analysis/build_extension_assets.py"],
        [sys.executable, "manuscript/analysis/build_remedy_assets.py"],
        [sys.executable, "manuscript/analysis/verify_manuscript_numbers.py", "--skip-pdf-freshness"],
    ]
    with tempfile.TemporaryDirectory(prefix="tmlr_repro_") as tmp:
        tmp_root = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_root)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_root) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        for cmd in commands:
            print(f"[smoke-test] running: {' '.join(cmd[1:])}")
            proc = subprocess.run(
                cmd,
                cwd=tmp_root,
                env=env,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Offline regeneration failed for {cmd[1:]} (exit {proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
        expected_outputs = (
            "manuscript/generated/numbers.tex",
            "manuscript/generated/phase6_numbers.tex",
            "manuscript/generated/cluster_numbers.tex",
            "manuscript/generated/strengthening_numbers.tex",
            "manuscript/generated/solar_baseline_numbers.tex",
            "manuscript/generated/origin_numbers.tex",
            "manuscript/generated/main_assets_numbers.tex",
            "manuscript/generated/extension_numbers.tex",
            "manuscript/generated/remedy_numbers.tex",
            "manuscript/generated/remedy_extra_checks.json",
            "manuscript/tables/tab_datasets_all.tex",
            "manuscript/tables/tab_remedy_datasets.tex",
            "manuscript/tables/tab_remedy_existing.tex",
            "manuscript/tables/tab_remedy_cohort2_verdicts.tex",
            "manuscript/tables/tab_remedy_cohort2_full.tex",
            "manuscript/tables/tab_remedy_h2b_pairs.tex",
            "manuscript/tables/tab_remedy_per_seed_signs.tex",
            "manuscript/tables/tab_remedy_tracker_check.tex",
            "manuscript/tables/tab_remedy_aci_sensitivity.tex",
            "manuscript/tables/tab_remedy_date_shift.tex",
            "manuscript/tables/tab_multiparadigm_main.tex",
            "manuscript/tables/tab_mechanistic_revin.tex",
            "manuscript/tables/tab_prospective_verdicts.tex",
            "manuscript/tables/tab_ext_synthetic.tex",
            "manuscript/tables/tab_ext_multiparadigm_full.tex",
            "manuscript/tables/tab_ext_mechanistic_full.tex",
            "manuscript/tables/tab_ext_prospective_full.tex",
            "manuscript/tables/tab_ext_aci_sensitivity.tex",
            "manuscript/tables/tab_ext_per_seed_signs.tex",
            "manuscript/tables/tab_confirmatory_merged.tex",
            "manuscript/tables/tab_cluster_scores_wide.tex",
            "manuscript/tables/tab_controls_merged.tex",
            "manuscript/tables/tab_phase6_sensitivity.tex",
            "manuscript/figures/fig1a_protocol_dag.pdf",
            "manuscript/figures/fig1b_revin_ablation.pdf",
            "manuscript/figures/fig2a_regimes_i_ii.pdf",
            "manuscript/figures/fig2b_heavy_tail_gsweep.pdf",
            "manuscript/figures/fig2c_drift_crossover.pdf",
            "manuscript/figures/fig3a_profile_stability.pdf",
            "manuscript/figures/fig3b_confounding_forest.pdf",
            "manuscript/figures/fig4a_coverage_winkler.pdf",
            "manuscript/figures/fig4b_remedy_forest.pdf",
            "manuscript/suppl_figure/forest_winkler.pdf",
            "manuscript/suppl_figure/coverage_width_trade.pdf",
            "manuscript/suppl_figure/origin_difference.pdf",
            "manuscript/suppl_figure/cluster_phase_effects_ECL.pdf",
            "manuscript/suppl_figure/cluster_phase_effects_solar.pdf",
            "manuscript/suppl_figure/cluster_coverage_width_ECL.pdf",
            "manuscript/suppl_figure/cluster_coverage_width_solar.pdf",
            "manuscript/suppl_figure/cluster_paired_ci_ECL.pdf",
            "manuscript/suppl_figure/cluster_paired_ci_solar.pdf",
            "manuscript/suppl_figure/fig_cohort2_summary.pdf",
        )
        missing = [rel for rel in expected_outputs if not (tmp_root / rel).is_file()]
        if missing:
            raise RuntimeError(f"Offline regeneration missing expected outputs: {missing}")
    print("[smoke-test] PASS: all 11 regeneration and verification scripts succeeded offline inside extracted ZIP.")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output submission directory (default: <root>/submission).",
    )
    parser.add_argument(
        "--main-pdf",
        type=Path,
        default=None,
        help="Compiled main manuscript PDF (default: <root>/manuscript/build/main.pdf).",
    )
    parser.add_argument(
        "--supp-pdf",
        type=Path,
        default=None,
        help="Compiled supplementary PDF (default: <root>/manuscript/build/supplementary.pdf).",
    )
    parser.add_argument(
        "--cluster-results",
        type=Path,
        default=Path("results/paper_cluster_20261128_fixed"),
        help="Cluster follow-up results directory (relative to root or absolute).",
    )
    parser.add_argument(
        "--strengthening-results",
        type=Path,
        default=Path("results/paper_strengthening_followup"),
        help="Exposed follow-up results directory (relative to root or absolute).",
    )
    parser.add_argument(
        "--solar-scores",
        type=Path,
        default=Path("results/solar_saved_scoring_20261128T074429817010Z/scores.json"),
        help="Solar baseline saved-score audit JSON (relative to root or absolute).",
    )
    parser.add_argument("--max-zip-mb", type=float, default=100.0, help="ZIP size cap in MB.")
    parser.add_argument(
        "--max-main-pages",
        type=int,
        default=12,
        help="Maximum allowed main-content pages before References.",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run size, PII, metadata, and 12-page verification checks (default: enabled).",
    )
    parser.add_argument(
        "--smoke-test-repro",
        action="store_true",
        default=False,
        help="Extract the ZIP to a temp folder and run all 7 offline regeneration scripts.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    out_dir = _resolve(root, args.out_dir) if args.out_dir else root / "submission"
    main_pdf = _resolve(root, args.main_pdf) if args.main_pdf else root / "manuscript" / "build" / "main.pdf"
    supp_pdf = (
        _resolve(root, args.supp_pdf)
        if args.supp_pdf
        else root / "manuscript" / "build" / "supplementary.pdf"
    )
    cluster_results = _resolve(root, args.cluster_results)
    strengthening_results = _resolve(root, args.strengthening_results)
    solar_scores = _resolve(root, args.solar_scores)

    if not main_pdf.is_file():
        raise FileNotFoundError(
            f"Missing compiled main PDF: {main_pdf}. Compile manuscript/main.tex first."
        )
    if not supp_pdf.is_file():
        raise FileNotFoundError(
            f"Missing compiled supplementary PDF: {supp_pdf}. Compile manuscript/supplementary.tex first."
        )
    for label, tex_p, pdf_p in (
        ("main", root / "manuscript" / "main.tex", main_pdf),
        ("supplementary", root / "manuscript" / "supplementary.tex", supp_pdf),
    ):
        if tex_p.is_file() and pdf_p.stat().st_mtime + 1.0 < tex_p.stat().st_mtime:
            raise RuntimeError(
                f"Stale compiled {label} PDF ({pdf_p}) is older than {tex_p}. Recompile before packaging."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_main_pdf = out_dir / "tmlr_manuscript.pdf"
    out_zip = out_dir / "supplementary_material.zip"

    shutil.copy2(main_pdf, out_main_pdf)
    print(f"[build] copied {main_pdf.relative_to(root)} -> {out_main_pdf.relative_to(root)}")

    with tempfile.TemporaryDirectory(prefix="tmlr_stage_") as tmp:
        stage = Path(tmp) / "stage"
        counts = stage_supplementary_archive(
            root,
            stage,
            supp_pdf=supp_pdf,
            cluster_results=cluster_results,
            strengthening_results=strengthening_results,
            solar_scores=solar_scores,
        )
        n_files, raw_bytes = write_deterministic_zip(stage, out_zip, compresslevel=6)

    zip_bytes = out_zip.stat().st_size
    zip_mb = zip_bytes / 1_000_000.0
    zip_mib = zip_bytes / (1024 * 1024)
    pct_cap = 100.0 * zip_mb / args.max_zip_mb
    print(
        f"[build] wrote {out_zip.relative_to(root)}: {n_files} files, "
        f"{raw_bytes / 1_000_000.0:.2f} MB uncompressed -> "
        f"{zip_mb:.2f} MB ({zip_mib:.2f} MiB, {pct_cap:.1f}% of {args.max_zip_mb:.0f} MB cap)"
    )
    print("[build] staged counts:", ", ".join(f"{k}={v}" for k, v in counts.items()))

    if args.verify:
        errors: list[str] = []
        main_pages, main_pii_errs = verify_pdf_anonymity(out_main_pdf, "tmlr_manuscript.pdf")
        errors.extend(main_pii_errs)
        try:
            ref_page, total_pages, page_msg = verify_main_page_budget(
                out_main_pdf, max_main_pages=args.max_main_pages
            )
            print(f"[verify] tmlr_manuscript.pdf ({total_pages} pages): {page_msg}")
        except AssertionError as exc:
            errors.append(str(exc))
            print(f"[verify] tmlr_manuscript.pdf ({main_pages} pages): FAIL - {exc}")

        errors.extend(verify_cross_doc_parity(root))
        zip_errs = verify_zip_archive(out_zip, max_zip_mb=args.max_zip_mb)
        errors.extend(zip_errs)
        if errors:
            print("\n[verify] FAILED with the following issues:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print("[verify] PASS: zero PII, strict 2-file split, .aux parity verified, valid ZIP <=100 MB, <=12 main pages.")

    if args.smoke_test_repro:
        smoke_test_repro(
            out_zip,
            cluster_rel=cluster_results.relative_to(root).as_posix(),
            strengthening_rel=strengthening_results.relative_to(root).as_posix(),
            solar_scores_rel=solar_scores.relative_to(root).as_posix(),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
