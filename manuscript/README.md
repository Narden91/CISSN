# TMLR manuscript

`manuscript/` is the single manuscript folder. Every LaTeX input and figure resolves
inside it. The backup of the previous sources
(`results/_manuscript_layout_backup_20261112/`) is no longer on disk (checked 2026-11-17).

| Path | Contents |
| --- | --- |
| `main.tex`, `refs.bib`, `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` | Anonymous TMLR entry point, bibliography, and official styles |
| `sections/`, `appendix/` | Manuscript text |
| `tables/` | Generated LaTeX table bodies |
| `figures/` | Figure PDFs and PNG previews |
| `generated/` | Numerical macros, status text, and supporting CSV files |
| `analysis/` | Scripts that regenerate numbers, tables, and figures |
| `build/` | Compiled PDF and temporary LaTeX build files |
| `hpc/` | Saved cluster inventory, manifest, and forecast-rank diagnostic |
| `submission_metadata.md` | Author details and competing-interest declaration; exclude from anonymous archives |

Build from the repository root:

```powershell
Push-Location manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
Pop-Location
```

The PDF is `manuscript/build/main.pdf`; `.latexmkrc` keeps build files out of the source folders.

Regenerate historical evidence with the project environment:

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_numbers.py
.\.venv\Scripts\python.exe manuscript/analysis/make_figures.py
```

Regenerate the follow-up evidence (nine calibrators) from the two result folders:

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/cluster_complete_20261116_161806/paper_cluster --prefix cluster
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/paper_strengthening_v2
```

Each call writes tables to `tables/` (`tab_<prefix>_*.tex`), macros and data to
`generated/` (`<prefix>_numbers.tex`), and figures to `figures/`. The `cluster`
prefix holds ECL and Solar and defines `\Cluster...` macros. The `strengthening`
prefix holds ETTh2, Weather, and Exchange and defines `\Followup...` macros. A cell
macro is named suite, dataset, horizon (`Short` = 96, `Long` = 336), forecaster
(empty for CISSN), quantity: `\ClusterSolarLongVsPhaseRel` is State minus Phase on
Solar at `H=336`, in percent of the Phase score.
For isolated checks, pass `--generated-dir`, `--table-dir`, and `--figure-dir`.
For compatibility, `--generated-dir` alone redirects both macros/data and tables.
Every reported number must come from these generators, not a manual edit.

Regenerate the separate Solar baseline supplement from the verified saved-score audit:

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_solar_baselines.py --scores results/solar_saved_scoring_20261128T074429817010Z/scores.json
```

This writes `tables/tab_solar_baselines.tex` and `generated/solar_baseline_numbers.tex`.
It recomputes the four summaries from the twelve per-run audit records, checks their
agreement with the saved summaries, and preserves the historical `tab_point.tex`.
The underlying audit verified completion hashes and recomputed scores from the
saved prediction/target/bound arrays. The generator requires that audit JSON;
include it with reproduction inputs. `--generated-dir` and `--table-dir` support
isolated checks. Full-calibration intervals at alpha 0.1 are descriptive and are
separate from the unfinished Solar comparison using frozen CISSN states.

This is a working draft. The follow-up results on all five datasets are in the text
(2026-11-16): the written reading rule gives outcome A on ECL and on Solar. Open
items: the matched Solar CISSN-state comparison still needs the frozen HPC weights
(`TASKS.md` steps 2 and 3). The twelve Solar DLinear/PatchTST-lite runs and their
saved-array scores are included as a separate supplement. The main text previously
had 17 pages against the 12-page target; check pagination after rebuilding. The Phase 6 figure and its macros
(`generated/origin_numbers.tex`) come from
`.\.venv\Scripts\python.exe manuscript/analysis/plot_origin_difference.py`.
Review co-authors, funding, declarations, bibliography fields, and the
anonymous archive before submission. The ACI results depend on the fixed cap and gamma.

The styles are unchanged files from the
[official TMLR template](https://github.com/JmlrOrg/tmlr-style-file), retrieved
2026-11-12. The four added references were checked against their primary abstract
pages: [ResCP](https://arxiv.org/abs/2510.05060v3),
[KOWCPI](https://arxiv.org/abs/2405.16828),
[CT-SSF](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dbfb7b1443583fc7ab87e8b1b4f48c9c-Abstract-Conference.html),
and [RareCP](https://arxiv.org/abs/2605.08857).
Feedback schedules and one-step versus multi-step protocols still require full-paper review.
