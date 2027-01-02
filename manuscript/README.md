# TMLR manuscript

`manuscript/` is the self-contained manuscript folder. Every LaTeX input and figure resolves
inside it. Main content and supplementary materials compile into strictly separated PDFs:

- `manuscript/build/main.pdf` (synced to `manuscript/main.pdf`): standalone regular-length TMLR
  manuscript (<= 12 pages of main content plus References, zero appendices).
- `manuscript/build/supplementary.pdf` (synced to `manuscript/supplementary.pdf`): consolidated
  standalone supplementary PDF (Sections S1--S15, packaged as `supplementary_material.pdf` at the
  root of `submission/supplementary_material.zip`).

| Path | Contents |
| --- | --- |
| `main.tex`, `supplementary.tex`, `refs.bib`, `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` | Anonymous TMLR main manuscript, standalone supplementary PDF source, bibliography, and official styles |
| `tables/` | Generated LaTeX table bodies (`tab_*.tex`, `tab_remedy_*.tex`) |
| `figures/` | Nine standalone main-text panel PDFs (`fig1a`--`fig4b`), TikZ sources for Fig. 1, and PNG previews |
| `suppl_figure/` | Fifteen supplementary figure PDFs (including split ECL/Solar cluster panels and `fig_cohort2_summary.pdf`) and PNG previews |
| `generated/` | Generated numerical macros (`*.tex`, including `remedy_numbers.tex`), `remedy_extra_checks.json`, and supporting CSV files |
| `analysis/` | Scripts that regenerate and verify every number, table, and figure offline |
| `build/` | Compiled PDFs (`main.pdf`, `supplementary.pdf`) and temporary LaTeX build files |
| `hpc/` | Saved forecast-rank diagnostic (`ecl_forecast_rank.json`) |

## Building the PDFs

From the repository root:

```powershell
Push-Location manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
Pop-Location
Copy-Item manuscript/build/main.pdf manuscript/main.pdf
Copy-Item manuscript/build/supplementary.pdf manuscript/supplementary.pdf
```

`.latexmkrc` keeps intermediate LaTeX build files inside `build/`.

## Regenerating and verifying numbers, tables, and figures

Every reported number across all 11 benchmark datasets comes from the offline generators in
`manuscript/analysis/`, not manual edits:

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_numbers.py
.\.venv\Scripts\python.exe manuscript/analysis/build_phase6.py
.\.venv\Scripts\python.exe manuscript/analysis/make_figures.py
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/paper_cluster_20261128_fixed --prefix cluster
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/paper_strengthening_followup
.\.venv\Scripts\python.exe manuscript/analysis/build_solar_baselines.py --scores results/solar_saved_scoring_20261128T074429817010Z/scores.json
.\.venv\Scripts\python.exe manuscript/analysis/plot_origin_difference.py
.\.venv\Scripts\python.exe manuscript/analysis/build_main_assets.py
.\.venv\Scripts\python.exe manuscript/analysis/build_extension_assets.py
.\.venv\Scripts\python.exe manuscript/analysis/build_remedy_assets.py
.\.venv\Scripts\python.exe manuscript/analysis/verify_manuscript_numbers.py
```

- `build_numbers.py` writes `generated/numbers.tex` and historical/confirmatory tables (`tab_datasets`,
  `tab_confirmatory_merged`, `tab_primary`, `tab_solar`, `tab_exposed`, `tab_trade`, `tab_mechanisms`,
  `tab_point`, `tab_hybrid`, `tab_ablation`, `tab_deepstate`, `tab_aci`, `tab_provenance`), excluding
  the separate rerun Solar baseline files from the historical inventory.
- `build_phase6.py` reads `results/phase6_statistics/*.json` and writes
  `generated/phase6_numbers.tex` and `tables/tab_phase6_sensitivity.tex`.
- `build_strengthening.py` writes `tables/tab_<prefix>_*.tex`, `generated/<prefix>_numbers.tex`,
  `generated/<prefix>_diagnostics.csv`, and follow-up figures for both `cluster` (ECL and Solar,
  `\Cluster...` macros, split into `_ECL` and `_solar` panels) and `strengthening` (ETTh2, Weather, Exchange, `\Followup...` macros).
- `build_solar_baselines.py` reads the verified Solar baseline score JSON and writes
  `tables/tab_solar_baselines.tex` and `generated/solar_baseline_numbers.tex`.
- `plot_origin_difference.py` writes `suppl_figure/origin_difference.pdf` and `generated/origin_numbers.tex`.
- `build_main_assets.py` reads the generated CSVs and writes the merged historical summary tables and
  `generated/main_assets_numbers.tex`.
- `build_extension_assets.py` reads `results/tmlr_extension_20261224/` and writes
  `generated/extension_numbers.tex` and the Cohort~1 prospective, multi-family, and ablation tables.
- `build_remedy_assets.py` reads `results/remedy_and_cohort2/` and writes `generated/remedy_numbers.tex`,
  `generated/remedy_extra_checks.json`, all nine `tables/tab_remedy_*.tex` tables, all nine standalone
  main panel PDFs (`fig1a`--`fig4b`), and `suppl_figure/fig_cohort2_summary.pdf`.
- `verify_manuscript_numbers.py` checks macro resolution, canonical CSV/JSON numbers, standalone `.tex`
  self-containment, bibliography citation coverage, prose style rules, and PDF freshness.

## Packaging the anonymous TMLR submission

To assemble the standalone submission PDF and verified anonymous supplementary ZIP in `submission/`:

```powershell
.\.venv\Scripts\python.exe scripts/build_tmlr_submission.py --smoke-test-repro
```

The TMLR style files come unchanged from the
[official TMLR template](https://github.com/JmlrOrg/tmlr-style-file). All 40 bibliography entries
are peer-reviewed publications (zero preprints), including verified records for
[ResCP](https://openreview.net/forum?id=WGqibe5H3W),
[KOWCPI](https://openreview.net/forum?id=oP7arLOWix),
[CT-SSF](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dbfb7b1443583fc7ab87e8b1b4f48c9c-Abstract-Conference.html),
the [Monash Archive](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/eddea82ad2755b24c4e168c5fc2ebd40-Abstract-round2.html),
and [Beijing Air Quality](https://doi.org/10.1098/rspa.2017.0457).
