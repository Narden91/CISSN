# TMLR manuscript

`manuscript/` is the self-contained manuscript folder. Every LaTeX input and figure resolves
inside it.

| Path | Contents |
| --- | --- |
| `main.tex`, `supplementary.tex`, `refs.bib`, `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` | Anonymous TMLR manuscript, standalone supplementary PDF source, bibliography, and official styles |
| `sections/`, `appendix/` | Main manuscript sections (Sections 1--7) and Appendices A--F |
| `tables/` | Generated LaTeX table bodies |
| `figures/` | Generated figure PDFs |
| `generated/` | Generated numerical macros and supporting CSV files |
| `analysis/` | Scripts that regenerate every number, table, and figure |
| `build/` | Compiled PDFs (`main.pdf`, `supplementary.pdf`) and temporary LaTeX build files |
| `hpc/` | Saved forecast-rank diagnostic (`ecl_forecast_rank.json`) |

## Building the PDFs

From the repository root:

```powershell
Push-Location manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
Pop-Location
```

The outputs are `manuscript/build/main.pdf` and `manuscript/build/supplementary.pdf`;
`.latexmkrc` keeps intermediate LaTeX artifacts inside `build/`.

## Regenerating numbers, tables, and figures

Every reported number comes from the generators in `manuscript/analysis/`, not manual edits:

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_numbers.py
.\.venv\Scripts\python.exe manuscript/analysis/build_phase6.py
.\.venv\Scripts\python.exe manuscript/analysis/make_figures.py
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/cluster_complete_20261116_161806/paper_cluster --prefix cluster
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/paper_strengthening_v2
.\.venv\Scripts\python.exe manuscript/analysis/build_solar_baselines.py --scores results/solar_saved_scoring_20261128T074429817010Z/scores.json
.\.venv\Scripts\python.exe manuscript/analysis/plot_origin_difference.py
```

- `build_numbers.py` writes `generated/numbers.tex` and the historical tables (`tab_datasets`,
  `tab_primary`, `tab_solar`, `tab_exposed`, `tab_trade`, `tab_mechanisms`, `tab_point`,
  `tab_hybrid`, `tab_ablation`, `tab_deepstate`, `tab_aci`, `tab_provenance`), excluding the
  later RTX 5080 Solar baseline runs from the historical inventory.
- `build_phase6.py` reads `results/phase6_statistics/*.json` and writes
  `generated/phase6_numbers.tex` and `tables/tab_phase6_sensitivity.tex` (block multipliers
  $m\in\{1,2,4\}$ and ratio-of-means intervals).
- `build_strengthening.py` writes `tables/tab_<prefix>_*.tex`, `generated/<prefix>_numbers.tex`,
  and follow-up figures for both `cluster` (ECL and Solar, `\Cluster...` macros) and
  `strengthening` (ETTh2, Weather, Exchange, `\Followup...` macros).
- `build_solar_baselines.py` reads the verified Solar baseline audit JSON and writes
  `tables/tab_solar_baselines.tex` and `generated/solar_baseline_numbers.tex`.
- `plot_origin_difference.py` writes `figures/origin_difference.pdf` and
  `generated/origin_numbers.tex`.

## Packaging the anonymous TMLR submission

To assemble the submission PDF and verified anonymous supplementary ZIP in `submission/`:

```powershell
.\.venv\Scripts\python.exe scripts/build_tmlr_submission.py
```

The TMLR style files come unchanged from the
[official TMLR template](https://github.com/JmlrOrg/tmlr-style-file). The four added
related-work entries were verified against their primary abstract pages:
[ResCP](https://arxiv.org/abs/2510.05060v3), [KOWCPI](https://arxiv.org/abs/2405.16828),
[CT-SSF](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dbfb7b1443583fc7ab87e8b1b4f48c9c-Abstract-Conference.html),
and [RareCP](https://arxiv.org/abs/2605.08857).
