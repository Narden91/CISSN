# CISSN

Matched calendar controls and constructive conformal calibrators for periodic multivariate time-series forecasting, alongside the Conformal Interval State-Space Network (CISSN).

## Core findings

- **Calendar confounding:** Across 44 cells on 10 evaluation benchmarks (excluding diagnostic ETTh1), zero-parameter five-bin calendar controls (Coarse phase) beat constant-width split conformal prediction (Flat paired) in 34/34 cells with calibration profile correlation $r \ge 0.80$ versus 0/10 remaining cells (exploratory point signs; 8/12 Cohort 2 Holm wins), accounting for apparent gains from non-attention neural states, Transformer embeddings, and reservoir weights.
- **RevIN ablation:** On Weather ($H=336$, single cell), reversible instance normalization (RevIN) removes window scale before encoding and reapplies it at denormalization, multiplying state-phase normalized mutual information (NMI) $7.3\times$ and flipping state clusters from beating coarse clocks ($-3.73\%$) to trailing them ($+1.54\%$).
- **Constructive remedies:**
  - `WeekPhase` ($2T$ weekday/weekend $\times$ slot) and exploratory `WeeklyPhase` ($7T$) add multi-period controls when series carry authentic weekly calendars.
  - Chronological `CalSelect+` beats pooled selection in 8/38 cells (ETTh2 and ETTm2 PatchTST-lite, $-6.69\%$ to $-14.1\%$; 4/6 AusElec) and wins 6/6 Holm tests versus Flat on Australian Electricity Demand (`aus_elec`), but loses to pooled selection in 14/38 cells (up to $+16.2\%$ on Exchange, $+9.39\%$ on ECL, $+0.63\%$ to $+0.90\%$ on `beijing_air`).
  - Unclipped delay-block-normalized `Phase-ACI+` (floored geometric scales, fixed $\eta_{\mathrm{blk}} = 0.30$, strict tracker indicator) records 0 clips across all 38 evaluated cells, beats clipped ACI in 31/38 point comparisons (including 6/6 Holm wins on `aus_elec` and $-13.9\%$ on Weather), yet trails clipped Phase-ACI in 20/38 cells. It reduces Cohort 2 mean coverage error from $2.19$ to $1.08$~pp versus static Phase ($0.47$~pp for ACI; 4/10 eligible Holm wins).

## Quick start

```powershell
uv sync
uv run python scripts/verify_datasets.py
uv run pytest -q
```

Run a quick benchmark smoke test:

```powershell
uv run python experiments/run_benchmark.py --data ETTh1 --pred_len 24 --train_epochs 2 --patience 2 --require_gpu --checkpoints ./checkpoints/smoke --results_dir ./results/smoke
```

## Main suites and scripts

- `experiments/run_benchmark.py`: trains CISSN and calibrates paired flat, cluster, and state-scaled split CP on shared residuals.
- `experiments/run_baseline.py`: runs DLinear, PatchTST-lite, DeepState-lite, MC-Dropout, and Deep Ensemble comparators.
- `experiments/run_paper_suite.py`: reloads fixed historical checkpoints to compare flat, calendar, state, and delayed-feedback ACI calibrators.
- `experiments/run_multiparadigm_suite.py`: evaluates six adaptive conformal families (`State`, `PatchTST`, `HopCPT-style`, `ResCP-style`, `RevIN`, `State scaled`) and runs the Weather/ETTh2 RevIN ablation.
- `experiments/run_prospective_suite.py`: runs Prospective Cohort 1 (`traffic`, `ETTm1`, `ETTm2`, plus descriptive ECL DLinear).
- `experiments/prepare_cohort2_data.py` and `experiments/run_cohort2_suite.py`: build and evaluate Prospective Cohort 2 (`aus_elec`, `beijing_air`) under `docs/protocol_cohort2_aus_beijing.md`.
- `experiments/run_remedy_suite.py`: evaluates `WeekPhase`, `CalSelect+`, and unclipped `Phase-ACI+` across 78 saved checkpoints on existing benchmarks.

## Regenerating manuscript assets and PDFs

Every manuscript number, table, and figure regenerates offline from `results/` via `manuscript/analysis/` (see `manuscript/README.md` for all commands):

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_remedy_assets.py
.\.venv\Scripts\python.exe manuscript/analysis/verify_manuscript_numbers.py
```

Compile the standalone TMLR manuscript and supplementary PDFs:

```powershell
Push-Location manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
Pop-Location
```

Assemble the anonymous submission bundle:

```powershell
.\.venv\Scripts\python.exe scripts/build_tmlr_submission.py --smoke-test-repro
```

## Documentation

- [CLAUDE.md](CLAUDE.md): repository engineering and scientific contracts.
- [docs/architecture.md](docs/architecture.md): encoder, forecasters, and conformal calibrators.
- [docs/datasets.md](docs/datasets.md): 11-dataset inventory, chronological splits, and timestamp checks.
- [docs/methodology.md](docs/methodology.md): matched-control evaluation rules, constructive remedies, and open research directions.
- [docs/flow.md](docs/flow.md): chronological training, calibration, evaluation, and packaging steps.
- [docs/protocol_cohort2_aus_beijing.md](docs/protocol_cohort2_aus_beijing.md): fixed Cohort 2 evaluation protocol for `aus_elec` and `beijing_air`.
- [manuscript/README.md](manuscript/README.md): offline asset regeneration and LaTeX build guide.
