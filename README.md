# CISSN

Matched calendar controls and constructive conformal calibrators for periodic multivariate time-series forecasting, alongside the Conformal Interval State-Space Network (CISSN).

## Core findings

- **Calendar confounding:** Across 44 cells on 11 public benchmarks, zero-parameter calendar controls beat constant-width split conformal prediction (flat CP) in 34/34 cells with high calibration profile stability ($r \ge 0.80$) versus 0/10 low-$r$ cells, accounting for apparent gains from neural states, Transformer embeddings, and reservoir weights.
- **Causal RevIN effect:** On Weather ($H=336$), reversible instance normalization (RevIN) strips input scale before encoding and reapplies it at denormalization, multiplying state-phase normalized mutual information (NMI) $7.3\times$ and flipping state clusters from beating coarse clocks ($-3.73\%$) to trailing them ($+1.54\%$).
- **Constructive remedies:**
  - `WeekPhase` ($2T$ weekday/weekend $\times$ slot) and exploratory `WeeklyPhase` ($7T$) add multi-period controls when series carry authentic weekly calendars.
  - Chronological `CalSelect+` reverses drift over-pooling on ETTh2 and ETTm2 ($-6.69\%$ to $-14.1\%$), wins 6/6 Holm tests on Australian Electricity Demand (`aus_elec`), and avoids degradations on Beijing Air Quality (`beijing_air`).
  - Unclipped delay-block-normalized `Phase-ACI+` (floored geometric scales, fixed $\eta_{\mathrm{blk}} = 0.30$, strict tracker indicator) records 0 blowups across all 38 evaluated cells, cuts Weather Winkler score versus clipped ACI ($-13.9\%$) and clipped Phase-ACI ($-32.4\%$), wins 6/6 Holm tests on `aus_elec`, ranks first on `beijing_air` ($H=96$), and halves Cohort 2 coverage error ($2.19$ to $1.08$~pp).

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
- `experiments/run_multiparadigm_suite.py`: evaluates six adaptive conformal families (`State`, `PatchTST`, `HopCPT-style`, `ResCP-style`, `RevIN`, `State scaled`) and runs the causal Weather/ETTh2 RevIN ablation.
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
