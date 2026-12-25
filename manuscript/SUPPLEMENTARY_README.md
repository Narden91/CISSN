# Supplementary Material for Matched Calendar Controls for Localized and State-Conditional Conformal Prediction in Periodic Time Series

This anonymous archive accompanies the regular-length manuscript submitted to Transactions on Machine Learning Research (TMLR). Main content (Sections 1--7 and References) and supplementary materials are strictly separated: this archive contains the unified standalone supplementary PDF (`supplementary_material.pdf`, Sections S1--S15), full source code, fixed evaluation protocol documents, stored experiment configurations and summary outputs, and the scripts required to regenerate and verify every reported number, table, and figure offline across all 11 benchmark datasets.

## 1. Archive Structure

| Path | Contents |
| --- | --- |
| `supplementary_material.pdf` | Unified standalone supplementary document (Sections S1--S15: full CISSN specification, code-parity notes, complete proofs of Lemma 1, Propositions 1--3, Theorems 1--3, and Corollaries 1--2; historical point, interval, bootstrap, calendar, ablation, and multi-$\alpha$ tables; controlled simulation checks; 33-run multi-family and 12-run causal RevIN ablation tables; 45-run Prospective Cohort 1 and descriptive ECL tables; uniform clipped vs.\ unclipped ACI sensitivity; 78-run existing-checkpoint constructive remedy checks and LTSF timestamp check; and 36-run Prospective Cohort 2 AusElec and BeijingAir results). |
| `cissn/` | Core package: structured state-space encoder (`models/encoder.py`, `models/anchored.py`), forecast head, reversible instance normalization (`revin.py`), disentanglement loss, state-conditional / phase / multi-period / `CalSelect+` / unclipped delay-block-normalized `Phase-ACI+` / localized conformal calibrators (`conformal/localized.py`, `conformal/aci.py`), data loaders, and moving-block bootstrap inference. |
| `experiments/` | Benchmark runner (`run_benchmark.py`), fixed-checkpoint follow-up suite (`run_paper_suite.py`), controlled simulation verification (`synthetic_regimes.py`), multi-family and causal RevIN runner (`run_multiparadigm_suite.py`), Cohort 1 prospective runner (`run_prospective_suite.py`), Cohort 2 data preparation (`prepare_cohort2_data.py`), existing-checkpoint remedy evaluator (`run_remedy_suite.py`), Cohort 2 prospective runner (`run_cohort2_suite.py`), and YAML protocol files. |
| `scripts/` | Paired inference (`paired_interval_inference.py`), ACI comparison, dataset verification/download utilities, submission packager (`build_tmlr_submission.py`), and diagnostic scripts. |
| `config_examples/` | Command-line parameter reference for benchmark experiments. |
| `docs/` | Fixed evaluation protocol documents (`prespecification.md`, `prespecification_solar.md`, Cohort 1 `prespecification_prospective_20261224.md`, and Cohort 2 `protocol_cohort2_aus_beijing.md`) and technical documentation (`architecture.md`, `datasets.md`, `flow.md`, `methodology.md`). |
| `manuscript/` | Anonymous LaTeX sources (`main.tex`, `supplementary.tex`, `refs.bib`, TMLR styles), generated macros (`generated/`, including `remedy_numbers.tex`), table bodies (`tables/`, including `tab_remedy_*.tex`), figures (`figures/` and `suppl_figure/`), forecast-rank diagnostic (`hpc/ecl_forecast_rank.json`), and regeneration/verification scripts (`analysis/*.py`). |
| `results/` | Stored run configurations, environments, metrics, selection records, Phase 6 bootstrap sensitivity JSONs, saved-array Solar baseline verification JSON, lightweight per-origin and per-horizon `.npy` score arrays, historical follow-up summaries (`results/paper_strengthening_followup/`), Cohort 1 summaries (`results/tmlr_extension_20261224/`), and Cohort 2 and existing-checkpoint remedy summaries (`results/remedy_and_cohort2/{existing_remedies,cohort2}/`) needed to regenerate all manuscript outputs offline. |
| `tests/` | Automated unit tests covering models, losses, conformal calibrators (including localized HopCPT-style/ResCP-style/PatchTST/RevIN/WeekPhase/CalSelect+/Phase-ACI+), controlled simulation checks, prospective suite checks, manuscript verification, and paired inference. |
| `pyproject.toml`, `LICENSE` | Package specification and public-domain license. |

## 2. Environment Setup

The experiments and analysis scripts were developed with Python 3.12, PyTorch 2.11, NumPy 2.3, pandas, scikit-learn 1.8, SciPy 1.17, Matplotlib, and PyYAML.

Using `uv`:

```bash
uv sync
```

Or with standard `pip` in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## 3. Regenerating Every Number, Table, and Figure Offline

All manuscript macros, LaTeX tables, and PDF figures can be regenerated directly from the stored artifacts in `results/` without retraining models or downloading raw datasets. From the archive root:

```bash
python manuscript/analysis/build_numbers.py
python manuscript/analysis/build_phase6.py
python manuscript/analysis/make_figures.py
python manuscript/analysis/build_strengthening.py \
    --results results/paper_cluster_20261128_fixed \
    --prefix cluster
python manuscript/analysis/build_strengthening.py \
    --results results/paper_strengthening_followup
python manuscript/analysis/build_solar_baselines.py \
    --scores results/solar_saved_scoring_20261128T074429817010Z/scores.json
python manuscript/analysis/plot_origin_difference.py
python manuscript/analysis/build_main_assets.py
python manuscript/analysis/build_extension_assets.py
python manuscript/analysis/build_remedy_assets.py
python manuscript/analysis/verify_manuscript_numbers.py --skip-pdf-freshness
```

If running without installing the package into the active environment, prefix each command with `PYTHONPATH=.` (or `$env:PYTHONPATH = "."` in PowerShell).

### Recomputing Phase 6 Block-Multiplier Sensitivity Files

The nine JSON files in `results/phase6_statistics/` can also be recomputed from the included per-origin arrays in `results/publication/`:

```bash
for m in 1 2 4; do
  python scripts/paired_interval_inference.py \
      --results_root results/publication --datasets ECL \
      --block_multiplier "$m" --n_boot 5000 --seed 0 \
      --output "results/phase6_statistics/ECL_primary_m${m}.json"
  for meth in primary state_scaled; do
    python scripts/paired_interval_inference.py \
        --results_root results/publication --datasets solar --method "$meth" \
        --block_multiplier "$m" --n_boot 5000 --seed 0 \
        --output "results/phase6_statistics/solar_${meth}_m${m}.json"
  done
done
```

## 4. Compiling the Manuscript and Supplementary Material PDFs

With TeX Live (`latexmk` and `pdflatex`), build both PDFs from the `manuscript/` directory:

```bash
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

Compiled outputs are written to `manuscript/build/main.pdf` and `manuscript/build/supplementary.pdf` (configured via `manuscript/.latexmkrc`) and mirrored to `manuscript/main.pdf` and `manuscript/supplementary.pdf`.

## 5. Running the Unit Test Suite

```bash
pytest -q
```

## 6. Contents of `supplementary_material.pdf`

- **Section S1:** Full CISSN architecture, disentanglement loss, hybrid specification, code-parity notes, and complete measure-theoretic proofs of Lemma 1, Propositions 1--3, Theorems 1--3, and Corollaries 1--2 (including stride-1 dependence, delay-block step-size calibration, and convex subdifferential coverage-slope derivations).
- **Section S2:** Point-forecast accuracy under RevIN (`Table S1`), fixed-protocol ECL hybrid test (`Table S2`), and descriptive Solar baseline supplement (`Table S3`).
- **Section S3:** Interval results by dataset and horizon (`Tables S4--S6`), bootstrap sensitivity (`Table S7`), and interval diagnostics (`Figures S1--S3`).
- **Section S4:** Calibration-only calendar, NMI, and gain-correlation diagnostics (`Table S8`), calibration counts (`Table S9`), additional paired differences (`Table S10`), strong-forecaster ECL and Solar summary (`Table S11`), historical ACI grid (`Table S12`), and test cluster-phase composition (`Figure S4`).
- **Section S5:** Component ablations without RevIN (`Table S13`) and DeepState-lite (`Table S14`).
- **Section S6:** Test-set reuse, validation choices, reproducibility checks, and training devices (`Table S15`). The matched ECL and Solar comparisons use H100 fits. The additional Solar comparison, extension runs, existing-checkpoint remedy checks, and Cohort 2 runs use RTX 5080 fits.
- **Section S7:** Complete historical follow-up metrics across all nine calibrators at $\alpha \in \{0.05, 0.10, 0.20\}$.
- **Section S8:** Historical paired differences in absolute units and additional nested/ratio-of-means CIs.
- **Section S9:** Historical per-horizon-step empirical coverage quantiles (minimum, 5th percentile, median).
- **Section S10:** Controlled simulation verification of Proposition 1, Theorem 1, Corollary 1, and Proposition 2 (`Table S16`).
- **Section S11:** Complete 33-run multi-family tables across six adaptive conformal families and 12-run causal RevIN ablation details (`Table S17`).
- **Section S12:** Prospective Cohort 1 fixed-protocol evaluation, per-fit sign agreement (`Table S18`), and complete 45-run tables on Traffic, ETTm1, ETTm2, and descriptive ECL DLinear.
- **Section S13:** Uniform clipped versus unclipped delayed-feedback ACI sensitivity sweep across $\eta \in \{0.002, 0.005, 0.01\}$.
- **Section S14:** Constructive remedies (`CalSelect+`, `WeekPhase`, unclipped `Phase-ACI+`) across 78 saved checkpoints on 9 existing benchmarks (`Table S19`) and the LTSF Autoformer timestamp check (`Table S20`).
- **Section S15:** Prospective Cohort 2 fixed-protocol evaluation on held-out AusElec and BeijingAir: summary figure (`Figure S12`), protocol verdicts (`Table S21`), full 12-cell Winkler and coverage grid (`Table S22`), 18-pair 2-clock versus 3-clock AusElec classification (`Table S23`), per-fit sign agreement (`Table S24`), deterministic tracker-bound parity and collapse-guard checks (`Table S25`), and descriptive $\eta_{\mathrm{blk}} \in \{0.15, 0.20, 0.30\}$ online sensitivity (`Table S26`).
- Sections S4, S7, S8, and S15 contain Figures S5--S7, S8--S9, S10--S11, and S12, respectively.

## 7. Omitted Heavy Artifacts and Public Datasets

To stay well below the 100 MB supplementary archive limit while preserving full offline regeneration of every reported number, table, and figure, the following large binary files are omitted from this archive:

1. **Trained model checkpoints (`checkpoints/`, ~7.1 GB):** PyTorch `.pth` weight files and cached arrays for the historical publication grid, Solar baseline runs, and prospective suites. Every run's exact configuration, random initialization, training history, hardware device, and metrics remain archived in `results/`.
2. **Dense forecast tensors (`results/publication/*/{pred,true,lower,upper,residuals,states}.npy`, ~39.5 GB; `results/validation/*.npy`, ~575 MB):** Elementwise `(origins, horizon, channels)` prediction, target, and interval arrays. All lightweight per-origin summary arrays (`CISSN_*/per_origin_*.npy`, `*/test_origin_indices.npy`) and per-horizon coverage arrays (`*_horizon.npy`) required to recompute bootstrap intervals and tables are retained.
3. **Follow-up intermediate array caches (`results/paper_strengthening_followup/cache/` and remote ECL caches):** Omitted because the aggregated `summary.csv`, `uncertainty.csv`, `phase_effects.csv`, `runs.csv`, calibration/diagnostic JSONs, `*_horizon.npy` arrays, and `{state,flat_paired,phase}_alpha0.1.npy` arrays suffice to regenerate every follow-up number, table, and figure offline.
4. **Public benchmark datasets (`data/`, ~445 MB):** All 11 public forecasting datasets (ECL, Solar, ETTh1, ETTh2, Weather, Exchange, Traffic, ETTm1, ETTm2, AusElec, and BeijingAir) are standard public benchmarks (Zhou et al., 2021; Wu et al., 2021; Lai et al., 2018; Godahewa et al., 2021; Zhang et al., 2017). See `docs/datasets.md`, `scripts/download_datasets.py`, and `experiments/prepare_cohort2_data.py` for dataset acquisition and checksum verification (`scripts/verify_datasets.py`) if rerunning training from scratch. Offline regeneration of manuscript outputs does not require `data/`.
5. **Cluster-specific batch launchers (`slurm/`):** Omitted to preserve double-blind anonymity; all experiment invocations are standard Python commands documented in `experiments/run_benchmark.py`, `experiments/run_paper_suite.py`, `experiments/run_prospective_suite.py`, `experiments/run_remedy_suite.py`, and `experiments/run_cohort2_suite.py`.
