# Supplementary Material for Matched Calendar Controls for State-Conditional Conformal Prediction in Periodic Time Series

This anonymised archive accompanies the regular-length manuscript submitted to Transactions on Machine Learning Research (TMLR). Main content (Sections 1--7 and References) and supplementary materials are strictly separated: this archive contains the unified standalone supplementary PDF (`supplementary_material.pdf`, Sections S1--S10), full source code, dated prespecifications, stored experiment configurations and summary outputs, and the scripts required to regenerate every reported number, table, and figure offline.

## 1. Archive Structure

| Path | Contents |
| --- | --- |
| `supplementary_material.pdf` | Unified standalone supplementary document (Sections S1--S10: full model specification and proof of Proposition 1, point-accuracy and Solar baseline supplement, secondary interval tables and Phase 6 bootstrap sensitivity, follow-up calendar/NMI/gain-correlation diagnostics and ACI grid, no-RevIN ablations and DeepState-lite, protocol deviations and run provenance, complete multi-$\alpha$ grids, absolute-unit paired CIs, per-horizon coverage quantiles, and supplementary diagnostic figure sheets). |
| `cissn/` | Core package: structured state-space encoder (`models/encoder.py`, `models/anchored.py`), forecast head, reversible instance normalisation (`revin.py`), disentanglement loss, state-conditional / phase / ACI conformal calibrators, data loaders, and moving-block bootstrap inference. |
| `experiments/` | Benchmark runner (`run_benchmark.py`), frozen-checkpoint follow-up suite (`run_paper_suite.py`), and YAML protocol files. |
| `scripts/` | Paired inference (`paired_interval_inference.py`), ACI comparison, dataset verification/download utilities, and diagnostic scripts. |
| `config_examples/` | Command-line parameter reference for benchmark experiments. |
| `docs/` | Dated prespecifications (`prespecification.md`, `prespecification_solar.md`) and technical documentation (`architecture.md`, `datasets.md`, `flow.md`, `methodology.md`). |
| `manuscript/` | Anonymised LaTeX sources (`main.tex`, `supplementary.tex`, single self-contained `tmlr_all_in_one.tex`, `sections/`, `appendix/`, `refs.bib`, TMLR styles), generated macros (`generated/`), table bodies (`tables/`), vector figures (`figures/*.pdf`), forecast-rank diagnostic (`hpc/ecl_forecast_rank.json`), and regeneration scripts (`analysis/*.py`). |
| `results/` | Stored run configurations, environments, metrics, selection records, Phase 6 bootstrap sensitivity JSONs, saved-array Solar baseline verification JSON, lightweight per-origin and per-horizon `.npy` score arrays, and follow-up summaries needed to regenerate all manuscript outputs offline. (The Solar manifest records `<redacted_path>/rescore_solar_fast.py`, a thin driver that called the archived `experiments/run_paper_suite.py` scorers with clipped ACI on transferred H100 prediction caches; all reload checks passed.) |
| `tests/` | Automated unit tests covering models, losses, conformal calibrators, inference, and follow-up scoring logic. |
| `pyproject.toml`, `LICENSE` | Package specification and public-domain licence. |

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

All manuscript macros, LaTeX tables, and PDF figures can be regenerated directly from the stored artefacts in `results/` without retraining models or downloading raw datasets. From the archive root:

```bash
python manuscript/analysis/build_numbers.py
python manuscript/analysis/build_phase6.py
python manuscript/analysis/make_figures.py
python manuscript/analysis/build_strengthening.py \
    --results results/paper_cluster_20261128_fixed \
    --prefix cluster
python manuscript/analysis/build_strengthening.py \
    --results results/paper_strengthening_v3
python manuscript/analysis/build_solar_baselines.py \
    --scores results/solar_saved_scoring_20261128T074429817010Z/scores.json
python manuscript/analysis/plot_origin_difference.py
python manuscript/analysis/build_main_assets.py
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

Compiled outputs are written to `manuscript/build/main.pdf` and `manuscript/build/supplementary.pdf` (configured via `manuscript/.latexmkrc`). To compile the single all-in-one PDF (main text, references, and Appendices S1--S10 with zero `\input{}` calls and inlined bibliography):

```bash
cd manuscript
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build tmlr_all_in_one.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build tmlr_all_in_one.tex
```

## 5. Running the Unit Test Suite

```bash
pytest -q
```

## 6. Contents of `supplementary_material.pdf`

- **Section S1:** Full CISSN architecture, disentanglement loss, hybrid specification, and distribution-free proof of Proposition 1 (including the convex subdifferential coverage-slope and finite-sample granularity derivations).
- **Section S2:** Point-forecast accuracy under RevIN (`Table S1`), prespecified ECL hybrid test (`Table S2`), and descriptive Solar baseline supplement (`Table S3`).
- **Section S3:** Interval results by dataset and horizon (`Tables S4--S6`), bootstrap sensitivity (`Table S7`), and interval diagnostics (`Figures S1--S3`).
- **Section S4:** Calibration-only calendar, NMI, and gain-correlation diagnostics (`Table S8`), calibration counts (`Table S9`), additional paired differences (`Table S10`), strong-forecaster ECL and Solar summary (`Table S11`), full clipped-vs-unclipped ACI grid (`Table S12`), and test cluster-phase composition (`Figure S4`).
- **Section S5:** Component ablations without RevIN (`Table S13`) and DeepState-lite (`Table S14`).
- **Section S6:** Test-set reuse, validation choices, reproducibility checks, and training devices (`Table S15`). The matched ECL and Solar comparisons use H100 fits. The additional Solar comparison uses separate RTX 5080 fits.
- **Section S7:** Complete follow-up metrics across all nine calibrators at $\alpha \in \{0.05, 0.10, 0.20\}$.
- **Section S8:** Paired differences in absolute units and additional nested/ratio-of-means CIs.
- **Section S9:** Per-horizon-step empirical coverage quantiles (minimum, 5th percentile, median).
- **Section S10:** Seven full-page diagnostic figure sheets (`Figures S5--S11`).

## 7. Omitted Heavy Artefacts and Public Datasets

To stay well below the 100 MB supplementary archive limit while preserving full offline regeneration of every reported number, table, and figure, the following large binary files are omitted from this archive:

1. **Trained model checkpoints (`checkpoints/`, ~7.1 GB):** PyTorch `.pth` weight files and cached arrays for the historical publication grid and Solar baseline runs. Every run's exact configuration, random seed, training history, hardware device, and metrics remain archived in `results/publication/*/`.
2. **Dense forecast tensors (`results/publication/*/{pred,true,lower,upper,residuals,states}.npy`, ~39.5 GB; `results/validation/*.npy`, ~575 MB):** Elementwise `(origins, horizon, channels)` prediction, target, and interval arrays. All lightweight per-origin summary arrays (`CISSN_*/per_origin_*.npy`, `*/test_origin_indices.npy`) and per-horizon coverage arrays (`*_horizon.npy`) required to recompute bootstrap intervals and tables are retained.
3. **Follow-up intermediate array caches (`results/paper_strengthening_v3/cache/` and remote ECL caches):** Omitted because the aggregated `summary.csv`, `uncertainty.csv`, `phase_effects.csv`, `runs.csv`, calibration/diagnostic JSONs, `*_horizon.npy` arrays, and `{state,flat_paired,phase}_alpha0.1.npy` arrays suffice to regenerate every follow-up number, table, and figure offline.
4. **Public benchmark datasets (`data/`, ~445 MB):** The six public long-horizon forecasting datasets (ECL, Solar, ETTh1, ETTh2, Weather, and Exchange) are standard public benchmarks (Zhou et al., 2021; Wu et al., 2021; Lai et al., 2018). See `docs/datasets.md` and `scripts/download_datasets.py` for dataset acquisition and SHA-256 verification (`scripts/verify_datasets.py`) if rerunning training from scratch. Offline regeneration of manuscript outputs does not require `data/`.
5. **Cluster-specific batch launchers (`slurm/`):** Omitted to preserve double-blind anonymity; all experiment invocations are standard Python commands documented in `experiments/run_benchmark.py` and `experiments/run_paper_suite.py`.
