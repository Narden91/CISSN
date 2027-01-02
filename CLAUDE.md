# CISSN repository guide

## Verified evidence across 11 public benchmarks

- **Historical benchmarks (6 datasets):** `ETTh1` is a development diagnostic only; `ETTh2`, `weather`, and `exchange_rate` (placebo, no daily cycle) are descriptive; `ECL` and `solar` follow `docs/prespecification.md` and `docs/prespecification_solar.md`. Across all stable historical cells ($r \ge 0.80$), matched 5-bin coarse phase beats CISSN state clusters, and crossing phase with state adds nothing beyond a fine clock.
- **Multi-family confounding and RevIN ablation:** Calendar confounding holds without periodic initialization on `PatchTST-lite` embeddings, untrained static-memory `HopCPT-style` cosine weights, and untrained window-reset `ResCP-style` reservoirs. On `weather` ($H=336$, single cell), RevIN multiplies state-phase NMI $7.3\times$ and flips state clusters from beating coarse clocks ($-3.73\%$) to trailing them ($+1.54\%$). `RevIN-KM` recovers two volatility regimes on `weather` ($H=336$) but collapses to 1 active test cluster (`n_unique_test_widths = 1`, zero residual NMI, $-3.67$~pp coverage drop) on `ETTh2` ($H=336$) and `ETTh1` ($H=336$).
- **Prospective Cohort 1 (`docs/prespecification_prospective_20261224.md`, untouched):** `traffic` ($H=96$, independent) plus `ETTm1`/`ETTm2` ($T=96$ replications) and descriptive `ECL` DLinear (45 runs). Profile stability $r \ge 0.80$ separates Coarse vs. Flat in 14/14 cells. On `traffic`, `HopCPT-style` beats 24-hour Phase ($-6.30\%$) via multi-day structure; checking Autoformer CSV timestamps revealed a constructed `2016-07-01` start date shifted $+1$ day on `traffic` and $-1$ day on `ECL`.
- **Prospective Cohort 2 (`docs/protocol_cohort2_aus_beijing.md`):** Independent held-out `aus_elec` ($H\in\{96,336\}$, $T=48$, $2T=96$, authentic AEST timestamps) and `beijing_air` ($H\in\{96,192\}$, $T=24$, $2T=48$, causal `ffill` on $0.03\%$--$0.58\%$ all-station outages) across DLinear, PatchTST-lite, and CISSN (12 cells, 36 runs, fixed $\eta_{\mathrm{blk}}=0.30$).
  - Across 44 cells on 10 evaluation datasets (excluding diagnostic `ETTh1`), $r \ge 0.80$ separates Coarse vs. Flat point signs in 34/34 high-$r$ cells versus 0/10 low-$r$ cells (Cohort 2: 8/12 Holm wins).
  - On `aus_elec`, 3-clock controls (`Coarse`, $T$, $2T$) account for all 12/12 non-attention proxies (`PatchTST kernel` at $H=336$ flips from diurnal B to 3-clock A-weak); exploratory $7T$ full beats `HopCPT-style` on 4/6 cells.
  - `CalSelect+` wins 6/6 Holm tests vs. Flat on `aus_elec` and beats pooled selection in 8/38 cells (including `ETTh2` and `ETTm2` PatchTST-lite, $-6.69\%$ to $-14.1\%$), but loses to pooled selection in 14/38 cells (up to $+16.2\%$ Exchange, $+9.39\%$ ECL, $+0.63\%$--$+0.90\%$ `beijing_air`).
  - Unclipped `Phase-ACI+` passes deterministic tracker-bound checks on 36/36 runs (tolerance $10^{-12}$, 0 clips), beats clipped ACI in 31/38 point comparisons (including 6/6 Holm wins on `aus_elec`, $-13.9\%$ on `weather`, and rank 1 on `beijing_air` $H=96$ DLinear), yet trails clipped Phase-ACI in 20/38 cells. Mean Cohort 2 coverage error falls from $2.19$ to $1.08$~pp vs. static Phase ($0.47$~pp for ACI; 4/10 eligible Holm wins).

## Scientific and engineering contracts

- **Chronological splits and matched halves:** Splits follow `train -> cal -> val -> test` with `StandardScaler` fit strictly on `train` (excluding `cal`) and causal RevIN from lookback inputs only. Calibration splits chronologically into $\mathcal{D}_{\mathrm{fit}}$ (all learned parameters, centroids, scales, $\beta$, ridge weights) and $\mathcal{D}_{\mathrm{q}}$ (split quantiles). Every paired comparison shares identical forecasts and residuals from the same model fit. Deterministic `full` clocks learn zero parameters and calibrate on $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$.
- **Calendar alignment check:** Verify true weekday/weekend alignment on raw data before applying `WeekPhase` ($2T$) or `WeeklyPhase` ($7T$); standard LTSF `traffic` and `ECL` CSVs have shifted constructed start timestamps.
- **Single-cluster collapse guard:** Always log `n_unique_test_widths` for every discrete calibrator (`revin_kmeans`, `state`, `patchtst_kmeans`, calendar clocks). Never claim adaptive recovery when `n_unique_test_widths == 1`.
- **Online delayed-feedback contract:** Any online calibrator (`aci`, `phase_aci`, `phase_qaci`) updates strictly after lag $t_i + H \le t_j$ and must be disclosed as an online test-feedback method rather than split CP. `PhaseQACIConformal` uses shrunk floored geometric scales on $\mathcal{D}_{\mathrm{fit}}$, delay-block step size $\gamma = (\eta_{\mathrm{blk}} / K)\max(\tilde q_0, \varepsilon_\gamma)$ with $K = \lceil H / \Delta t_{\min} \rceil$, zero clipping on $\tilde q_j \in \mathbb{R}$, strict tracker indicator $\mathrm{err}_i^{\mathrm{trk}} = \mathbf{1}\{\tilde r_i > \tilde q_i\}$ (required on zero-atom series), and non-negative half-width $q_j = \hat s_{b(t_j)}\max(0, \tilde q_j)$.
- **Score geometry and coverage claims:** `per_feature` targets cellwise marginal coverage (`coverage_joint` is near zero by construction); `max` targets simultaneous coverage (reaches only ~0.49 on ETTh1-h336 under shift, reported honestly as a negative result). Overlapping horizons break exchangeability: record dependence diagnostics in `dependence_diagnostics.json` without heuristic ACF inflation, and never claim distribution-free finite-sample split coverage on overlapping windows.
- **CISSN architecture scope:** Present the 5-D state encoder as an interpretability and calibration design choice with a measured point-accuracy cost vs. DLinear, not a competitive point forecaster (under RevIN, effective forecast rank is 7--8 on ETTh1-h336, and the additive hybrid lost to its DLinear base on 3/3 ECL fits). MC-Dropout and Deep Ensemble share the CISSN backbone (`state_dim=5`) and are UQ-method ablations, not independent architectures.
- **Artifact validity and provenance:** Every completed run writes `metrics.json`, `sanity.json`, `history.json`, `runtime.json`, `config.json`, `environment.json`, and `protocol.json`. Exclude a run only when `structural_passed` in `sanity.json` is false; quality warnings are advisory and logged beside verdicts. Quote manuscript numbers only through generated macros (`manuscript/generated/*.tex`, including `remedy_numbers.tex` `\Rem...` macros) verified by `manuscript/analysis/verify_manuscript_numbers.py`.
- **Prose rules:** Never use banned words from `C:/Users/emanu/.claude/docs/writing-style.md` or `manuscript/analysis/verify_manuscript_numbers.py` (`gate`, `sanity`, `audit`, `framework`, `mechanism`, `paradigm`, `robust`, `novel`, `synthetic`, etc.) in prose; keep existing filenames and API symbols (`sanity.json`, `check_forecast_sanity`) unchanged for compatibility.

## Key commands

```powershell
uv run pytest -q
uv run python scripts/verify_datasets.py
.\.venv\Scripts\python.exe manuscript/analysis/build_remedy_assets.py
.\.venv\Scripts\python.exe manuscript/analysis/verify_manuscript_numbers.py
.\.venv\Scripts\python.exe scripts/build_tmlr_submission.py --smoke-test-repro
```

## Repository layout

- `cissn/models/`: `DisentangledStateEncoder`, `AnchoredStateEncoder`, `ForecastHead`, `RevIN`.
- `cissn/conformal/`: flat, state-conditional, state-scaled, calendar (`Phase`, `Coarse`, `WeekPhase`, `WeeklyPhase`), `CalSelect`, `CalSelect+`, localized (`HopCPT-style`, `ResCP-style`, `PatchTST`, `RevIN`), clipped/unclipped `ACI`, and unclipped delay-block `Phase-ACI+`.
- `cissn/baselines/`, `cissn/data/`, `cissn/evaluation/`: comparators, canonical 11-dataset registry with checksum checks, moving-block bootstrap and structural checks.
- `experiments/`: benchmark, baseline, follow-up, multi-family, Cohort 1, Cohort 2, and existing-checkpoint remedy runners.
- `results/`: stored configurations, summaries, and lightweight per-origin `.npy` arrays (`publication/`, `phase6_statistics/`, `paper_cluster_20261128_fixed/`, `paper_strengthening_followup/`, `tmlr_extension_20261224/`, `remedy_and_cohort2/`).
- `manuscript/`: standalone LaTeX sources (`main.tex`, `supplementary.tex`, `refs.bib`), offline generators (`analysis/`), generated macros (`generated/`), tables (`tables/`), and figures (`figures/`, `suppl_figure/`).
- `docs/`: current architecture, dataset, flow, methodology, and fixed protocol records.

## Future reusable research directions

1. Pair fully trained attention localizers (`HopCPT` trained $W_Q, W_K$ with error-alignment loss and online memory) and non-RevIN scale-preserving encoders against $T$, $2T$, and $7T$ matched clocks.
2. Add complexity-regularized selection to `CalSelect+` so weak-weekday series (such as `beijing_air`) avoid unnecessary $2T$ variance taxes while preserving drift safety.
3. Combine multi-period floored geometric calendar normalization with joint or copula multi-step trajectory regions.
4. Couple delay-block `Phase-ACI+` with adaptive step-size or Conformal PID controllers for faster recovery after abrupt distribution breaks.
