# Prespecification: Prospective Confirmatory Study (Traffic, ETTm1, ETTm2)

**Status:** Sealed before any test evaluation on `traffic`, `ETTm1`, or `ETTm2` (written 2026-12-24).
This document governs the prospective confirmatory study in `experiments/run_prospective_suite.py`.
Before any test window is opened, the SHA-256 digest of this file is computed and logged to the swarm board and into `results/tmlr_extension_20261224/prospective/protocol.json`.
`experiments/run_prospective_suite.py` verifies this exact SHA-256 digest at runtime and aborts if the file differs by a single byte.
Prior prespecifications (`docs/prespecification.md` for ECL; `docs/prespecification_solar.md` for Solar) stay unchanged.

## 1. Exposure Disclosure and Data Integrity (Verified Before Sealing)

Before sealing this file, we verified zero existing runs for `traffic`, `ETTm1`, or `ETTm2` in `results/` and `checkpoints/`.
We ran `cissn/data/registry.py::verify_dataset` and metadata checks on each CSV without reading, printing, summarizing, or scoring any numeric value from any validation or test row.
Numeric summary statistics below were computed strictly on the training-plus-calibration slice (`rows [0, n_train)`).

| Dataset | Domain & Independence Role | File Path | Verified SHA-256 | Rows x Channels | Cadence & Period $T$ | Date Range | Total NaNs | Zero-Var Channels (Train+Cal) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `traffic` | **Primary independent domain** (Bay Area freeway occupancy; never evaluated) | `data/traffic.csv` | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` | `17,544 x 862` | Exact `1h`, $T=24$ | `2016-07-01 02:00:00` to `2018-07-02 01:00:00` | `0` | `0` |
| `ETTm1` | **Prospective period-$T=96$ replication** (never evaluated; non-independent source, see below) | `data/ETT/ETTm1.csv` | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` | `69,680 x 7` | Exact `15min`, $T=96$ | `2016-07-01 00:00:00` to `2018-06-26 19:45:00` | `0` | `0` |
| `ETTm2` | **Prospective period-$T=96$ replication** (never evaluated; non-independent source, see below) | `data/ETT/ETTm2.csv` | `db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd` | `69,680 x 7` | Exact `15min`, $T=96$ | `2016-07-01 00:00:00` to `2018-06-26 19:45:00` | `0` | `0` |
| `ECL` | **Non-prospective descriptive extension** (test split previously read; excluded from all confirmatory claims) | `data/electricity.csv` | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` | `26,304 x 321` | Exact `1h`, $T=24$ | `2016-07-01 02:00:00` to `2019-07-02 01:00:00` | `0` | `0` |

### Transparent Non-Independence Disclosure for `ETTm1` and `ETTm2`

- `ETTm1` and `ETTm2` record the same two physical electricity transformer plants and 2016-2018 calendar span as `ETTh1` (previously read development set) and `ETTh2` (previously read secondary set), sampled at 4x finer 15-minute resolution ($T=96$ daily slots instead of $T=24$).
- Neither `ETTm1` nor `ETTm2` has ever been trained or scored in this project.
- Because they share physical plants with `ETTh1` and `ETTh2`, claims from `ETTm1` and `ETTm2` are always labeled as **prospective period-$T=96$ resolution replications**, never as domain-independent replications.
- Only `traffic` carries domain-independent prospective confirmation claims.

### Train-Plus-Calibration Metadata Read Before Sealing

- `traffic` (`[0, 12280)`): 0 NaNs, 0 Infs, 0 zero-variance channels, zero fraction `0.0080`, range `[0.0000, 0.7240]`.
- `ETTm1` (`[0, 34560)`): 0 NaNs, 0 Infs, 0 zero-variance channels, zero fraction `0.0129`, range `[-22.1030, 46.0070]`.
- `ETTm2` (`[0, 34560)`): 0 NaNs, 0 Infs, 0 zero-variance channels, zero fraction `0.0923`, range `[-31.4620, 107.8930]`.
- `ECL` (`[0, 18412)`): 0 NaNs, 0 Infs, 0 zero-variance channels, zero fraction `0.0106`, range `[0.0000, 764000.0000]`.
- Prior results on previously read datasets (`ECL`, `Solar`, `ETTh2`, `Weather`, `Exchange`) motivated the `Prof. r >= 0.80` rule (where previously read stable cells sat at `>= 0.85` and unstable/placebo cells sat at `<= 0.39`) and the constructive methods (`phase_full`, `phase_coarse_full`, `calselect`, `phase_aci`). None of the previously read datasets enter any prospective test below.

## 2. Exact Splits, Strides, Calibration Counts, and Bootstrap Blocks

All datasets use the canonical registry split policies in `cissn/data/dataset.py` with `seq_len = 96`, `label_len = 48`, `cal_fraction = 0.2`, `calibration_stride = 1`:

- `Dataset_Custom` (`traffic`, `ECL`): 70% train+cal (last 20% of that 70% is `cal`), 10% `val`, remaining 20% `test`. Scaler fit strictly on `train` (excluding `cal`).
- `Dataset_ETT_minute` (`ETTm1`, `ETTm2`): canonical LTSF 12/4/4-month boundaries (`[0, 27648)` `train`, `[27648, 34560)` `cal`, `[34560, 46080)` `val`, `[46080, 57600)` `test`; trailing `[57600, 69680)` unused). Scaler fit strictly on `train`.

Chronological calibration halves split `cal` at `mid = N_cal // 2`: conditioning half $\mathcal{D}_{\mathrm{fit}}$ (`[0, mid)`) and paired quantile half $\mathcal{D}_{\mathrm{q}}$ (`[mid, N_cal)`), matching `Experiment._split_calibration_indices`.

| Dataset | Horizon $H$ | Role | Train Windows | Cal Windows ($\mathcal{D}_{\mathrm{fit}}$ / $\mathcal{D}_{\mathrm{q}}$) | Min Phase Count in $\mathcal{D}_{\mathrm{q}}$ ($T$) | Val Windows | Test Windows | Test Stride ($\gcd(s,T)$) | Test Origins | Block Len $\lceil H/s \rceil$ | Effective Blocks ($1\times$ / $2\times$ / $4\times$) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `traffic` | `96` | **Primary prospective independent** | `9,633` | `2,361` (`1,180` / `1,181`) | `49` ($T=24$) | `1,659` | `3,415` | `23` (`1`, 24/24 phases) | `149` | `5` | `29.80` / `16.56` / `8.76` |
| `traffic` | `336` | *Excluded (<10 blocks)* | `9,393` | `2,121` (`1,060` / `1,061`) | `44` ($T=24$) | `1,419` | `3,175` | `23` (`1`, 24/24 phases) | `139` | `15` | `9.27` / `4.63` / `2.36` |
| `ETTm1` | `96` | **Prospective period-96** | `27,457` | `6,817` (`3,408` / `3,409`) | `35` ($T=96$) | `11,425` | `11,425` | `19` (`1`, 96/96 phases) | `602` | `6` | `100.33` / `54.73` / `28.67` |
| `ETTm1` | `336` | **Prospective period-96** | `27,217` | `6,577` (`3,288` / `3,289`) | `34` ($T=96$) | `11,185` | `11,185` | `19` (`1`, 96/96 phases) | `589` | `18` | `32.72` / `16.36` / `8.30` |
| `ETTm2` | `96` | **Prospective period-96** | `27,457` | `6,817` (`3,408` / `3,409`) | `35` ($T=96$) | `11,425` | `11,425` | `19` (`1`, 96/96 phases) | `602` | `6` | `100.33` / `54.73` / `28.67` |
| `ETTm2` | `336` | **Prospective period-96** | `27,217` | `6,577` (`3,288` / `3,289`) | `34` ($T=96$) | `11,185` | `11,185` | `19` (`1`, 96/96 phases) | `589` | `18` | `32.72` / `16.36` / `8.30` |
| `ECL` | `336` | *Non-prospective descriptive* | `14,299` | `3,347` (`1,673` / `1,674`) | `69` ($T=24$) | `2,295` | `4,927` | `23` (`1`, 24/24 phases) | `215` | `15` | `14.33` / `7.17` / `3.64` |

### Key Structural Guarantees From the Table

- Every included prospective cell has `effective_blocks >= 29.80` at block multiplier `1` (`traffic H=96`: `29.80`; `ETTm1/ETTm2 H=336`: `32.72`; `ETTm1/ETTm2 H=96`: `100.33`).
- `traffic H=336` yields only `9.27 < 10` effective blocks and is therefore excluded from prospective confirmatory tests (consistent with `docs/prespecification_solar.md` Section 8).
- Every chosen stride is coprime to $T$ (`gcd(23, 24) = 1`, `gcd(19, 96) = 1`), so test origins visit all `24/24` hourly phases on `traffic`/`ECL` and all `96/96` quarter-hour phases on `ETTm1`/`ETTm2`.
- Every calendar phase in $\mathcal{D}_{\mathrm{q}}$ has at least `34` calibration windows (`>= 20 = max(5, ceil(1/0.05))`), guaranteeing zero fallback groups for `phase` and `phase_coarse` across all $\alpha \in \{0.05, 0.10, 0.20\}$.

## 3. Forecasters, Seeds, and Training Settings (No Tuning)

All forecasters use the exact canonical RevIN hyperparameters from `results/publication/` with zero hyperparameter search on `traffic`, `ETTm1`, or `ETTm2`:

- Shared settings: `features = "M"`, `seq_len = 96`, `label_len = 48`, `cal_fraction = 0.2`, `revin = True` (`RevIN(enc_in, affine=True)`), `batch_size = 128`, `learning_rate = 0.001`, `lradj = "cosine"`, `train_epochs = 20`, `patience = 5`, `grad_clip = 1.0`, `dropout = 0.05`, `strict_determinism = True`, `seeds = [42, 123, 456]`.
- **`dlinear` (`DLinear + RevIN`)**: `kernel_size = 25`.
- **`patchtst` (`PatchTST-lite + RevIN`)**: `patch_len = 16`, `patch_stride = 8`, `d_model = 64`, `nhead = 8`, `num_layers = 3`, `dim_feedforward = 256`, `dropout = 0.05`.
- **`cissn` (`CISSN + RevIN`, legacy architecture)**: `state_dim = 5`, `d_model = 64`, `dropout = 0.05`, `lambda_cov = 1.0`, `lambda_temp = 0.5`, `seasonal_period = T`.

### Run Matrix (45 Training Runs Total)

1. **Prospective independent (`traffic`, $H=96$, `stride=23`):** `dlinear` (3 seeds) and `cissn` (3 seeds) = **6 runs** (2 cells).
   `patchtst` is omitted on 862-channel `traffic` because channel-independent attention over `128 x 862 = 110,336` variate sequences per batch exceeds the single-GPU runtime budget; `patchtst` runs across all `ETTm1`/`ETTm2` cells.
2. **Prospective period-$T=96$ (`ETTm1` and `ETTm2`, $H \in \{96, 336\}$, `stride=19`):** `dlinear`, `patchtst`, and `cissn` (3 seeds each) = **36 runs** (12 cells).
3. **Non-prospective descriptive (`ECL`, $H=336$, `stride=23`):** `dlinear` (3 seeds) = **3 runs** (1 descriptive cell).

### Structural Validity Exclusion Rule

- Every trained run is checked by `cissn/evaluation/sanity.py::check_forecast_sanity`.
- A run with `structural_passed == False` (non-finite forecasts or bounds, shape mismatch, or inverted intervals) is excluded and rerun once at the same seed.
- No run is ever excluded for weak point-forecast quality; quality flags remain advisory and visible in `diagnostics.csv`.

## 4. Conformal Calibrators and Zero-Leakage Contract

All calibrators run at $\alpha \in \{0.05, 0.10, 0.20\}$; primary confirmatory inference uses $\alpha = 0.10$.
Every learned parameter (K-means centroids, PCA projection, HopCPT temperature $\beta$, ResCP reservoir temperature $\beta$, ridge log-scale weights, phase scales $\hat{s}_{p,h,d}$, flat scale multiplier $c$, and `calselect` choice) is fitted **strictly on $\mathcal{D}_{\mathrm{fit}}$**, and split quantiles are calibrated **strictly on $\mathcal{D}_{\mathrm{q}}$** (all from `cissn/conformal/localized.py`, `cissn/conformal/phase.py`, `cissn/conformal/state_conditional.py`, and `cissn/conformal/aci.py`).
Deterministic full-calibration methods (`flat_full`, `phase_full`, `phase_coarse_full`) learn zero parameters and calibrate on $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$.
Online delayed-feedback methods (`aci`, `phase_aci`) use clipped miscoverage updates $\alpha_{t+1} = \mathrm{clip}(\alpha_t + \eta(\alpha - \mathrm{miss}_t), 0, 1)$ with $\eta = 0.005$, updating only after $t_i + H \le t_j$.
As descriptive sensitivity diagnostics at $\alpha = 0.10$, every run also logs clipped vs unclipped `aci` and `phase_aci` across $\eta \in \{0.002, 0.005, 0.01\}$ (`level_min`, `level_max`, `n_clipped_low`, `n_clipped_high`, `n_capped`, `n_zero_width`) in `aci_sensitivity.csv`, plus full within-step residual NMI and phase-conditioned AMI diagnostics in `diagnostics.csv`.

- **Common calibrators (all 3 forecasters):**
  - Split flat and scaled flat: `flat_paired`, `flat_full`, `flat_scaled`.
  - Matched calendar controls: `phase` ($T$ slots on $\mathcal{D}_{\mathrm{q}}$), `phase_coarse` ($G=5$ equal-arc bins `phase * 5 // T` on $\mathcal{D}_{\mathrm{q}}$), `phase_scaled` (per-cell phase scale on $\mathcal{D}_{\mathrm{fit}}$, calibrated on $\mathcal{D}_{\mathrm{q}}$).
  - Full-calibration deterministic calendar methods: `phase_full`, `phase_coarse_full`.
  - Automated calibration-only selector: `calselect` (selects among `{flat_full, phase_coarse_full, phase_full}` by chronological $\mathcal{D}_{\mathrm{fit}} \to \mathcal{D}_{\mathrm{q}}$ Winkler loss).
  - Multi-family localized and input-stat CP: `hopcpt` (RevIN-standardized lookback cosine softmax, $\beta \in \{0, 1, 2, 5, 10, 20\}$ tuned on $\mathcal{D}_{\mathrm{fit}}$), `rescp` (untrained echo-state reservoir, spectral radius `0.9`, $h_t \in \mathbb{R}^{32}$, averaged across 5 fixed reservoir seeds `0..4`, $\beta$ tuned on $\mathcal{D}_{\mathrm{fit}}$), `revin_kmeans` (5-means on causal input-window RevIN stats), `revin_scaled` (per-cell log-linear ridge scaling on causal input-window RevIN stats).
  - Constructive phase-normalized and online methods: `phase_norm_revin` (phase normalization plus causal RevIN-stat scaling), `aci` (clipped delayed-feedback ACI), `phase_aci` (clipped delayed-feedback ACI on phase-normalized residuals).
- **Additional calibrators for `cissn`:** `state` (5-means on CISSN state), `state_scaled_per_cell` (per-cell state-scaled CP on CISSN state), `phase_coarse_state` (`phase_coarse` crossed with CISSN 5-means), `phase_norm_state` (phase normalization plus CISSN state scaling).
- **Additional calibrators for `patchtst`:** `patchtst_kmeans` (5-means on PatchTST encoder embeddings), `patchtst_kernel` (kernel-localized CP on PatchTST encoder embeddings), `state_scaled_per_cell` (per-cell scaling on PatchTST embeddings), `phase_coarse_state` (`phase_coarse` crossed with PatchTST 5-means), `phase_norm_state` (phase normalization plus PatchTST embedding scaling).

## 5. Statistical Estimator, Sign Convention, and Outcome Classification

For each cell `(dataset, H, model)` at $\alpha = 0.10$:

1. Verify all 3 seeds share identical `test_origins`, `test_phases`, and `test_true`.
2. Average per-origin metrics (coverage, width, Winkler score, miss penalty) across the 3 seeds at each origin $t \in \{1, \dots, n_{\mathrm{orig}}\}$.
3. For any ordered comparison `A minus B`, define paired origin differences $d_t = \bar{W}_t(A) - \bar{W}_t(B)$ and relative mean difference:
   $$\Delta_{\mathrm{rel}}(A, B) = \frac{\frac{1}{n_{\mathrm{orig}}}\sum_{t=1}^{n_{\mathrm{orig}}} d_t}{\bar{W}(B)}.$$
   **Sign convention:** negative values ($\Delta_{\mathrm{rel}}(A, B) < 0$) mean method `A` has lower (better) Winkler score than method `B`; positive values ($\Delta_{\mathrm{rel}}(A, B) > 0$) mean method `B` has lower (better) Winkler score than method `A`.
4. Compute moving-block bootstrap percentile CIs at block length $b = \lceil m \cdot H / \text{stride} \rceil$ with `n_boot = 5000`, `seed = 0`, primary multiplier `m = 1`, and sensitivity multipliers `m in {2, 4}` (plus ratio-of-means bootstrap CIs as sensitivity).
   - Two-sided confidence level $c$ uses quantiles `[(1 - c) / 2, 1 - (1 - c) / 2]` of the resampled relative means $\bar{d}^* / \bar{W}(B)$ (exact sign match with $\bar{d}^*$ because $\bar{W}(B) > 0$).
   - Define the exact two-sided bootstrap p-value from the same 5,000 resamples as $p = \frac{2 \min(\#\{\bar{d}^* \le 0\}, \#\{\bar{d}^* \ge 0\}) + 1}{5001}$ (strictly monotone with the nested percentile CI exclusion of zero, used to order Holm step-down ranks).
5. **Outcome classification for learned/localized method $M$ vs controls** (at the assigned CI `[L, U]` for `M minus control`):
   - **Outcome A (not separated from a clock, or clock wins):** $U \ge 0$ for at least one calendar control $C \in \{\text{phase\_coarse}, \text{phase}\}$. Sub-labels: **Outcome A-strong (clock beats learned)** if $L > 0$ for at least one $C$; **Outcome A-weak (not separated)** if $L \le 0 \le U$ and no $C$ has $L > 0$.
   - **Outcome C (beats both clocks, not separated from global scale):** $U < 0$ for both `phase_coarse` and `phase`, AND $U \ge 0$ for `flat_scaled`.
   - **Outcome B (beats both clocks and global scale):** $U < 0$ for `phase_coarse`, `phase`, and `flat_scaled`. Attach the coverage qualifier `"with lower coverage"` if mean coverage of $M$ is more than `1.0 pp` (`0.01`) below any of those three controls.

## 6. Pre-Registered Prospective Hypotheses and Decision Rules

All prospective verdicts below are computed automatically by `experiments/run_prospective_suite.py` and saved to `results/tmlr_extension_20261224/prospective/prospective_verdict.json`.

### Hypothesis H1: Prospective Validation of the Calibration-Only `Prof. r >= 0.80` Rule

- **Scope:** All **14 prospective cells** (`traffic H=96`: 2 cells; `ETTm1/ETTm2 H in {96, 336}`: 12 cells) at $\alpha = 0.10$.
- **Calibration-only predictor:** For each seed, compute `profile_correlation` (`Prof. r`) strictly on calibration halves $(\mathcal{D}_{\mathrm{fit}}, \mathcal{D}_{\mathrm{q}})$ via `calendar_diagnostic` (Pearson correlation between phase-centered $(T, H)$ mean absolute residual profiles). Average `Prof. r` across the 3 seeds per cell before inspecting test scores.
- **Evaluated learned comparators per forecaster:**
  - `dlinear`: `hopcpt`, `rescp`.
  - `cissn`: `state`, `hopcpt`, `rescp`.
  - `patchtst`: `patchtst_kmeans`, `patchtst_kernel`, `hopcpt`, `rescp`.
  (Across all 14 prospective cells: 5 `dlinear` cells x 2 + 5 `cissn` cells x 3 + 4 `patchtst` cells x 4 = **41 `(cell, learned_method)` pairs**.)
- **Pre-registered predictions:**
  - **H1a (`Prof. r >= 0.80`):** For every cell with calibration `Prof. r >= 0.80`, `phase_coarse` achieves lower Winkler than each evaluated learned comparator $M$ (Outcome A: 95% CI of `M minus phase_coarse` has $U_{0.95} \ge 0$, with point estimate $\hat{\Delta}_{\mathrm{rel}}(M, \text{phase\_coarse}) > 0$ and strong win when $L_{0.95} > 0$).
  - **H1b (`Prof. r < 0.80`):** For cells with calibration `Prof. r < 0.80`, `phase_coarse` does not reliably outperform `flat_paired` or learned comparators.
- **Exact verdict rule for H1:**
  - **H1a confirmed** if among all cells with `Prof. r >= 0.80`: (1) `100%` of evaluated `(cell, M)` pairs yield Outcome A against `phase_coarse` ($U_{0.95} \ge 0$), AND (2) at least `80%` yield point-estimate lower Winkler for `phase_coarse` ($\hat{\Delta}_{\mathrm{rel}}(M, \text{phase\_coarse}) > 0$).
  - **H1b verdict:** If at least one prospective cell has `Prof. r < 0.80`, **H1b confirmed** if the mean relative gain of `phase_coarse` over `flat_paired` is strictly smaller (less negative) in `Prof. r < 0.80` cells than in `Prof. r >= 0.80` cells and fewer than `50%` of `Prof. r < 0.80` pairs have `L_{0.95}(M, phase_coarse) > 0`. If zero prospective cells have `Prof. r < 0.80`, record H1b as `not_triggered_all_cells_high_r` (never claim H1b confirmed without low-`r` cells).
  - Also report `traffic` (`2` independent cells) separately from `ETTm1`/`ETTm2` (`12` period-96 cells); never pool them silently.

### Hypothesis H2: Prospective Multi-Family Confounding on Independent `traffic H=96`

- **Scope:** Strictly the domain-independent `traffic H=96` (`stride=23`, `29.80` effective blocks, $\alpha = 0.10$).
- **Three primary confirmatory families (each tested against BOTH calendar controls `phase_coarse` and `phase` via 2-test Holm step-down: 97.5% -> 95.0% CIs):**
  - **H2.1 (`HopCPT` on `DLinear + RevIN`):** `hopcpt` minus `phase_coarse` and `hopcpt` minus `phase`.
  - **H2.2 (`ResCP` on `DLinear + RevIN`):** `rescp` minus `phase_coarse` and `rescp` minus `phase`.
  - **H2.3 (`State-CISSN` on `CISSN + RevIN`):** `state` minus `phase_coarse` and `state` minus `phase`.
- **Holm-Bonferroni step-down procedure (within each 2-control pair, familywise $\alpha = 0.05$):**
  1. Compute 97.5% moving-block CIs for `M - phase_coarse` and `M - phase`.
  2. If either CI excludes 0 (i.e., $L_{0.975} > 0$ or $U_{0.975} < 0$), that comparison passes at 97.5% and the second comparison is read at its 95.0% CI.
  3. If neither CI excludes 0 at 97.5%, both comparisons are read at their 97.5% CIs.
- **Additional global familywise check across H2.1-H2.3:** Also compute the 3-family Holm step-down across the 3 primary `M - phase_coarse` comparisons (`98.333% -> 97.5% -> 95.0%` CIs) and report exact `M - flat_paired` (95% CI) beside each family to show whether $M$ beats flat CP.
- **Exact verdict rule for each family H2.k ($k \in \{1, 2, 3\}$):**
  - **Confounding confirmed (strong):** Holm-adjusted lower bound $L > 0$ for `M - phase_coarse` or `M - phase` (the zero-parameter clock achieves strictly lower Winkler than $M$).
  - **Confounding confirmed (weak / Outcome A):** $U_{0.95} \ge 0$ for at least one of `{phase_coarse, phase}` (the data do not separate $M$ from a clock).
  - **Confounding refuted (Outcome B):** Holm-adjusted $U < 0$ for BOTH `phase_coarse` and `phase`, AND $U_{0.95} < 0$ for `flat_scaled`.
- **Secondary descriptive checks on `traffic H=96` (no confirmatory claim):** `hopcpt` and `rescp` on `CISSN + RevIN`, `revin_kmeans` vs `phase_coarse`, `revin_scaled` vs `phase_scaled`, and `state_scaled_per_cell` vs `phase_scaled`.

### Hypothesis H3: Prospective Constructive Methods Validation (`Phase full`, `CalSelect`, `Phase-ACI`)

- **Primary independent confirmatory scope:** `traffic H=96` (`DLinear + RevIN`, and identically evaluated on `CISSN + RevIN`, $\alpha = 0.10$, `29.80` effective blocks).
- **Period-$T=96$ prospective replication scope:** All 12 `ETTm1` and `ETTm2` cells ($H \in \{96, 336\}$, 3 forecasters, $\alpha = 0.10$, reported per cell without pooling with `traffic`).
- **Three primary constructive comparisons (3-test Holm-Bonferroni step-down on `traffic H=96` per forecaster: 98.333% -> 97.5% -> 95.0% CIs):**
  - **H3.1 (Zero data-splitting tax, Corollary 1):**
    - Primary: `phase_full` minus `phase` (Winkler).
    - Paired check (within-pair 97.5% -> 95.0% Holm CIs): `phase_coarse_full` minus `phase_coarse` (Winkler).
    - Prediction: $U_{\mathrm{Holm}} < 0$ (strict improvement from doubling calibration sample size $n_g \to 2n_g$ without splitting tax), or $U_{0.95} \le 0$ without degradation. If $L_{0.95} > 0$, report calibration-to-test non-stationarity reversal explicitly (Theorem 1 shift term).
  - **H3.2 (`CalSelect` automated selector):**
    - Primary: `calselect` minus `flat_paired` (Winkler).
    - Secondary diagnostic: which candidate (`flat_full`, `phase_coarse_full`, `phase_full`) `calselect` selected per seed on $\mathcal{D}_{\mathrm{fit}} \to \mathcal{D}_{\mathrm{q}}$, and `calselect` minus best static calendar comparator.
    - Prediction: $U_{\mathrm{Holm}} < 0$ on `calselect - flat_paired` (beats `flat_paired` strictly from calibration data).
  - **H3.3 (`Phase-ACI`, clipped $\alpha_t \in [0, 1]$, $\eta = 0.005$):**
    - Primary: `phase_aci` minus `aci` (Winkler).
    - Paired check (2-test 97.5% -> 95.0% Holm CIs): `phase_aci` minus `phase` on Winkler score AND on absolute coverage calibration error $|\mathrm{Cov}(\text{phase\_aci}) - 0.90| - |\mathrm{Cov}(\text{phase}) - 0.90|$ (computed via moving-block bootstrap over origin-level coverages: $|\bar{C}^*(\text{phase\_aci}) - 0.90| - |\bar{C}^*(\text{phase}) - 0.90|$).
    - Prediction: $U_{\mathrm{Holm}} < 0$ on `phase_aci - aci` (Winkler) and lower absolute coverage calibration error than static `phase` ($U < 0$ on coverage-error difference). Always disclose that both `aci` and `phase_aci` use delayed test feedback after lag $H$.
- **Secondary constructive diagnostics (descriptive):** Compare non-sparse `phase_norm_revin` against `phase_coarse`, and `phase_norm_state` against sparse crossed `phase_coarse_state` and `phase_coarse`, across all 14 prospective cells.

## 7. Non-Prospective Descriptive Extension (`ECL`, $H=336$, `DLinear + RevIN`)

- Evaluated in a separate output group (`evidence_role = "descriptive_non_prospective"`) using `DLinear + RevIN`, 3 seeds (`42, 123, 456`), $H=336$, `stride=23` (`215` origins, `14.33` effective blocks).
- Computes the full common calibrator suite (`flat_paired`, `flat_full`, `flat_scaled`, `phase`, `phase_coarse`, `phase_full`, `phase_coarse_full`, `phase_scaled`, `hopcpt`, `rescp`, `revin_kmeans`, `revin_scaled`, `phase_norm_revin`, `calselect`, clipped `aci`, clipped `phase_aci`), plus clipped vs unclipped ACI diagnostics across $\eta \in \{0.002, 0.005, 0.01\}$ and full within-step residual NMI and conditional AMI diagnostics.
- Because `ECL` test scores were previously read, `ECL` results NEVER enter H1, H2, or H3 verdicts and are always reported as descriptive.

## 8. Allowed and Disallowed Claims

- **Allowed:**
  - Prospective independent confirmation of H1, H2, and H3 on `traffic H=96` strictly following the verdicts in `prospective_verdict.json`.
  - Prospective period-$T=96$ replication on `ETTm1` and `ETTm2`, explicitly disclosing shared transformer plants with `ETTh1` and `ETTh2`.
  - Paired moving-block CIs (block multiplier 1 primary, multipliers 2 and 4 sensitivity) and exact Holm-adjusted decisions.
  - Descriptive reporting of `ECL` multi-family localized CP and clipped `aci`/`phase_aci`.
- **Not allowed:**
  - Pooling `traffic` with `ETTm1`/`ETTm2` or previously read datasets into a single confirmatory estimate.
  - Calling `ETTm1`/`ETTm2` domain-independent or calling `ECL` prospective.
  - Claiming H1b confirmed if no prospective cell has `Prof. r < 0.80`.
  - Presenting `aci` or `phase_aci` as split-conformal methods without noting delayed test feedback.
  - Modifying any hypothesis, stride, horizon, seed, or decision rule after the first prospective test window is evaluated.

## 9. Deviations Log

Any post-seal deviation must be recorded below with date and reason; primary comparisons, horizons, strides, seeds, bootstrap settings, and Holm rules do not change.

- *(None as of sealing on 2026-12-24.)*
