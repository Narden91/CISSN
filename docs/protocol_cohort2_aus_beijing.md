# Cohort 2 Prospective Protocol (`aus_elec`, `beijing_air`)

**Status:** Fixed before reading, summarizing, or scoring any validation or test row of `aus_elec` or `beijing_air` (2026-12-25).
This document governs Prospective Cohort 2 in `experiments/run_cohort2_suite.py`.
**Provenance note (post-run filename cleanup):** The pre-access protocol locked before executing Cohort 2 was stored as `docs/prespecification_prospective_v2_20261225.md` (SHA-256 `5a6b1509e60638ee32b9e68c9b423182540685227f5606183d36c8792a9dfb25`), which is the digest recorded in `results/remedy_and_cohort2/cohort2/protocol.json` and `cohort2_verdict.json`. After Cohort 2 finished on 2026-12-25, the file was renamed and text-cleaned to `docs/protocol_cohort2_aus_beijing.md` without changing any split, horizon, hyperparameter, hypothesis clause, or Holm decision rule; `experiments/run_cohort2_suite.py` verifies the current file's SHA-256 digest at startup.
Historical fixed protocols (`docs/prespecification.md`, `docs/prespecification_solar.md`, and Cohort 1 `docs/prespecification_prospective_20261224.md`, SHA-256 `d6a126f3946c41b1748d04e4411a211206d4835a6607c3a9279654587ea7dd87`) remain untouched.

## 1. Exposure Disclosure, Provenance, and Data Integrity

Before finalizing this protocol, we verified zero prior training runs, checkpoints, or evaluations for `aus_elec` or `beijing_air` in `results/` and `checkpoints/`.
Both CSV files were built deterministically from official public archives by `experiments/prepare_cohort2_data.py` and verified by `cissn/data/registry.py::verify_dataset(..., require_exact_checksum=True)`.
No numeric value from any validation or test row (`rows >= int(0.7 * N)`) was read, printed, plotted, or summarized before running the test suite; all numeric summaries below come strictly from the training-plus-calibration slice (`rows [0, int(0.7 * N))`).

| Dataset | Domain and Independence Role | Source Archive and SHA-256 | Built CSV and SHA-256 (Semantic SHA-256) | Rows x Channels | Cadence and Periods ($T$, $2T$) | Date Range | Final NaNs | Zero-Var Channels (Train+Cal) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `aus_elec` | **Primary independent multi-period domain** (Australian 5-state electricity grid demand; held out) | Monash/AEMO Zenodo `10.5281/zenodo.4659727` (`b1439c28a631766bd05ee327f1f430a887b9f53b38a8cd5c0769ded1fd4aaf5a`) | `data/aus_elec.csv` `de72202b77103d7bf66dbbd5e435fc0422f42a35e237d0d2bee1d6a5a4ea2261` (`32464fc9ff7e2717ec1f05078995c4b3251f97fd41c3adb706ec37a4d7bcd482`) | `70,128 x 5` (`NSW, VIC, QUN, SA, TAS`) | Exact `30min`, $T=48$, $2T=96$ | `2011-03-01 00:00:00` to `2015-02-28 23:30:00` | `0` (`0` imputed) | `0` |
| `beijing_air` | **Primary independent atmospheric chemistry domain** (Beijing 12-station mean air quality and co-located meteorology; held out) | UCI ML Repo 501, Zhang et al. (2017) (`b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4`) | `data/beijing_air.csv` `6538d4815a53bfa89ce49ed3645610d0d9e72b32c65b95a599e00a70f1db47af` (`2dadcced46a9d5811945d1a61db5a2156b48bec1208bed7f7c77c38ab9da3232`) | `35,064 x 10` (`PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, WSPM`) | Exact `1h`, $T=24$, $2T=48$ | `2013-03-01 00:00:00` to `2017-02-28 23:00:00` | `0` (`0.03%-0.58%` causal `ffill`) | `0` |

### Construction Details, Rejected Candidates, and Train+Cal Metadata

- **Candidates rejected during data checks before finalizing the protocol:**
  - Monash `pedestrian_counts_dataset` (`10.5281/zenodo.4656626`): dropped missing/DST hours without `?` placeholders, shifting wall-clock hour-of-day phases by $\ge 1\text{ h/yr}$ across sensors.
  - UCI `bike_sharing` (`hour.csv`, `17,379` rows): contained 76 missing-hour gaps (up to 23h) and lacked sufficient weekend observations per slot for `2T = 48` at $\alpha = 0.05$.
- **`aus_elec` construction:** Exact 4-year contiguous window (`2011-03-01 00:00:00` to `2015-02-28 23:30:00`, `70,128` 30-min steps, 0 timestamp gaps, 0 NaNs, 0 imputation) across all 5 states on fixed AEST time. Strictly on `train+cal` (`rows [0, 49089)`): range `[232.21, 12285.49]`, zero fraction `0.0000`, `lag1_ac = 0.9828` (min `0.9792`), `lag48_ac = 0.8549`, `lag336_ac = 0.8472`, year-to-year slot alignment `r = 0.981-0.9997`, weekday/weekend demand ratio `1.13-1.17x`, and `R2(2T=96) - R2(T=48) = +0.062` to `+0.186`.
- **`beijing_air` construction:** Exact 4-year contiguous grid (`2013-03-01 00:00:00` to `2017-02-28 23:00:00`, `35,064` hourly rows, 0 timestamp gaps) taking the cross-station arithmetic mean across all 12 Beijing stations for each of the 10 continuous channels. Row 0 has 10-12 non-missing stations on every channel. Rare hours where all 12 stations were simultaneously offline (`PM2.5: 81/35064 [0.23%]`, `PM10: 83 [0.24%]`, `SO2: 87 [0.25%]`, `NO2: 87 [0.25%]`, `CO: 204 [0.58%]`, `O3: 107 [0.31%]`, `TEMP/PRES/DEWP: 18 [0.05%]`, `WSPM: 12 [0.03%]`) are filled strictly causally with forward-fill (`ffill`, zero backward peeking). Strictly on `train+cal` (`rows [0, 24544)`): range `[-31.23, 8871.43]`, zero fraction `0.000086`, `lag1_ac = 0.9751` (min `0.9015`), `lag24_ac = 0.6178`, `lag168_ac = 0.4111`.
- **Transparent note on `aus_elec` vs `ECL`:** `aus_elec` records regional state-grid aggregate half-hourly demand in Australia (5 states, 2011-2015, real AEST wall-clock timestamps, $T=48$), distinct in geography, aggregation level, cadence, and period from Portuguese municipal smart-meter `ECL` (321 clients, hourly, $T=24$, which also carries Autoformer's constructed `2016-07-01` date stamp shifted by `-1` day). `beijing_air` is an atmospheric chemistry and urban air pollution domain with zero overlap with electricity, traffic, finance, solar, or European meteorology.

## 2. Exact Splits, Horizons, Strides, Calibration Counts, and Effective Blocks

Both datasets use `Dataset_Custom` (`cissn/data/dataset.py`) with canonical 70/10/20 splits, `seq_len = 96`, `label_len = 48`, `cal_fraction = 0.2` (carved from the tail of the 70% train slice; `StandardScaler` fit strictly on `train` excluding `cal`), `calibration_stride = 1`, and chronological calibration halves $\mathcal{D}_{\mathrm{fit}} = [0, \lfloor N_{\mathrm{cal}}/2 \rfloor)$ and $\mathcal{D}_{\mathrm{q}} = [\lfloor N_{\mathrm{cal}}/2 \rfloor, N_{\mathrm{cal}})$.

**Pre-data horizon inclusion cutoff:** Every confirmatory cell must achieve at least **`25` effective horizon blocks** at primary multiplier $m=1$ (`n_origins / ceil(H / stride) >= 25`). Under this fixed rule:
- `aus_elec` includes $H \in \{96, 336\}$ (`121.20` and `39.73` effective blocks).
- `beijing_air` includes $H \in \{96, 192\}$ (`60.20` and `33.00` effective blocks) and excludes $H = 336$ (`19.40 < 25` effective blocks).

| Dataset | Horizon $H$ | Role | Train Windows | Cal Windows ($\mathcal{D}_{\mathrm{fit}}$ / $\mathcal{D}_{\mathrm{q}}$) | Min Bin in $\mathcal{D}_{\mathrm{q}}$ ($T$ / $2T$) | Min $2T$ Bin in $\mathcal{D}_{\mathrm{fit},2}$ | Val Windows | Test Windows | Stride ($\gcd(s,2T)$) | Test Origins | Delay $K = \lceil H/s \rceil$ | Effective Blocks ($1\times$ / $2\times$ / $4\times$) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `aus_elec` | `96` | **Cohort 2 independent** | `39,080` | `9,723` (`4,861` / `4,862`) | `101` / `29` | `14` | `6,917` | `13,932` | `23` (`1`) | `606` | `5` | `121.20` / `67.33` / `35.65` |
| `aus_elec` | `336` | **Cohort 2 independent** | `38,840` | `9,483` (`4,741` / `4,742`) | `98` / `28` | `14` | `6,677` | `13,692` | `23` (`1`) | `596` | `15` | `39.73` / `19.87` / `10.10` |
| `beijing_air` | `96` | **Cohort 2 independent** | `19,444` | `4,814` (`2,407` / `2,407`) | `100` / `29` | `14` | `3,411` | `6,919` | `23` (`1`) | `301` | `5` | `60.20` / `33.44` / `17.71` |
| `beijing_air` | `192` | **Cohort 2 independent** | `19,348` | `4,718` (`2,359` / `2,359`) | `98` / `28` | `14` | `3,315` | `6,823` | `23` (`1`) | `297` | `9` | `33.00` / `17.47` / `8.74` |
| `beijing_air` | `336` | *Excluded (<25 blocks)* | `19,204` | `4,574` (`2,287` / `2,287`) | `95` / `26` | `14` | `3,171` | `6,679` | `23` (`1`) | `291` | `15` | `19.40` / `9.70` / `4.93` |

- Every included cell satisfies $N_{\mathrm{q}} \gg \frac{7}{2} m T$ at all $\alpha \in \{0.05, 0.10, 0.20\}$ (`D_q min_2T >= 28 >= 20 = max(5, ceil(1/0.05))`), giving zero fallback bins in `phase`, `phase_wkday`, `phase_full`, and `phase_wkday_full`.
- Even inside the recent sub-half $\mathcal{D}_{\mathrm{fit},2}$ of `CalSelect+`, `min_2T = 14 >= 10` at primary $\alpha = 0.10$.
- `stride = 23` is coprime to $T$, $2T$, and $7T$ on both datasets (`gcd(23, 336) = gcd(23, 168) = 1`), visiting all diurnal and weekly slots evenly.

## 3. Forecasters, Initializations, and Training Settings (Zero Tuning)

All three RevIN forecasters run across all 4 `(dataset, horizon)` combinations = **12 cells x 3 independent initializations (`42, 123, 456`) = 36 training runs** using exact canonical hyperparameters from `results/publication/` and Cohort 1:

- Shared: `features = "M"`, `seq_len = 96`, `label_len = 48`, `cal_fraction = 0.2`, `revin = True` (`RevIN(enc_in, affine=True)`), `batch_size = 128`, `learning_rate = 0.001`, `lradj = "cosine"`, `train_epochs = 20`, `patience = 5`, `grad_clip = 1.0`, `dropout = 0.05`, `strict_determinism = True`.
- **`dlinear` (`DLinear + RevIN`)**: `kernel_size = 25`.
- **`patchtst` (`PatchTST-lite + RevIN`)**: `patch_len = 16`, `patch_stride = 8`, `d_model = 64`, `nhead = 8`, `num_layers = 3`, `dim_feedforward = 256`, `dropout = 0.05`.
- **`cissn` (`CISSN + RevIN`, base architecture)**: `state_dim = 5`, `d_model = 64`, `dropout = 0.05`, `lambda_cov = 1.0`, `lambda_temp = 0.5`, `seasonal_period = T`.
- **Structural validity rule:** Verified by `check_forecast_sanity`; a run failing `structural_passed` retries once at the same initialization and is excluded if it fails twice. Advisory forecast-quality warnings from `sanity.json` never exclude runs and are logged beside every verdict.

## 4. Conformal Calibrators, Fixed `eta_blk = 0.30`, and Zero-Leakage Contract

All calibrators run at $\alpha \in \{0.05, 0.10, 0.20\}$; primary confirmatory inference uses $\alpha = 0.10$.
Every learned parameter fits strictly on $\mathcal{D}_{\mathrm{fit}}$, split quantiles calibrate strictly on $\mathcal{D}_{\mathrm{q}}$, deterministic full-calibration controls learn zero parameters and calibrate on $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$, and `ResCP-style` uses unified **5-draw half-width averaging** across fixed reservoir draws `0..4`.

- **Common calibrators (all 3 forecasters):**
  - Flat and scale: `flat_paired`, `flat_full`, `flat_scaled`.
  - Matched calendar controls ($\mathcal{D}_{\mathrm{q}}$): `phase_coarse` ($G=5$ equal-arc bins), `phase` ($T$ slots), `phase_wkday` ($2T$ weekday/weekend $\times$ slot via `WeekdayPhaseConformal` with nested fallback `(slot, wknd) -> slot -> global`), `phase_scaled`.
  - Full-calibration deterministic calendar ($\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$): `phase_coarse_full`, `phase_full`, `phase_wkday_full`, plus descriptive `phase_weekly_full` ($7T$ via `WeeklyPhaseConformal`).
  - Automated calibration-only selectors: pooled `calselect` and drift-safe **`calselect_plus`** (`CalSelectPlusConformal`: chronological sub-half split $\mathcal{D}_{\mathrm{fit}} = \mathcal{D}_{\mathrm{fit},1} \cup \mathcal{D}_{\mathrm{fit},2}$ validated on strictly future $\mathcal{D}_{\mathrm{q}}$ across `{flat, phase_coarse, phase, phase_wkday} x {full, recent}` with strict `<` tie-breaking simplest and `full` first).
  - Multi-family localized and input-stat proxies (strictly untrained static-memory proxies where applicable): `hopcpt`, `rescp` (5-draw averaged half-widths), `revin_kmeans`, `revin_scaled`, `phase_norm_revin`.
  - Online delayed-feedback methods (all strictly updating after $t_i + H \le t_j$, disclosed as online test-feedback methods):
    - `aci` (clipped $\alpha_t \in [0, 1]$, $\eta = 0.005$) and `aci_unclipped` (unclipped $\alpha_t$, $\eta = 0.005$, secondary comparator).
    - `phase_aci` (clipped arithmetic-scaled Phase-ACI, $\eta = 0.005$).
    - **`phase_qaci`** (unclipped delay-block-normalized quantile-space `PhaseQACIConformal`: granularity chosen strictly inside $\mathcal{D}_{\mathrm{fit},1} \to \mathcal{D}_{\mathrm{fit},2}$, shrunk floored geometric scales on $\mathcal{D}_{\mathrm{fit}}$ with $\lambda_s = 2.0$, $s_{\min} = 2\times 10^{-3}$, strict tracker indicator $\mathrm{err}_i^{\mathrm{trk}} = \mathbf{1}\{\tilde r_i > \tilde q_i\}$, non-negative output $\hat s_{b(t_j)}\max(0, \tilde q_j)$, and **fixed delay-block gain $\eta_{\mathrm{blk}} = 0.30$** giving $\gamma = (\eta_{\mathrm{blk}} / K)\max(\tilde q_0, 10^{-3})$ with $K = \lceil H / \Delta t_{\min} \rceil$, chosen strictly on previously read checkpoints in `results/remedy_and_cohort2/existing_remedies/` with zero tuning on `aus_elec` or `beijing_air`).
- **Additional model-specific calibrators:**
  - `cissn`: `state`, `state_scaled_per_cell`, `phase_coarse_state`, `phase_norm_state`.
  - `patchtst`: `patchtst_kmeans`, `patchtst_kernel`, `state_scaled_per_cell`, `phase_coarse_state`, `phase_norm_state`.
- **Mandatory collapse and diagnostic logging:** Every run logs `n_unique_test_widths` for all discrete calibrators (`revin_kmeans`, `state`, `patchtst_kmeans`, `phase_coarse`, `phase`, `phase_wkday`) to detect any 1-cluster shift collapse automatically, `per_seed_sign_agreement` (`3/3`, `2/3`, etc.) on every paired verdict, `sanity.json` advisory warning counts, diurnal and `2T` `Prof. r`, `calselect_plus` candidate choices, `phase_qaci` scale granularity, and descriptive sensitivity across $\eta_{\mathrm{blk}} \in \{0.15, 0.20, 0.30\}$.

## 5. Statistical Estimator, Sign Convention, and Outcome Classification

- Fit averaging: verify identical `test_origins`, `test_phases`, and `test_true` across all 3 fits per cell, then average per-origin `(coverage, width, winkler)` across the 3 fits.
- Sign convention for `A minus B`: $\Delta_{\mathrm{rel}}(A, B) = \bar{d} / \bar{W}(B)$ where $d_t = \bar{W}_t(A) - \bar{W}_t(B)$; negative values favor `A`.
- Moving-block bootstrap: `n_boot = 5000`, `seed = 0`, primary multiplier $m = 1$ ($b = \lceil H / s \rceil$) plus sensitivity $m \in \{2, 4\}$. **Primary CI estimator:** fixed-denominator relative percentile CI; **secondary sensitivity:** ratio-of-means percentile CI. Exact Holm-Bonferroni step-down follows `experiments/run_prospective_suite.py::holm_step_down`.
- **Zero-gray-zone Outcome classification for learned or localized proxy $M$ against 3-clock controls `{phase_coarse, phase, phase_wkday}` on $\mathcal{D}_{\mathrm{q}}$** (per-pair 3-test Holm `98.333% -> 97.5% -> 95.0%` + 95% `flat_scaled`):
  - **Outcome A-strong:** $L_{\mathrm{Holm}} > 0$ for at least one clock $C \in \{\text{phase\_coarse}, \text{phase}, \text{phase\_wkday}\}$.
  - **Outcome A-weak:** $U_{\mathrm{Holm}} \ge 0$ for at least one clock and no clock has $L_{\mathrm{Holm}} > 0$.
  - **Outcome C:** $U_{\mathrm{Holm}} < 0$ for all 3 clocks AND $U_{0.95} \ge 0$ for `M - flat_scaled`.
  - **Outcome B:** $U_{\mathrm{Holm}} < 0$ for all 3 clocks AND $U_{0.95} < 0$ for `M - flat_scaled` (attach `"with lower coverage"` if coverage of $M$ is $> 1.0\text{ pp}$ below any of those four comparators).
  - Also compute the exact 2-clock diurnal verdict (`{phase_coarse, phase}`, 2-test Holm `97.5% -> 95%`) on every pair to count diurnal-Outcome-B pairs resolved to 3-clock Outcome A.

## 6. Cohort 2 Hypotheses and Decision Rules

All verdicts below are computed automatically by `experiments/run_cohort2_suite.py` and written to `results/remedy_and_cohort2/cohort2/cohort2_verdict.json`.

### H1: Calibration-Only Diurnal `Prof. r >= 0.80` Stability Rule (12 cells)

- Calibration-only diurnal `Prof. r` averaged across 3 fits per cell (`2T` `Prof. r` logged descriptively).
- Unexercised guards: if `n_high_r == 0`, record `high_r_verdict = "not_triggered"`; if `n_low_r == 0`, record `low_r_verdict = "not_triggered"`.
- **High-$r$ confirmation:** Among all cells with `Prof. r >= 0.80`, **confirmed** iff `100%` achieve negative point difference `phase_coarse - flat_paired < 0` AND `>= 80%` achieve $U_{\mathrm{Holm}} < 0$ (Holm step-down across all high-$r$ cells; per-cell $U_{0.95} < 0$ count also reported).
- **Low-$r$ confirmation (if `n_low_r > 0`):** Mean relative `phase_coarse - flat_paired` gain is strictly stronger (more negative) in high-$r$ cells than in low-$r$ cells.

### H2: Multi-Period Calendar Control on `aus_elec` (6 cells / 18 adaptive pairs)

- **H2a-paired (6-test Holm across 6 `aus_elec` cells on `phase_wkday - phase`):** Confirmed iff $U_{\mathrm{Holm}} < 0$ in `>= 5/6` cells (also log per-cell 2-test Holm with `phase_wkday_full - phase_full` and per-cell $U_{0.95}$).
- **H2a-full (6-test Holm across 6 `aus_elec` cells on `phase_wkday_full - phase_full`):** Confirmed iff $U_{\mathrm{Holm}} < 0$ in `>= 5/6` cells.
- **H2b (18 `(cell, adaptive_proxy)` pairs on `aus_elec`:** `dlinear`: `{hopcpt, rescp}`; `cissn`: `{state, hopcpt, rescp}`; `patchtst`: `{patchtst_kmeans, patchtst_kernel, hopcpt, rescp}`):
  - Evaluate 3-clock Outcome A-strong / A-weak / C / B individually on all 18 pairs (plus 2-clock diurnal verdict and exact resolution count).
  - Summary pass threshold: `>= 15/18` pairs yield Outcome A under 3-clock controls; all 18 pairs and any Outcome B cells are reported transparently without pooling away exceptions.

### H3: Zero-Split-Tax and Drift-Safe `CalSelect+`

- **H3a (`aus_elec`, 6 cells):** Two explicit 6-cell Holm families (also log per-cell 2-test Holm `97.5% -> 95%`):
  - Zero-split-tax clause: `phase_wkday_full - phase_wkday` has $U_{\mathrm{Holm}} < 0$ in `>= 5/6` cells.
  - `CalSelect+` clause: `calselect_plus - flat_paired` has $U_{\mathrm{Holm}} < 0$ in `6/6` cells (confirmed when both clauses hold; report both clauses individually).
- **H3b (`beijing_air`, 6 cells, drift-safety):** Per-cell 2-test Holm (`97.5% -> 95%`) on `{calselect_plus - calselect, calselect_plus - flat_paired}` (also log 6-cell Holm across cells):
  - **Confirmed** iff (i) `0/6` strict degradations vs `calselect` ($L_{\mathrm{Holm}} > 0$), AND (ii) `0/6` strict degradations vs `flat_paired` ($L_{\mathrm{Holm}} > 0$), AND (iii) strict improvement ($U_{\mathrm{Holm}} < 0$) vs at least one of `{calselect, flat_paired}` in `>= 4/6` cells.

### H4: Unclipped Delay-Block-Normalized `Phase-ACI+` at Fixed `eta_blk = 0.30`

- **Deterministic Tracker-Bound Parity Check (verified on `36/36` runs, 100% of `(h, d)` cells, tolerance `1e-12`; separate from empirical tests):**
  - Zero hard clipping (`n_clipped == 0`), exact tracker range $-\eta_{\mathrm{blk}}\alpha\tilde q_{\mathrm{step}} \le \tilde q_j \le \max(\tilde q_0, B_N) + \eta_{\mathrm{blk}}(1-\alpha)\tilde q_{\mathrm{step}}$, and exact two-sided $O(1/N_{\mathrm{eff}})$ tracker coverage inequality hold on every `(run, h, d)` cell.
- **H4a (`aus_elec`, 6 cells):** 6-test Holm on `phase_qaci - aci` (clipped ACI): confirmed iff $U_{\mathrm{Holm}} < 0$ in `>= 5/6` cells and `0/6` with $L_{\mathrm{Holm}} > 0$ (also report $U_{0.95}$ count and `phase_qaci - aci_unclipped` as secondary).
- **H4b (`beijing_air`, 6 cells, heavy-tail synoptic stress test):** Per-cell 2-test Holm (`97.5% -> 95%`) on `{phase_qaci - phase_aci, phase_qaci - aci}` (also log 6-cell Holm and `n_degradations_vs_phase_aci`):
  - **Confirmed** iff `0/6` strict degradations vs clipped `aci` ($L_{\mathrm{Holm}} > 0$), AND strict win ($U_{\mathrm{Holm}} < 0$) vs `phase_aci` or `aci` in `>= 4/6` cells.
- **H4c (all 12 cells, coverage calibration vs static `phase`):**
  - Triggered set: cells where static `phase` miscalibrates by $|\mathrm{Cov}(\text{phase}) - 0.90| > 0.01$. If 0 cells trigger, record `"not_triggered"`.
  - Confirmed iff paired moving-block bootstrap of $|\mathrm{Cov}(\text{phase\_qaci}) - 0.90| - |\mathrm{Cov}(\text{phase}) - 0.90|$ achieves $U_{\mathrm{Holm}} < 0$ (Holm across triggered cells; $U_{0.95}$ also reported) on `>= 75%` of triggered cells AND reduces mean $|\mathrm{Cov} - 0.90|$ across all 12 cells.

## 7. Allowed Claims and Deviations Log

- **Allowed:** Independent prospective confirmation of H1 through H4 strictly per `cohort2_verdict.json`, keeping Cohort 1 (`d6a126f3946c`) and Cohort 2 reported in separate tables without post-hoc re-thresholding or silently pooling Cohort 2 with Cohort 1 or previously read benchmarks.
- **Not allowed:** Editing horizons, strides, initializations, `eta_blk`, or decision rules after any Cohort 2 test window is opened; presenting `phase_qaci`, `aci`, or `phase_aci` as split-conformal without disclosing lag-$H$ test feedback; claiming adaptive recovery on any 1-cluster collapsed calibrator (`n_unique_test_widths == 1`).
- **Deviations log:** None (2026-12-25).
