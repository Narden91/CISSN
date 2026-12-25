# Methodology and scientific scope

## 1. Matched-control protocol and outcome rules

On periodic time series, beating flat CP on Winkler score does not establish uncertainty skill beyond time of day: lookback windows carry diurnal and weekly shape, so an encoder or similarity kernel can gain over constant widths by acting as a noisy clock.

Every comparison therefore fixes the trained forecaster, calibration residuals $r_t = |y_t - \hat y_t|$, and group budget across calibrators. For paired difference $M - C$ against matched clock $C$ (95\% moving-block bootstrap CI $[L, U]$, $B = 5000$, block length $\lceil mH/\text{stride}\rceil$, negative favoring $M$):

- **Outcome A (calendar confounding):** *A-strong* when $L_{\mathrm{Holm}} > 0$ against at least one matched clock; *A-weak* when $U_{\mathrm{Holm}} \ge 0$ against at least one clock and no clock has $L_{\mathrm{Holm}} > 0$.
- **Outcome B (beyond matched clocks):** $U_{\mathrm{Holm}} < 0$ against all matched clocks and $U_{0.95} < 0$ against `flat_scaled` (annotating any coverage shortfall above $1.0$~pp).
- **Outcome C (level adjustment only):** $U_{\mathrm{Holm}} < 0$ against matched clocks while tying or trailing `flat_scaled` ($U_{0.95} \ge 0$).

Calibration profile correlation (`Prof. r`) measures the Pearson correlation between phase-centered $(T, H)$ mean residual profiles on $\mathcal{D}_{\mathrm{fit}}$ and $\mathcal{D}_{\mathrm{q}}$. Across 44 cells on 11 benchmarks, $r \ge 0.80$ separates calendar gains over flat CP in 34/34 high-$r$ cells versus 0/10 low-$r$ cells.

## 2. Diagnostic findings

- **Why RevIN turns neural states into clocks:** On `weather` ($H=336$), RevIN strips window location and scale $(\mu, \sigma)$ before encoding and reapplies $\sigma$ when denormalizing forecasts. The encoder sees normalized diurnal shape while residual scale varies with $\sigma$, multiplying state-phase NMI $7.3\times$ and flipping state clusters from beating coarse clocks ($-3.73\%$) to trailing them ($+1.54\%$).
- **Single-cluster collapse guard:** Conditioning on RevIN's $(\mu, \log\sigma)$ via `RevIN-KM` recovers two active volatility clusters on `weather` ($H=336$, $13.4\times$ mean residual NMI), yet collapses to one active test cluster on `ETTh2` ($H=336$) and `ETTh1` (`n_unique_test_widths = 1`, zero residual NMI, $-3.67$~pp coverage drop). Logging `n_unique_test_widths` catches collapse directly.
- **Why fine or multi-period clocks help or hurt:** Partitioning into $G$ bins incurs an order-statistic variance cost proportional to $(1-\alpha) / (n_g f_g)$ that vanishes on zero-irradiance Solar slots but blows up on thin heavy tails (`weather`). Pooling $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$ halves variance for zero-parameter clocks under stationarity or mean reversion, yet increases shift error under monotone drift (`ETTh2`, `ETTm2`). Unbalanced weekday/weekend $2T$ clocks avoid weekend fallback when $N \ge \frac{7}{2}mT$.
- **Forecast rank and collapse diagnostics:** Every run records `var(pred) / var(true)` (`variance_ratio`) to separate amplitude collapse toward the mean from rank limits. Without RevIN, CISSN's 5-D state caps forecast rank; with RevIN, measured effective rank on `ETTh1` ($H=336$) is 7--8 (still far below DLinear), so CISSN's 5-D encoder is evaluated as a state-conditioning design choice rather than a competitive point forecaster.

## 3. Constructive remedies

- **Multi-period clocks (`WeekPhase` $2T$, exploratory `WeeklyPhase` $7T$):** Nested fallback `(slot, wknd) -> slot -> global` handles sparse weekend bins and resolves diurnal-to-weekly confounding on `aus_elec` (12/12 non-attention proxies reach 3-clock Outcome A; exploratory $7T$ full beats `HopCPT-style` on 4/6 cells).
- **Chronological `CalSelect+`:** Splits $\mathcal{D}_{\mathrm{fit}} = \mathcal{D}_{\mathrm{fit},1} \cup \mathcal{D}_{\mathrm{fit},2}$, fits `{flat, coarse, T, 2T} x {full, recent}`, selects the lowest Winkler score on strictly future $\mathcal{D}_{\mathrm{q}}$, and refits on $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$ or $\mathcal{D}_{\mathrm{q}}$. Under $B$-dependent heavy-tailed data ($\mathbb{E}[\|R\|_1] < \infty$), selection satisfies a distribution-free oracle inequality while rejecting pooling under monotone drift (`ETTh2`/`ETTm2`: $-6.69\%$ to $-14.1\%$; `aus_elec`: 6/6 Holm wins; `beijing_air`: 0/6 degradations).
- **Unclipped delay-block-normalized `Phase-ACI+`:** Selects scale granularity inside $\mathcal{D}_{\mathrm{fit},1} \to \mathcal{D}_{\mathrm{fit},2}$, fits shrunk floored geometric scales $\hat s_b^{\mathrm{geom},\lambda}$ (sub-exponential concentration for all Pareto $\nu > 0$, positive on zero-heavy slots), and tracks unclipped $\tilde q_j \in \mathbb{R}$ at delay-block gain $\gamma = (\eta_{\mathrm{blk}} / K)\max(\tilde q_0, \varepsilon_\gamma)$ ($\eta_{\mathrm{blk}} = 0.30$, $K = \lceil H / \Delta t_{\min} \rceil$) with strict miss indicator $\mathrm{err}_i^{\mathrm{trk}} = \mathbf{1}\{\tilde r_i > \tilde q_i\}$ and output $q_j = \hat s_{b(t_j)}\max(0, \tilde q_j)$. This guarantees exact $O(1/N_{\mathrm{eff}})$ coverage and delay-invariant zero-wind-up without hard clipping, yielding 0 blowups across all 38 evaluated cells and halving Cohort 2 coverage error ($2.19$ to $1.08$~pp).

## 4. Known disclosures and scope boundaries

- **Overlapping windows and validation gap:** Stride-1 calibration and multi-step horizons break exchangeability, and placing `val` before `test` adds a 1--4 month gap. Split-conformal coverages are empirical (recorded alongside lag-1 autocorrelation in `dependence_diagnostics.json`, with no heuristic ACF inflation); exact finite-sample bounds apply to the deterministic online `Phase-ACI+` tracker.
- **Training-window overlap in context:** Standard LTSF `Dataset_Custom` draws lookback context for the first ~`seq_len` calibration windows from the tail of `train` while keeping all targets strictly disjoint.
- **Simultaneous vs. marginal coverage:** `per_feature` targets cellwise marginal coverage (`coverage_joint` is near zero at $H=336$). `--multivariate_strategy max` targets simultaneous coverage but achieves ~0.49 joint against nominal 0.90 under shift on `ETTh1` ($H=336$) and is reported as a negative result.
- **Three-fit averaging and localized proxies:** Origin-level bootstrap CIs omit forecaster retraining variance, so per-fit sign agreement (`3/3`, `2/3`) is reported beside CIs. `HopCPT-style` and `ResCP-style` isolate untrained RevIN-standardized static-memory weights rather than trained $(W_Q, W_K)$ attention networks with online memory or continuous leaky reservoirs.
- **Structural vs. quality checks:** `sanity.json` separates structural validity (finite, shape-consistent, non-inverted intervals) from advisory forecast-quality warnings; only structural failures exclude a run.

## 5. Future research directions

1. Benchmark fully trained attention localizers and scale-preserving non-RevIN encoders against matched $T$, $2T$, and $7T$ clocks.
2. Add complexity-regularized selection to `CalSelect+` to remove small variance taxes on weak-weekday series (`beijing_air`) while retaining drift safety.
3. Combine multi-period geometric calendar normalization with joint or copula trajectory prediction regions.
4. Couple delay-block `Phase-ACI+` with adaptive step-size or Conformal PID controllers to speed recovery after abrupt post-calibration breaks.
