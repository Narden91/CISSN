# Architecture

## Forecasters (`cissn/models/`, `cissn/baselines/`)

All main interval comparisons evaluate three RevIN-wrapped forecasters (`cissn/models/revin.py`, affine per channel, causal lookback statistics only):

- **DLinear (`cissn/baselines/dlinear.py`):** Moving-average trend/remainder decomposition (`kernel_size=25`, replicate padding) with linear horizon heads.
- **PatchTST-lite (`cissn/baselines/patchtst.py`):** 3-layer pre-norm channel-independent Transformer (`d_model=64`, `nhead=8`, `dim_feedforward=256`, `patch_len=16`, `patch_stride=8`, no positional embeddings).
- **CISSN (`cissn/models/encoder.py`, `cissn/models/head.py`):** Projects each step to 64 dimensions and updates a 5-D latent state with a block-diagonal transition (level-like, trend-like, seasonal rotation initialized at $\omega = 2\pi / T$, residual-like) plus a spectrally normalized residual MLP, trained under MSE plus covariance and temporal state penalties. Present the 5-D bottleneck as an interpretability and calibration design choice with a measured accuracy cost vs. DLinear (effective RevIN forecast rank 7--8 on `ETTh1` $H=336$; additive `HybridCISSN` in `models/anchored.py` trailed its fixed DLinear base on 3/3 ECL fits).

Supplementary comparators include `DeepState-lite` (independent architecture) plus `MC-Dropout` and `Deep Ensemble` (UQ-method ablations sharing the 5-D CISSN backbone, conformalized on the calibration split by default, with raw intervals marked `raw_uq`).

## Conformal calibrators (`cissn/conformal/`)

Every split calibrator operates on absolute residuals $r_t = |y_t - \hat y_t|$ from the same fixed forecaster fit. Learned parameters fit strictly on the chronological first calibration half $\mathcal{D}_{\mathrm{fit}}$, and split quantiles calibrate on the second half $\mathcal{D}_{\mathrm{q}}$ (`per_feature` cellwise marginal coverage by default; `max` simultaneous geometry available for diagnostic reporting):

- **Flat baselines (`flat.py`):** `flat_paired` ($\mathcal{D}_{\mathrm{q}}$), `flat_full` ($\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$), and `flat_scaled` ($\rho \in \{0.80, \dots, 1.20\}$ tuned on $\mathcal{D}_{\mathrm{fit}}$).
- **Matched calendar controls (`localized.py`):** `phase_coarse` ($G=5$ equal-arc bins), `phase` ($T$ diurnal slots), `phase_scaled` (log-space geometric scales), `WeekPhase` (`WeekdayPhaseConformal`, $2T$ weekday/weekend $\times$ slot with nested fallback `(slot, wknd) -> slot -> global`), and exploratory `WeeklyPhase` (`WeeklyPhaseConformal`, $7T$). Deterministic `full` clocks learn zero parameters and calibrate on $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$.
- **Adaptive split families (`state_conditional.py`, `state_scaled.py`, `localized.py`):**
  - `State (CISSN)`: 5-means clustering on standardized CISSN states ($G \le 5$, $\ge 10$ windows per cluster on $\mathcal{D}_{\mathrm{fit}}$ at $\alpha=0.10$, reused across $\alpha$).
  - `State scaled (per-cell)`: ridge log-scale regression per $(h, d)$ cell on standardized states.
  - `PatchTST K-means / kernel`: top-5 PCA on flattened channel-mean PatchTST tokens (704-D, no $2\pi/T$ rotation) with 5-means or cosine-softmax CP.
  - `HopCPT-style`: untrained static-memory plug-in localized proxy weighting RevIN-standardized lookbacks via cosine softmax with Kish self-weight and $\beta \in \{0, 1, 2, 5, 10, 20\}$ tuned on $\mathcal{D}_{\mathrm{fit}}$ (omits trained $(W_Q, W_K)$, error-alignment loss, and online memory).
  - `ResCP-style`: untrained window-reset non-leaky 32-D echo-state reservoir across 5 fixed draws (unified 5-draw half-width averaging across prospective cohorts).
  - `RevIN K-means / scaled` and `Phase-normalized`: condition on causal 4-D window statistics $[\operatorname{mean}_d\mu, \operatorname{std}_d\mu, \operatorname{mean}_d\log\sigma, \operatorname{std}_d\log\sigma]$ or divide by shrunk arithmetic phase scales before fitting non-phase scales strictly on $\mathcal{D}_{\mathrm{fit}}$ and calibrating one global split quantile on $\mathcal{D}_{\mathrm{q}}$.
- **Constructive calendar selectors and online trackers (`localized.py`, `aci.py`):**
  - `CalSelectPlusConformal` (`CalSelect+`): splits $\mathcal{D}_{\mathrm{fit}} = \mathcal{D}_{\mathrm{fit},1} \cup \mathcal{D}_{\mathrm{fit},2}$ chronologically, evaluates `{flat, phase_coarse, phase, phase_wkday} x {full, recent}` on strictly future $\mathcal{D}_{\mathrm{q}}$, and refits on $\mathcal{D}_{\mathrm{fit}} \cup \mathcal{D}_{\mathrm{q}}$ (`full`) or $\mathcal{D}_{\mathrm{q}}$ (`recent`).
  - `PhaseQACIConformal` (`Phase-ACI+`): selects scale granularity inside $\mathcal{D}_{\mathrm{fit},1} \to \mathcal{D}_{\mathrm{fit},2}$, fits shrunk floored geometric scales on $\mathcal{D}_{\mathrm{fit}}$, initializes $\tilde q_0$ on $\mathcal{D}_{\mathrm{q}}$, and updates an unclipped delay-block-normalized quantile tracker $\tilde q_j \in \mathbb{R}$ ($\gamma = (\eta_{\mathrm{blk}}/K)\max(\tilde q_0, \varepsilon_\gamma)$, fixed $\eta_{\mathrm{blk}} = 0.30$) after lag $t_i + H \le t_j$ with strict indicator $\mathrm{err}_i^{\mathrm{trk}} = \mathbf{1}\{\tilde r_i > \tilde q_i\}$ and output $q_j = \hat s_{b(t_j)}\max(0, \tilde q_j)$.
