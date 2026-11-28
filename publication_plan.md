# Publication Plan — ECML PKDD 2027 Journal Track (DMKD / DAMI)

**Created:** 2026-11-28 (updated against official CFP [docs/ecml-pkdd.pdf](docs/ecml-pkdd.pdf))  
**Target Venue:** **ECML PKDD 2027 Journal Track — *Data Mining and Knowledge Discovery* (DMKD / DAMI)** (Eindhoven, Netherlands, Aug 30 – Sep 3, 2027; JT Chairs: Devendra Singh Dhami, Antonio Vergari, Kai Puolamäki)  
**Target Submission Window:** **January 5–10, 2027** *(hard cutoff: January 31, 2027, 23:59 AoE; rolling first-come intake capped at ≥100 manuscripts per journal by AE capacity; papers accepted by **20 June 2027** present at ECML PKDD 2027, later acceptances present at ECML PKDD 2028)*  
**Strategic Payoff:** Single submission yielding a **WoS SCIE Q1 + Scopus Q1 Crossref-DOI journal article** (Springer Hybrid, €0 APC subscription track) **plus** an official **CORE A / GGS A+ conference presentation** (conference registration/travel commitment if accepted by 20 June 2027).

> **Document governance:** This file is the master execution plan for the **ECML PKDD 2027 Journal Track (DMKD / DAMI)** submission under **Path B+**. It supersedes the venue choice and TMLR-only scope locks in `plan.md` and `TASKS.md`. Dated prespecification records (`docs/prespecification_*.md`) and historical publication runbooks (`docs/RUNBOOK.md`) remain immutable historical records. Cluster setup/transfer blocks remain in `slurm/CINECA_RUNBOOK.md`.

---

## 0. Verified Official CFP Rules (`docs/ecml-pkdd.pdf`) & Binding Rules

### 0.1 Official ECML PKDD 2027 Journal Track (DAMI) Requirements
- **Dual-Portal Requirement (Desk-Reject if Incomplete):**
  1. **OpenReview:** Submit title, abstract, **cover letter**, and **manuscript PDF (identical version to SNAPP)** with author names, keywords, and target journal (**DAMI**). **Every author must have an approved OpenReview profile** (*approvals can take time—create well in advance*).
  2. **Springer SNAPP:** Submit full paper to **Springer *Data Mining and Knowledge Discovery***, explicitly selecting the **`ECML PKDD 2027` collection**, uploading the Cover Letter (≤2 pages) as supplementary material.
  - **Intake slot locks ONLY once BOTH submissions are complete.** Missing either portal or submitting to both MLJ and DAMI triggers immediate desk rejection.
- **Review Model:** **Single-blind** (author identities are visible to anonymous reviewers).
- **Hard Locks at Submission (No Post-Submission Edits Allowed):**
  - **Author list & order are FINAL at submission** (no additions, removals, or re-ordering during review or camera-ready).
  - **Corresponding author (exactly one) is FINAL at submission** and cannot be changed later.
  - **Abstract cannot be altered significantly** after submission (no placeholder abstracts).
- **Page Limit & Single-File Appendix Rule (Desk-Reject Trap):**
  - Main manuscript must **NOT exceed 21 pages, including references**, formatted in Springer's `sn-jnl` template (`https://www.springernature.com/gp/authors/campaigns/latex-author-support`).
  - **Unlimited appendices are allowed ONLY as part of the SAME PDF file** (do *not* split critical material into a separate PDF). Reviewers are not required to read appendices: **important content appearing only in appendices is grounds for rejection**.
- **Mandatory Reproducible Research Policy (Desk-Reject Trap):**
  - **At submission:** The cover letter **must** provide a live link to the data, software, and documentation needed to reproduce all reported results (or a valid legal/confidentiality justification). Submitting neither triggers desk rejection.
  - **Upon acceptance:** Archive artifacts with a persistent identifier—**Zenodo DOI** (can archive a GitHub release directly) for data/code or **SWHID** (Software Heritage ID) for source code—and cite it in the final paper (a plain GitHub/GitLab URL is insufficient for camera-ready).
- **Mandatory Reviewing Obligation (Desk-Reject Trap):**
  - Every submission **must nominate at least one qualified reviewer** from the author list (at least **two papers** in ECML PKDD or other top-ranked related conferences/journals; if none qualifies, nominate the best-qualified author for JT chair consideration). Failure to nominate a qualified author or perform assigned reviews properly is grounds for desk rejection.
- **Mandatory DAMI Cover Letter (≤2 pages, submitted to OpenReview AND as supplementary material on SNAPP) — Must Answer All 7 Required Prompts:**
  1. Main claim of the paper and why it is an important contribution to ML / data mining.
  2. Precise summary of the evidence supporting the claims.
  3. **3–5 closest related contributions in the past 7 years** (authored *outside* the authors' research group) and brief relation to each.
  4. **5 general keywords** and **5 specific keywords**.
  5. Exact link to code/data/documentation for reproducing results (or justification).
  6. **Conflicts of Interest (COI):** Email domains of all institutions where any author has an institutional COI (employment or extensive collaboration in past 3 years) + all Action Editors with a COI (co-authorship or same institution in past 5 years, advisor/student, parentage).
  7. **AE & Reviewer Suggestions:** Most suitable Action Editors (from the live JT Programme Committee page) + **up to 4 candidate reviewers** with brief motivation (**PhD students cannot be suggested**); optionally up to 4 excluded reviewers with competing interests.
- **Time Scale & Early-Submission Imperative:**
  - Targets: ~8 weeks to first decision, ~4.5 months to acceptance for minor revisions. **In 2026, every accepted paper went through at least two revision rounds.** Submitting in late January almost guarantees missing the **20 June 2027** presentation cut-off (rolling over to ECML PKDD 2028) and risks hitting DAMI's intake cap.
  - Rejected Journal Track papers cannot be resubmitted to ECML PKDD 2027 JT (neither DAMI nor MLJ), **but** may be recommended by JT Chairs for the new **Findings of ECML PKDD** track.
- **Cost & Indexing:** Native **Crossref DOI** (`10.1007/s10618-...`), **WoS SCIE Q1**, **Scopus Q1** (JIF ~4.4–5.5), **€0 APC** under Springer's Hybrid subscription track.

### 0.2 Non-Negotiable Scientific & Engineering Rules
1. **No Retraining of Historical Confirmatory Models:** Never retrain CISSN on ECL or Solar. Preserve the exact 6 frozen H100 Solar CISSN checkpoints and 18 frozen H100 ECL checkpoints.
2. **Dated Addendum Before Execution:** Commit `docs/prespecification_path_b_plus.md` defining all Path B+ controls and both outcome branches *before* running or reading any new test comparisons.
3. **Integrity Checks Before Comparisons:** All `plan.md` §§7.1–7.2 integrity, reproduction, hash, and control-identity checks must pass before inspecting any new score table.
4. **Zero Manual Numbers in LaTeX:** Every number, CI, count, and figure annotation in `manuscript/` must be generated programmatically by `manuscript/analysis/*.py` scripts.
5. **Version Control & Determinism Hygiene:** The agent keeps Git read-only; the user reviews, commits, and pushes. Never edit code or switch branches while CINECA jobs run. Always record RTX 5080 vs. H100 provenance separately.
6. **Test Runner Rule (Windows PowerShell):** Run tests via `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp "results/_pytest_$(Get-Date -Format yyyyMMdd_HHmmss)"`.

---

## 1. Baseline Audit Snapshot (2026-11-28)

### Already Completed (Updated 2026-11-28 After `results/solar_transfer_20261128` Audit)
- **Manuscript build:** `manuscript/build/main.pdf` (14 pp = 12 main + 2 refs, zero undefined refs) and `manuscript/build/supplementary.pdf` (39 pp, zero warnings).
- **Path B Solar & ECL — COMPLETE & VERIFIED (36 Homogeneous NVIDIA H100 Runs!):**
  - `results/cluster_complete_20261116_161806/paper_cluster/ECL`: **18/18** completed H100 ECL runs (CISSN, DLinear, PatchTST-lite × $H \in \{96, 336\}$ × 3 seeds).
  - `results/solar_transfer_20261128/cluster_artifacts/results/paper_cluster/solar`: **18/18** completed **NVIDIA H100** Solar runs (6 CISSN + 6 DLinear + 6 PatchTST-lite, clean commit `1b3bc482b7`, `git_dirty: False`) **plus** all **18 frozen H100 Solar checkpoints** and all **18 Solar prediction caches** (`cal_*`, `test_*`) locally on disk!
  - **All `plan.md` §§7.1–7.2 integrity checks PASSED:** 12/12 CISSN reproduction reports `passed: True` (max width drift `2.07e-7`, Winkler `1.91e-5`, coverage `1.22e-4` within 1-cell CPU tolerance); bit-exact parity (`0.0` max diff across 162 rows) against `20261116` Solar CISSN; 0 calendar/state fallbacks; 0/54 `flat_scaled` grid saturation; `c == 1` max diff `0.00`; width ratio max err `1.15e-7`; coverage monotonicity `38/38`.
  - **Key Path B finding:** All 4 new Solar strong-forecaster cells (`Prof. r = 0.990–0.993`) replicate Outcome A with 95% CIs strictly $> 0$ for both `Phase` and `Coarse phase` (expanding the stability law to **14/14 stable cells favoring `Coarse phase`, 13/14 CIs $> 0$**). On Solar PatchTST-lite ($H = 96$ MSE `0.1977`; $H = 336$ MSE `0.2428`), `Phase` achieves **strict Pareto dominance over `Flat paired` at $\alpha = 0.1$** ($H = 96$: `0.8900` vs `0.8759` coverage, `-17.6%` width, `-39.95%` Winkler; $H = 336$: `0.8727` vs `0.8465` coverage, `-19.5%` width, `-43.50%` Winkler).
  - **Hardware separation rule:** Keep the cluster H100 Solar checkpoints under `results/solar_transfer_20261128/cluster_artifacts/` strictly separate from the workstation RTX 5080 Solar checkpoints in `checkpoints/publication/` (never overwrite the RTX models).
- **Exposed datasets & Phase 6:** 18 local v2 runs (`results/paper_strengthening_v2`: ETTh2/Weather/Exchange, checkpoints & caches local), 9 Phase-6 bootstrap JSONs (`results/phase6_statistics/`). Zero new GPU training is required.

### Remaining Critical Defects Blocking Q1 Submission (Fixed in Phases 1–3)
1. **Horizon-pooled NMI confound & selective range** (`experiments/run_paper_suite.py:567-582`, `main.tex:45-46`, `06_results_controls.tex:74-79`, hardcoded in `build_main_assets.py:360`): averaging residuals over $H = 336$ erases diurnal structure (Solar $H = 96$ ratio is $2\times$, not $12\text{--}32\times$).
2. **"Abstract-only" citations for the 4 closest CP papers** (`02_related_work.tex:17-23`, `08_discussion.tex:35-37`): ResCP, KOWCPI, CT-SSF, RareCP must be read in full—also required to answer Cover Letter Prompt #3 accurately.
3. **Unclipped ACI integral wind-up & $\alpha_t > 0.5$ off-by-one quantile bug** (`cissn/conformal/aci.py:73-88`): Weather $H = 336$ `level` drifts across `[-2.60, +1.10]`, triggering $\alpha_t > 0.5$ on 88.9% of origins and $\alpha_t \le 0$ wind-up on 58.3% of cells.
4. **External-validity "5D CISSN strawman" (`patchtst_pca5`, `revin_stats`, `untrained_state`, `phase_full`, `nexcp`):** Solar paired Path B is now complete, so only the **Path B+ non-CISSN representation & CP controls** remain (runnable **100% locally on Solar + exposed datasets** using the transferred checkpoints/caches; ECL Path B+ needs either an ECL checkpoint/cache transfer from HPC or one small ECL-only CINECA CPU pass).
5. **Theoretical remarks, factual typos, and dead weight:** `03_method.tex:134` (finite-sample estimation regret), `a_model_and_loss.tex:133-145` ($q$-weighted slope, $23/24$ vs $23/25$ rank/coverage distinction, factual typo `0.927`), non-circular MBB endpoint bias (`inference.py:45-52`), and the failed no-RevIN `DLinear+CISSN` hybrid cluttering the main text.

---

## 2. Phased Execution Plan

### Phase 0 — Administrative Lock, Profile Readiness & Dated Stage-2 Addendum (Nov 29 – Dec 1, 2026)

- [ ] **Step 0.1 [you]: Lock administrative prerequisites (sole author; prevent desk-rejection traps early).**
  - **OpenReview profile:** Verify your OpenReview profile is active and approved (institutional email, 5-year affiliation history, DBLP, ORCID, accurate publication list & career stage). Create/update it immediately—approvals take days.
  - **Final authorship & corresponding author:** Sole author = single corresponding author (locked at submission; cannot be changed later).
  - **Mandatory reviewer nomination:** Nominate **yourself** as sole author. If you have ≥2 papers in ECML PKDD or comparable top-ranked venues, you qualify directly; if not, nominating yourself fulfills *"nominate the best-qualified author for consideration by the Journal Track chairs"* (`docs/ecml-pkdd.pdf` p. 3)—complete any assigned reviews responsibly and on time.
  - **Live CFP & AE list check:** Check `https://2027.ecmlpkdd.org` for: (a) live DAMI intake-cap status, (b) updated Action Editors list (for Cover Letter Prompts #6–#7), (c) DAMI `sn-jnl` citation option (`sn-basic` vs `sn-mathphys-num`), and (d) Eindhoven travel/registration budget confirmation.
- [ ] **Step 0.2 [agent + you]: Write and commit `docs/prespecification_path_b_plus.md`.**
  - Lock the exact Path B + Path B+ scoring design, calibrator definitions, NMI metric replacements, ACI clipping behavior, and **win-win interpretation rules** *before* launching any new run:
    - *Branch 1 (PatchTST-lite PCA-5 embedding loses to or does not separate from `Phase`/`Coarse phase`):* establishes that calendar confounding generalizes across RevIN architectures beyond CISSN's 5D bottleneck.
    - *Branch 2 (PatchTST-lite embedding or RevIN $(\mu_t, \log\sigma_t)$ beats both calendar controls at comparable coverage):* causally validates RevIN scale-stripping / 5D bottlenecking as the failure mechanism while establishing matched calendar controls as the required separator.
  - Label all Path B+ comparisons strictly **descriptive** (splits scored previously).
- [ ] **Gate 0:** All author OpenReview profiles active/submitted, final author list & qualified reviewer confirmed, and `docs/prespecification_path_b_plus.md` committed on a clean tree.

---

### Phase 1 — Tier-0 Integrity Fixes & Path B+ Code Implementation (Dec 2 – Dec 9, 2026 | 0 GPU)

#### 1A. Mandatory Technical Fixes
- [ ] **Step 1.1 [agent]: Fix NMI horizon-pooling confound & remove hardcoded figure annotations.**
  - In `experiments/run_paper_suite.py` (`diagnostics()`, L562–584): retain `cluster_residual_regime_nmi` (labelled explicitly as `origin_mean_resid_nmi` for backward auditability) and add:
    1. **First-step residual-regime NMI** (`first_step_resid_nmi`): channel-mean absolute residual at $h = 1$ (matching first-target phase $p$, eliminating multi-day pooling), tertile-binned on $\mathcal{D}_{\mathrm{q}}$.
    2. **Step-averaged cellwise residual-regime NMI** (`mean_step_resid_nmi`): mean across $h \in \{1, \dots, H\}$ of $\mathrm{NMI}(C, \text{tertile}(\bar r_{t,h}))$.
    3. **Conditional phase-adjusted residual MI** (empirical $\hat I(C; R_{\text{bin}} \mid P) / H(R_{\text{bin}} \mid P)$ on calibration-defined bins).
  - In `manuscript/analysis/build_main_assets.py` (L360, L512, L520, L535): replace hardcoded `"12–32×"`, `"Solar 336 (+5.24%)"`, `"10/10 stable cells > 0"`, and `"(14 cells)"` with values read directly from the generated diagnostics CSVs.
- [ ] **Step 1.2 [agent]: Fix ACI unclipped wind-up & $\alpha_t > 0.5$ quantile off-by-one.**
  - In `cissn/conformal/aci.py` (L73–88):
    - Compute the exact order statistic for *all* $\alpha_t \in (0, 1)$ via direct `k = ceil((n+1)*(1-alpha_t)) - 1` clipped to `[0, n-1]` (eliminating the `+1` off-by-one when $\alpha_t > 0.5$), returning width `0` for $\alpha_t \ge 1$ and `ordered[n-1]` for $\alpha_t \le 0$.
    - Add `clip_alpha: bool = True` clipping `level` to `[0.0, 1.0]` (preventing multi-thousand-step integral wind-up on Weather) while logging `n_clipped_low`, `n_clipped_high`, and `n_capped` (preserving historical unclipped ACI logs for transparent comparison).
  - Add unit tests in `tests/test_paper_suite.py` verifying exact quantile parity across $\alpha \in \{0.05, 0.10, 0.20, 0.55, 0.80, 0.95\}$ and asserting `aci(gamma=0) == Flat paired`.
- [ ] **Step 1.3 [agent]: Add circular-MBB sensitivity diagnostic.**
  - In `cissn/evaluation/inference.py` (L45–52) and `scripts/paired_interval_inference.py`: add optional `circular: bool = False` moving-block bootstrap wrap-around check alongside the unchanged prespecified non-circular estimator to quantify ECL $H = 336$ endpoint bias ($m \in \{1, 2, 4\}$).
- [ ] **Step 1.4 [agent]: Read full papers for ResCP, KOWCPI, CT-SSF, RareCP (and key DMKD/CP citations).**
  - Inspect full texts of `neglia2026rescp`, `lee2025kowcpi`, `chen2024ctssf`, and `heurich2026rarecp` (verifying exact feedback schedules, multi-step vs one-step protocols, RevIN usage, and datasets evaluated), plus **Hewamalage, Ackermann & Bergmeir (2023, DMKD)** for evaluation-pitfall framing.
  - Prepare replacement prose for `02_related_work.tex` & `08_discussion.tex` (removing the "abstract-only" confession and adding a 3-axis taxonomy) and select the **3–5 closest related papers (past 7 years, external groups)** for Cover Letter Prompt #3.

#### 1B. Implement Path B+ Zero-Retraining Controls (`plan.md` Appendix A)
All five controls operate strictly on **frozen checkpoints and identical frozen calibration/test residuals** with **zero new training**:

- [ ] **Step 1.5 [agent]: PatchTST-lite frozen embedding (`patchtst_pca5`).**
  - Add read-only `encode(x: torch.Tensor) -> torch.Tensor` to `PatchTST` (`cissn/baselines/patchtst.py`, reusing `self.patch_embed` + `self.transformer` from L128–137 without modifying `forward()` or checkpoint state dicts).
  - Pool across channels $D$ while preserving patch temporal positions (`enc_out.reshape(B, D, n_patches, d_model).mean(dim=1).reshape(B, n_patches * d_model)` $\in \mathbb{R}^{B \times 704}$).
  - Fit `StandardScaler` + `PCA(n_components=5, random_state=seed)` strictly on $\mathcal{D}_{\mathrm{fit}}$, fit K-means ($K = 5$, occupancy rule $m = \max(5, \lceil 1/\alpha \rceil)$) on $\mathcal{D}_{\mathrm{fit}}$, calibrate on $\mathcal{D}_{\mathrm{q}}$, and pair with PatchTST-lite's own frozen residuals on ECL and Solar ($H \in \{96, 336\}$, 3 seeds).
- [ ] **Step 1.6 [agent]: RevIN window-statistics control (`revin_stats` & `state_plus_revin_stats`).**
  - Extract 2D per-window summary $(\frac{1}{C}\sum_c \mu_{t,c},\; \frac{1}{C}\sum_c \log \sigma_{t,c})$ strictly from lookback $x_t$ (with a unit test asserting zero dependence on target $y_t$), standardize and fit K-means ($K = 5$) on $\mathcal{D}_{\mathrm{fit}}$, calibrate on $\mathcal{D}_{\mathrm{q}}$. Also evaluate 7D `state_plus_revin_stats` (`[s_L; mu_bar; log_sigma_bar]`).
- [ ] **Step 1.7 [agent]: Untrained-encoder state control (`untrained_state`, ResCP-style).**
  - Instantiate `DisentangledStateEncoder` with identical config and fixed random init seeds `0..4` (untrained, eval mode), extract states from RevIN-normalized inputs, fit K-means ($K = 5$) on $\mathcal{D}_{\mathrm{fit}}$, calibrate on trained-forecaster residuals on $\mathcal{D}_{\mathrm{q}}$, and report mean and min–max range across the 5 random initializations (no draw selection).
- [ ] **Step 1.8 [agent]: Full-calibration calendar controls (`phase_full`, `phase_coarse_full`).**
  - Fit `PhaseConformal` on all $N_{\mathrm{cal}}$ calibration windows (matching `Flat full`), quantifying the zero-split deployment advantage of state-free calendar partitions.
- [ ] **Step 1.9 [agent]: Exponential-decay NexCP (`nexcp`, Barber et al., 2023).**
  - Implement ~20 lines of exponentially weighted conformal quantiles on frozen calibration residuals ($\rho \in \{0.99, 0.995\}$; unit test asserting $\rho = 1.0$ reproduces `Flat paired` to float precision).

#### 1C. Local Verification Gate 1
- [ ] **Step 1.10 [agent]: Run full test suite & local exposed-dataset `v3` run.**
  - All `pytest` unit/parity/no-leakage/ACI/NexCP/PatchTST-encode tests pass.
  - Run `experiments/run_paper_suite.py` locally on the 18 exposed runs (ETTh2, Weather, Exchange) into `results/paper_strengthening_v3/` and verify all 6 legacy methods reproduce `results/paper_strengthening_v2` to `0.0` drift.
- [ ] **Step 1.11 [you]: Review diff, commit, and push clean source tree.**
  - Gate 1 completes once tests pass, legacy parity holds, and the commit is pushed for CINECA pull.

---

### Phase 2 — Local Solar Path B+ Pass & ECL Path B+ Pass (Dec 10 – Dec 17, 2026 | 0 GPU Training)

Because `results/solar_transfer_20261128` already delivered **all 18 scored H100 Solar runs, all 18 H100 Solar checkpoints, and all 18 Solar prediction caches** to the workstation, **Path B (36 homogeneous H100 runs = 18 ECL + 18 Solar) is already complete**, and **Solar Path B+ runs 100% locally**!

- [x] **Step 2.0 [done 2026-11-28]: Verify transferred H100 Solar Path B bundle (`results/solar_transfer_20261128`).**
  - All 18 Solar runs completed, 12/12 CISSN reproduction checks passed, bit-exact parity (`0.0` drift) with `20261116` Solar CISSN, all `plan.md` §7.2 control identities passed.
- [ ] **Step 2.1 [agent]: Merge 36-run homogeneous H100 Path B report locally + run Solar Path B+ locally.**
  - Merge `results/cluster_complete_20261116_161806/paper_cluster/ECL` (18 H100 runs) with `results/solar_transfer_20261128/cluster_artifacts/results/paper_cluster/solar` (18 H100 runs) into a clean 36-run report folder without touching source bundles.
  - Run all **Path B+ controls on Solar** (`patchtst_pca5`, `revin_stats`, `state_plus_revin_stats`, 5-seed `untrained_state`, `phase_full`, `phase_coarse_full`, `nexcp`, step-wise NMI, clipped ACI) **locally on the workstation** directly against `results/solar_transfer_20261128/cluster_artifacts/` (never overwriting workstation RTX 5080 checkpoints).
- [ ] **Step 2.2 [you]: Run ECL Path B+ (Choose Option A or Option B).**
  - **Option A (Fastest if you still have HPC access):** Transfer an analogous `ecl_transfer` bundle (the 18 frozen H100 ECL checkpoints + caches) from CINECA to the workstation and run ECL Path B+ locally in minutes.
  - **Option B (No large transfer):** Pull the Gate 1 commit on CINECA and run one short **ECL-only** CPU scoring job (`--datasets ECL`) on the existing frozen ECL runs, then download the compact ECL report archive.
- [ ] **Gate 2 [agent]: Execute `plan.md` §§7.1–7.2 integrity checks on the complete 36-run Path B+ bundle BEFORE reading comparisons.**
  - Verify: 36/36 cluster (18 ECL + 18 Solar) + 18/18 local `v3` `completed`; all reproduction checks `passed: true`; exact control identities (`flat_scaled(c=1) == flat_paired`, `nexcp(rho=1.0) == flat_paired`, `aci(gamma=0) == flat_paired`, zero calendar fallbacks); legacy 36-run Path B parity holds to float precision.
  - **Only after Gate 2 passes:** inspect the Path B+ (`patchtst_pca5`, `revin_stats`, `untrained_state`, `phase_full`, `nexcp`, step-wise NMI, clipped ACI) comparison tables and record the exact outcomes under `docs/prespecification_path_b_plus.md`.

---

### Phase 3 — Regenerate Assets, Reframe Narrative & Format Single-File `sn-jnl` PDF (Dec 18 – Dec 30, 2026)

#### 3A. Automated Macro, Table & Figure Regeneration
- [ ] **Step 3.1 [agent]: Update generators and rebuild all artifacts offline.**
  - Update `manuscript/analysis/build_strengthening.py` and `manuscript/analysis/build_main_assets.py` for the 36-run merged bundle + `paper_strengthening_v3` (**18-cell** stability law, Path B+ representation/mechanism table `tab_path_b_plus.tex`, paired Solar strong-forecaster rows, step-wise NMI macros for both $H=96$ and $H=336$, dynamic Figure 1–2 annotations).
  - Run all generators cleanly from the repo root:
    ```powershell
    .\.venv\Scripts\python.exe manuscript/analysis/build_numbers.py
    .\.venv\Scripts\python.exe manuscript/analysis/build_phase6.py
    .\.venv\Scripts\python.exe manuscript/analysis/make_figures.py
    .\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/cluster_complete_<DATE>/paper_cluster --prefix cluster
    .\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/paper_strengthening_v3
    .\.venv\Scripts\python.exe manuscript/analysis/plot_origin_difference.py
    .\.venv\Scripts\python.exe manuscript/analysis/build_main_assets.py
    ```

#### 3B. Manuscript Reframing & Self-Containment Audit (≤21 pp Main + Refs)
- [ ] **Step 3.2 [agent]: Reframe for DMKD and ensure ALL main-claim evidence sits inside pages 1–21.**
  - **Title & Scope:** Scope explicitly to *frozen split state-conditional conformal prediction* (making exclusion of online feedback methods HopCPT/SPCI/EnbPI airtight).
  - **Abstract (≤250 words, FINAL at submission):** Lead constructively with (1) exact atom-safe Proposition 1 regret decomposition, (2) matched-control study across 18 cells & three forecasters on ECL and Solar, (3) RevIN scale-stripping mechanism validated across CISSN, PatchTST-lite embeddings, RevIN $(\mu_t, \log\sigma_t)$, and untrained encoders, (4) calibration-only stability rule (`Prof. r`) & zero-split `Coarse phase full` practical baseline, and (5) Solar matched-coverage dominance ($\alpha = 0.05$ Phase dominating $\alpha = 0.10$ Flat paired).
  - **Self-Containment Rule (`docs/ecml-pkdd.pdf` p. 2):** Move the full atom-safe **proof of Proposition 1**, the **18-cell stability table**, the **Path B+ representation/mechanism table**, and the **Solar matched-coverage result** directly into the **≤21-page main body**. Nothing needed to judge the main claims may sit solely in the appendices.
  - **Demote Dead Weight:** Move the failed no-RevIN `DLinear+CISSN` hybrid (and its buggy `state_revin` arm) out of the main body into a brief transparent Appendix note (≤2 sentences in main text).
  - **Integrate Full-Paper Related Work & Audit Fixes:**
    - Replace abstract-only paragraph (`02_related_work.tex:17-23`, `08_discussion.tex:35-37`) with the verified 3-axis taxonomy (citing ResCP, KOWCPI, CT-SSF, RareCP, Hewamalage et al. 2023).
    - Patch `03_method.tex:59-61` ($\alpha \le 0.5$ & ACI clipping/indexing), `03_method.tex:134` (finite-sample estimation regret), `03_method.tex:146-148` & `a_model_and_loss.tex:138-145` ($23/24$ in-sample rank vs $23/25$ expected coverage), `a_model_and_loss.tex:133-135` ($q$-weighted slope + `\SolarCovFlat`), `a_model_and_loss.tex:143` (fix typo `0.927` → actual Weather Flat paired macro; macro-ize `0.009`), circular-MBB sensitivity note (`inference.py:45-52`), `run_ablation.py` `R(+omega)`/unconstrained-$\kappa$ & `RevIN` `eps**2` disclosures, and RTX 5080 vs H100 provenance.

#### 3C. Single-File Springer `sn-jnl` Compilation
- [ ] **Step 3.3 [agent]: Convert to official Springer `sn-jnl` single-file PDF (Main + Refs ≤21 pp + Appendices in same file).**
  - Download official `sn-jnl.cls` and `sn-basic.bst` / `sn-mathphys-num.bst` from Springer Nature (`https://www.springernature.com/gp/authors/campaigns/latex-author-support`).
  - Configure **single-blind** title block: final author names, affiliations, ORCIDs, single corresponding author, **5 general + 5 specific keywords** (or journal keyword style), mandatory Springer `Declarations` (Funding, Competing interests, Ethics / Code of Conduct statement, Data/Code availability pointing to the live reproduction repository—placeholder reserved for Zenodo DOI upon acceptance, Author contributions, Use of AI).
  - Append extended appendices (S1–S10 equivalents, properly captioned/labeled) **after `\bibliography{refs}` inside the SAME compiled PDF (`main.pdf`)** per `docs/ecml-pkdd.pdf` p. 2.
  - Wrap `chen2024ctssf` URL (`\usepackage{xurl}`); verify `main.log` has **0 undefined references**, **0 `Overfull \hbox`**, **0 `Underfull \hbox (badness 10000)`**, and **References end on page ≤21** (target **18–20 pages** main + refs).

---

### Phase 4 — Reproducibility Link, 2-Page Cover Letter & Dual-Portal Submission (Dec 31, 2026 – Jan 10, 2027)

- [ ] **Step 4.1 [agent]: Build & smoke-test the public/review reproduction repository & verification script.**
  - Adapt `scripts/build_tmlr_submission.py` → `scripts/build_dmkd_submission.py`:
    - Enforce `verify_main_page_budget(..., max_pages_incl_refs=21)` (counting title through final line of References, before `\begin{appendices}`).
    - Enforce zero broken cross-references inside the merged single-file PDF.
    - Scrub local Windows paths, CINECA usernames/accounts, and `.env` secrets from all packaged manifests/scripts while preserving full single-blind author attribution.
    - Run `--smoke-test-repro` verifying clean offline regeneration of every reported macro, table, and figure from the published bundle.
  - Grep `manuscript/` for stale strings (`TMLR`, `pending`, `todo`, `not yet`, `International Journal of Forecasting`, `abstracts`, `0.927`)—zero unintended hits.
  - Prepare a clean **GitHub repository (or Zenodo pre-release / OSF link)** hosting code, dated prespecifications, stored summary/uncertainty outputs, offline regeneration scripts, and exact weight-omission/reproduction documentation (mandatory at submission per `docs/ecml-pkdd.pdf` p. 1).
- [ ] **Step 4.2 [agent + you]: Draft the mandatory 2-page DAMI Cover Letter (`manuscript/cover_letter.pdf`).**
  - Strictly ≤2 pages, answering **all 7 official CFP prompts** verbatim:
    1. **Main claim & ML/DM importance.**
    2. **Precise supporting evidence** (macros/numbers matching `main.pdf` exactly).
    3. **3–5 closest related contributions (past 7 years, external groups)** — e.g., Hewamalage et al. (2023, DMKD), Barber et al. (2023, Annals of Statistics), Auer et al. (2023, NeurIPS — HopCPT), Chen et al. (2024, NeurIPS — CT-SSF), Neglia et al. (2026, ICLR — ResCP) — with crisp differentiation.
    4. **5 general keywords** (e.g., *Time Series Forecasting; Uncertainty Quantification; Conformal Prediction; Model Evaluation; Deep Learning*) and **5 specific keywords** (e.g., *State-Conditional Conformal Prediction; Calendar Controls; Reversible Instance Normalization; Winkler Score Regret; Moving-Block Bootstrap*).
    5. **Live reproducibility URL** (data, code, regeneration instructions).
    6. **COI declaration:** institutional email domains (past 3 years) + any conflicted JT Action Editors (past 5 years).
    7. **Suggested Action Editors** (from live JT PC list) + **up to 4 qualified non-PhD-student candidate reviewers** with brief motivation + optional competing-interest exclusions.
- [ ] **Step 4.3 [you]: External sanity read & final pre-submission check.**
  - Have one outside colleague read `main.pdf` (pages 1–21) and `cover_letter.pdf` to verify self-containment, tone, and alignment with the dated reading rules.
- [ ] **Step 4.4 [you]: Submit to BOTH portals by January 10, 2027 (21 days ahead of Jan 31 cutoff).**
  1. **OpenReview (ECML PKDD 2027 Journal Track):** Submit title, final abstract, final author list & corresponding author, nominated qualified reviewer(s), keywords, target journal (**DAMI**), `cover_letter.pdf`, and `main.pdf`.
  2. **Springer SNAPP (*Data Mining and Knowledge Discovery*):** Choose collection **`ECML PKDD 2027`**, upload the **exact same `main.pdf`** (+ LaTeX source bundle if required by SNAPP), upload `cover_letter.pdf` as supplementary material, and select the **Hybrid / Subscription (€0 APC)** publishing option.
  3. Confirm BOTH portals show complete submission receipts (locking your slot under DAMI's intake cap), tag the exact Git commit (`v1.0-ecmlpkdd2027-dmkd-submission`), and archive both receipts + uploaded PDFs locally.
- [ ] **Step 4.5 [you, upon acceptance]: Mint persistent identifier & register for ECML PKDD 2027.**
  - Archive the final GitHub release on **Zenodo** (minting a persistent **Zenodo DOI**, optionally also SWHID) and cite the DOI in the camera-ready paper per `docs/ecml-pkdd.pdf` p. 1.
  - If final acceptance arrives by **20 June 2027**, register and prepare presentation for **ECML PKDD 2027** (Eindhoven, Aug 30 – Sep 3, 2027); if accepted after 20 June 2027, present at **ECML PKDD 2028**.

---

## 3. Master Schedule (Anchored to 2026-11-28)

| Dates | Phase | Owner | Deliverable / Exit Gate |
| :--- | :--- | :--- | :--- |
| **Nov 29 – Dec 1, 2026** | **Phase 0** | [you] + [agent] | OpenReview profiles, final author list, qualified reviewer nomination, live AE list/cap check, commit `docs/prespecification_path_b_plus.md` (**Gate 0**) |
| **Dec 2 – Dec 9, 2026** | **Phase 1** | [agent] → [you] | Fix NMI confound, ACI wind-up/bug, circular MBB, read 4 CP papers, implement Path B+ controls, pass full `pytest` + local `v3` parity, commit & push (**Gate 1**) |
| **Dec 10 – Dec 17, 2026** | **Phase 2** | [you] → [agent] | Single CINECA CPU pass (36 runs + Path B+ controls), download bundle, pass `plan.md` §§7.1–7.2 checks before reading comparisons (**Gate 2**) |
| **Dec 18 – Dec 30, 2026** | **Phase 3** | [agent] | Regenerate all macros/tables/figures (18 cells + Path B+), reframe narrative, move Prop. 1 proof + core evidence into ≤21 pp main+refs, compile single-file `sn-jnl` PDF with appendices |
| **Dec 31 – Jan 4, 2027** | **Phase 4a** | [agent] + [you] | Smoke-test `build_dmkd_submission.py`, publish review repo link, draft 2-page 7-prompt Cover Letter, external colleague read |
| **Jan 5 – Jan 10, 2027** | **Phase 4b** | [you] | **Complete dual submission** on OpenReview + Springer SNAPP (`ECML PKDD 2027` / DAMI collection) well ahead of Jan 31 cap/cutoff |
| **~Mar 2027 – Jun 20, 2027** | **Revisions** | [you] + [agent] | Respond rapidly to R1/R2 revisions (in 2026, every accepted paper needed ≥2 rounds) to make the **20 June 2027** Eindhoven cut-off |
| **Aug 30 – Sep 3, 2027** | **Conference** | [you] | Mint Zenodo DOI for camera-ready; present at **ECML PKDD 2027** (Eindhoven) |

---

## 4. Contingency & Zero-Reformat Fallback Cascade

Because the manuscript is formatted in **Springer `sn-jnl`** with Path B+ complete, every primary fallback minimizes rework:

1. **If DAMI hits its ECML PKDD 2027 intake cap before you submit:**
   - **Option 1A (Journal priority, €0 APC):** Submit directly to **regular DMKD** on Springer SNAPP (identical `sn-jnl`, no 21-page ceiling).
   - **Option 1B (Conference priority, CORE A + Crossref DOI):** Pivot to **ECML PKDD 2027 Research Track** (~early/mid-March 2027, **double-blind**, Springer LNCS, 16 pp incl. refs, Crossref DOI + Scopus).
2. **If ECML PKDD 2027 Journal Track (DAMI) rejects:**
   - *Remember:* Cannot resubmit to ECML PKDD 2027 JT (DAMI or MLJ). Evaluate any JT Chair recommendation to **Findings of ECML PKDD** first (check indexing/DOI details once published).
   - **Pure Conference Fallback (CORE A / A\* + Crossref DOI):**
     1. **ECML PKDD 2027 Research Track** (~March 2027, CORE A, Springer LNCS, 16 pp) — *only if rejected early enough and allowed by track rules*.
     2. **IEEE DSAA 2027** (~April/May 2027, CORE A, IEEE/ACM/ASA, IEEE Xplore Crossref DOI, ~35–48% Path B+).
     3. **IEEE ICDM 2027** (~June 2027, CORE A\*, IEEE Xplore Crossref DOI).
   - **Journal Fallback Cascade (all €0 Hybrid, Crossref DOI, Springer `sn-jnl`):**
     1. **Backup 1A (Co-Q1 ML/CP):** ***Machine Learning* (MLJ)** (regular track, WoS SCIE Q1 / Scopus Q1, JIF ~4.2–4.9).
     2. **Backup 1B (Highest-EV WoS SCIE):** ***Knowledge and Information Systems* (KAIS)** (WoS SCIE Q2 / Scopus Q1-IS, JIF ~3.6, ~2–4 mo first decision, 40–52% Path B+).
     3. **Backup 2A (Fastest Scopus Q1, if WoS ESCI is acceptable):** ***Int. J. of Data Science and Analytics* (JDSA)** (Scopus Q1, WoS ESCI JIF ~2.9, ~4–8 wk first decision, 52–65% Path B+).
     4. **Backup 2B (If WoS SCIE is mandatory):** ***Computational Statistics* (Springer 00180)** (WoS SCIE Q2, €0 Hybrid, `sn-jnl` — add one brief synthetic periodic heteroscedastic Monte Carlo simulation) or ***Neurocomputing* (Elsevier)** (SCIE Q1/Q2, JIF ~6.5, €0 Hybrid, ~2.5 mo first decision).

### Venues Permanently Excluded
- ***Statistics and Computing* (Springer 11222):** Flips to mandatory Fully Open Access Jan 2027 (~\$2,990 APC) + July 2026 resignation of 18 Associate Editors.
- ***ACM TKDD*:** Transitioned to 100% Open Access Jan 1, 2026 (APC unless covered by ACM Open) + 9–12 month review lag.
- ***TMLR* / *JMLR*:** No native Crossref DOIs (TMLR also lacks WoS SCIE/JIF).
- ***ICIAP 2027*:** Computer Vision / Image Analysis scope mismatch (CORE B).
- ***IEEE TNNLS* / *IEEE TKDE* / *ESWA* / *Pattern Recognition* (regular) / *JTSA*:** Scope, positive-SOTA novelty bias, or overlength-fee mismatch.
