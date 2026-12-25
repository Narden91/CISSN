# Agent learnings

Each entry states a concrete failure and the durable rule that prevents it.

## Conformal calibration and time-series methodology

- **Delay-block normalization under multi-step lag (`Phase-ACI+`):**
  - *Failure:* Fixed per-origin step sizes $\gamma$ oscillate on stride-1 series where concurrency $K = \lceil H / \Delta t_{\min} \rceil$ reaches 336, while unclipped probability-space $\alpha_t$ winds below zero under lag-$H$ bursts and hard clipping breaks coverage guarantees.
  - *Rule:* Track normalized quantiles $\tilde q_j \in \mathbb{R}$ without clipping at delay-block step size $\gamma = (\eta_{\mathrm{blk}} / K)\max(\tilde q_0, \varepsilon_\gamma)$ ($\eta_{\mathrm{blk}} = 0.30$), and output non-negative half-widths $q_j = \hat s_{b(t_j)}\max(0, \tilde q_j)$.
- **Strict tracker indicator on zero-atom series:**
  - *Failure:* Updating the online tracker with the clipped output error $\mathbf{1}\{r_i > q_i\}$ instead of $\mathbf{1}\{\tilde r_i > \tilde q_i\}$ breaks the telescoping coverage identity whenever $\tilde q_i < 0$ and $r_i = 0$ (such as nighttime Solar).
  - *Rule:* Always update the tracker with strict indicator $\mathrm{err}_i^{\mathrm{trk}} = \mathbf{1}\{\tilde r_i > \tilde q_i\}$ while keeping $q_i = \hat s_{b(t_i)}\max(0, \tilde q_i)$ for evaluation.
- **Floored geometric scales vs. arithmetic means and medians:**
  - *Failure:* Arithmetic bin means suffer polynomial worst-bin blowups under Pareto heavy tails (Weather $+37.7\%$ in clipped Phase-ACI), whereas sample medians collapse to zero whenever $\mathbb{P}(R = 0 \mid b) \ge 0.5$ (nighttime Solar).
  - *Rule:* Use shrunk floored geometric scales $\hat s_b^{\mathrm{geom},\lambda}$ fit strictly on $\mathcal{D}_{\mathrm{fit}}$, which concentrate sub-exponentially for every Pareto tail index $\nu > 0$ and remain positive on zero-heavy slots.
- **Single-cluster collapse under distribution shift:**
  - *Failure:* `RevIN-KM` on `ETTh2` ($H=336$) and `ETTh1` appeared to lower Winkler score ($-28.8\%$) while actually assigning every test origin to one cluster (`n_unique_test_widths = 1`, zero residual NMI, $-3.67$~pp coverage drop).
  - *Rule:* Log `n_unique_test_widths` for every discrete calibrator and inspect it before claiming adaptive recovery.
- **Standard LTSF timestamp shift before weekday binning:**
  - *Failure:* Standard Autoformer CSVs for `traffic` and `ECL` carry constructed `2016-07-01 02:00:00` timestamps shifted $+1$ day on `traffic` (lowest load Mon/Sun) and $-1$ day on `ECL` (Sat/Fri), splitting true weekends under naive Sat/Sun clocks.
  - *Rule:* Verify empirical day-of-week load troughs on training data before fitting $2T$ or $7T$ calendar clocks.
- **Per-dataset calendar periods and fallback rules:**
  - *Failure:* Carrying one dataset's period (such as 24) to other datasets misstated bin counts and fallback thresholds across `ECL`/`ETTh1`/`ETTh2`/`traffic`/`beijing_air` ($T=24$), `aus_elec` ($T=48$), `ETTm1`/`ETTm2` ($T=96$), `solar`/`weather` ($T=144$), and `exchange_rate` ($T=7$).
  - *Rule:* Read the dataset's true period from `cissn/data/registry.py` and verify minimum bin occupancy on $\mathcal{D}_{\mathrm{q}}$ and $\mathcal{D}_{\mathrm{fit},2}$ (weekend fallback avoidance requires $N \ge \frac{7}{2}mT$).
- **Match evaluation unit to calibrator unit:**
  - *Failure:* Selecting a calendar partition using horizon-averaged residual levels reversed the Solar ranking relative to per-step quantiles.
  - *Rule:* Compare partitions on the exact $(h, d)$ unit the calibrator fits, evaluated strictly on the chronological future calibration slice.
- **Explicit method dispatch in evaluation runners:**
  - *Failure:* A catch-all `else:` branch in `experiments/run_paper_suite.py::score_cache` silently routed unrecognized method names to ACI.
  - *Rule:* End every calibrator dispatch with explicit `elif` branches and `raise ValueError`, backed by a unit test covering every registered method name.

## Windows, PowerShell, LaTeX, and packaging

- **Line endings on Windows Python rewrites:**
  - *Failure:* `Path.write_text()` converted LF files into CRLF on Windows, which also alters SHA-256 protocol hashes.
  - *Rule:* Write binary UTF-8 (`write_bytes(text.encode("utf-8"))`) or use `edit_file`, and verify `CRLF=0` before hashing or compiling.
- **Single-writer ZIP and PDF builds on Windows:**
  - *Failure:* Running two overlapping `build_tmlr_submission.py` processes or editing a `.tex` file while `latexmk` runs causes Windows file locks or stale PDFs.
  - *Rule:* Run `latexmk` only after all `.tex` edits finish, sync `build/*.pdf` to root `manuscript/*.pdf`, and run `build_tmlr_submission.py` from a single process.
- **Pytest temporary directories in the Windows sandbox:**
  - *Failure:* Default `AppData/Local/Temp` permissions caused `tmp_path` fixture setup failures.
  - *Rule:* Pass a fresh `--basetemp` folder inside a scratch location when needed, and remove any temporary `_pytest_*` directory right after running.
- **PowerShell array splatting and quoting:**
  - *Failure:* Assigning an `if (...) { @('--flag') }` expression directly into a variable unrolled a one-element array into a string, and unquoted comma lists split into separate arguments.
  - *Rule:* Initialize arrays explicitly (`$argsList = @(); if (...) { $argsList = @('--flag') }`), quote comma-separated flag values, and avoid placeholder angle brackets (`<date>`) in copy-paste commands.
- **Backslashes in LaTeX generators and duplicate macro names:**
  - *Failure:* Shell-escaped Python strings corrupted LaTeX backslashes, and unprefixed generated macro files collided on `\newcommand`.
  - *Rule:* Edit LaTeX or backslash-heavy strings with `edit_file`, assign every offline generator its own unique macro prefix (`\Cluster...`, `\Followup...`, `\Prosp...`, `\Rem...`), and verify via `manuscript/analysis/verify_manuscript_numbers.py` and clean `latexmk` builds.
- **Updating docs when renaming or removing files:**
  - *Failure:* Deleting scratch folders or obsolete docs left stale references in `README.md` and `CLAUDE.md`.
  - *Rule:* Search the full repository for any renamed or deleted path and update all active docs in the same pass.
