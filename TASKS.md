# TASKS: finish the TMLR submission

This is the only to-do list. Follow it from top to bottom. Target: submit by 15 January 2027.

This file holds the open steps. Copy-and-paste HPC commands are in
[`slurm/CINECA_RUNBOOK.md`](slurm/CINECA_RUNBOOK.md). `plan.md` holds the decisions, the evidence,
the fixed design, the result checks, and the rules. No other file is a plan or a to-do list.

Each step says who does it: **[you]** or **[agent]**. Workstation commands are PowerShell from the
repository root. Cluster commands are bash from the cluster checkout.

## Experiment state checked on 2026-11-28

- Saved cluster follow-up: 24/24 completed runs (18 ECL, 6 Solar CISSN).
- Local v2 follow-up: 18/18 completed CISSN runs. All 60 saved reproduction reports pass.
- Solar DLinear and PatchTST-lite (`p5`): **12/12 trained**, with 24 nonempty weight
  files. JSON hashes match completion manifests; large arrays were not rehashed.
- All 12 Solar baselines recorded clean-tree commit
  `1b3bc482b70aec123a825c51ac3abf3137debc02` and an RTX 5080 Laptop GPU.
- Remaining experiment work: transfer those trained baselines, score Solar with all
  three forecasters on HPC, check the output, and merge with the completed ECL report.
  No new training is needed. The new merged report should contain 36 runs.
- The audit's initial focused test run: 92 passed, 2 failed, 1 skipped. The two
  failures were historical `launch.sh` fixture dry runs with filesystem permission
  errors on Windows. No HPC job was submitted during the audit.
- Working tree was clean before the approved documentation edits. The previous
  uncommitted-merge warning below is historical.

## Manuscript and project state recorded on 2026-11-17

The following manuscript facts were recorded then, not rebuilt in this audit.

- The evidence for the paper is complete. The reading rule gives outcome A on ECL and on Solar:
  a calendar partition scored at least as well as the learned state. The paper is a
  matched-control study with a negative result.
- The manuscript builds with no undefined reference: 46 pages. The main text ends on page 17,
  the appendix starts on page 20. The target is 12 pages of main text.
- Tests: 60 passed (`tests/test_paper_suite.py`, `tests/test_paper_jobs.py`).
- The working tree is not clean. The `.gitignore` edit makes `manuscript/` and `plan.md`
  visible to Git as untracked files, and the document merge of 2026-11-17 is not committed
  (`plan.md` Appendix C). The sealed training runs refuse a tree that is not clean.
- Solar DLinear and PatchTST-lite training was then incomplete; it is now complete.
- The CISSN Solar weights are not on the workstation. They are on the cluster only.
- No manuscript text has the words `pending`, `todo`, or `not yet`.

Only the optional Solar strong-forecaster scoring and manuscript integration remain
(steps 2 and 3). Step 1 is complete. The manuscript's old sentence saying no Solar
baseline was trained is now stale; step 3 must distinguish completed training from
the still-unintegrated comparison. Steps 4 and 5 do not wait for that comparison.

## Step 0. [you] Publish the reviewed source before cloning

The old 2026-11-17 staging/commit checklist is superseded. The working tree was
clean before this documentation audit. Review the new documentation changes and
publish them through your normal Git workflow before using a fresh HPC clone.
Do not stage unrelated files or change Git state while experiments run.

## Step 1. Completed: the 12 Solar baseline training runs

- [x] DLinear and PatchTST-lite, horizons 96 and 336, seeds 42, 123, 456.
- [x] `slurm/cells.py list p5` reports `12 cells, 0 to do` on the workstation.
- [x] Both checkpoint files exist and are nonempty for each run.

Do not rerun training. Preserve the original complete training artifacts.

## Step 2. [you] Score Solar with the three forecasters (cluster, CPU only)

Follow [CINECA_RUNBOOK.md](slurm/CINECA_RUNBOOK.md) sections 2 through 8 in order.
It contains all setup, upload, frozen-input recovery, launch, retry, merge, and
download commands. A fresh clone needs the six exact CISSN Solar runs from the
original HPC checkout. Do not train replacement CISSN models.

- [ ] Upload the 12 completed baseline models, Solar data, and completed ECL report.
- [ ] Locate the frozen Solar CISSN inputs and pass the resource/scheduler preflight.
- [ ] Preview and submit only Solar scoring into a new output directory.
- [ ] Confirm successful job exit, 18 completed Solar runs, and passing reproduction checks.
- [ ] Merge with the existing 18 ECL runs: 36 completed runs in total.
- [ ] Download the report archive into a new workstation folder.

Give the downloaded `paper_cluster` folder path to the agent for step 3.

## Step 3. [agent] Read the Solar result and update the paper

Ask the agent to do step 3 with the downloaded `paper_cluster` folder path.

- [ ] Apply `plan.md` section 7.1 and 7.2 to the new folder before any comparison is read.
- [ ] Rebuild the `cluster` tables and macros from the new folder.
- [ ] Put the new folder name in `plan.md` section 5, `CLAUDE.md`, `manuscript/README.md`, and
  step 5 of this file.
- [ ] Add a new table for the Solar point results. Do not change `tab_point.tex`.
- [ ] Replace the sentence "No DLinear or PatchTST-lite model was trained on Solar"
  (`sections/07_results_strong_forecaster_aci.tex`, lines 58 to 59) and the matching limit in
  `sections/08_discussion.tex` with the result. The result is descriptive.
- [ ] State in the provenance appendix that the 12 Solar baseline runs trained on an RTX 5080
  at commit `1b3bc482b70aec123a825c51ac3abf3137debc02`, alongside the historical
  H100-trained cluster models. Seeds give
  different weights on the two GPUs.
- [ ] Rebuild the PDF. No undefined reference.

## Step 4. [agent] Manuscript work that can start now

Ask: "Do TASKS.md step 4." None of this waits for steps 1 to 3.

- [ ] Write the Phase 6 numbers as generated macros: the intervals at block multipliers 2 and 4
  and the ratio-of-means intervals, from `results/phase6_statistics`. Today the appendix has
  only the figure and one qualitative sentence.
- [ ] Shorten the main text. It ends on page 17 and the target is 12. Move tables to the
  appendix in the order of `plan.md` section 8.4. Keep every table that an abstract claim
  rests on. The target is not a condition: above 12 pages TMLR allows reviewers 4 weeks, not 2.
- [ ] Check that every number in the Results and Discussion is a macro or a fixed constant.
- [ ] Confirm that the text has each replacement of `plan.md` sections 8.2 and 8.3.
- [ ] Replace the Elsevier heading of the AI statement in `sections/09_conclusion.tex` with a
  plain one. The statement is one sentence already.
- [ ] Rebuild the PDF. Record the page on which the references start: `____`

## Step 5. [you and agent] Final checks, then submit

- [ ] [agent] Regenerate every input and build. The figures and CSV files are not in Git, so a
  clean copy needs these commands before `latexmk`. After step 3, use the new folder name in the
  third command:

```powershell
.\.venv\Scripts\python.exe manuscript/analysis/build_numbers.py
.\.venv\Scripts\python.exe manuscript/analysis/make_figures.py
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/cluster_complete_20261116_161806/paper_cluster --prefix cluster
.\.venv\Scripts\python.exe manuscript/analysis/build_strengthening.py --results results/paper_strengthening_v2
.\.venv\Scripts\python.exe manuscript/analysis/plot_origin_difference.py
Push-Location manuscript; latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex; Pop-Location
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp "results/_pytest_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

- [ ] [agent] Search `manuscript` for `pending`, `todo`, `not yet`, and
  `International Journal of Forecasting`. None may stay outside the references.
- [ ] [agent] Build the anonymous archive, under 100 MB: code, generated files, run
  configurations, environment files, regeneration commands, and a list of the omitted weights.
  Search it for your name, e-mail, Windows user name, machine names, and cluster account. Check
  `analysis_manifest.json`, `environment.json`, `config.json`, and `slurm/env.sh` first.
- [ ] [you] Give the PDF to one reader outside the project. List their questions.
- [ ] [you] Read the abstract against `plan.md` section 4.3 (allowed claims for outcome A).
- [ ] [you] Submit on the TMLR OpenReview page: PDF and supplementary archive.

## Closed: do not reopen without a reviewer request

- No new dataset and no new prespecified test.
- No CISSN training on Solar or ECL on the workstation.
- No untrained-encoder control, no ResCP, KOWCPI, CT-SSF, or RareCP comparison. The related
  work says that the paper compares with none of them.
- No search for the RevIN baseline weights of ETTh2, Weather, and Exchange.
- No wider `flat_scaled` grid.

## Schedule

| Week of | Work |
| - | - |
| 17 Nov | Steps 0 and 1 (you). Step 4 (agent). |
| 24 Nov | Step 2 (you). Step 3 (agent). |
| 1 to 15 Dec | Read and revise the full text. |
| 5 Jan | Step 5. |
| 15 Jan 2027 | Submit. |
