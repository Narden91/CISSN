# CINECA Leonardo runbook (copy and paste)

Run blocks in order from the repository root, after cloning and entering `CISSN/`.
**Workstation** means PowerShell; **cluster** means Bash on the login node.
Commands prompt for site-specific values. Publish the reviewed source changes
yourself before cloning; the agent does not commit or push them.

## 1. Experiment audit: 2026-11-28

| Experiment | Observed evidence | Remaining action |
| --- | --- | --- |
| ECL follow-up, CISSN/DLinear/PatchTST-lite | 18 completed frozen runs | Reuse the completed ECL report. |
| Solar follow-up, CISSN | 6 completed frozen runs | Score alongside the two additional forecasters in a separate output. |
| ETTh2/Weather/Exchange follow-up, CISSN | 18 completed frozen runs in `results/paper_strengthening_v2` | No further experiment planned. |
| Solar DLinear/PatchTST-lite training (`p5`) | 12/12 complete, 24 nonempty weight files; JSON completion hashes match | Transfer the models and run the CPU follow-up below. |
| Historical inference sensitivity | Nine JSON outputs in `results/phase6_statistics`, block multipliers 1, 2, 4 | Manuscript integration remains. |

The saved cluster report is `results/cluster_complete_20261116_161806/paper_cluster`:
24 completed runs and 648 method/alpha/run rows. The local v2 report contains
18 completed runs and 486 rows. All 60 saved CISSN reproduction checks report
`passed: true`. These are saved artifact checks, not newly executed HPC jobs.
The audit did not rehash the large prediction arrays or reload every checkpoint.

All 12 Solar baselines recorded commit `1b3bc482b70aec123a825c51ac3abf3137debc02`,
a clean training tree, and an NVIDIA GeForce RTX 5080 Laptop GPU. Retain this
provenance alongside the historical H100-trained models. `cells.py list p5`
reports `12 cells, 0 to do`; no further training is needed.

The existing reading rule gives outcome A on ECL and Solar: learned state has not
shown added value beyond the calendar controls. Lower Winkler alone does not
establish better coverage. Follow-ups use previously exposed tests and remain
descriptive. Preserve the frozen splits, alphas, strides (ECL 23, Solar 25), and
paired calibration selection. Solar's 144-slot phase uses a synthetic time index.
Bootstrap intervals are approximate under temporal dependence; few blocks limit
interpretation. New datasets, additional comparator implementations, and a wider
scale search remain deferred under `TASKS.md` and `plan.md`.

## 2. Cluster: environment and account

A clone has no benchmark data, results, or weights. The workstation supplies the
completed Solar baselines, Solar data, and ECL report in section 3. The original
HPC checkout supplies six frozen Solar CISSN models in section 4. Do not train
replacement CISSN models.

The project previously used CPU-only `dcgp_fua_prod`. Preflight must check that
your current account accepts the requested resources. Keep `GRES` empty. Build
the environment on the login node; jobs use `.venv/bin/python` without installing
packages. `setup_cluster.sh` uses Python 3.12 and `uv sync --frozen`.

```bash
set -euo pipefail
test -f slurm/setup_cluster.sh
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
command -v uv >/dev/null
bash slurm/setup_cluster.sh
mkdir -p data results/publication checkpoints/publication logs/slurm
if [ ! -f .env ]; then
    read -r -p 'CINECA project account: ' site_account
    read -r -p 'Partition [dcgp_fua_prod]: ' site_partition
    read -r -p 'QOS [blank uses scheduler default]: ' site_qos
    test -n "$site_account"
    printf 'ACCOUNT=%q\nPARTITION=%q\nQOS=%q\nMAIL_USER=""\nGRES=""\nPAPER_TIME="24:00:00"\nCPUS="8"\nMEM="64G"\n' \
        "$site_account" "${site_partition:-dcgp_fua_prod}" "$site_qos" > .env
fi
ROOT=$(pwd -P)
source slurm/env.sh
require_cluster_settings
test -z "$GRES" || { echo 'Set GRES="" in .env for this CPU workflow.'; false; }
printf 'Checkout to use as the transfer destination: %s\n' "$ROOT"
```

Keep account details in the ignored `.env`. If `uv` is absent, the block uses
Astral's [standalone installer](https://docs.astral.sh/uv/getting-started/installation/)
in your user environment. Do not edit source,
change branches, or update the checkout while jobs run.

## 3. Workstation: pack and upload completed inputs

Use the absolute checkout path printed above. This PowerShell block prompts for
the destination and retains the values for downloading in the same session.
The archive contains baseline JSON files and weights, the Solar dataset, and the
historical ECL report. Baseline prediction arrays are omitted: this scoring subset
does not replace the original complete training artifacts.

```powershell
$ErrorActionPreference = 'Stop'
$env:CU = Read-Host 'CINECA user name'
$env:LOGIN = Read-Host 'CINECA login host'
$env:CLONE = Read-Host 'Absolute CISSN checkout path printed on the cluster'
if (!$env:CU -or !$env:LOGIN -or !$env:CLONE) { throw 'All transfer values are required' }
$runs = @(Get-ChildItem results/publication -Directory | Where-Object Name -match '^BASELINE_(dlinear|patchtst)_solar_.*fullrevin')
$weights = @($runs | ForEach-Object {
    $folder = Join-Path 'checkpoints/publication' $_.Name
    Get-Item (Join-Path $folder 'checkpoint.pth'), (Join-Path $folder 'checkpoint_revin.pth')
})
if ($runs.Count -ne 12 -or $weights.Count -ne 24 -or @($weights | Where-Object Length -eq 0).Count) {
    throw 'Expected 12 RevIN baseline runs and 24 nonempty weights'
}
$metadata = @($runs | Get-ChildItem -File -Filter *.json)
$paths = @(@($metadata) + @($weights) | ForEach-Object {
    $_.FullName.Substring($PWD.Path.Length + 1) -replace '\\', '/'
})
$paths += 'data/solar_AL.txt', 'results/cluster_complete_20261116_161806/paper_cluster/ECL'
foreach ($path in $paths) { if (!(Test-Path -LiteralPath $path)) { throw "Missing input: $path" } }
tar -czf results/p5_solar_inputs.tar.gz @paths
if ($LASTEXITCODE) { throw 'Archive creation failed' }
scp results/p5_solar_inputs.tar.gz "${env:CU}@${env:LOGIN}:${env:CLONE}/results/"
if ($LASTEXITCODE) { throw 'Upload failed' }
```

Use the site's normal authentication procedure for `scp`. Do not put credentials
in this file or chat. This archive contains benchmark data and model artifacts.

## 4. Cluster: unpack and locate frozen CISSN inputs

Extraction keeps existing files. Investigate differing existing inputs before
replacing anything; preflight checks the exact dataset hash.

```bash
set -euo pipefail
test -f results/p5_solar_inputs.tar.gz
tar --skip-old-files -xzf results/p5_solar_inputs.tar.gz
.venv/bin/python slurm/cells.py list p5
```

Expected: `12 cells, 0 to do`. On the original HPC checkout, the six frozen Solar
CISSN runs should already exist. For a fresh clone, enter the original checkout's
absolute path below. The block selects six RevIN CISSN runs with the real inventory
function and copies missing run folders inside the cluster. Existing destination
folders remain intact for preflight. Press Enter to use the current checkout.
The original must retain configs, weights, and per-origin reproduction arrays.

```bash
read -r -p 'Original HPC CISSN checkout with frozen Solar models [current checkout]: ' FROZEN_ROOT
export FROZEN_ROOT="${FROZEN_ROOT:-$PWD}"
.venv/bin/python - <<'PY'
import os
import shutil
from pathlib import Path
import yaml
from experiments.run_paper_suite import inventory

source = Path(os.environ['FROZEN_ROOT']).resolve()
settings = yaml.safe_load(Path('experiments/paper_suite.yaml').read_text())
settings.update(results_root=str(source / 'results/publication'), datasets=['solar'], models=['cissn'])
runs = inventory(settings)
assert len(runs) == 6, f'Expected six frozen CISSN runs in {source}; found {len(runs)}'
assert {(c['pred_len'], c['seed']) for _, c, _ in runs} == {
    (h, s) for h in (96, 336) for s in (42, 123, 456)
}
for run, _, _ in runs:
    for origin, target in (
        (run, Path('results/publication') / run.name),
        (source / 'checkpoints/publication' / run.name, Path('checkpoints/publication') / run.name),
    ):
        assert origin.is_dir(), f'Missing frozen input: {origin}'
        if not target.exists():
            shutil.copytree(origin, target)
print('Six frozen Solar CISSN run folders located; run preflight next.')
PY
```

If the original checkout is unavailable, recover those exact artifacts before
continuing. The workstation's local inventory cannot supply these CISSN models.

## 5. Cluster: create a separate report and submit Solar scoring

Run this once per follow-up with no `cissn_paper_solar` job active. It creates a
new output, copies the completed ECL report, and saves the path under ignored
`logs/` for later sessions. Section 6 retries using the same output.

```bash
set -euo pipefail
test -d results/cluster_complete_20261116_161806/paper_cluster/ECL
mkdir -p logs/slurm
OUTPUT=$(mktemp -d results/paper_solar_followup_XXXXXXXX)
cp -a results/cluster_complete_20261116_161806/paper_cluster/ECL "$OUTPUT/ECL"
printf '%s\n' "$OUTPUT" > logs/solar_followup_output.txt
bash slurm/paper_preflight.sh --datasets solar --output "$OUTPUT"
bash slurm/launch_paper.sh --datasets solar --output "$OUTPUT" --dry-run
bash slurm/launch_paper.sh --datasets solar --output "$OUTPUT"
```

Preflight must end with `Paper preflight OK`. It checks 18 Solar configurations,
required weights, original CISSN reproduction arrays, the exact data checksum,
shell line endings, cache space, and scheduler acceptance. Dry run also performs
these checks, including `sbatch --test-only`. Only Solar is submitted: 18 frozen
runs across CISSN, DLinear, and PatchTST-lite, nine calibrators, three alphas,
and three bootstrap block multipliers. No training occurs. The 24-hour request
is a limit, not a measured runtime estimate.

## 6. Cluster: monitor and retry

```bash
squeue -u "$(id -un)"
squeue --start -u "$(id -un)"
sacct -u "$(id -un)" -S today -o JobID%14,JobName%24,State,Elapsed,MaxRSS,ExitCode
latest_log=$(find logs/slurm -maxdepth 1 -name 'cissn_paper_solar_*.out' -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')
if [ -n "$latest_log" ]; then tail -n 30 "$latest_log"; fi
```

Merge only when the relevant job is `COMPLETED` with exit code `0:0` and its log
ends with `End UTC:`. The job checks that all 18 Solar records completed.
To cancel a particular job:

```bash
read -r -p 'Job ID to cancel: ' job_id
test -n "$job_id" && scancel "$job_id"
```

After a failure, read the log and fix its cause. Wait until the previous Solar job
has stopped before retrying with the same output and unchanged source:

```bash
OUTPUT=$(cat logs/solar_followup_output.txt)
bash slurm/launch_paper.sh --datasets solar --output "$OUTPUT" --dry-run
bash slurm/launch_paper.sh --datasets solar --output "$OUTPUT"
```

Matching prediction caches are reused; scores and bootstrap summaries are computed
again. Do not start two jobs writing the same dataset output.

## 7. Cluster: validate, merge, and pack

Run after the successful job. Check inventories, the model/horizon/seed grid,
saved CISSN reproduction checks, and basic metric constraints before merging.
Scientific interpretation still requires `plan.md` sections 7.1 and 7.2, including
source provenance, calibration control identities, and reproduction drift.

```bash
set -euo pipefail
OUTPUT=$(cat logs/solar_followup_output.txt)
.venv/bin/python - "$OUTPUT" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
for dataset in ('ECL', 'solar'):
    child = root / dataset
    rows = json.loads((child / 'inventory.json').read_text())
    assert len(rows) == 18 and all(r['status'] == 'completed' for r in rows), dataset
    frame = pd.read_csv(child / 'runs.csv')
    assert set(zip(frame.model, frame.horizon, frame.seed)) == {
        (m, h, s) for m in ('cissn', 'dlinear', 'patchtst')
        for h in (96, 336) for s in (42, 123, 456)
    }, dataset
    assert len(frame) == 486, (dataset, len(frame))
    for name in ('coverage', 'width', 'winkler'):
        assert np.isfinite(frame[name]).all(), (dataset, name)
    assert frame.coverage.between(0, 1).all(), dataset
    assert (frame.width > 0).all(), dataset
    assert (frame.winkler >= frame.width - 1e-10).all(), dataset
    reports = list(child.rglob('reproduction_*.json'))
    assert len(reports) == 12, (dataset, len(reports))
    for path in reports:
        report = json.loads(path.read_text())
        assert report['passed'] and report['n_common_origins'] > 0, str(path)
print('Report checks passed: 18 ECL and 18 Solar runs.')
PY
.venv/bin/python slurm/paper_jobs.py merge --datasets ECL,solar --output "$OUTPUT"
tar --exclude='cache' -czf "$OUTPUT/report.tar.gz" -C "$OUTPUT" ECL solar inventory.json runs.csv summary.csv uncertainty.csv phase_effects.csv
printf 'Download this absolute report path: %s/%s/report.tar.gz\n' "$PWD" "$OUTPUT"
```

Expected merge: **36 completed frozen runs**, including 18 Solar runs. The archive
contains report inputs and per-dataset provenance without caches or weights.
The historical 24-run report remains intact.

## 8. Workstation: download for manuscript integration

Use the same PowerShell session as the upload, or enter the transfer values again
using section 3. Paste the report path printed by section 7 at the prompt.

```powershell
$ErrorActionPreference = 'Stop'
if (!$env:CU -or !$env:LOGIN) { throw 'Set the transfer values from section 3 first' }
$remoteReport = Read-Host 'Absolute report.tar.gz path printed on the cluster'
if (!$remoteReport) { throw 'Report path is required' }
$bundleDir = "results/cluster_complete_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory $bundleDir | Out-Null
scp "${env:CU}@${env:LOGIN}:$remoteReport" "$bundleDir/report.tar.gz"
if ($LASTEXITCODE) { throw 'Download failed' }
New-Item -ItemType Directory "$bundleDir/paper_cluster" | Out-Null
tar -xzf "$bundleDir/report.tar.gz" -C "$bundleDir/paper_cluster"
if ($LASTEXITCODE) { throw 'Report extraction failed' }
"Use TASKS.md step 3 with folder $bundleDir/paper_cluster"
```

Retain original arrays and checkpoints on their training machines. After integrity
and control checks, add the descriptive Solar comparison and RTX 5080/H100
provenance to the manuscript. `TASKS.md` steps 4 and 5 do not depend on this optional
comparison.

## 9. Failure reference and historical training

| Symptom | Next action |
| --- | --- |
| Missing config, weight, or original reproduction array | Recover exact inputs from the original HPC checkout; do not retrain CISSN. |
| Dataset SHA-256 mismatch | Copy original bytes without line-ending conversion or a different download. |
| Missing `.venv` or imports | Run `bash slurm/setup_cluster.sh` on the login node. |
| Missing `uv` | Repeat section 2; it installs the existing project manager in your user environment if absent. |
| CRLF in shell source | Save LF on the workstation and transfer the reviewed source before submission. |
| Scheduler rejects resource shape | Check account, partition, QOS, memory, and time. Keep `GRES=""` for CPU scoring. |
| Insufficient disk space | Use a larger work area; preflight prints cache and headroom estimates. |
| Reproduction failure | Preserve the output; inspect source/data/weights and drift. Do not loosen tolerances to obtain a pass. |
| Merge rejects incomplete jobs | Read the inventory/log, repair the cause, and retry section 6. |
| Job reaches time limit | Review runtime and site limits before changing `PAPER_TIME` in `.env`; retry the same output. |

Historical GPU training is recorded in `slurm/README.md`. It is closed for this
task. Do not run the bare training launcher or reopen `p5`. Paper follow-ups record
source hashes and accept uncommitted code; sealed training has separate clean-tree
requirements.

## 10. Verification limits

The audit inspected saved inventories and reproduction reports, verified Solar
baseline JSON completion hashes, and ran `cells.py list p5` (12 cells, 0 to do).
No training, remote account check, or Slurm submission was performed. The initial
focused tests had 92 passed, 2 failed, 1 skipped; both failures were historical
`launch.sh` fixture dry runs receiving Windows filesystem permission errors.
Actual scheduler acceptance, runtime, and new Solar scores require the cluster
checks above.

After the documentation edits: 90 tests passed, 1 skipped, 4 deselected in the
same three test files, excluding the historical launcher parameter group above.
All Bash blocks passed `bash -n`; embedded Python compiled; both PowerShell blocks
parsed. The exact upload block selected 12 runs, 24 weights, and 96 JSON files with
`tar`/`scp` intercepted (no transfer). The exact report validator accepted a
synthetic complete report and rejected the old six-run Solar report. These local
checks do not substitute for running the new scoring job.
