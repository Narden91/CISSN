# Datasets and split protocol

All 11 public benchmarks, their file paths, dimensions, cadences, periods, checksums, and structural checks are registered in `cissn/data/registry.py`. Every runner calls `verify_dataset` before loading and records the verified SHA-256 in `protocol.json`.

| Dataset | Channels | Cadence | Period $T$ | Multi-period $2T$ | Evaluation role |
| --- | ---: | --- | ---: | ---: | --- |
| `ECL` | 321 | 1 h | 24 | 48 | Historical confirmatory (`docs/prespecification.md`) + descriptive DLinear |
| `solar` | 137 | 10 min | 144 | 288 | Historical confirmatory (`docs/prespecification_solar.md`) + multi-family |
| `ETTh1` | 7 | 1 h | 24 | 48 | Development diagnostic only |
| `ETTh2` | 7 | 1 h | 24 | 48 | Historical descriptive + RevIN ablation |
| `weather` | 21 | 10 min | 144 | 288 | Historical descriptive + RevIN ablation |
| `exchange_rate` | 8 | 1 day | 7 | -- | Historical placebo (no daily cycle) |
| `traffic` | 862 | 1 h | 24 | 48 | Prospective Cohort 1 independent ($H=96$) |
| `ETTm1` | 7 | 15 min | 96 | 192 | Prospective Cohort 1 period-96 replication |
| `ETTm2` | 7 | 15 min | 96 | 192 | Prospective Cohort 1 period-96 replication |
| `aus_elec` | 5 | 30 min | 48 | 96 | Prospective Cohort 2 independent ($H\in\{96,336\}$; Monash/AEMO Zenodo) |
| `beijing_air` | 10 | 1 h | 24 | 48 | Prospective Cohort 2 independent ($H\in\{96,192\}$; UCI 501, causal `ffill` on 0.03%--0.58% all-station outages) |

## Chronological split and timestamp rules

- **Chronological splits:** `Dataset_Custom` (`cissn/data/dataset.py`) uses chronological `train -> cal -> val -> test` splits (`seq_len = 96`, `cal_fraction = 0.2` carved from the tail of the 70% training slice, `StandardScaler` fit strictly on `train` excluding `cal`). Calibration splits chronologically into $\mathcal{D}_{\mathrm{fit}}$ and $\mathcal{D}_{\mathrm{q}}$ at stride 1.
- **Effective-block horizon cutoff (Cohort 2):** Evaluates horizons achieving at least 25 effective horizon blocks at stride 23 (`n_origins / ceil(H / 23) >= 25`), selecting `aus_elec` $H \in \{96, 336\}$ and `beijing_air` $H \in \{96, 192\}$ while excluding `beijing_air` $H=336$ ($19.4$ blocks).
- **Timestamp alignment note:** `aus_elec` (AEST) and `beijing_air` (UTC+8) carry authentic wall-clock timestamps; `aus_elec` has exact Sat/Sun low-load troughs. Standard Autoformer CSVs for `traffic` and `ECL` carry constructed `2016-07-01 02:00:00` timestamps shifted $+1$ day on `traffic` (lowest load Mon/Sun) and $-1$ day on `ECL` (Sat/Fri). Always check weekday alignment before applying $2T$ or $7T$ clocks to a benchmark file.
- **Data acquisition:** See `scripts/download_datasets.py`, `experiments/prepare_cohort2_data.py`, and `scripts/verify_datasets.py`. Offline regeneration of manuscript tables, macros, and figures reads `results/` only and does not require `data/`.
