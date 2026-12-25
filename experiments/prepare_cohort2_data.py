"""Deterministic, zero-leakage builder for the two untouched Cohort 2 benchmarks.

Builds:
  1. data/aus_elec.csv     -- Australian Electricity Demand (Monash/AEMO, Zenodo 10.5281/zenodo.4659727)
                              4 full calendar years: 2011-03-01 00:00:00 .. 2015-02-28 23:30:00
                              70,128 rows x 5 states (NSW, VIC, QUN, SA, TAS), 30-min cadence, 0 NaNs.
  2. data/beijing_air.csv  -- Beijing Multi-Site Air Quality (UCI ML Repository 501, Zhang et al. 2017)
                              4 full calendar years: 2013-03-01 00:00:00 .. 2017-02-28 23:00:00
                              35,064 rows x 10 city-wide 12-station mean channels
                              (PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, WSPM), 1h cadence.
                              Rare all-12-station outages (0.03%-0.58%, row 0 non-NaN) filled strictly
                              causally with forward-fill (ffill, zero backward peeking).

ZERO DATA LEAKAGE: prints ONLY file metadata, SHA-256 checksums, structural NaN/gap checks,
and numeric summaries computed strictly on the train+cal slice rows [0, int(0.7 * N)).
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cissn.data.registry import _semantic_sha256, _sha256

RAW_DIR = Path("data/external_raw")
DATA_DIR = Path("data")


def _profile_train_cal_only(
    df: pd.DataFrame,
    *,
    name: str,
    period: int,
    cadence: pd.Timedelta,
    csv_path: Path,
    source_zip: Path,
) -> dict:
    n_rows = len(df)
    dates = pd.to_datetime(df["date"])
    diffs = dates.diff().dropna()
    n_gaps = int((diffs != cadence).sum())
    if n_gaps != 0:
        raise RuntimeError(f"{name}: expected 0 timestamp gaps at cadence {cadence}, got {n_gaps}")
    total_nans = int(df.isna().sum().sum())
    if total_nans != 0:
        raise RuntimeError(f"{name}: expected 0 NaNs in final CSV, got {total_nans}")

    # Strictly slice train+cal ONLY before inspecting ANY numeric value!
    n_tc = int(n_rows * 0.7)
    n_val = int(n_rows * 0.1)
    n_test = n_rows - n_tc - n_val
    n_cal = int(round(0.2 * n_tc))
    n_train = n_tc - n_cal

    data_cols = list(df.columns[1:])
    tc_df = df.iloc[:n_tc][data_cols].astype(np.float64)
    zero_var_cols = [c for c in data_cols if float(tc_df[c].std()) == 0.0]
    lag1_acs = [float(tc_df[c].autocorr(1)) for c in data_cols]
    lagT_acs = [float(tc_df[c].autocorr(period)) for c in data_cols]
    lag7T_acs = [float(tc_df[c].autocorr(7 * period)) for c in data_cols]

    # Exact split window counts & calendar bin counts (dates only, zero val/test values!)
    split_stats = {}
    for H in (96, 192, 336):
        train_w = n_train - 96 - H + 1
        cal_w = n_cal - H + 1
        val_w = n_val - H + 1
        test_w = n_test - H + 1
        cal_dates = dates.iloc[n_train : n_train + cal_w]
        mid = cal_w // 2
        dq_dates = cal_dates.iloc[mid:]
        df2_dates = cal_dates.iloc[mid // 2 : mid]
        slot_dq = (dq_dates.dt.hour * 60 + dq_dates.dt.minute) // (1440 // period)
        wk_dq = (dq_dates.dt.dayofweek >= 5).astype(int) * period + slot_dq
        slot_df2 = (df2_dates.dt.hour * 60 + df2_dates.dt.minute) // (1440 // period)
        wk_df2 = (df2_dates.dt.dayofweek >= 5).astype(int) * period + slot_df2
        stride = 23
        n_orig = len(range(0, test_w, stride))
        blk = int(np.ceil(H / stride))
        split_stats[f"H{H}"] = {
            "train_windows": int(train_w),
            "cal_windows": int(cal_w),
            "d_fit": int(mid),
            "d_q": int(cal_w - mid),
            "d_q_min_T": int(np.bincount(slot_dq, minlength=period).min()),
            "d_q_min_2T": int(np.bincount(wk_dq, minlength=2 * period).min()),
            "d_fit2_min_2T": int(np.bincount(wk_df2, minlength=2 * period).min()),
            "val_windows": int(val_w),
            "test_windows": int(test_w),
            "stride": int(stride),
            "test_origins": int(n_orig),
            "block_len": int(blk),
            "effective_blocks_1x": round(n_orig / blk, 2),
            "effective_blocks_2x": round(n_orig / int(np.ceil(2 * H / stride)), 2),
            "effective_blocks_4x": round(n_orig / int(np.ceil(4 * H / stride)), 2),
        }

    return {
        "dataset": name,
        "source_zip": str(source_zip),
        "source_zip_sha256": _sha256(source_zip),
        "csv_path": str(csv_path),
        "csv_bytes": int(csv_path.stat().st_size),
        "csv_sha256": _sha256(csv_path),
        "csv_semantic_sha256": _semantic_sha256(df),
        "n_rows": int(n_rows),
        "n_channels": int(len(data_cols)),
        "columns": data_cols,
        "date_start": str(df["date"].iloc[0]),
        "date_end": str(df["date"].iloc[-1]),
        "cadence": str(cadence),
        "period": int(period),
        "timestamp_gaps": int(n_gaps),
        "total_nans": int(total_nans),
        "train_cal_rows": int(n_tc),
        "train_cal_zero_var_channels": zero_var_cols,
        "train_cal_min": float(tc_df.min().min()),
        "train_cal_max": float(tc_df.max().max()),
        "train_cal_mean_abs": float(np.abs(tc_df.to_numpy()).mean()),
        "train_cal_zero_frac": float((tc_df.to_numpy() == 0.0).mean()),
        "train_cal_lag1_ac_min": round(min(lag1_acs), 4),
        "train_cal_lag1_ac_mean": round(float(np.mean(lag1_acs)), 4),
        "train_cal_lagT_ac_mean": round(float(np.mean(lagT_acs)), 4),
        "train_cal_lag7T_ac_mean": round(float(np.mean(lag7T_acs)), 4),
        "splits": split_stats,
    }


def build_aus_elec() -> dict:
    src = RAW_DIR / "australian_electricity_demand_dataset.zip"
    dst = DATA_DIR / "aus_elec.csv"
    s_dt = pd.Timestamp("2011-03-01 00:00:00")
    e_dt = pd.Timestamp("2015-02-28 23:30:00")
    dates = pd.date_range(s_dt, e_dt, freq="30min")
    n_rows = len(dates)

    with zipfile.ZipFile(src) as zf:
        tsf_name = [i.filename for i in zf.infolist() if i.filename.endswith(".tsf")][0]
        lines = zf.read(tsf_name).decode("utf-8").splitlines()
    data_start = next(i + 1 for i, l in enumerate(lines) if l.strip().lower() == "@data")

    cols: dict[str, np.ndarray] = {}
    for line in lines[data_start:]:
        if not line.strip():
            continue
        parts = line.split(":")
        state = parts[1].strip()
        start_ts = pd.to_datetime(parts[2].strip(), format="%Y-%m-%d %H-%M-%S")
        tokens = ":".join(parts[3:]).split(",")
        i0 = int((s_dt - start_ts) / pd.Timedelta(minutes=30))
        sl = tokens[i0 : i0 + n_rows]
        if len(sl) != n_rows:
            raise RuntimeError(f"AusElec {state}: expected {n_rows} values, got {len(sl)}")
        arr = np.array([float(tok) for tok in sl], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"AusElec {state}: non-finite values found")
        cols[state] = arr

    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d %H:%M:%S")})
    for st in ("NSW", "VIC", "QUN", "SA", "TAS"):
        df[st] = cols[st]
    df.to_csv(dst, index=False, lineterminator="\n")
    return _profile_train_cal_only(
        df, name="aus_elec", period=48, cadence=pd.Timedelta(minutes=30), csv_path=dst, source_zip=src
    )


def build_beijing_air() -> dict:
    src = RAW_DIR / "beijing_air.zip"
    dst = DATA_DIR / "beijing_air.csv"
    cols10 = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM"]

    with zipfile.ZipFile(src) as zf:
        inner = zf.read("PRSA2017_Data_20130301-20170228.zip")
    with zipfile.ZipFile(io.BytesIO(inner)) as izf:
        csvs = sorted(i.filename for i in izf.infolist() if i.filename.endswith(".csv"))
        station_dfs = [pd.read_csv(izf.open(m)) for m in csvs]

    dates = pd.to_datetime(station_dfs[0][["year", "month", "day", "hour"]])
    n_rows = len(dates)
    for d in station_dfs[1:]:
        if len(d) != n_rows:
            raise RuntimeError("Beijing station length mismatch")

    out_cols: dict[str, np.ndarray] = {}
    pre_ffill_na: dict[str, int] = {}
    for c in cols10:
        mat = np.column_stack([d[c].to_numpy(dtype=np.float64) for d in station_dfs])
        # Compute cross-station mean without RuntimeWarning on all-NaN rows.
        valid = np.isfinite(mat)
        cnt = valid.sum(axis=1)
        s = np.where(valid, mat, 0.0).sum(axis=1)
        mean_arr = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        if not np.isfinite(mean_arr[0]):
            raise RuntimeError(f"Beijing {c}: row 0 is NaN, causal ffill impossible without bfill")
        pre_ffill_na[c] = int(np.isnan(mean_arr).sum())
        # Strictly causal forward-fill (zero backward leakage across any split!).
        out_cols[c] = pd.Series(mean_arr).ffill().to_numpy(dtype=np.float64)

    df = pd.DataFrame({"date": dates.dt.strftime("%Y-%m-%d %H:%M:%S")})
    for c in cols10:
        df[c] = np.round(out_cols[c], 6)
    df.to_csv(dst, index=False, lineterminator="\n")
    report = _profile_train_cal_only(
        df, name="beijing_air", period=24, cadence=pd.Timedelta(hours=1), csv_path=dst, source_zip=src
    )
    report["pre_causal_ffill_all12_na_counts"] = pre_ffill_na
    return report


def main() -> int:
    rep_aus = build_aus_elec()
    rep_bj = build_beijing_air()
    print(json.dumps({"aus_elec": rep_aus, "beijing_air": rep_bj}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
