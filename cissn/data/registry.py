"""Canonical dataset metadata for CISSN experiments."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ORIG_PD_READ_CSV = pd.read_csv
_VERIFICATION_CACHE_MAX = 16
_verification_cache: OrderedDict[
    tuple[Path, str, bool, bool],
    tuple[tuple[int, int], dict[str, Any]],
] = OrderedDict()


DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "ETTh1": {
        "root_path": "./data/ETT/",
        "data_path": "ETTh1.csv",
        "freq": "h",
        "enc_in": 7,
        "c_out": 7,
        "target": "OT",
        "seasonal_period": 24,
        "horizons": [24, 96, 192, 336, 720],
        "integrity": {
            "n_rows": 17420,
            "date_start": "2016-07-01 00:00:00",
            "date_end": "2018-06-26 19:00:00",
            "sha256": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
            "semantic_sha256": "58256e4f718e7b2c215418f808b961b6e9b1d4c45cd8aed12d55501165a9a49a",
            "min_col_mean_abs": 0.5,
            "min_lag1_autocorr": 0.80,
        },
    },
    "ETTh2": {
        "root_path": "./data/ETT/",
        "data_path": "ETTh2.csv",
        "freq": "h",
        "enc_in": 7,
        "c_out": 7,
        "target": "OT",
        "seasonal_period": 24,
        "horizons": [24, 96, 192, 336, 720],
        "integrity": {
            "n_rows": 17420,
            "date_start": "2016-07-01 00:00:00",
            "date_end": "2018-06-26 19:00:00",
            "sha256": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
            "semantic_sha256": "92d53a9dab0da72aedb714c3c51ac0e605032ab26b794993d2d0b0aa3ca0b26e",
            "min_col_mean_abs": 0.5,
            "min_lag1_autocorr": 0.80,
        },
    },
    "ETTm1": {
        "root_path": "./data/ETT/",
        "data_path": "ETTm1.csv",
        "freq": "t",
        "enc_in": 7,
        "c_out": 7,
        "target": "OT",
        "seasonal_period": 96,
        "horizons": [24, 96, 192, 336, 720],
        "integrity": {
            "n_rows": 69680,
            "date_start": "2016-07-01 00:00:00",
            "date_end": "2018-06-26 19:45:00",
            "sha256": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
            "min_col_mean_abs": 0.5,
            "min_lag1_autocorr": 0.80,
        },
    },
    "ETTm2": {
        "root_path": "./data/ETT/",
        "data_path": "ETTm2.csv",
        "freq": "t",
        "enc_in": 7,
        "c_out": 7,
        "target": "OT",
        "seasonal_period": 96,
        "horizons": [24, 96, 192, 336, 720],
        "integrity": {
            "n_rows": 69680,
            "date_start": "2016-07-01 00:00:00",
            "date_end": "2018-06-26 19:45:00",
            "sha256": "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
            "min_col_mean_abs": 0.5,
            "min_lag1_autocorr": 0.80,
        },
    },
    "weather": {
        "root_path": "./data/",
        "data_path": "weather.csv",
        "freq": "t",
        "enc_in": 21,
        "c_out": 21,
        "target": "OT",
        "seasonal_period": 144,
        "horizons": [96, 192, 336, 720],
        "integrity": {
            "n_rows": 52696,
            "date_start": "2020-01-01 00:10:00",
            "date_end": "2021-01-01 00:00:00",
            "sha256": "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63",
            "semantic_sha256": "20172e6cc66cad15bd9681792838e5f338c76e349535e92163fde35652290a1a",
            "min_col_mean_abs": 0.5,
            "min_lag1_autocorr": 0.60,
        },
    },
    "exchange_rate": {
        "root_path": "./data/",
        "data_path": "exchange_rate.csv",
        "freq": "d",
        "enc_in": 8,
        "c_out": 8,
        "target": "OT",
        "seasonal_period": 7,
        "horizons": [96, 192, 336, 720],
        "integrity": {
            "n_rows": 7588,
            "date_start": "1990/1/1 0:00",
            "date_end": "2010/10/10 0:00",
            "sha256": "48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842",
            "semantic_sha256": "424ad5c161c34bf75426b1dd2f0333d13bcfe6a0686a3fb4c89a42489afded03",
            "min_col_mean_abs": 0.1,
            "min_lag1_autocorr": 0.80,
        },
    },
    "ECL": {
        "root_path": "./data/",
        "data_path": "electricity.csv",
        "freq": "h",
        "enc_in": 321,
        "c_out": 321,
        "target": "OT",
        "seasonal_period": 24,
        "horizons": [96, 192, 336, 720],
        "integrity": {
            "n_rows": 26304,
            "date_start": "2016-07-01 02:00:00",
            "date_end": "2019-07-02 01:00:00",
            "sha256": "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad",
            "min_col_mean_abs": 0.5,
            "min_lag1_autocorr": 0.60,
        },
    },
    "traffic": {
        "root_path": "./data/",
        "data_path": "traffic.csv",
        "freq": "h",
        "enc_in": 862,
        "c_out": 862,
        "target": "OT",
        "seasonal_period": 24,
        "horizons": [96, 192, 336, 720],
        "integrity": {
            "n_rows": 17544,
            "date_start": "2016-07-01 02:00:00",
            "date_end": "2018-07-02 01:00:00",
            "sha256": "cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16",
            "min_col_mean_abs": 0.01,
            "min_lag1_autocorr": 0.60,
        },
    },
    "ILI": {
        "root_path": "./data/",
        "data_path": "national_illness.csv",
        "freq": "w",
        "enc_in": 7,
        "c_out": 7,
        "target": "OT",
        "seasonal_period": 52,
        "horizons": [24, 36, 48, 60],
        "integrity": {
            "n_rows": 966,
            "date_start": "2002-01-01 00:00:00",
            "date_end": "2020-06-30 00:00:00",
            "sha256": "93601f64d2566dc796ca4305adad8b8560c2db1a1ff04543c3bd813a7263570a",
            "min_col_mean_abs": 1.0,
            "min_lag1_autocorr": 0.60,
        },
    },
    "solar": {
        "root_path": "./data/",
        "data_path": "solar_AL.txt",
        "freq": "t",
        "enc_in": 137,
        "c_out": 137,
        "target": "OT",
        "seasonal_period": 144,
        "horizons": [96, 192, 336, 720],
        # solar_AL.txt has no header/date column; structural checks only.
        "integrity": None,
    },
    "aus_elec": {
        "root_path": "./data/",
        "data_path": "aus_elec.csv",
        "freq": "t",
        "enc_in": 5,
        "c_out": 5,
        "target": "TAS",
        "seasonal_period": 48,
        "horizons": [96, 192, 336],
        "integrity": {
            "n_rows": 70128,
            "date_start": "2011-03-01 00:00:00",
            "date_end": "2015-02-28 23:30:00",
            "sha256": "de72202b77103d7bf66dbbd5e435fc0422f42a35e237d0d2bee1d6a5a4ea2261",
            "semantic_sha256": "32464fc9ff7e2717ec1f05078995c4b3251f97fd41c3adb706ec37a4d7bcd482",
            "min_col_mean_abs": 100.0,
            "min_lag1_autocorr": 0.90,
        },
    },
    "beijing_air": {
        "root_path": "./data/",
        "data_path": "beijing_air.csv",
        "freq": "h",
        "enc_in": 10,
        "c_out": 10,
        "target": "PM2.5",
        "seasonal_period": 24,
        "horizons": [96, 192, 336],
        "integrity": {
            "n_rows": 35064,
            "date_start": "2013-03-01 00:00:00",
            "date_end": "2017-02-28 23:00:00",
            "sha256": "6538d4815a53bfa89ce49ed3645610d0d9e72b32c65b95a599e00a70f1db47af",
            "semantic_sha256": "2dadcced46a9d5811945d1a61db5a2156b48bec1208bed7f7c77c38ab9da3232",
            "min_col_mean_abs": 10.0,
            "min_lag1_autocorr": 0.85,
        },
    },
}


def get_dataset_spec(name: str) -> dict[str, Any]:
    """Return a copy of the canonical metadata for a supported dataset."""
    if name not in DATASET_REGISTRY:
        supported = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unknown dataset {name!r}. Supported datasets: {supported}.")
    return deepcopy(DATASET_REGISTRY[name])


def supported_datasets() -> list[str]:
    return sorted(DATASET_REGISTRY)


class DatasetIntegrityError(RuntimeError):
    """Raised when a dataset CSV on disk fails a structural integrity check."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _semantic_sha256(df: pd.DataFrame) -> str:
    """Hash parsed values so CSV whitespace and line endings cannot hide edits."""
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, df.columns)).encode("utf-8"))
    for column in df.columns:
        values = df[column]
        if pd.api.types.is_numeric_dtype(values):
            digest.update(np.asarray(values, dtype="<f8").tobytes(order="C"))
        else:
            digest.update("\x1e".join(values.astype(str).str.strip()).encode("utf-8"))
    return digest.hexdigest()


def verify_dataset(
    name: str,
    data_root: str | Path | None = None,
    strict: bool = True,
    require_exact_checksum: bool = False,
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check a dataset CSV on disk against its registered integrity fingerprint.

    Verifies row count, date bounds, checksum (if known), and two structural
    invariants that catch the two failure modes that matter for time series:
    a pre-standardized file (near-zero column means) and a noise substitution
    (near-zero lag-1 autocorrelation). Both are cheap and need no external
    reference beyond values captured once from a known-good download.

    Returns a report dict with 'passed' and 'failures'/'warnings' lists.
    Raises DatasetIntegrityError when strict and any check fails.
    """
    spec = get_dataset_spec(name)
    integrity = spec.get("integrity")
    root = Path(data_root) if data_root is not None else Path(spec["root_path"])
    path = root / (data_path if data_path is not None else spec["data_path"])

    report: dict[str, Any] = {
        "dataset": name, "path": str(path), "passed": True, "failures": [], "warnings": [],
        "expected_sha256": integrity.get("sha256") if integrity else None,
        "actual_sha256": None,
        "expected_semantic_sha256": integrity.get("semantic_sha256") if integrity else None,
        "actual_semantic_sha256": None,
    }

    if not path.exists():
        report["passed"] = False
        report["failures"].append(f"file not found: {path}")
        if strict:
            raise DatasetIntegrityError(report["failures"][0])
        return report

    cache_key: tuple[Path, str, bool, bool] | None = None
    fingerprint: tuple[int, int] | None = None
    if pd.read_csv is _ORIG_PD_READ_CSV:
        resolved = path.resolve()
        stat = resolved.stat()
        fingerprint = (stat.st_size, stat.st_mtime_ns)
        cache_key = (resolved, name, bool(strict), bool(require_exact_checksum))
        cached = _verification_cache.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            _verification_cache.move_to_end(cache_key)
            return deepcopy(cached[1])

    if integrity is None:
        report["actual_sha256"] = _sha256(path)
        report["warnings"].append("no integrity fingerprint registered for this dataset")
        if cache_key is not None and fingerprint is not None:
            _verification_cache[cache_key] = (fingerprint, deepcopy(report))
            if len(_verification_cache) > _VERIFICATION_CACHE_MAX:
                _verification_cache.popitem(last=False)
        return report

    df = pd.read_csv(path)
    report["actual_semantic_sha256"] = _semantic_sha256(df)
    n_rows = len(df)
    if n_rows != integrity["n_rows"]:
        report["failures"].append(f"row count {n_rows} != expected {integrity['n_rows']}")

    date_col = df.columns[0]
    date_start, date_end = str(df[date_col].iloc[0]), str(df[date_col].iloc[-1])
    if date_start != integrity["date_start"] or date_end != integrity["date_end"]:
        report["failures"].append(
            f"date range [{date_start}, {date_end}] != expected "
            f"[{integrity['date_start']}, {integrity['date_end']}]"
        )

    values = df.select_dtypes("number").values
    if values.size:
        col_mean_abs = float(np.abs(values).mean())
        if col_mean_abs < integrity["min_col_mean_abs"]:
            report["failures"].append(
                f"mean(|value|)={col_mean_abs:.4f} below {integrity['min_col_mean_abs']} "
                "— file looks pre-standardized"
            )

        lag1 = [
            float(np.corrcoef(values[:-1, i], values[1:, i])[0, 1])
            for i in range(values.shape[1])
            if np.std(values[:-1, i]) > 0 and np.std(values[1:, i]) > 0
        ]
        mean_lag1 = float(np.mean(lag1)) if lag1 else 0.0
        if mean_lag1 < integrity["min_lag1_autocorr"]:
            report["failures"].append(
                f"mean lag-1 autocorrelation={mean_lag1:.4f} below {integrity['min_lag1_autocorr']} "
                "— file looks like noise, not a real time series"
            )

    actual_sha256 = _sha256(path)
    report["actual_sha256"] = actual_sha256
    if actual_sha256 != integrity["sha256"]:
        report["warnings"].append(
            f"sha256 mismatch (got {actual_sha256[:12]}…, expected {integrity['sha256'][:12]}…); "
            "file differs byte-for-byte from the known-good download but passed structural checks"
        )

    if require_exact_checksum and actual_sha256 != integrity["sha256"]:
        report["failures"].append("raw checksum mismatch")
    expected_semantic = integrity.get("semantic_sha256")
    if expected_semantic and report["actual_semantic_sha256"] != expected_semantic:
        report["warnings"].append("semantic checksum mismatch; parsed values differ from the registry")
        if require_exact_checksum:
            report["failures"].append("semantic checksum mismatch")

    report["passed"] = not report["failures"]
    if not report["passed"] and strict:
        raise DatasetIntegrityError(f"{name}: " + "; ".join(report["failures"]))
    if report["passed"] and cache_key is not None and fingerprint is not None:
        _verification_cache[cache_key] = (fingerprint, deepcopy(report))
        if len(_verification_cache) > _VERIFICATION_CACHE_MAX:
            _verification_cache.popitem(last=False)
    return report
