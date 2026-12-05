import copy
import os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from typing import List, Optional, Tuple

_ORIG_PD_READ_CSV = pd.read_csv
_RAW_DF_CACHE_MAX = 2
_SCALER_CACHE_MAX = 4
_RAW_DF_CACHE: OrderedDict[
    tuple[Path, str, Optional[str]],
    tuple[tuple[int, int], pd.DataFrame],
] = OrderedDict()
_SCALER_CACHE: OrderedDict[
    tuple[Path, str, str, str, int, int],
    tuple[tuple[int, int], StandardScaler],
] = OrderedDict()


class BaseETTDataset(Dataset):
    """
    Base class for ETT datasets (Electricity Transformer Temperature).
    Handles data loading, scaling, and time feature extraction.
    """

    _DEFAULT_DATA_PATH: str = "ETTh1.csv"

    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[List[int]] = None,
        features: str = "S",
        data_path: str = "",
        target: str = "OT",
        scale: bool = True,
        cal_fraction: float = 0.2,
        include_marks: bool = True,
        dtype: Optional[np.dtype] = None,
        **kwargs,
    ):
        if size is None:
            size = [24 * 4 * 4, 24 * 4, 24 * 4]
        if len(size) != 3:
            raise ValueError(f"size must contain [seq_len, label_len, pred_len]; got {size!r}.")

        self.seq_len, self.label_len, self.pred_len = size
        for name, value in (
            ("seq_len", self.seq_len),
            ("label_len", self.label_len),
            ("pred_len", self.pred_len),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value}.")
        if self.label_len > self.seq_len:
            raise ValueError(
                f"label_len must be <= seq_len for overlapping decoder context; got label_len={self.label_len}, seq_len={self.seq_len}."
            )
        if not (0.0 < cal_fraction < 1.0):
            raise ValueError(f"cal_fraction must be in (0, 1); got {cal_fraction}.")

        if flag not in {"train", "val", "cal", "test", "pred"}:
            raise ValueError(f"flag must be one of ['cal', 'pred', 'test', 'train', 'val']; got {flag!r}.")
        self.flag = flag
        self.set_type = 0

        self.features = features
        self.target = target
        self.scale = scale
        self.cal_fraction = cal_fraction
        self.root_path = root_path
        self.data_path = data_path or self._DEFAULT_DATA_PATH
        self.include_marks = bool(include_marks)
        self.dtype = np.dtype(dtype) if dtype is not None else None
        self.kwargs = kwargs
        self._read_data()

    def _cache_file_fingerprint(self) -> Optional[tuple[Path, tuple[int, int]]]:
        if pd.read_csv is not _ORIG_PD_READ_CSV:
            return None
        if type(self)._load_raw_dataframe not in (
            BaseETTDataset._load_raw_dataframe,
            Dataset_Solar._load_raw_dataframe,
        ):
            return None
        file_path = Path(self.root_path) / self.data_path
        if not file_path.is_file():
            return None
        resolved = file_path.resolve()
        st = resolved.stat()
        return resolved, (st.st_size, st.st_mtime_ns)

    def _load_raw_dataframe(self) -> pd.DataFrame:
        return pd.read_csv(os.path.join(self.root_path, self.data_path))

    def _resolve_split_index(self, n_splits: int) -> int:
        if n_splits == 4:
            return {"train": 0, "val": 1, "cal": 2, "test": 3, "pred": 3}[self.flag]
        if n_splits == 3:
            return {"train": 0, "val": 1, "cal": 1, "test": 2, "pred": 2}[self.flag]
        raise ValueError(f"Expected 3 or 4 chronological split borders; got {n_splits}.")

    def _select_data_columns(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        data_columns = list(df_raw.columns[1:])

        if self.features == "M":
            return df_raw[data_columns]
        if self.features == "MS":
            if self.target not in data_columns:
                raise ValueError(f"Target column {self.target!r} not found in dataset columns.")
            ordered_columns = [col for col in data_columns if col != self.target] + [self.target]
            return df_raw[ordered_columns]
        if self.features == "S":
            if self.target not in df_raw.columns:
                raise ValueError(f"Target column {self.target!r} not found in dataset columns.")
            return df_raw[[self.target]]
        raise ValueError(f"features must be one of 'M', 'MS', or 'S'; got {self.features!r}.")

    def _read_data(self):
        self.scaler = StandardScaler()
        file_fp = self._cache_file_fingerprint()
        if file_fp is not None:
            resolved_path, fingerprint = file_fp
            df_key = (
                resolved_path,
                type(self).__name__,
                self.target if isinstance(self, Dataset_Solar) else None,
            )
            cached_df = _RAW_DF_CACHE.get(df_key)
            if cached_df is not None and cached_df[0] == fingerprint:
                _RAW_DF_CACHE.move_to_end(df_key)
                df_raw = cached_df[1]
            else:
                df_raw = self._load_raw_dataframe()
                _RAW_DF_CACHE[df_key] = (fingerprint, df_raw)
                if len(_RAW_DF_CACHE) > _RAW_DF_CACHE_MAX:
                    _RAW_DF_CACHE.popitem(last=False)
        else:
            df_raw = self._load_raw_dataframe()
        if "date" not in df_raw.columns:
            raise ValueError("Dataset must contain a 'date' column for time feature extraction.")

        if "borders" in self.kwargs:
            border1s, border2s = self.kwargs["borders"]
        else:
            border1s, border2s = self._get_borders(df_raw)

        if len(border1s) != len(border2s):
            raise ValueError("Split border start/end lists must have the same length.")
        self.set_type = self._resolve_split_index(len(border1s))

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        n_rows = len(df_raw)
        if not (0 <= border1 < border2 <= n_rows):
            raise ValueError(
                f"Invalid split borders for {self.data_path}: border1={border1}, border2={border2}, rows={n_rows}."
            )

        df_data = self._select_data_columns(df_raw)

        if self.scale:
            if file_fp is not None:
                resolved_path, fingerprint = file_fp
                scaler_key = (
                    resolved_path,
                    type(self).__name__,
                    self.features,
                    self.target,
                    int(border1s[0]),
                    int(border2s[0]),
                )
                cached_scaler = _SCALER_CACHE.get(scaler_key)
                if cached_scaler is not None and cached_scaler[0] == fingerprint:
                    _SCALER_CACHE.move_to_end(scaler_key)
                    self.scaler = copy.deepcopy(cached_scaler[1])
                else:
                    train_data = df_data[border1s[0]:border2s[0]]
                    self.scaler.fit(train_data.values)
                    _SCALER_CACHE[scaler_key] = (fingerprint, copy.deepcopy(self.scaler))
                    if len(_SCALER_CACHE) > _SCALER_CACHE_MAX:
                        _SCALER_CACHE.popitem(last=False)
            else:
                train_data = df_data[border1s[0]:border2s[0]]
                self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.iloc[border1:border2].values)
        else:
            data = df_data.iloc[border1:border2].values

        if self.dtype is not None and data.dtype != self.dtype:
            data = data.astype(self.dtype, copy=True)
        elif not self.scale:
            data = data.copy()

        # data_x and data_y share the same array.  They are kept separate so
        # that future subclasses can override one (e.g. multi-target setups).
        self.data_x = data
        self.data_y = data

        self._raw_dates = df_raw["date"].iloc[border1:border2].to_numpy(copy=True)
        self._data_stamp: Optional[np.ndarray] = None
        if self.include_marks:
            _ = self.data_stamp
        self._empty_mark = np.empty((0,), dtype=self.data_x.dtype)

        self.length = len(self.data_x) - self.seq_len - self.pred_len + 1
        if self.length <= 0:
            raise ValueError(
                "Dataset split is too short for the requested window sizes: "
                f"split_length={len(self.data_x)}, seq_len={self.seq_len}, pred_len={self.pred_len}."
            )

    @property
    def data_stamp(self) -> np.ndarray:
        if self._data_stamp is None:
            df_stamp = pd.DataFrame({"date": pd.to_datetime(self._raw_dates)})
            self._data_stamp = self._extract_time_features(df_stamp)
        return self._data_stamp

    @data_stamp.setter
    def data_stamp(self, value: np.ndarray) -> None:
        self._data_stamp = value

    @staticmethod
    def _build_time_features(
        df_stamp: pd.DataFrame,
        fields: List[Tuple[str, float]],
    ) -> np.ndarray:
        """
        Build a normalized time-feature array.

        Args:
            df_stamp: DataFrame with a 'date' datetime column.
            fields: List of (accessor_name, normalizer_period) pairs.
                    Normalization: value / period - 0.5
                    Accessor names map to pd.DatetimeIndex attributes,
                    e.g. 'month', 'day', 'dayofweek', 'hour', 'minute'.
                    For ISO week use 'isocalendar_week'.
        Returns:
            np.ndarray of shape (len(df_stamp), len(fields))
        """
        data = np.zeros((len(df_stamp), len(fields)))
        for col, (accessor, period) in enumerate(fields):
            if accessor == "isocalendar_week":
                values = df_stamp.date.dt.isocalendar().week.values.astype(float)
            else:
                values = getattr(df_stamp.date.dt, accessor).values.astype(float)
            data[:, col] = values / period - 0.5
        return data

    # Hourly cadence by default (Dataset_ETT_hour); Dataset_ETT_minute overrides
    # to 4 (15-minute steps), matching the canonical LTSF 12/4/4-month protocol.
    _SPLIT_UNIT: int = 1

    def _get_borders(self, df_raw: pd.DataFrame):
        """
        Canonical LTSF (Informer/Autoformer/DLinear) ETT boundaries: 12/4/4
        months for train/val/test, so val and test are byte-identical to the
        published benchmark. The calibration split CISSN needs (and standard
        baselines don't) is carved out of the *tail of train*, not from val or
        test, so those two remain literature-comparable:

            train : [0,                 train_end)
            cal   : [train_end,         n_train)      <- cal_fraction of n_train
            val   : [n_train,           n_train+n_val)
            test  : [n_train+n_val,     n_train+n_val+n_test)
        """
        unit = self._SPLIT_UNIT
        n_train = 12 * 30 * 24 * unit
        n_val = 4 * 30 * 24 * unit
        n_test = 4 * 30 * 24 * unit
        n_cal = int(round(self.cal_fraction * n_train))
        train_end = n_train - n_cal

        border1s = [0, n_train - self.seq_len, train_end - self.seq_len, (n_train + n_val) - self.seq_len]
        border2s = [train_end, n_train + n_val, n_train, n_train + n_val + n_test]
        return border1s, border2s

    def _extract_time_features(self, df_stamp: pd.DataFrame) -> np.ndarray:
        """Extract time features from date column. Override in subclasses."""
        raise NotImplementedError

    def __getitem__(self, index):
        if index < 0 or index >= self.length:
            raise IndexError(f"Index {index} is out of range for dataset of length {self.length}.")

        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        expected_x = self.seq_len
        expected_y = self.label_len + self.pred_len
        if self.include_marks:
            stamp = self.data_stamp
            seq_x_mark = stamp[s_begin:s_end]
            seq_y_mark = stamp[r_begin:r_end]
            if len(seq_x) != expected_x or len(seq_x_mark) != expected_x:
                raise RuntimeError(
                    f"Encoder window extraction failed at index {index}: expected {expected_x} rows, "
                    f"got data={len(seq_x)} marks={len(seq_x_mark)}."
                )
            if len(seq_y) != expected_y or len(seq_y_mark) != expected_y:
                raise RuntimeError(
                    f"Decoder window extraction failed at index {index}: expected {expected_y} rows, "
                    f"got data={len(seq_y)} marks={len(seq_y_mark)}."
                )
        else:
            if len(seq_x) != expected_x:
                raise RuntimeError(
                    f"Encoder window extraction failed at index {index}: expected {expected_x} rows, "
                    f"got data={len(seq_x)}."
                )
            if len(seq_y) != expected_y:
                raise RuntimeError(
                    f"Decoder window extraction failed at index {index}: expected {expected_y} rows, "
                    f"got data={len(seq_y)}."
                )
            seq_x_mark = self._empty_mark
            seq_y_mark = self._empty_mark

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return self.length

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


_HOURLY_FIELDS = [("month", 12.0), ("day", 31.0), ("dayofweek", 7.0), ("hour", 24.0)]
_MINUTE_FIELDS = _HOURLY_FIELDS + [("minute", 60.0)]


class Dataset_ETT_hour(BaseETTDataset):
    _DEFAULT_DATA_PATH = "ETTh1.csv"

    def _extract_time_features(self, df_stamp: pd.DataFrame) -> np.ndarray:
        return self._build_time_features(df_stamp, _HOURLY_FIELDS)


class Dataset_ETT_minute(BaseETTDataset):
    _DEFAULT_DATA_PATH = "ETTm1.csv"
    _SPLIT_UNIT = 4  # 15-minute cadence: 4 samples/hour vs. the hourly datasets' 1.

    def _extract_time_features(self, df_stamp: pd.DataFrame) -> np.ndarray:
        return self._build_time_features(df_stamp, _MINUTE_FIELDS)


_DAILY_FIELDS = [("month", 12.0), ("day", 31.0), ("dayofweek", 7.0)]
_WEEKLY_FIELDS = [("month", 12.0), ("isocalendar_week", 52.0)]


class Dataset_Custom(BaseETTDataset):
    """
    Generic dataset class for non-ETT benchmark datasets (Weather, Exchange-Rate,
    Electricity/ECL, Traffic, ILI, Solar-Energy, etc.).

    Split policy: canonical LTSF 70% train / 10% validation / 20% test, with
    the calibration split carved out of the tail of the 70% train window
    (cal_fraction of it). The test split starts at int(0.7n) + int(0.1n), not at
    n - int(0.2n) as in the LTSF reference code, so test can hold one or two more
    rows than the reference split (ECL 2, Exchange 2, Weather 1, Solar 0). The scaler is
    fit on train without the calibration tail. Both choices are fixed: every
    test split has been read, so they stay as they are.

    Args:
        freq: Sampling frequency string used to select time features.
              'h' (hourly, default), 't'/'10min'/'15min' (sub-hourly),
              'd' (daily), 'w' (weekly).
    """

    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[List[int]] = None,
        features: str = "S",
        data_path: str = "weather.csv",
        target: str = "OT",
        scale: bool = True,
        freq: str = "h",
        **kwargs,
    ):
        self.freq = freq
        super().__init__(root_path, flag, size, features, data_path, target, scale, **kwargs)

    def _get_borders(self, df_raw: pd.DataFrame):
        """Canonical LTSF 70/10/20 split; cal is carved from the tail of the
        70% train window. Test starts one or two rows earlier than in the
        LTSF reference code; see the class docstring."""
        n = len(df_raw)
        n_train = int(n * 0.7)
        n_val = int(n * 0.1)
        n_test = n - n_train - n_val
        n_cal = int(round(self.cal_fraction * n_train))
        train_end = n_train - n_cal

        border1s = [0, n_train - self.seq_len, train_end - self.seq_len, (n_train + n_val) - self.seq_len]
        border2s = [train_end, n_train + n_val, n_train, n]
        return border1s, border2s

    def _extract_time_features(self, df_stamp: pd.DataFrame) -> np.ndarray:
        freq = self.freq.lower()
        if freq in ("t", "min", "10min", "15min"):
            fields = _MINUTE_FIELDS
        elif freq in ("d", "daily", "1d"):
            fields = _DAILY_FIELDS
        elif freq in ("w", "weekly", "1w"):
            fields = _WEEKLY_FIELDS
        else:
            fields = _HOURLY_FIELDS
        return self._build_time_features(df_stamp, fields)


class Dataset_Solar(Dataset_Custom):
    """Solar-Energy benchmark loader for the raw LSTNet `solar_AL.txt` file.

    The source file has no date column or header. We create a deterministic
    10-minute synthetic index and name the final channel `OT` so `S`/`MS`
    target selection behaves like the other benchmark CSV files.
    """

    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[List[int]] = None,
        features: str = "S",
        data_path: str = "solar_AL.txt",
        target: str = "OT",
        scale: bool = True,
        freq: str = "t",
        **kwargs,
    ):
        super().__init__(root_path, flag, size, features, data_path, target, scale, freq, **kwargs)

    def _load_raw_dataframe(self) -> pd.DataFrame:
        path = os.path.join(self.root_path, self.data_path)
        df = pd.read_csv(path, header=None)
        if df.empty:
            raise ValueError(f"Solar dataset at {path!r} is empty.")
        columns = [str(i) for i in range(df.shape[1] - 1)] + [self.target]
        df.columns = columns
        date = pd.DataFrame({"date": pd.date_range("2006-01-01", periods=len(df), freq="10min")})
        return pd.concat([date, df], axis=1)
