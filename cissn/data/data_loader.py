import logging
import os
import random
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset
from cissn.data.dataset import BaseETTDataset, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Solar
from cissn.data.registry import supported_datasets, verify_dataset
from typing import Tuple, Union, Any, Dict, Optional
from types import SimpleNamespace

logger = logging.getLogger(__name__)

_verified_datasets: dict[tuple[Path, str, bool], tuple[int, int]] = {}

_DATA_REGISTRY: dict = {
    'ETTh1':         (Dataset_ETT_hour,   'h'),
    'ETTh2':         (Dataset_ETT_hour,   'h'),
    'ETTm1':         (Dataset_ETT_minute, 't'),
    'ETTm2':         (Dataset_ETT_minute, 't'),
    'weather':       (Dataset_Custom,     't'),
    'exchange_rate': (Dataset_Custom,     'd'),
    'ECL':           (Dataset_Custom,     'h'),
    'traffic':       (Dataset_Custom,     'h'),
    'ILI':           (Dataset_Custom,     'w'),
    'solar':         (Dataset_Solar,      't'),
    'aus_elec':      (Dataset_Custom,     't'),
    'beijing_air':   (Dataset_Custom,     'h'),
}


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_data_loader(args: Union[SimpleNamespace, Dict[str, Any]], flag: str) -> Tuple[Any, DataLoader]:
    """
    Get data loader for time-series benchmark datasets.

    Args:
        args: Configuration object (Namespace or dict) containing:
              data, root_path, data_path, seq_len, label_len, pred_len,
              features, target, batch_size, freq, num_workers
        flag: Split flag ('train', 'val', 'test', 'pred')

    Returns:
        dataset: The created dataset object
        data_loader: The PyTorch DataLoader
    """
    if isinstance(args, dict):
        args = SimpleNamespace(**args)

    if getattr(args, 'batch_size', 0) <= 0:
        raise ValueError(f"batch_size must be a positive integer; got {getattr(args, 'batch_size', None)}.")

    if args.data not in _DATA_REGISTRY:
        supported = ', '.join(supported_datasets())
        raise ValueError(f"Unknown dataset {args.data!r}. Supported datasets: {supported}.")

    if flag not in {'train', 'val', 'cal', 'test', 'pred'}:
        raise ValueError(f"flag must be one of 'train', 'val', 'cal', 'test', 'pred'; got {flag!r}.")

    if not os.environ.get('CISSN_SKIP_DATA_VERIFY'):
        # Sealed confirmation runs require a byte-exact dataset match, not
        # just a structurally plausible one -- a silently modified file with
        # the same shape would otherwise pass verification.
        require_exact = getattr(args, 'evidence_role', None) == 'confirmation'
        dataset_path = (Path(args.root_path) / args.data_path).resolve()
        if not dataset_path.exists():
            verify_dataset(
                args.data, data_root=getattr(args, 'root_path', None), strict=True,
                require_exact_checksum=require_exact,
                data_path=args.data_path,
            )
        stat = dataset_path.stat()
        fingerprint = (stat.st_size, stat.st_mtime_ns)
        cache_key = (dataset_path, args.data, require_exact)
        if _verified_datasets.get(cache_key) != fingerprint:
            verify_dataset(
                args.data, data_root=getattr(args, 'root_path', None), strict=True,
                require_exact_checksum=require_exact,
                data_path=args.data_path,
            )
            _verified_datasets[cache_key] = fingerprint

    Data, default_freq = _DATA_REGISTRY[args.data]
    freq = getattr(args, 'freq', default_freq) or default_freq

    if flag == 'train':
        shuffle_flag = True
        # Never drop training data. drop_last exists to shield batch-statistics
        # layers from a short final batch, but these models use LayerNorm (which
        # normalises per sample) and a covariance loss computed over
        # batch x seq_len, so even a single-sample batch yields finite,
        # well-conditioned gradients. Dropping the remainder would discard
        # len(split) % batch_size samples every epoch -- 45% of exchange_rate at
        # batch 2048 -- making results incomparable to baselines trained on the
        # full split.
        drop_last = False
        batch_size = args.batch_size
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
    else:
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size

    dataset_kwargs = dict(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        cal_fraction=getattr(args, 'cal_fraction', 0.2),
        include_marks=bool(getattr(args, 'include_marks', False)),
        dtype=getattr(args, 'data_dtype', np.float32),
    )
    if issubclass(Data, Dataset_Custom):
        dataset_kwargs['freq'] = freq

    data_set = Data(**dataset_kwargs)

    dataset_length = len(data_set)
    if flag == 'train' and dataset_length < batch_size:
        raise ValueError(
            f"Training split contains only {dataset_length} samples, which is smaller than batch_size={batch_size}."
        )

    logger.debug("%s split: %d samples", flag, dataset_length)
    
    split_seed = {"train": 0, "val": 1, "cal": 2, "test": 3, "pred": 4}[flag]
    generator = torch.Generator().manual_seed(int(getattr(args, "seed", 0)) + split_seed)
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        generator=generator,
        worker_init_fn=_seed_worker if args.num_workers > 0 else None,
    )
    
    return data_set, data_loader


class GPUResidentWindowLoader:
    """Gather sliding windows directly on CUDA from resident split tensors.

    Mirrors PyTorch DataLoader's RNG draw order (`_BaseDataLoaderIter.__init__`
    followed by `RandomSampler.__iter__`) so multi-epoch shuffled batches are
    bit-identical to `DataLoader` under `--strict_determinism`.
    """

    def __init__(
        self,
        base_ds: BaseETTDataset,
        loader: DataLoader,
        device: torch.device,
        subset_indices: Optional[np.ndarray] = None,
    ) -> None:
        self._base_ds = base_ds
        self._loader = loader
        self._device = device
        self._subset_indices = subset_indices
        self.batch_size = int(loader.batch_size)
        self.drop_last = bool(loader.drop_last)
        self.sampler = loader.sampler
        self.dataset = loader.dataset

        shares_xy = np.shares_memory(base_ds.data_x, base_ds.data_y)
        x_np = np.ascontiguousarray(base_ds.data_x, dtype=np.float32)
        self._x_gpu = torch.as_tensor(x_np).to(device)
        if shares_xy:
            self._y_gpu = self._x_gpu
        else:
            y_np = np.ascontiguousarray(base_ds.data_y, dtype=np.float32)
            self._y_gpu = torch.as_tensor(y_np).to(device)

        self._x_offsets = torch.arange(base_ds.seq_len, device=device, dtype=torch.int64).unsqueeze(0)
        self._y_offsets = torch.arange(
            base_ds.seq_len - base_ds.label_len,
            base_ds.seq_len + base_ds.pred_len,
            device=device,
            dtype=torch.int64,
        ).unsqueeze(0)
        self._empty_mark = torch.empty((0,), device=device, dtype=torch.float32)

        if isinstance(loader.sampler, SequentialSampler):
            seq_idx = (
                subset_indices
                if subset_indices is not None
                else np.arange(len(base_ds), dtype=np.int64)
            )
            self._seq_indices_gpu: Optional[torch.Tensor] = torch.as_tensor(
                seq_idx, dtype=torch.int64, device=device
            )
        else:
            self._seq_indices_gpu = None
            self._subset_indices_gpu: Optional[torch.Tensor] = (
                torch.as_tensor(subset_indices, dtype=torch.int64, device=device)
                if subset_indices is not None
                else None
            )

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self):
        gen = self._loader.generator
        if gen is not None:
            # Mirror _BaseDataLoaderIter.__init__ consuming 1 int64 from loader.generator.
            torch.empty((), dtype=torch.int64).random_(generator=gen)

        if self._seq_indices_gpu is not None:
            indices_gpu = self._seq_indices_gpu
        else:
            sampler = self._loader.sampler
            if (
                isinstance(sampler, RandomSampler)
                and not sampler.replacement
                and sampler.num_samples == len(sampler.data_source)
            ):
                s_gen = sampler.generator
                if s_gen is None:
                    seed = int(torch.empty((), dtype=torch.int64).random_().item())
                    s_gen = torch.Generator()
                    s_gen.manual_seed(seed)
                n = len(sampler.data_source)
                perm = torch.randperm(n, generator=s_gen)
                # RandomSampler.__iter__ always performs a trailing randperm for num_samples % n.
                torch.randperm(n, generator=s_gen)
                indices_gpu = perm.to(self._device, non_blocking=True)
                if self._subset_indices is not None:
                    indices_gpu = self._subset_indices_gpu[indices_gpu]
            else:
                idx_list = list(sampler)
                if self._subset_indices is not None:
                    idx_arr = self._subset_indices[idx_list]
                    indices_gpu = torch.as_tensor(idx_arr, dtype=torch.int64, device=self._device)
                else:
                    indices_gpu = torch.as_tensor(idx_list, dtype=torch.int64, device=self._device)

        total = int(indices_gpu.numel())
        bs = self.batch_size
        x_gpu = self._x_gpu
        y_gpu = self._y_gpu
        x_off = self._x_offsets
        y_off = self._y_offsets
        empty = self._empty_mark
        for start in range(0, total, bs):
            batch_idx = indices_gpu[start : start + bs].unsqueeze(1)
            yield x_gpu[batch_idx + x_off], y_gpu[batch_idx + y_off], empty, empty


def make_gpu_window_loader(
    data_set: Any,
    loader: Any,
    device: torch.device,
    max_vram_fraction: float = 0.25,
    max_bytes: int = 512 * 1024 * 1024,
):
    """Wrap a DataLoader in GPUResidentWindowLoader when safe and beneficial.

    Automatically falls back to returning ``loader`` unchanged on CPU,
    multi-worker loaders, drop_last=True, datasets with marks enabled, or
    splits exceeding the VRAM safety budget.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return loader
    if not isinstance(loader, DataLoader):
        return loader
    if loader.num_workers != 0 or loader.drop_last:
        return loader
    if loader.batch_size is None or loader.batch_size <= 0:
        return loader

    ds = loader.dataset
    if isinstance(ds, Subset):
        base_ds = ds.dataset
        subset_indices: Optional[np.ndarray] = np.asarray(ds.indices, dtype=np.int64)
    else:
        base_ds = ds
        subset_indices = None

    if not isinstance(base_ds, BaseETTDataset):
        return loader
    if getattr(base_ds, "include_marks", True):
        return loader
    if len(ds) <= 0:
        return loader
    if base_ds.data_x.ndim != 2 or base_ds.data_y.ndim != 2:
        return loader
    if subset_indices is not None and (
        subset_indices.min() < 0 or subset_indices.max() >= len(base_ds)
    ):
        return loader

    shares_xy = np.shares_memory(base_ds.data_x, base_ds.data_y)
    series_bytes = int(base_ds.data_x.size) * 4
    if not shares_xy:
        series_bytes += int(base_ds.data_y.size) * 4
    window_elems = (base_ds.seq_len + base_ds.label_len + base_ds.pred_len) * int(base_ds.data_x.shape[1])
    batch_bytes = int(loader.batch_size) * window_elems * 4
    free_vram, _ = torch.cuda.mem_get_info(device)
    budget = min(int(max_bytes), int(free_vram * max_vram_fraction))
    if series_bytes + batch_bytes > budget:
        return loader

    return GPUResidentWindowLoader(base_ds, loader, device, subset_indices=subset_indices)
