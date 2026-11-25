"""Targeted unit and differential tests for Milestone 3 optimizations."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cissn.baselines import (
    FlatConformal,
    collect_baseline_residuals,
    evaluate_baseline,
)
from cissn.evaluation.metrics import mean_absolute_error, mean_squared_error
from cissn.models.revin import RevIN


class _NonContiguousPermuteModel(nn.Module):
    """Produces non-C-contiguous (B, H, C) outputs via permute, mirroring DLinear/PatchTST."""

    def __init__(self, seq_len: int, pred_len: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(seq_len, pred_len)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> (B, C, L) -> (B, C, H) -> permute (B, H, C) (non-contiguous)
        return self.proj(x.permute(0, 2, 1)).permute(0, 2, 1)


def _make_loader(
    n_samples: int = 17,
    seq_len: int = 12,
    label_len: int = 4,
    pred_len: int = 6,
    channels: int = 5,
    batch_size: int = 6,
    drop_last: bool = False,
    seed: int = 123,
) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, seq_len, channels, generator=gen, dtype=torch.float32)
    y = torch.randn(n_samples, label_len + pred_len, channels, generator=gen, dtype=torch.float32)
    xm = torch.zeros(n_samples, 0, dtype=torch.float32)
    ym = torch.zeros(n_samples, 0, dtype=torch.float32)
    return DataLoader(TensorDataset(x, y, xm, ym), batch_size=batch_size, shuffle=False, drop_last=drop_last)


def test_evaluate_baseline_prealloc_non_contiguous_partial_batch_and_point_metrics_flag():
    torch.manual_seed(7)
    seq_len, label_len, pred_len, channels = 12, 4, 6, 5
    model = _NonContiguousPermuteModel(seq_len, pred_len, channels)
    revin = RevIN(num_features=channels)
    loader = _make_loader(n_samples=17, seq_len=seq_len, label_len=label_len, pred_len=pred_len, channels=channels, batch_size=6)

    res_full = evaluate_baseline(model, loader, torch.device("cpu"), pred_len, "M", revin=revin, compute_point_metrics=True)
    res_skip = evaluate_baseline(model, loader, torch.device("cpu"), pred_len, "M", revin=revin, compute_point_metrics=False)

    assert res_full.predictions.shape == (17, pred_len, channels)
    assert res_full.targets.shape == (17, pred_len, channels)
    assert res_full.predictions.flags["C_CONTIGUOUS"]
    assert res_full.targets.flags["C_CONTIGUOUS"]

    np.testing.assert_array_equal(res_full.predictions, res_skip.predictions)
    np.testing.assert_array_equal(res_full.targets, res_skip.targets)

    expected_mse = mean_squared_error(res_full.targets.flatten(), res_full.predictions.flatten())
    expected_mae = mean_absolute_error(res_full.targets.flatten(), res_full.predictions.flatten())
    assert res_full.mse == expected_mse
    assert res_full.mae == expected_mae
    assert math.isnan(res_skip.mse)
    assert math.isnan(res_skip.mae)


def test_evaluate_baseline_and_residuals_drop_last_unknown_length_and_overflow_fallbacks():
    torch.manual_seed(11)
    seq_len, label_len, pred_len, channels = 10, 4, 5, 4
    model = _NonContiguousPermuteModel(seq_len, pred_len, channels)
    loader_dl = _make_loader(n_samples=17, seq_len=seq_len, label_len=label_len, pred_len=pred_len, channels=channels, batch_size=6, drop_last=True)

    res_dl = evaluate_baseline(model, loader_dl, torch.device("cpu"), pred_len, "M")
    assert res_dl.predictions.shape == (12, pred_len, channels)
    assert res_dl.predictions.flags["C_CONTIGUOUS"]

    # Generator loader with no __len__, sampler, or dataset
    gen_batches = list(loader_dl)
    res_gen = evaluate_baseline(model, iter(gen_batches), torch.device("cpu"), pred_len, "M")
    np.testing.assert_array_equal(res_gen.predictions, res_dl.predictions)
    np.testing.assert_array_equal(res_gen.targets, res_dl.targets)
    assert res_gen.mse == res_dl.mse
    assert res_gen.mae == res_dl.mae

    # Under-yield (dataset reports 20 samples, yields 12) and over-yield (reports 8, yields 12)
    class _MisreportedLoader:
        def __init__(self, batches, reported_len: int):
            self._batches = batches
            self.dataset = range(reported_len)
            self.drop_last = False

        def __iter__(self):
            return iter(self._batches)

    res_under = evaluate_baseline(model, _MisreportedLoader(gen_batches, 20), torch.device("cpu"), pred_len, "M")
    res_over = evaluate_baseline(model, _MisreportedLoader(gen_batches, 8), torch.device("cpu"), pred_len, "M")
    np.testing.assert_array_equal(res_under.predictions, res_dl.predictions)
    np.testing.assert_array_equal(res_over.predictions, res_dl.predictions)

    cal_over = collect_baseline_residuals(model, _MisreportedLoader(gen_batches, 8), torch.device("cpu"), pred_len, "M")
    np.testing.assert_array_equal(cal_over, np.abs(res_dl.predictions - res_dl.targets))

    with pytest.raises(RuntimeError, match="produced no batches"):
        evaluate_baseline(model, [], torch.device("cpu"), pred_len, "M")
    with pytest.raises(RuntimeError, match="produced no batches"):
        collect_baseline_residuals(model, [], torch.device("cpu"), pred_len, "M")


@pytest.mark.parametrize("strategy", ["per_feature", "max"])
def test_collect_baseline_residuals_and_flat_conformal_overwrite_input_bit_exact(strategy):
    torch.manual_seed(19)
    seq_len, label_len, pred_len, channels = 12, 4, 6, 5
    model = _NonContiguousPermuteModel(seq_len, pred_len, channels)
    revin = RevIN(num_features=channels)
    loader = _make_loader(n_samples=23, seq_len=seq_len, label_len=label_len, pred_len=pred_len, channels=channels, batch_size=7)

    eval_res = evaluate_baseline(model, loader, torch.device("cpu"), pred_len, "M", revin=revin)
    expected_residuals = np.abs(eval_res.predictions - eval_res.targets)
    collected_residuals = collect_baseline_residuals(model, loader, torch.device("cpu"), pred_len, "M", revin=revin)

    assert collected_residuals.dtype == np.float32
    assert collected_residuals.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(collected_residuals, expected_residuals)

    snapshot = expected_residuals.copy()
    cp_safe = FlatConformal(alpha=0.1, multivariate_strategy=strategy)
    cp_safe.fit(expected_residuals, overwrite_input=False)
    # Default overwrite_input=False must not mutate caller's array.
    np.testing.assert_array_equal(expected_residuals, snapshot)

    cp_inplace = FlatConformal(alpha=0.1, multivariate_strategy=strategy)
    cp_inplace.fit(collected_residuals, overwrite_input=True)
    np.testing.assert_array_equal(cp_inplace.quantile_, cp_safe.quantile_)


def test_metrics_3d_non_contiguous_vs_flatten_below_and_above_threshold():
    rng = np.random.default_rng(42)

    # Below 32_000_000 threshold (non-C-contiguous y_pred via transpose)
    y_true_small = rng.normal(size=(19, 12, 7)).astype(np.float32)
    y_pred_small = rng.normal(size=(19, 7, 12)).astype(np.float32).transpose(0, 2, 1)
    assert not y_pred_small.flags["C_CONTIGUOUS"]
    assert mean_squared_error(y_true_small, y_pred_small) == mean_squared_error(
        y_true_small.flatten(), y_pred_small.flatten()
    )
    assert mean_absolute_error(y_true_small, y_pred_small) == mean_absolute_error(
        y_true_small.flatten(), y_pred_small.flatten()
    )

    # Above 32_000_000 threshold (33_000_000 elements, non-C-contiguous y_pred)
    y_true_large = rng.normal(size=(3300, 100, 100)).astype(np.float32)
    y_pred_large = rng.normal(size=(3300, 100, 100)).astype(np.float32).transpose(0, 2, 1)
    assert y_true_large.size == 33_000_000 > 32_000_000
    assert not y_pred_large.flags["C_CONTIGUOUS"]

    mse_3d = mean_squared_error(y_true_large, y_pred_large)
    mse_flat = mean_squared_error(y_true_large.flatten(), y_pred_large.flatten())
    mae_3d = mean_absolute_error(y_true_large, y_pred_large)
    mae_flat = mean_absolute_error(y_true_large.flatten(), y_pred_large.flatten())

    assert abs(mse_3d - mse_flat) <= 1e-12 * max(1.0, abs(mse_flat))
    assert abs(mae_3d - mae_flat) <= 1e-12 * max(1.0, abs(mae_flat))
