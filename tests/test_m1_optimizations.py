"""Targeted unit and regression tests for Milestone 1 optimizations."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from cissn.baselines.patchtst import PatchTST
from cissn.data import data_loader as data_loader_mod
from cissn.data import dataset as dataset_mod
from cissn.data import registry as registry_mod
from cissn.data.data_loader import GPUResidentWindowLoader, get_data_loader, make_gpu_window_loader
from cissn.data.dataset import Dataset_Custom, Dataset_ETT_hour
from cissn.data.registry import DatasetIntegrityError, verify_dataset
from cissn.losses.disentangle_loss import DisentanglementLoss
from cissn.models.encoder import DisentangledStateEncoder
from experiments.run_benchmark import Experiment, HybridExperiment, _StreamingStateCorrelation


def _make_synthetic_csv(path: Path, n_rows: int = 240, n_cols: int = 3) -> Path:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="h")
    data = {"date": dates}
    for i in range(n_cols - 1):
        data[f"feat_{i}"] = np.cumsum(rng.normal(size=n_rows)) + 10.0
    data["OT"] = np.cumsum(rng.normal(size=n_rows)) + 20.0
    pd.DataFrame(data).to_csv(path, index=False)
    return path


def test_lazy_data_stamp_include_marks_and_float32_bit_parity(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path / "custom.csv", n_rows=200, n_cols=3)
    ds64 = Dataset_Custom(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="train",
        size=[8, 4, 4],
        features="M",
        include_marks=True,
        dtype=None,
    )
    ds32_nomark = Dataset_Custom(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="train",
        size=[8, 4, 4],
        features="M",
        include_marks=False,
        dtype=np.float32,
    )

    assert ds64.data_x.dtype == np.float64
    assert ds32_nomark.data_x.dtype == np.float32
    assert ds32_nomark._data_stamp is None
    np.testing.assert_array_equal(
        torch.from_numpy(ds32_nomark.data_x),
        torch.from_numpy(ds64.data_x).float(),
    )

    sx32, sy32, sxm32, sym32 = ds32_nomark[0]
    assert sx32.dtype == np.float32 and sy32.dtype == np.float32
    assert sxm32.shape == (0,) and sym32.shape == (0,)

    # Accessing .data_stamp lazily computes identical features.
    np.testing.assert_array_equal(ds32_nomark.data_stamp, ds64.data_stamp)


def test_dataset_scaler_and_verify_cache_hit_invalidation_and_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_mod, "_RAW_DF_CACHE", dataset_mod._RAW_DF_CACHE.__class__())
    monkeypatch.setattr(dataset_mod, "_SCALER_CACHE", dataset_mod._SCALER_CACHE.__class__())
    monkeypatch.setattr(registry_mod, "_verification_cache", registry_mod._verification_cache.__class__())

    csv_path = _make_synthetic_csv(tmp_path / "ETTh1.csv", n_rows=200, n_cols=2)
    borders = ([0, 120, 100, 150], [100, 150, 120, 200])

    train_ds = Dataset_ETT_hour(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="train",
        size=[8, 4, 4],
        features="S",
        borders=borders,
        dtype=np.float32,
    )
    val_ds = Dataset_ETT_hour(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="val",
        size=[8, 4, 4],
        features="S",
        borders=borders,
        dtype=np.float32,
    )
    np.testing.assert_array_equal(train_ds.scaler.mean_, val_ds.scaler.mean_)
    np.testing.assert_array_equal(train_ds.scaler.scale_, val_ds.scaler.scale_)
    assert len(dataset_mod._RAW_DF_CACHE) == 1
    assert len(dataset_mod._SCALER_CACHE) == 1

    # Touch file with changed data -> cache invalidates and scaler updates
    _make_synthetic_csv(csv_path, n_rows=220, n_cols=2)
    os.utime(csv_path, ns=(csv_path.stat().st_atime_ns, csv_path.stat().st_mtime_ns + 1_000_000))
    train_ds2 = Dataset_ETT_hour(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="train",
        size=[8, 4, 4],
        features="S",
        borders=borders,
        dtype=np.float32,
    )
    assert train_ds2.scaler.mean_ is not None
    assert len(dataset_mod._RAW_DF_CACHE) == 1

    # verify_dataset fails properly on invalid file and does not cache failures.
    with pytest.raises(DatasetIntegrityError):
        verify_dataset("ETTh1", data_root=tmp_path, strict=True)
    assert len(registry_mod._verification_cache) == 0

    # Solar passes and caches, then invalidates on file change.
    solar_path = tmp_path / "solar_AL.txt"
    solar_path.write_text("0.1,0.2\n0.3,0.4\n", encoding="utf-8")
    rep1 = verify_dataset("solar", data_root=tmp_path, strict=True)
    assert len(registry_mod._verification_cache) == 1
    rep2 = verify_dataset("solar", data_root=tmp_path, strict=True)
    assert rep1["actual_sha256"] == rep2["actual_sha256"]

    solar_path.write_text("0.1,0.2\n0.3,0.9\n", encoding="utf-8")
    os.utime(solar_path, ns=(solar_path.stat().st_atime_ns, solar_path.stat().st_mtime_ns + 1_000_000))
    rep3 = verify_dataset("solar", data_root=tmp_path, strict=True)
    assert rep3["actual_sha256"] != rep1["actual_sha256"]


@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("use_subset", [False, True])
def test_gpu_resident_window_loader_multi_epoch_and_rng_parity(tmp_path, shuffle, use_subset):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPUResidentWindowLoader parity test")

    csv_path = _make_synthetic_csv(tmp_path / "custom.csv", n_rows=260, n_cols=4)
    ds = Dataset_Custom(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="train",
        size=[12, 4, 6],
        features="M",
        include_marks=False,
        dtype=np.float32,
    )
    target_ds = Subset(ds, list(range(0, len(ds), 3))) if use_subset else ds

    gen_ref = torch.Generator().manual_seed(1234)
    gen_gpu = torch.Generator().manual_seed(1234)

    ref_loader = DataLoader(
        target_ds, batch_size=11, shuffle=shuffle, num_workers=0, drop_last=False, generator=gen_ref
    )
    raw_gpu_loader = DataLoader(
        target_ds, batch_size=11, shuffle=shuffle, num_workers=0, drop_last=False, generator=gen_gpu
    )
    device = torch.device("cuda")
    gpu_loader = make_gpu_window_loader(ds, raw_gpu_loader, device)
    assert isinstance(gpu_loader, GPUResidentWindowLoader)

    for _epoch in range(4):
        ref_batches = list(ref_loader)
        gpu_batches = list(gpu_loader)
        assert len(ref_batches) == len(gpu_batches)
        for (rx, ry, _, _), (gx, gy, gxm, gym) in zip(ref_batches, gpu_batches):
            assert gx.is_cuda and gy.is_cuda
            assert gxm.numel() == 0 and gym.numel() == 0
            torch.testing.assert_close(gx.cpu(), rx.float(), atol=0.0, rtol=0.0)
            torch.testing.assert_close(gy.cpu(), ry.float(), atol=0.0, rtol=0.0)
        torch.testing.assert_close(gen_gpu.get_state(), gen_ref.get_state(), atol=0, rtol=0)


def test_gpu_resident_window_loader_fallbacks(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path / "custom.csv", n_rows=200, n_cols=3)
    ds = Dataset_Custom(
        root_path=str(tmp_path),
        data_path=csv_path.name,
        flag="train",
        size=[8, 4, 4],
        features="M",
        include_marks=False,
        dtype=np.float32,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, drop_last=False)

    # CPU fallback
    assert make_gpu_window_loader(ds, loader, torch.device("cpu")) is loader

    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        # Tight VRAM cap fallback
        assert make_gpu_window_loader(ds, loader, cuda, max_bytes=16) is loader
        # Marks enabled fallback
        ds_marks = Dataset_Custom(
            root_path=str(tmp_path),
            data_path=csv_path.name,
            flag="train",
            size=[8, 4, 4],
            features="M",
            include_marks=True,
            dtype=np.float32,
        )
        loader_marks = DataLoader(ds_marks, batch_size=8, shuffle=False, num_workers=0, drop_last=False)
        assert make_gpu_window_loader(ds_marks, loader_marks, cuda) is loader_marks


def test_streaming_state_correlation_matches_disentanglement_loss():
    torch.manual_seed(0)
    batches = [torch.randn(16, 24, 5), torch.randn(7, 24, 5), torch.randn(11, 24, 5)]
    # Include a constant batch column check in a second test
    acc = _StreamingStateCorrelation()
    for b in batches:
        acc.update(b)
    got = acc.summary()
    ref = DisentanglementLoss.get_metrics(torch.cat(batches, dim=0))

    assert abs(got["mean_abs_off_diag_corr"] - ref["mean_abs_off_diag_corr"]) < 1e-6
    np.testing.assert_allclose(got["per_dim_variance"], ref["per_dim_variance"], atol=1e-6, rtol=1e-6)

    # Constant dimension edge case -> zero correlation, no NaN
    zero_col = torch.cat([torch.zeros(10, 8, 1), torch.randn(10, 8, 4)], dim=-1)
    acc2 = _StreamingStateCorrelation()
    acc2.update(zero_col[:4])
    acc2.update(zero_col[4:])
    got2 = acc2.summary()
    ref2 = DisentanglementLoss.get_metrics(zero_col)
    assert abs(got2["mean_abs_off_diag_corr"] - ref2["mean_abs_off_diag_corr"]) < 1e-6


def test_batched_strided_experiment_test_matches_single_window(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path / "ETTh1.csv", n_rows=260, n_cols=3)
    args_dict = dict(
        data="weather",
        root_path=str(tmp_path),
        data_path=csv_path.name,
        features="M",
        target="OT",
        freq="h",
        seq_len=12,
        label_len=4,
        pred_len=6,
        enc_in=3,
        c_out=3,
        d_model=16,
        state_dim=5,
        dropout=0.0,
        lambda_cov=0.0,
        lambda_temp=0.0,
        lambda_refinement=0.0,
        lambda_correction_scale=0.0,
        revin=True,
        no_refinement=False,
        batch_size=8,
        train_epochs=1,
        patience=2,
        learning_rate=1e-3,
        grad_clip=1.0,
        num_workers=0,
        conformal_alpha=0.1,
        n_clusters=3,
        calibration_stride=1,
        test_origin_stride=5,
        conformal_conditioning="cluster",
        scale_geometry="scalar",
        multivariate_strategy="per_feature",
        seed=42,
        require_gpu=False,
        no_progress=True,
        checkpoints=str(tmp_path / "ckpt"),
        results_dir=str(tmp_path / "res"),
        protocol={"git_commit": "test"},
    )
    args = SimpleNamespace(**args_dict)

    # Force CPU for deterministic direct comparison vs batch_size=1
    exp = Experiment.__new__(Experiment)
    exp.args = args
    exp.device = torch.device("cpu")
    exp.model = exp._build_model()
    exp.head = exp._build_head()
    from cissn.models.revin import RevIN
    exp.revin = RevIN(num_features=3)
    setting = "test_stride_equiv"
    ckpt_dir = tmp_path / "ckpt" / setting
    ckpt_dir.mkdir(parents=True)
    torch.save(exp.model.state_dict(), ckpt_dir / "checkpoint.pth")
    torch.save(exp.head.state_dict(), ckpt_dir / "checkpoint_head.pth")
    torch.save(exp.revin.state_dict(), ckpt_dir / "checkpoint_revin.pth")

    # Monkeypatch get_dataset_spec & environment_snapshot & CISSN_SKIP_DATA_VERIFY
    with patch.dict(os.environ, {"CISSN_SKIP_DATA_VERIFY": "1"}), \
         patch("experiments.run_benchmark.environment_snapshot", return_value={"git_commit": "test"}), \
         patch("experiments.run_benchmark.get_dataset_spec", return_value={"seasonal_period": 24}):
        exp.test(setting)
        batched_pred = np.load(tmp_path / "res" / setting / "pred.npy")
        batched_states = np.load(tmp_path / "res" / setting / "states.npy")

        # Compare against batch_size=1 (single-window path)
        args.batch_size = 1
        args.results_dir = str(tmp_path / "res_bs1")
        exp.test(setting)
        single_pred = np.load(tmp_path / "res_bs1" / setting / "pred.npy")
        single_states = np.load(tmp_path / "res_bs1" / setting / "states.npy")

    np.testing.assert_allclose(batched_pred, single_pred, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(batched_states, single_states, atol=1e-5, rtol=1e-5)


def test_hybrid_forward_and_slice_single_pass_and_legacy_equivalence():
    torch.manual_seed(0)
    args_fast = SimpleNamespace(
        enc_in=4,
        c_out=4,
        seq_len=16,
        label_len=4,
        pred_len=6,
        state_dim=5,
        d_model=16,
        dropout=0.0,
        features="M",
        state_revin=False,
        state_dynamics="anchored",
        data="ETTh1",
        require_gpu=False,
    )
    with patch("experiments.run_benchmark.get_dataset_spec", return_value={"seasonal_period": 24}):
        exp_fast = HybridExperiment(args_fast)
    exp_fast.hybrid.eval()
    with torch.no_grad():
        exp_fast.hybrid.correction.weight.normal_(0.0, 0.1)
        exp_fast.hybrid.correction.bias.normal_(0.0, 0.1)

    bx = torch.randn(5, 16, 4, device=exp_fast.device)
    by = torch.randn(5, 10, 4, device=exp_fast.device)
    call_count = 0
    orig_forward = exp_fast.hybrid.encoder.forward

    def counted_forward(*f_args, **f_kwargs):
        nonlocal call_count
        call_count += 1
        return orig_forward(*f_args, **f_kwargs)

    with patch.object(exp_fast.hybrid.encoder, "forward", side_effect=counted_forward), torch.no_grad():
        all_states, final_state, outputs, targets = exp_fast._forward_and_slice(bx, by, return_all_states=True)
    assert call_count == 1
    with torch.no_grad():
        parts = exp_fast.hybrid.forward_components(bx)
    torch.testing.assert_close(final_state, all_states[:, -1, :], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(final_state, parts["state"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(outputs, parts["total"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(targets, by[:, -6:, :], atol=0.0, rtol=0.0)

    # In train() mode (spectral_norm power iteration + optional dropout/state_revin),
    # preserve exact two-pass semantics and RNG/buffer state.
    for state_revin, dropout in ((False, 0.0), (True, 0.0), (False, 0.1)):
        args_leg = SimpleNamespace(**{**vars(args_fast), "state_revin": state_revin, "dropout": dropout})
        with patch("experiments.run_benchmark.get_dataset_spec", return_value={"seasonal_period": 24}):
            exp_leg = HybridExperiment(args_leg)
            exp_ref = HybridExperiment(args_leg)
        exp_ref.hybrid.load_state_dict(exp_leg.hybrid.state_dict())
        exp_leg.hybrid.train()
        exp_ref.hybrid.train()
        with torch.no_grad():
            exp_leg.hybrid.correction.weight.normal_(0.0, 0.1)
            exp_leg.hybrid.correction.bias.normal_(0.0, 0.1)
            exp_ref.hybrid.correction.weight.copy_(exp_leg.hybrid.correction.weight)
            exp_ref.hybrid.correction.bias.copy_(exp_leg.hybrid.correction.bias)
        torch.manual_seed(77)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(77)
        all_s, fin_s, out_s, tgt_s = exp_leg._forward_and_slice(bx, by, return_all_states=True)
        torch.manual_seed(77)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(77)
        parts_ref = exp_ref.hybrid.forward_components(bx)
        all_ref = exp_ref.hybrid.encoder(bx, return_all_states=True)
        torch.testing.assert_close(all_s, all_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(fin_s, parts_ref["state"], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_s, parts_ref["total"], atol=0.0, rtol=0.0)
        torch.testing.assert_close(tgt_s, by[:, -6:, :], atol=0.0, rtol=0.0)


def test_encoder_cuda_graph_parity_partial_batch_and_invalidation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for encoder CUDA graph test")

    device = torch.device("cuda")
    torch.manual_seed(0)
    enc = DisentangledStateEncoder(input_dim=7, hidden_dim=32, seasonal_period=24).to(device)
    enc.eval()

    x_full = torch.randn(8, 24, 7, device=device)
    x_partial = torch.randn(3, 24, 7, device=device)

    with torch.no_grad():
        eager_full = enc(x_full)
        eager_partial = enc(x_partial)

    enc.enable_cuda_graph(True, expected_batch_size=8)
    with torch.no_grad():
        graph_full_1 = enc(x_full)
        graph_full_2 = enc(x_full)
        # Partial batch must run eagerly without adding a graph entry
        partial_out = enc(x_partial)
    assert len(enc._cuda_graphs) == 1
    torch.testing.assert_close(graph_full_1, eager_full, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(graph_full_2, eager_full, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(partial_out, eager_partial, atol=1e-6, rtol=1e-6)

    # Weight reload must invalidate cached graphs
    state_dict = {k: v.clone() for k, v in enc.state_dict().items()}
    for k in state_dict:
        if state_dict[k].is_floating_point():
            state_dict[k] = state_dict[k] * 0.5
    enc.load_state_dict(state_dict)
    assert len(enc._cuda_graphs) == 0
    with torch.no_grad():
        after_reload_graph = enc(x_full)
    enc.enable_cuda_graph(False)
    assert len(enc._cuda_graphs) == 0
    with torch.no_grad():
        after_reload_eager = enc(x_full)
    torch.testing.assert_close(after_reload_graph, after_reload_eager, atol=1e-6, rtol=1e-6)


def test_patchtst_optional_channel_chunking_parity():
    torch.manual_seed(0)
    m_unchunked = PatchTST(
        input_dim=16, seq_len=32, pred_len=12, patch_len=8, stride=4,
        d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.1,
    )
    m_chunked = PatchTST(
        input_dim=16, seq_len=32, pred_len=12, patch_len=8, stride=4,
        d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.1,
        channel_chunk_size=10,
    )
    m_chunked.load_state_dict(m_unchunked.state_dict())

    x = torch.randn(4, 32, 16)
    # Eval mode: chunking applies and matches unchunked
    m_unchunked.eval()
    m_chunked.eval()
    with torch.no_grad():
        torch.testing.assert_close(m_chunked(x), m_unchunked(x), atol=1e-5, rtol=1e-5)

    # Train mode with dropout > 0: chunking is skipped to preserve RNG equivalence
    m_unchunked.train()
    m_chunked.train()
    torch.manual_seed(99)
    y_ref = m_unchunked(x)
    torch.manual_seed(99)
    y_chk = m_chunked(x)
    torch.testing.assert_close(y_chk, y_ref, atol=0.0, rtol=0.0)
