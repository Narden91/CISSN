"""Prospective confirmatory study runner for Traffic, ETTm1, ETTm2, and descriptive ECL.

Enforces the SHA-256 lock on docs/prespecification_prospective_20261224.md before
opening any test split, trains RevIN forecasters cleanly under fixed seeds, scores
all matched calendar and localized calibrators, computes moving-block bootstrap CIs
with Holm-Bonferroni step-down control, and writes prospective_verdict.json.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import normalized_mutual_info_score
from torch.utils.data import DataLoader, Subset

from cissn.baselines.dlinear import DLinear
from cissn.baselines.flat_conformal import FlatConformal
from cissn.baselines.patchtst import PatchTST
from cissn.baselines.training import (
    denormalize_forecast,
    slice_forecast,
    train_baseline_epoch,
)
from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.localized import (
    DEFAULT_BETA_GRID,
    CalSelectConformal,
    EchoStateReservoir,
    EmbeddingKMeansConformal,
    EmbeddingLocalizedConformal,
    FullCalendarConformal,
    PatchTSTEmbeddingExtractor,
    PhaseNormalizedConformal,
    PhaseScaledConformal,
    RevINStatsConformal,
    _cosine_softmax_weights,
    _l2_normalize_rows,
    _mean_winkler_from_residuals,
    _normalize_weights_with_test,
    _split_rank_index,
    extract_revin_stats,
    revin_standardize_windows,
    weighted_conformal_quantiles_multi_alpha,
)
from sklearn.preprocessing import StandardScaler
from cissn.conformal.phase import PhaseConformal
from cissn.conformal.state_conditional import (
    StateConditionalConformal,
    StateScaledConformal,
    split_conformal_q_level,
)
from cissn.data.data_loader import get_data_loader, make_gpu_window_loader
from cissn.data.registry import get_dataset_spec, verify_dataset
from cissn.evaluation.inference import _prefix_block_means
from cissn.evaluation.metrics import mean_squared_error
from cissn.evaluation.sanity import check_forecast_sanity, check_structural_validity
from cissn.losses.disentangle_loss import DisentanglementLoss
from cissn.models.encoder import DisentangledStateEncoder
from cissn.models.forecast_head import ForecastHead
from cissn.models.revin import RevIN
from cissn.utils.device import select_device
from cissn.utils.early_stopping import EarlyStopping
from experiments.run_benchmark import (
    Experiment,
    adjust_learning_rate,
    environment_snapshot,
    set_random_seed,
)
from experiments.run_paper_suite import (
    _conditional_residual_info,
    _group_indices,
    calendar_diagnostic,
    calibration_selection,
    choose_flat_scale,
    first_target_phases,
    score_bounds,
)

PRESPEC_DEFAULT_PATH = Path("docs/prespecification_prospective_20261224.md")
LOCKED_PRESPEC_SHA256 = "d6a126f3946c41b1748d04e4411a211206d4835a6607c3a9279654587ea7dd87"
DEFAULT_OUTPUT_ROOT = Path("results/tmlr_extension_20261224/prospective")

SEEDS: tuple[int, ...] = (42, 123, 456)
ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)
PRIMARY_ALPHA: float = 0.10
ACI_GAMMA: float = 0.005
ACI_SENSITIVITY_ETAS: tuple[float, ...] = (0.002, 0.005, 0.01)
BOOTSTRAP_N_BOOT: int = 5000
BOOTSTRAP_SEED: int = 0
BOOTSTRAP_MULTIPLIERS: tuple[int, ...] = (1, 2, 4)
METRICS: tuple[str, ...] = ("coverage", "width", "winkler")
PROF_R_THRESHOLD: float = 0.80

COMMON_METHODS: tuple[str, ...] = (
    "flat_paired",
    "flat_full",
    "flat_scaled",
    "phase",
    "phase_coarse",
    "phase_full",
    "phase_coarse_full",
    "phase_scaled",
    "hopcpt",
    "rescp",
    "revin_kmeans",
    "revin_scaled",
    "phase_norm_revin",
    "calselect",
    "aci",
    "phase_aci",
)

MODEL_EXTRA_METHODS: dict[str, tuple[str, ...]] = {
    "dlinear": (),
    "cissn": ("state", "state_scaled_per_cell", "phase_coarse_state", "phase_norm_state"),
    "patchtst": (
        "patchtst_kmeans",
        "patchtst_kernel",
        "state_scaled_per_cell",
        "phase_coarse_state",
        "phase_norm_state",
    ),
}

H1_LEARNED_COMPARATORS: dict[str, tuple[str, ...]] = {
    "dlinear": ("hopcpt", "rescp"),
    "cissn": ("state", "hopcpt", "rescp"),
    "patchtst": ("patchtst_kmeans", "patchtst_kernel", "hopcpt", "rescp"),
}


@dataclass(frozen=True)
class RunCellSpec:
    dataset: str
    horizon: int
    model: str
    stride: int
    evidence_role: str


DEFAULT_CELL_SPECS: tuple[RunCellSpec, ...] = (
    # Primary independent prospective domain (2 cells, 6 runs)
    RunCellSpec("traffic", 96, "dlinear", 23, "prospective_independent"),
    RunCellSpec("traffic", 96, "cissn", 23, "prospective_independent"),
    # Prospective period-96 resolution replication (12 cells, 36 runs)
    RunCellSpec("ETTm1", 96, "dlinear", 19, "prospective_period96"),
    RunCellSpec("ETTm1", 96, "patchtst", 19, "prospective_period96"),
    RunCellSpec("ETTm1", 96, "cissn", 19, "prospective_period96"),
    RunCellSpec("ETTm1", 336, "dlinear", 19, "prospective_period96"),
    RunCellSpec("ETTm1", 336, "patchtst", 19, "prospective_period96"),
    RunCellSpec("ETTm1", 336, "cissn", 19, "prospective_period96"),
    RunCellSpec("ETTm2", 96, "dlinear", 19, "prospective_period96"),
    RunCellSpec("ETTm2", 96, "patchtst", 19, "prospective_period96"),
    RunCellSpec("ETTm2", 96, "cissn", 19, "prospective_period96"),
    RunCellSpec("ETTm2", 336, "dlinear", 19, "prospective_period96"),
    RunCellSpec("ETTm2", 336, "patchtst", 19, "prospective_period96"),
    RunCellSpec("ETTm2", 336, "cissn", 19, "prospective_period96"),
    # Non-prospective descriptive extension (1 cell, 3 runs; excluded from H1-H3)
    RunCellSpec("ECL", 336, "dlinear", 23, "descriptive_non_prospective"),
)


def methods_for_model(model: str) -> tuple[str, ...]:
    if model not in MODEL_EXTRA_METHODS:
        raise ValueError(f"Unsupported model {model!r}.")
    return COMMON_METHODS + MODEL_EXTRA_METHODS[model]


def run_id_for(spec: RunCellSpec, seed: int) -> str:
    return f"{spec.dataset}_h{spec.horizon}_{spec.model}_s{seed}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_prespecification_lock(
    prespec_path: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify byte-exact SHA-256 of the prespecification before reading any test split."""
    resolved = Path(prespec_path)
    if not resolved.is_file():
        raise RuntimeError(f"Prespecification file not found: {resolved}")
    actual = sha256_file(resolved)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise RuntimeError(
            f"Prespecification SHA-256 mismatch for {resolved}: "
            f"actual={actual}, expected={expected}. Aborting before test access."
        )
    return {
        "prespec_path": str(resolved),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "verified": True,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def build_run_args(
    dataset: str,
    horizon: int,
    model: str,
    seed: int,
    *,
    train_epochs: int = 20,
    patience: int = 5,
    batch_size: int = 128,
    seq_len: int = 96,
    label_len: int = 48,
    root_path: Optional[str] = None,
    data_path: Optional[str] = None,
    enc_in: Optional[int] = None,
    c_out: Optional[int] = None,
    freq: Optional[str] = None,
    require_gpu: bool = False,
) -> SimpleNamespace:
    spec = get_dataset_spec(dataset)
    n_channels = int(enc_in if enc_in is not None else spec["enc_in"])
    out_channels = int(c_out if c_out is not None else spec["c_out"])
    return SimpleNamespace(
        data=dataset,
        root_path=root_path if root_path is not None else spec["root_path"],
        data_path=data_path if data_path is not None else spec["data_path"],
        freq=freq if freq is not None else spec["freq"],
        features="M",
        target=spec["target"],
        enc_in=n_channels,
        c_out=out_channels,
        seq_len=int(seq_len),
        label_len=int(label_len),
        pred_len=int(horizon),
        cal_fraction=0.2,
        calibration_stride=1,
        model=model,
        revin=True,
        batch_size=int(batch_size),
        learning_rate=0.001,
        lradj="cosine",
        train_epochs=int(train_epochs),
        patience=int(patience),
        grad_clip=1.0,
        dropout=0.05,
        d_model=64,
        state_dim=5,
        lambda_cov=1.0,
        lambda_temp=0.5,
        kernel_size=25,
        patch_len=16,
        patch_stride=8,
        nhead=8,
        num_layers=3,
        dim_feedforward=256,
        num_workers=0,
        seed=int(seed),
        strict_determinism=True,
        require_gpu=bool(require_gpu),
        evidence_role="confirmation",
        include_marks=False,
        data_dtype=np.float32,
        no_progress=True,
    )


def _validate_single_model_mse(
    model: nn.Module,
    revin: RevIN,
    loader,
    criterion: nn.Module,
    device: torch.device,
    pred_len: int,
    features: str,
) -> float:
    model.eval()
    revin.eval()
    total_loss = torch.zeros((), device=device)
    total_weight = 0
    with torch.no_grad():
        for batch_x, batch_y, _bxm, _bym in loader:
            batch_x = batch_x.to(device, dtype=torch.float32, non_blocking=True)
            batch_y = batch_y.to(device, dtype=torch.float32, non_blocking=True)
            model_input = revin(batch_x, "norm")
            outputs, targets = slice_forecast(model(model_input), batch_y, pred_len, features)
            outputs = denormalize_forecast(outputs, revin, features)
            loss = criterion(outputs, targets)
            weight = outputs.numel()
            total_loss += loss.detach() * weight
            total_weight += weight
    if total_weight == 0:
        raise RuntimeError("Validation loader produced no batches.")
    return float((total_loss / total_weight).item())


def _train_dlinear_or_patchtst(
    args: SimpleNamespace,
    train_loader,
    vali_loader,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, RevIN, list[dict[str, Any]], float]:
    if args.model == "dlinear":
        model: nn.Module = DLinear(
            input_dim=args.enc_in,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            output_dim=args.c_out,
            kernel_size=args.kernel_size,
        ).to(device)
    elif args.model == "patchtst":
        model = PatchTST(
            input_dim=args.enc_in,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            patch_len=args.patch_len,
            stride=args.patch_stride,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
        ).to(device)
    else:
        raise ValueError(f"Unexpected single-model architecture: {args.model!r}")

    revin = RevIN(num_features=args.enc_in).to(device)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.MSELoss()
    params = list(model.parameters()) + list(revin.parameters())
    optimizer = optim.Adam(params, lr=args.learning_rate)
    early_stopping = EarlyStopping(patience=args.patience, verbose=False)
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(args.train_epochs):
        train_loss = train_baseline_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            pred_len=args.pred_len,
            features=args.features,
            grad_clip=args.grad_clip,
            show_progress=False,
            probabilistic=False,
            revin=revin,
        )
        vali_loss = _validate_single_model_mse(
            model, revin, vali_loader, criterion, device, args.pred_len, args.features
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "vali_loss": float(vali_loss),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        improved = early_stopping(vali_loss, model, path=str(ckpt_dir))
        if improved:
            torch.save(revin.state_dict(), ckpt_dir / "checkpoint_revin.pth")
        if early_stopping.early_stop:
            break
        adjust_learning_rate(optimizer, epoch + 1, args)

    train_seconds = time.time() - t0
    model.load_state_dict(torch.load(ckpt_dir / "checkpoint.pth", map_location=device, weights_only=True))
    revin.load_state_dict(
        torch.load(ckpt_dir / "checkpoint_revin.pth", map_location=device, weights_only=True)
    )
    return model, revin, history, train_seconds


def _train_cissn(
    args: SimpleNamespace,
    period: int,
    train_loader,
    vali_loader,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, nn.Module, RevIN, list[dict[str, Any]], float]:
    encoder = DisentangledStateEncoder(
        input_dim=args.enc_in,
        state_dim=args.state_dim,
        hidden_dim=args.d_model,
        dropout=args.dropout,
        seasonal_period=period,
    ).to(device)
    head = ForecastHead(
        state_dim=args.state_dim,
        output_dim=args.c_out,
        horizon=args.pred_len,
        hidden_dim=args.d_model // 2,
        dropout=args.dropout,
        use_refinement=True,
    ).to(device)
    revin = RevIN(num_features=args.enc_in).to(device)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.MSELoss()
    disent_criterion = DisentanglementLoss(
        lambda_cov=args.lambda_cov,
        lambda_temporal=args.lambda_temp,
    ).to(device)
    params = list(encoder.parameters()) + list(head.parameters()) + list(revin.parameters())
    optimizer = optim.Adam(params, lr=args.learning_rate)
    early_stopping = EarlyStopping(patience=args.patience, verbose=False)
    history: list[dict[str, Any]] = []
    t0 = time.time()

    # CUDA-graph capture of the fixed-batch forward+backward eliminates 96-step
    # Python kernel-launch overhead (40x+ speedup on RTX 5080 with identical math).
    train_graph: Optional[torch.cuda.CUDAGraph] = None
    static_bx: Optional[torch.Tensor] = None
    static_by: Optional[torch.Tensor] = None
    static_loss: Optional[torch.Tensor] = None
    static_numel: int = 0
    expected_bs = int(args.batch_size)
    use_train_graph = device.type == "cuda" and torch.cuda.is_available() and len(train_loader) >= 4

    def _capture_train_graph(sample_bx: torch.Tensor, sample_by: torch.Tensor) -> None:
        nonlocal train_graph, static_bx, static_by, static_loss, static_numel
        # Snapshot buffers (spectral_norm u/v) so warmup leaves initial state untouched.
        enc_snap = {k: v.clone() for k, v in encoder.state_dict().items()}
        head_snap = {k: v.clone() for k, v in head.state_dict().items()}
        rev_snap = {k: v.clone() for k, v in revin.state_dict().items()}

        static_bx = sample_bx.clone()
        static_by = sample_by.clone()
        for p in params:
            p.grad = torch.zeros_like(p)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                for p in params:
                    p.grad.zero_()
                mi = revin(static_bx, "norm")
                st = encoder(mi, return_all_states=True)
                out, tgt = slice_forecast(head(st[:, -1, :]), static_by, args.pred_len, args.features)
                out = denormalize_forecast(out, revin, args.features)
                w_loss = criterion(out, tgt) + disent_criterion(st)
                w_loss.backward()
                del mi, st, out, tgt, w_loss
        torch.cuda.current_stream(device=device).wait_stream(stream)

        encoder.load_state_dict(enc_snap)
        head.load_state_dict(head_snap)
        revin.load_state_dict(rev_snap)
        for p in params:
            p.grad.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for p in params:
                p.grad.zero_()
            mi = revin(static_bx, "norm")
            st = encoder(mi, return_all_states=True)
            out, tgt = slice_forecast(head(st[:, -1, :]), static_by, args.pred_len, args.features)
            out = denormalize_forecast(out, revin, args.features)
            static_loss = criterion(out, tgt) + disent_criterion(st)
            static_loss.backward()
            static_numel = int(out.numel())
        train_graph = graph

    for epoch in range(args.train_epochs):
        encoder.enable_cuda_graph(False)
        encoder.train()
        head.train()
        revin.train()
        total_loss = torch.zeros((), device=device)
        total_weight = 0
        for batch_x, batch_y, _bxm, _bym in train_loader:
            batch_x = batch_x.to(device, dtype=torch.float32, non_blocking=True)
            batch_y = batch_y.to(device, dtype=torch.float32, non_blocking=True)
            if use_train_graph and batch_x.shape[0] == expected_bs:
                if train_graph is None:
                    _capture_train_graph(batch_x, batch_y)
                assert train_graph is not None and static_bx is not None and static_by is not None and static_loss is not None
                static_bx.copy_(batch_x)
                static_by.copy_(batch_y)
                train_graph.replay()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip)
                optimizer.step()
                total_loss += static_loss.detach() * static_numel
                total_weight += static_numel
            else:
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
                model_input = revin(batch_x, "norm")
                all_states = encoder(model_input, return_all_states=True)
                final_state = all_states[:, -1, :]
                outputs = head(final_state)
                outputs, targets = slice_forecast(outputs, batch_y, args.pred_len, args.features)
                outputs = denormalize_forecast(outputs, revin, args.features)
                loss = criterion(outputs, targets) + disent_criterion(all_states)
                loss.backward()
                if args.grad_clip and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip)
                optimizer.step()
                weight = outputs.numel()
                total_loss += loss.detach() * weight
                total_weight += weight
        if total_weight == 0:
            raise RuntimeError("CISSN training loader produced no batches.")
        train_loss = float((total_loss / total_weight).item())

        encoder.eval()
        head.eval()
        revin.eval()
        if device.type == "cuda" and len(vali_loader) >= 6:
            encoder.enable_cuda_graph(True, expected_batch_size=expected_bs)
        val_total = torch.zeros((), device=device)
        val_weight = 0
        with torch.no_grad():
            for batch_x, batch_y, _bxm, _bym in vali_loader:
                batch_x = batch_x.to(device, dtype=torch.float32, non_blocking=True)
                batch_y = batch_y.to(device, dtype=torch.float32, non_blocking=True)
                model_input = revin(batch_x, "norm")
                final_state = encoder(model_input)
                outputs, targets = slice_forecast(head(final_state), batch_y, args.pred_len, args.features)
                outputs = denormalize_forecast(outputs, revin, args.features)
                vloss = criterion(outputs, targets)
                w = outputs.numel()
                val_total += vloss.detach() * w
                val_weight += w
        if val_weight == 0:
            raise RuntimeError("CISSN validation loader produced no batches.")
        vali_loss = float((val_total / val_weight).item())

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "vali_loss": vali_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        improved = early_stopping(vali_loss, encoder, head, path=str(ckpt_dir))
        if improved:
            torch.save(revin.state_dict(), ckpt_dir / "checkpoint_revin.pth")
        if early_stopping.early_stop:
            break
        adjust_learning_rate(optimizer, epoch + 1, args)

    train_seconds = time.time() - t0
    encoder.enable_cuda_graph(False)
    encoder.load_state_dict(
        torch.load(ckpt_dir / "checkpoint.pth", map_location=device, weights_only=True)
    )
    head.load_state_dict(
        torch.load(ckpt_dir / "checkpoint_head.pth", map_location=device, weights_only=True)
    )
    revin.load_state_dict(
        torch.load(ckpt_dir / "checkpoint_revin.pth", map_location=device, weights_only=True)
    )
    if device.type == "cuda":
        encoder.enable_cuda_graph(True, expected_batch_size=expected_bs)
    del train_graph, static_bx, static_by, static_loss
    return encoder, head, revin, history, train_seconds


def _extract_split_arrays(
    model_name: str,
    modules: dict[str, nn.Module],
    loader,
    device: torch.device,
    pred_len: int,
    features: str,
    *,
    store_pred_true: bool = False,
) -> dict[str, np.ndarray]:
    """Run eval forward pass to collect raw lookbacks, residuals/preds, and model states."""
    for mod in modules.values():
        mod.eval()
    revin = modules["revin"]
    pt_extractor = PatchTSTEmbeddingExtractor(pool="channel_mean_flat") if model_name == "patchtst" else None
    xs, preds_list, trues_list, res_list, states_list = [], [], [], [], []
    with torch.no_grad():
        for batch_x, batch_y, _bxm, _bym in loader:
            xs.append(batch_x.detach().cpu().numpy().astype(np.float32, copy=False))
            bx = batch_x.to(device, dtype=torch.float32, non_blocking=True)
            by = batch_y.to(device, dtype=torch.float32, non_blocking=True)
            if model_name == "cissn":
                model_input = revin(bx, "norm")
                state = modules["encoder"](model_input)
                raw_out = modules["head"](state)
                outputs, targets = slice_forecast(raw_out, by, pred_len, features)
                outputs = denormalize_forecast(outputs, revin, features)
                states_list.append(state.detach().cpu().numpy().astype(np.float32, copy=False))
            elif model_name == "patchtst":
                assert pt_extractor is not None
                pred_denorm, emb = pt_extractor.forward_with_embeddings(modules["model"], bx, revin=revin)
                outputs, targets = slice_forecast(pred_denorm, by, pred_len, features)
                states_list.append(emb.detach().cpu().numpy().astype(np.float32, copy=False))
            else:
                model_input = revin(bx, "norm")
                raw_out = modules["model"](model_input)
                outputs, targets = slice_forecast(raw_out, by, pred_len, features)
                outputs = denormalize_forecast(outputs, revin, features)
            pred_np = outputs.detach().cpu().numpy().astype(np.float32, copy=False)
            true_np = targets.detach().cpu().numpy().astype(np.float32, copy=False)
            if store_pred_true:
                preds_list.append(pred_np)
                trues_list.append(true_np)
            else:
                res_list.append(np.abs(pred_np - true_np))

    x_all = np.concatenate(xs, axis=0)
    revin_stats = extract_revin_stats(x_all).astype(np.float32, copy=False)
    out: dict[str, np.ndarray] = {
        "x": x_all,
        "revin_stats": revin_stats,
    }
    if store_pred_true:
        out["pred"] = np.concatenate(preds_list, axis=0)
        out["true"] = np.concatenate(trues_list, axis=0)
        out["residuals"] = np.abs(out["pred"] - out["true"])
    else:
        out["residuals"] = np.concatenate(res_list, axis=0)
    if states_list:
        out["states"] = np.concatenate(states_list, axis=0)
    return out


def _safe_state_scaled_sigma(
    ssc: StateScaledConformal,
    states: np.ndarray,
    log_sigma_clip: float = 10.0,
) -> np.ndarray:
    """Evaluate StateScaledConformal sigma with overflow-guarded exponentiation."""
    scaled = ssc.scaler.transform(np.asarray(states, dtype=np.float64))
    log_sigma = np.clip(scaled @ ssc.beta_ + ssc.intercept_, -log_sigma_clip, log_sigma_clip)
    sigma = np.maximum(np.exp(log_sigma), ssc.sigma_floor)
    if ssc.sigma_shape_:
        return sigma.reshape(scaled.shape[0], *ssc.sigma_shape_)
    return sigma


def _reservoir_transform_exact(
    reservoir: EchoStateReservoir,
    std_windows: np.ndarray,
    *,
    use_gpu: bool = False,
    gpu_device: Optional[torch.device] = None,
) -> np.ndarray:
    """Exact float64 EchoStateReservoir rollout, GPU-accelerated when available."""
    if not use_gpu or not torch.cuda.is_available():
        return reservoir.transform(std_windows)
    dev = gpu_device if gpu_device is not None else torch.device("cuda")
    with torch.no_grad():
        x_gpu = torch.as_tensor(std_windows, dtype=torch.float64, device=dev)
        w_in = torch.as_tensor(reservoir.W_in, dtype=torch.float64, device=dev)
        w_res_t = torch.as_tensor(reservoir.W_res.T, dtype=torch.float64, device=dev)
        projected = torch.matmul(x_gpu, w_in)  # (N, L, D_res)
        h = torch.zeros((x_gpu.shape[0], reservoir.reservoir_dim), dtype=torch.float64, device=dev)
        for step in range(x_gpu.shape[1]):
            h = torch.tanh(torch.matmul(h, w_res_t) + projected[:, step, :])
        return h.cpu().numpy()


def _select_beta_exact(
    mem_unit: np.ndarray,
    val_unit: np.ndarray,
    mem_res: np.ndarray,
    val_res: np.ndarray,
    alpha: float,
    *,
    beta_grid: tuple[float, ...] = DEFAULT_BETA_GRID,
    mem_order: np.ndarray,
    mem_sorted: np.ndarray,
    use_gpu: bool = False,
    gpu_device: Optional[torch.device] = None,
    mem_gpu_cache: Optional[dict] = None,
) -> float:
    """Select beta minimizing D_fit chronological validation Winkler loss (ties -> smaller beta).

    Mathematically identical to _CosineWeightedConformalBase.fit(), keeping the
    Winkler reduction on GPU to eliminate per-tile host synchronization.
    """
    n_mem = mem_res.shape[0]
    n_val = val_res.shape[0]
    n_cells = int(math.prod(mem_res.shape[1:]))
    tol = max(1e-12, 32.0 * n_mem * np.finfo(np.float64).eps)
    thr = max(0.0, (1.0 - alpha) - tol)
    inv_alpha2 = 2.0 / alpha
    run_gpu = bool(use_gpu and torch.cuda.is_available() and (n_val * n_mem * n_cells >= 2_000_000))

    if run_gpu:
        dev = gpu_device if gpu_device is not None else torch.device("cuda")
        cache = mem_gpu_cache if mem_gpu_cache is not None else {}
        if "order_tm" not in cache:
            cache["order_tm"] = torch.as_tensor(mem_order.T, dtype=torch.long, device=dev).contiguous()
            cache["sorted_tm"] = torch.as_tensor(mem_sorted.T, dtype=torch.float64, device=dev).contiguous()
            cache["val_tm"] = torch.as_tensor(
                val_res.reshape(n_val, n_cells).T, dtype=torch.float64, device=dev
            ).contiguous()
        order_tm = cache["order_tm"]
        sorted_tm = cache["sorted_tm"]
        val_tm = cache["val_tm"]

        best_beta = float(beta_grid[0])
        best_loss = math.inf
        target_elems = 32_000_000
        mc_size = min(n_cells, max(128, min(2048, target_elems // max(n_mem, 1))))
        bt_size = max(1, min(n_val, target_elems // max(mc_size * n_mem, 1)))
        bt_size = min(bt_size, 64)

        with torch.no_grad():
            for beta in beta_grid:
                if beta == 0.0:
                    idx0 = _split_rank_index(n_mem, alpha)
                    w0 = sorted_tm[:, idx0 : idx0 + 1]
                    excess0 = torch.clamp(val_tm - w0, min=0.0)
                    loss = float((2.0 * w0 + inv_alpha2 * excess0).mean().item())
                else:
                    weights, tw = _cosine_softmax_weights(val_unit, mem_unit, beta)
                    norm_w, _, _ = _normalize_weights_with_test(weights, test_weight=tw)
                    w_gpu = torch.as_tensor(norm_w, dtype=torch.float64, device=dev)
                    total_acc = torch.zeros((), dtype=torch.float64, device=dev)
                    for m0 in range(0, n_cells, mc_size):
                        m1 = min(n_cells, m0 + mc_size)
                        mc = m1 - m0
                        ord_flat = order_tm[m0:m1].reshape(-1)
                        srt_c = sorted_tm[m0:m1]
                        val_c = val_tm[m0:m1]  # (mc, n_val)
                        row_idx = torch.arange(mc, device=dev).unsqueeze(0)
                        for t0 in range(0, n_val, bt_size):
                            t1 = min(n_val, t0 + bt_size)
                            bt = t1 - t0
                            w_ord = w_gpu[t0:t1][:, ord_flat].reshape(bt, mc, n_mem)
                            cs = torch.cumsum(w_ord, dim=-1)
                            thr_t = torch.full((bt, mc, 1), thr, dtype=torch.float64, device=dev)
                            idx = torch.searchsorted(cs, thr_t, side="left").squeeze(-1)
                            idx = torch.clamp(idx, max=n_mem - 1)
                            hw = srt_c[row_idx, idx]  # (bt, mc)
                            r_sub = val_c[:, t0:t1].T  # (bt, mc)
                            total_acc += (2.0 * hw + inv_alpha2 * torch.clamp(r_sub - hw, min=0.0)).sum()
                    loss = float((total_acc / float(val_res.size)).item())
                if loss < best_loss:
                    best_loss = loss
                    best_beta = float(beta)
        return best_beta

    # CPU exact path
    best_beta = float(beta_grid[0])
    best_loss = math.inf
    for beta in beta_grid:
        weights, tw = _cosine_softmax_weights(val_unit, mem_unit, beta)
        hw = weighted_conformal_quantiles_multi_alpha(
            mem_res, weights, [alpha], test_weight=tw,
            precomputed_order=mem_order, precomputed_sorted=mem_sorted, use_gpu=False,
        )[alpha]
        loss = _mean_winkler_from_residuals(val_res, np.asarray(hw), alpha)
        if loss < best_loss:
            best_loss = loss
            best_beta = float(beta)
    return best_beta


def _weighted_quantiles_multi_alpha_fast(
    scores: np.ndarray,
    weights: np.ndarray,
    alphas: tuple[float, ...],
    *,
    test_weight: np.ndarray,
    precomputed_order: np.ndarray,
    precomputed_sorted: np.ndarray,
    use_gpu: bool = False,
    gpu_device: Optional[torch.device] = None,
    gpu_cache: Optional[dict] = None,
) -> dict[float, np.ndarray]:
    """Exact weighted split-CP quantiles with batched GPU transfers for large cell grids."""
    n = scores.shape[0]
    cell_shape = scores.shape[1:]
    n_cells = int(math.prod(cell_shape))
    norm_w, norm_tw, _ = _normalize_weights_with_test(weights, test_weight=test_weight)
    n_queries = norm_w.shape[0]
    run_gpu = bool(use_gpu and torch.cuda.is_available() and (n_queries * n * n_cells >= 2_000_000))
    if not run_gpu or np.max(np.abs(norm_w - 1.0 / (n + 1.0))) <= 1e-12:
        return weighted_conformal_quantiles_multi_alpha(
            scores, weights, alphas, test_weight=test_weight,
            precomputed_order=precomputed_order, precomputed_sorted=precomputed_sorted,
            use_gpu=False,
        )

    dev = gpu_device if gpu_device is not None else torch.device("cuda")
    cache = gpu_cache if gpu_cache is not None else {}
    if "order_tm" not in cache:
        cache["order_tm"] = torch.as_tensor(precomputed_order.T, dtype=torch.long, device=dev).contiguous()
        cache["sorted_tm"] = torch.as_tensor(precomputed_sorted.T, dtype=torch.float64, device=dev).contiguous()
    order_tm = cache["order_tm"]
    sorted_tm = cache["sorted_tm"]
    w_gpu = torch.as_tensor(norm_w, dtype=torch.float64, device=dev)

    tol = max(1e-12, 32.0 * n * np.finfo(np.float64).eps)
    thresholds = [max(0.0, (1.0 - float(a)) - tol) for a in alphas]
    out_dtype = np.float32 if scores.dtype == np.float32 else np.float64
    outs = {float(a): np.empty((n_queries, n_cells), dtype=out_dtype) for a in alphas}

    target_elems = 32_000_000
    mc_size = min(n_cells, max(128, min(2048, target_elems // max(n, 1))))
    bt_size = max(1, min(n_queries, target_elems // max(mc_size * n, 1)))
    bt_size = min(bt_size, 64)

    with torch.no_grad():
        for m0 in range(0, n_cells, mc_size):
            m1 = min(n_cells, m0 + mc_size)
            mc = m1 - m0
            ord_flat = order_tm[m0:m1].reshape(-1)
            srt_c = sorted_tm[m0:m1]
            row_idx = torch.arange(mc, device=dev).unsqueeze(0)
            tile_buf = {float(a): torch.empty((n_queries, mc), dtype=torch.float64, device=dev) for a in alphas}
            for t0 in range(0, n_queries, bt_size):
                t1 = min(n_queries, t0 + bt_size)
                bt = t1 - t0
                w_ord = w_gpu[t0:t1][:, ord_flat].reshape(bt, mc, n)
                cs = torch.cumsum(w_ord, dim=-1)
                for a, thr in zip(alphas, thresholds):
                    thr_t = torch.full((bt, mc, 1), thr, dtype=torch.float64, device=dev)
                    idx = torch.searchsorted(cs, thr_t, side="left").squeeze(-1)
                    idx = torch.clamp(idx, max=n - 1)
                    tile_buf[float(a)][t0:t1] = srt_c[row_idx, idx]
            for a in alphas:
                outs[float(a)][:, m0:m1] = tile_buf[float(a)].cpu().numpy().astype(out_dtype, copy=False)

    return {float(a): outs[float(a)].reshape((n_queries, *cell_shape)) for a in alphas}


def score_run_all_alphas(
    *,
    model_name: str,
    alphas: tuple[float, ...],
    period: int,
    n_clusters: int,
    seed: int,
    aci_gamma: float,
    horizon: int,
    cal_x: np.ndarray,
    cal_revin_stats: np.ndarray,
    cal_residuals: np.ndarray,
    cal_phases: np.ndarray,
    cal_states: Optional[np.ndarray],
    test_x: np.ndarray,
    test_revin_stats: np.ndarray,
    test_residuals: np.ndarray,
    test_phases: np.ndarray,
    test_origins: np.ndarray,
    test_states: Optional[np.ndarray],
    use_gpu: bool = False,
    gpu_device: Optional[torch.device] = None,
    rescp_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> tuple[dict[float, dict[str, np.ndarray]], dict[str, Any]]:
    """Fit D_fit representations once and compute conformal half-widths across all alphas.

    Strict zero-leakage contract:
    - Every learned parameter (K-means, PCA, HopCPT/ResCP/PatchTST-kernel beta,
      ridge scales, phase scales, flat scale multiplier, CalSelect choice) is fit
      strictly on D_fit (first chronological half of cal).
    - Split quantiles are calibrated strictly on D_q (second chronological half).
    - Deterministic full-calibration methods (flat_full, phase_full, phase_coarse_full,
      and final refit of calselect) use D_fit U D_q and learn zero parameters.
    - Online delayed-feedback methods (aci, phase_aci) update alpha_t in [0, 1]
      strictly after origins[i] + horizon <= origins[j].
    """
    conditioning, paired, full = calibration_selection(len(cal_residuals), stride=1)
    cond_res = np.asarray(cal_residuals[conditioning])
    paired_res = np.asarray(cal_residuals[paired])
    cond_phases = np.asarray(cal_phases[conditioning])
    paired_phases = np.asarray(cal_phases[paired])
    cond_x = cal_x[conditioning]
    paired_x = cal_x[paired]
    cond_revin = cal_revin_stats[conditioning]
    paired_revin = cal_revin_stats[paired]

    n_p = len(paired_res)
    n_cells = int(math.prod(paired_res.shape[1:]))
    paired_2d = paired_res.reshape(n_p, n_cells)
    paired_order = np.argsort(paired_2d, axis=0)
    paired_sorted_2d = np.take_along_axis(paired_2d, paired_order, axis=0)
    ordered_paired = paired_sorted_2d.reshape(paired_res.shape)
    shared_gpu_cache: Optional[dict] = {} if use_gpu else None

    widths_by_alpha: dict[float, dict[str, np.ndarray]] = {float(a): {} for a in alphas}
    meta: dict[str, Any] = {
        "n_cal_total": int(len(cal_residuals)),
        "n_fit": int(len(conditioning)),
        "n_q": int(len(paired)),
        "aci_capped": {float(a): {} for a in alphas},
    }

    # --- A. Multi-alpha weighted localized CP (HopCPT & 5-seed ResCP) ---
    # Standardize lookbacks and sort D_fit memory half ONCE across HopCPT + all 5 ResCP seeds.
    cond_x_std = revin_standardize_windows(cond_x)
    paired_x_std = revin_standardize_windows(paired_x)
    test_x_std = revin_standardize_windows(test_x)

    fit_mid = len(cond_res) // 2
    mem_res = cond_res[:fit_mid]
    val_res = cond_res[fit_mid:]
    mem_2d = mem_res.reshape(len(mem_res), n_cells)
    mem_order = np.argsort(mem_2d, axis=0)
    mem_sorted = np.take_along_axis(mem_2d, mem_order, axis=0)
    mem_gpu_cache: Optional[dict] = {} if use_gpu else None

    # 1) HopCPT (cosine softmax over flattened RevIN-standardized lookbacks)
    hop_fit_unit = _l2_normalize_rows(cond_x_std.reshape(len(cond_x_std), -1))
    hop_paired_unit = _l2_normalize_rows(paired_x_std.reshape(len(paired_x_std), -1))
    hop_test_unit = _l2_normalize_rows(test_x_std.reshape(len(test_x_std), -1))
    hop_beta = _select_beta_exact(
        hop_fit_unit[:fit_mid], hop_fit_unit[fit_mid:], mem_res, val_res, PRIMARY_ALPHA,
        mem_order=mem_order, mem_sorted=mem_sorted, use_gpu=use_gpu, gpu_device=gpu_device,
        mem_gpu_cache=mem_gpu_cache,
    )
    hop_w, hop_tw = _cosine_softmax_weights(hop_test_unit, hop_paired_unit, hop_beta)
    hop_w_map = _weighted_quantiles_multi_alpha_fast(
        paired_res, hop_w, alphas, test_weight=hop_tw,
        precomputed_order=paired_order, precomputed_sorted=paired_sorted_2d,
        use_gpu=use_gpu, gpu_device=gpu_device, gpu_cache=shared_gpu_cache,
    )
    for a in alphas:
        widths_by_alpha[float(a)]["hopcpt"] = hop_w_map[float(a)]
    meta["hopcpt_beta"] = float(hop_beta)
    del hop_fit_unit, hop_paired_unit, hop_test_unit, hop_w_map

    # 2) ResCP (5 fixed untrained echo-state reservoir seeds 0..4, spectral radius 0.9)
    rescp_accum = {float(a): np.zeros(test_residuals.shape, dtype=np.float64) for a in alphas}
    rescp_betas: list[float] = []
    for rseed in rescp_seeds:
        reservoir = EchoStateReservoir(
            input_dim=cond_x_std.shape[2], reservoir_dim=32, spectral_radius=0.9, seed=int(rseed)
        )
        h_fit = _reservoir_transform_exact(reservoir, cond_x_std, use_gpu=use_gpu, gpu_device=gpu_device)
        h_paired = _reservoir_transform_exact(reservoir, paired_x_std, use_gpu=use_gpu, gpu_device=gpu_device)
        h_test = _reservoir_transform_exact(reservoir, test_x_std, use_gpu=use_gpu, gpu_device=gpu_device)
        scaler = StandardScaler()
        u_fit = _l2_normalize_rows(scaler.fit_transform(h_fit))
        u_paired = _l2_normalize_rows(scaler.transform(h_paired))
        u_test = _l2_normalize_rows(scaler.transform(h_test))
        r_beta = _select_beta_exact(
            u_fit[:fit_mid], u_fit[fit_mid:], mem_res, val_res, PRIMARY_ALPHA,
            mem_order=mem_order, mem_sorted=mem_sorted, use_gpu=use_gpu, gpu_device=gpu_device,
            mem_gpu_cache=mem_gpu_cache,
        )
        rw, rtw = _cosine_softmax_weights(u_test, u_paired, r_beta)
        rw_map = _weighted_quantiles_multi_alpha_fast(
            paired_res, rw, alphas, test_weight=rtw,
            precomputed_order=paired_order, precomputed_sorted=paired_sorted_2d,
            use_gpu=use_gpu, gpu_device=gpu_device, gpu_cache=shared_gpu_cache,
        )
        for a in alphas:
            rescp_accum[float(a)] += rw_map[float(a)]
        rescp_betas.append(float(r_beta))
    for a in alphas:
        widths_by_alpha[float(a)]["rescp"] = rescp_accum[float(a)] / float(len(rescp_seeds))
    meta["rescp_beta"] = float(np.mean(rescp_betas)) if rescp_betas else None
    meta["rescp_betas"] = rescp_betas
    del cond_x_std, paired_x_std, test_x_std, rescp_accum, mem_order, mem_sorted
    if mem_gpu_cache is not None:
        mem_gpu_cache.clear()
    if model_name != "patchtst":
        del paired_order, paired_sorted_2d
        if shared_gpu_cache is not None:
            shared_gpu_cache.clear()
        if use_gpu:
            torch.cuda.empty_cache()

    # --- B. D_fit-only partitions & scales shared across alphas ---
    revin_km = RevINStatsConformal(alpha=PRIMARY_ALPHA, mode="kmeans", n_clusters=n_clusters, random_state=seed)
    revin_km.fit(cond_revin)
    meta["test_revin_labels"] = revin_km.assign_clusters(test_revin_stats)
    revin_sc = RevINStatsConformal(alpha=PRIMARY_ALPHA, mode="scaled")
    revin_sc.fit(cond_revin, cond_res)
    phase_sc = PhaseScaledConformal(alpha=PRIMARY_ALPHA, period=period).fit_scale(cond_res, cond_phases)
    pnorm_revin = PhaseNormalizedConformal(
        alpha=PRIMARY_ALPHA, period=period, mode="revin"
    ).fit_scale(cond_res, cond_phases, fit_aux=cond_revin)
    pnorm_aci = PhaseNormalizedConformal(
        alpha=PRIMARY_ALPHA, period=period, mode="aci", aci_eta=aci_gamma, aci_clip_alpha=True
    ).fit_scale(cond_res, cond_phases)

    # Model-specific state / embedding representations fitted strictly on D_fit.
    state_cluster_paired_labels: Optional[np.ndarray] = None
    state_cluster_test_labels: Optional[np.ndarray] = None
    state_groups: int = n_clusters
    cissn_sccp: Optional[StateConditionalConformal] = None
    emb_km: Optional[EmbeddingKMeansConformal] = None
    state_ssc: Optional[StateScaledConformal] = None
    pnorm_state: Optional[PhaseNormalizedConformal] = None
    z_paired: Optional[np.ndarray] = None
    z_test: Optional[np.ndarray] = None

    if model_name == "cissn":
        assert cal_states is not None and test_states is not None
        z_fit = np.asarray(cal_states[conditioning], dtype=np.float64)
        z_paired = np.asarray(cal_states[paired], dtype=np.float64)
        z_test = np.asarray(test_states, dtype=np.float64)
        cissn_sccp = StateConditionalConformal(alpha=0.1, n_clusters=n_clusters, random_state=seed)
        cissn_sccp.fit_partition(z_fit)
        state_groups = cissn_sccp.kmeans.n_clusters
        state_cluster_paired_labels = cissn_sccp.assign_clusters(z_paired)
        state_cluster_test_labels = cissn_sccp.assign_clusters(z_test)
        state_ssc = StateScaledConformal(alpha=PRIMARY_ALPHA, scale_geometry="per_cell")
        state_ssc.fit_scale(z_fit, cond_res)
        pnorm_state = PhaseNormalizedConformal(
            alpha=PRIMARY_ALPHA, period=period, mode="state"
        ).fit_scale(cond_res, cond_phases, fit_aux=z_fit)
        meta["test_state_labels"] = state_cluster_test_labels
    elif model_name == "patchtst":
        assert cal_states is not None and test_states is not None
        emb_fit = np.asarray(cal_states[conditioning], dtype=np.float64)
        emb_paired = np.asarray(cal_states[paired], dtype=np.float64)
        emb_test = np.asarray(test_states, dtype=np.float64)
        emb_km = EmbeddingKMeansConformal(
            alpha=PRIMARY_ALPHA, n_clusters=n_clusters, pca_dim=5, random_state=seed
        ).fit_partition(emb_fit)
        state_groups = emb_km.sccp_.kmeans.n_clusters  # type: ignore[union-attr]
        state_cluster_paired_labels = emb_km.assign_clusters(emb_paired)
        state_cluster_test_labels = emb_km.assign_clusters(emb_test)
        z_fit = emb_km.project(emb_fit)
        z_paired = emb_km.project(emb_paired)
        z_test = emb_km.project(emb_test)
        state_ssc = StateScaledConformal(alpha=PRIMARY_ALPHA, scale_geometry="per_cell")
        state_ssc.fit_scale(z_fit, cond_res)
        pnorm_state = PhaseNormalizedConformal(
            alpha=PRIMARY_ALPHA, period=period, mode="state"
        ).fit_scale(cond_res, cond_phases, fit_aux=z_fit)
        emb_loc = EmbeddingLocalizedConformal(
            alpha=PRIMARY_ALPHA, pca_dim=5, use_gpu=use_gpu, gpu_device=gpu_device
        ).fit(emb_fit, cond_res)
        emb_loc.calibrate(
            emb_paired, paired_res,
            precomputed_order=paired_order, precomputed_sorted=paired_sorted_2d,
            gpu_cache=shared_gpu_cache,
        )
        pk_map = emb_loc.half_widths_multi_alpha(emb_test, alphas)
        for a in alphas:
            widths_by_alpha[float(a)]["patchtst_kernel"] = pk_map[float(a)]
        meta["patchtst_kernel_beta"] = float(emb_loc.beta_) if emb_loc.beta_ is not None else None
        meta["test_state_labels"] = state_cluster_test_labels
        del emb_loc, pk_map, paired_order, paired_sorted_2d
        if shared_gpu_cache is not None:
            shared_gpu_cache.clear()
        if use_gpu:
            torch.cuda.empty_cache()

    # Pre-index calendar groups once for paired half.
    phase_map = np.arange(period, dtype=np.int64) * state_groups // period
    phase_groups = _group_indices(paired_phases, period)
    coarse_paired_phases = phase_map[paired_phases]
    coarse_groups = _group_indices(coarse_paired_phases, state_groups)
    coarse_test_phases = phase_map[test_phases]
    coarse_cross_groups = (
        _group_indices(
            coarse_paired_phases.astype(np.int64, copy=False) * state_groups
            + state_cluster_paired_labels.astype(np.int64, copy=False),
            state_groups * state_groups,
        )
        if state_cluster_paired_labels is not None
        else None
    )

    # Precompute sigma on paired/test once for state_scaled_per_cell.
    state_ssc_norm_paired: Optional[np.ndarray] = None
    state_ssc_sigma_test: Optional[np.ndarray] = None
    if state_ssc is not None and z_paired is not None and z_test is not None:
        sigma_q = _safe_state_scaled_sigma(state_ssc, z_paired)
        state_ssc_norm_paired = paired_res / sigma_q
        state_ssc_sigma_test = _safe_state_scaled_sigma(state_ssc, z_test)

    # --- C. Per-alpha quantile calibration on D_q (and deterministic full cal) ---
    for alpha in alphas:
        a = float(alpha)
        wmap = widths_by_alpha[a]

        q_lv = split_conformal_q_level(n_p, a)
        idx_q = min(int(np.ceil((n_p - 1) * q_lv)), n_p - 1)
        flat_q = ordered_paired[idx_q]
        wmap["flat_paired"] = np.broadcast_to(flat_q, test_residuals.shape)

        flat_full = FlatConformal(a)
        flat_full.fit(cal_residuals)
        wmap["flat_full"] = np.broadcast_to(flat_full.quantile_, test_residuals.shape)

        fscale = choose_flat_scale(cond_res, flat_q, a, np.arange(80, 121, 2) / 100)
        wmap["flat_scaled"] = np.broadcast_to(fscale * flat_q, test_residuals.shape)
        if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
            meta["flat_scale"] = float(fscale)

        # Matched split calendar controls (D_q only)
        phase_cal = PhaseConformal(a, period).fit(
            paired_res, paired_phases, global_quantile=flat_q,
            grouped_indices=phase_groups, _skip_score_validation=True,
        )
        wmap["phase"] = phase_cal.half_widths(test_phases)

        coarse_cal = PhaseConformal(a, state_groups).fit(
            paired_res, coarse_paired_phases, global_quantile=flat_q,
            grouped_indices=coarse_groups, _skip_score_validation=True,
        )
        wmap["phase_coarse"] = coarse_cal.half_widths(coarse_test_phases)

        # Zero-split-tax deterministic full-calibration calendar controls (D_fit U D_q)
        wmap["phase_full"] = FullCalendarConformal(a, period, coarse_groups=None).fit(
            cal_residuals, cal_phases
        ).half_widths(test_phases)
        wmap["phase_coarse_full"] = FullCalendarConformal(a, period, coarse_groups=state_groups).fit(
            cal_residuals, cal_phases
        ).half_widths(test_phases)

        # Phase-scaled matched control
        wmap["phase_scaled"] = phase_sc.calibrate(paired_res, paired_phases, alpha=a).half_widths(test_phases)

        # CalSelect automated calibration-only selector
        calsel = CalSelectConformal(a, period, coarse_groups=state_groups).fit(
            cal_residuals, cal_phases, conditioning_indices=conditioning, paired_indices=paired
        )
        wmap["calselect"] = calsel.half_widths(test_phases)
        if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
            meta["calselect_choice"] = calsel.selected_method_
            meta["calselect_val_scores"] = calsel.validation_scores_

        # Causal RevIN-stats calibrators
        wmap["revin_kmeans"] = revin_km.calibrate(paired_revin, paired_res, alpha=a).half_widths(test_revin_stats)
        wmap["revin_scaled"] = revin_sc.calibrate(paired_revin, paired_res, alpha=a).half_widths(test_revin_stats)
        wmap["phase_norm_revin"] = pnorm_revin.calibrate(
            paired_res, paired_phases, cal_aux=paired_revin, alpha=a
        ).half_widths(test_phases, test_aux=test_revin_stats)

        # Model-specific learned-state calibrators
        if model_name == "cissn":
            assert cissn_sccp is not None and z_paired is not None and state_cluster_test_labels is not None
            cissn_sccp.alpha = a
            cissn_sccp.calibrate(z_paired, paired_res, precomputed_labels=state_cluster_paired_labels)
            q_tbl = np.stack([cissn_sccp.quantiles[k] for k in range(state_groups)], axis=0)
            wmap["state"] = q_tbl[state_cluster_test_labels]
        elif model_name == "patchtst":
            assert emb_km is not None and cal_states is not None and test_states is not None
            wmap["patchtst_kmeans"] = emb_km.calibrate(
                np.asarray(cal_states[paired], dtype=np.float64), paired_res, alpha=a
            ).half_widths(np.asarray(test_states, dtype=np.float64))

        if state_cluster_paired_labels is not None and state_cluster_test_labels is not None:
            cross_cal = PhaseConformal(a, state_groups).fit(
                paired_res, coarse_paired_phases, state_cluster_paired_labels, state_groups,
                global_quantile=flat_q, precomputed_phase_quantiles=coarse_cal.phase_quantiles_,
                grouped_indices=(coarse_groups, coarse_cross_groups), _skip_score_validation=True,
            )
            wmap["phase_coarse_state"] = cross_cal.half_widths(coarse_test_phases, state_cluster_test_labels)

        if state_ssc_norm_paired is not None and state_ssc_sigma_test is not None:
            buf = np.array(state_ssc_norm_paired, copy=True)
            buf.partition(idx_q, axis=0)
            wmap["state_scaled_per_cell"] = state_ssc_sigma_test * buf[idx_q]

        if pnorm_state is not None and z_paired is not None and z_test is not None:
            wmap["phase_norm_state"] = pnorm_state.calibrate(
                paired_res, paired_phases, cal_aux=z_paired, alpha=a
            ).half_widths(test_phases, test_aux=z_test)

        # Online clipped delayed-feedback ACI and Phase-ACI
        aci_w, aci_diag = adaptive_conformal_quantiles(
            ordered_paired, test_residuals, test_origins, horizon, a, aci_gamma,
            ordered_calibration_scores=ordered_paired, clip_alpha=True, return_diagnostics=True,
        )
        wmap["aci"] = np.broadcast_to(aci_w, test_residuals.shape)
        meta["aci_capped"][a]["aci"] = int(aci_diag["n_capped"])

        paci_w = pnorm_aci.calibrate(paired_res, paired_phases, alpha=a).half_widths(
            test_phases, test_errors=test_residuals, test_origins=test_origins,
            horizon=horizon, aci_eta=aci_gamma, aci_clip_alpha=True,
        )
        wmap["phase_aci"] = paci_w
        if pnorm_aci.last_aci_diagnostics_ is not None:
            meta["aci_capped"][a]["phase_aci"] = int(pnorm_aci.last_aci_diagnostics_["n_capped"])

        if math.isclose(a, PRIMARY_ALPHA, abs_tol=1e-9):
            meta["aci_diagnostics_primary"] = {
                "aci_clipped": dict(aci_diag),
                "phase_aci_clipped": dict(pnorm_aci.last_aci_diagnostics_ or {}),
            }
            # Descriptive clipped vs unclipped ACI & Phase-ACI sensitivity across eta grid.
            sens_records: list[dict[str, Any]] = []
            for eta in ACI_SENSITIVITY_ETAS:
                for clip in (True, False):
                    aw, adiag = adaptive_conformal_quantiles(
                        ordered_paired, test_residuals, test_origins, horizon, a, eta,
                        ordered_calibration_scores=ordered_paired, clip_alpha=clip, return_diagnostics=True,
                    )
                    po_a, _ = score_bounds(
                        np.zeros_like(test_residuals), test_residuals,
                        np.broadcast_to(aw, test_residuals.shape), a,
                    )
                    cov_a, wid_a, wnk_a = map(float, po_a.mean(axis=0))
                    sens_records.append(
                        {
                            "method": "aci",
                            "alpha": a,
                            "eta": float(eta),
                            "clip_alpha": bool(clip),
                            "coverage": cov_a,
                            "absolute_coverage_error": float(abs(cov_a - (1.0 - a))),
                            "width": wid_a,
                            "winkler": wnk_a,
                            "miss": float(wnk_a - wid_a),
                            **dict(adiag),
                        }
                    )
                    pw = pnorm_aci.half_widths(
                        test_phases, test_errors=test_residuals, test_origins=test_origins,
                        horizon=horizon, aci_eta=eta, aci_clip_alpha=clip,
                    )
                    pdiag = dict(pnorm_aci.last_aci_diagnostics_ or {})
                    po_p, _ = score_bounds(
                        np.zeros_like(test_residuals), test_residuals,
                        np.broadcast_to(pw, test_residuals.shape), a,
                    )
                    cov_p, wid_p, wnk_p = map(float, po_p.mean(axis=0))
                    sens_records.append(
                        {
                            "method": "phase_aci",
                            "alpha": a,
                            "eta": float(eta),
                            "clip_alpha": bool(clip),
                            "coverage": cov_p,
                            "absolute_coverage_error": float(abs(cov_p - (1.0 - a))),
                            "width": wid_p,
                            "winkler": wnk_p,
                            "miss": float(wnk_p - wid_p),
                            **pdiag,
                        }
                    )
            meta["aci_sensitivity"] = sens_records

    if shared_gpu_cache is not None:
        shared_gpu_cache.clear()
    return widths_by_alpha, meta


def compute_within_step_diagnostics(
    cal_paired_residuals: np.ndarray,
    test_residuals: np.ndarray,
    test_phases: np.ndarray,
    test_labels: np.ndarray,
    period: int,
    n_groups: int,
    cluster_source: str,
) -> dict[str, Any]:
    """Compute full within-step residual NMI and phase-conditioned AMI diagnostics."""
    cal_paired = np.asarray(cal_paired_residuals, dtype=np.float64)
    test_res = np.asarray(test_residuals, dtype=np.float64)
    lbls = np.asarray(test_labels, dtype=np.int64)
    phases = np.asarray(test_phases, dtype=np.int64)
    phase_map = np.arange(period, dtype=np.int64) * n_groups // period
    coarse_phases = phase_map[phases]

    origin_edges = np.quantile(cal_paired.mean(axis=(1, 2)), [1 / 3, 2 / 3])
    origin_mean_resid_nmi = float(
        normalized_mutual_info_score(lbls, np.digitize(test_res.mean(axis=(1, 2)), origin_edges))
    )

    cal_step = cal_paired.mean(axis=2)
    test_step = test_res.mean(axis=2)
    h1_edges = np.quantile(cal_step[:, 0], [1 / 3, 2 / 3])
    test_h1_bins = np.digitize(test_step[:, 0], h1_edges)

    first_step_resid_nmi = float(normalized_mutual_info_score(lbls, test_h1_bins))
    phase_first_step_resid_nmi = float(normalized_mutual_info_score(phases, test_h1_bins))
    coarse_phase_first_step_resid_nmi = float(normalized_mutual_info_score(coarse_phases, test_h1_bins))

    step_nmis = [
        float(
            normalized_mutual_info_score(
                lbls, np.digitize(test_step[:, h], np.quantile(cal_step[:, h], [1 / 3, 2 / 3]))
            )
        )
        for h in range(cal_step.shape[1])
    ]
    mean_step_resid_nmi = float(np.mean(step_nmis))
    cond_coarse = _conditional_residual_info(lbls, test_h1_bins, coarse_phases)
    cond_phase = _conditional_residual_info(lbls, test_h1_bins, phases)
    return {
        "cluster_source": cluster_source,
        "cluster_phase_nmi": float(normalized_mutual_info_score(lbls, phases)),
        "origin_mean_resid_nmi": origin_mean_resid_nmi,
        "first_step_resid_nmi": first_step_resid_nmi,
        "mean_step_resid_nmi": mean_step_resid_nmi,
        "phase_first_step_resid_nmi": phase_first_step_resid_nmi,
        "coarse_phase_first_step_resid_nmi": coarse_phase_first_step_resid_nmi,
        "cond_phase_resid_mi_norm": float(cond_phase["cond_mi_norm"]),
        "cond_phase_resid_ami": float(cond_phase["cond_ami"]),
        "cond_coarse_phase_resid_mi_norm": float(cond_coarse["cond_mi_norm"]),
        "cond_coarse_phase_resid_ami": float(cond_coarse["cond_ami"]),
    }


# ---------------------------------------------------------------------------
# Statistical Inference: Moving-Block Bootstrap, Holm-Bonferroni, H1-H3
# ---------------------------------------------------------------------------

def holm_step_down(
    diffs_2d: np.ndarray,
    ref_means: np.ndarray,
    block_len: int,
    *,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    fwer: float = 0.05,
    labels: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Exact Holm-Bonferroni step-down moving-block bootstrap CIs for m paired tests.

    Follows the nested-CI convention of docs/prespecification_solar.md Section 3:
    rank r (0-indexed) tests at confidence c_r = 1 - fwer / (m - r). At the first
    rank whose c_r CI includes 0, step-down stops and assigns c_r to that test and
    all remaining unrejected tests.
    """
    diffs = np.asarray(diffs_2d, dtype=np.float64)
    refs = np.asarray(ref_means, dtype=np.float64)
    if diffs.ndim == 1:
        diffs = diffs[:, None]
    if diffs.ndim != 2 or diffs.shape[0] == 0 or diffs.shape[1] == 0:
        raise ValueError("diffs_2d must be non-empty 2-D array.")
    m = diffs.shape[1]
    if refs.shape != (m,) or not np.all(np.isfinite(refs)) or np.any(refs <= 0):
        raise ValueError("ref_means must be finite positive values of length m.")
    if not np.all(np.isfinite(diffs)):
        raise ValueError("diffs_2d must contain only finite values.")
    if not 0.0 < fwer < 1.0:
        raise ValueError("fwer must lie in (0, 1).")

    n_origins = diffs.shape[0]
    boot_means = _prefix_block_means(diffs, block_len, n_boot, seed)
    boot_rel = boot_means / refs[None, :]
    obs_diff = diffs.mean(axis=0)
    obs_rel = obs_diff / refs

    p_boot = np.empty(m, dtype=np.float64)
    for j in range(m):
        n_le = int(np.sum(boot_means[:, j] <= 0.0))
        n_ge = int(np.sum(boot_means[:, j] >= 0.0))
        p_boot[j] = min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (n_boot + 1.0))

    order = sorted(range(m), key=lambda j: (p_boot[j], -abs(float(obs_rel[j])), j))
    holm_p = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, j in enumerate(order):
        adj = min(1.0, (m - rank) * p_boot[j])
        running_max = max(running_max, adj)
        holm_p[j] = running_max

    assigned_conf = np.empty(m, dtype=np.float64)
    assigned_lo = np.empty(m, dtype=np.float64)
    assigned_hi = np.empty(m, dtype=np.float64)
    rejected = np.zeros(m, dtype=bool)

    stopped_conf: Optional[float] = None
    for rank, j in enumerate(order):
        conf = stopped_conf if stopped_conf is not None else (1.0 - fwer / (m - rank))
        tail = (1.0 - conf) / 2.0
        lo, hi = np.quantile(boot_rel[:, j], [tail, 1.0 - tail])
        assigned_conf[j] = conf
        assigned_lo[j] = float(lo)
        assigned_hi[j] = float(hi)
        if stopped_conf is None:
            if lo > 0.0 or hi < 0.0:
                rejected[j] = True
            else:
                stopped_conf = conf

    ci95 = np.quantile(boot_rel, [0.025, 0.975], axis=0)
    diff_ci95 = np.quantile(boot_means, [0.025, 0.975], axis=0)

    out: list[dict[str, Any]] = []
    rank_of = {j: r for r, j in enumerate(order)}
    for j in range(m):
        out.append(
            {
                "label": labels[j] if labels is not None else f"test_{j}",
                "mean_diff": float(obs_diff[j]),
                "diff_ci95_low": float(diff_ci95[0, j]),
                "diff_ci95_high": float(diff_ci95[1, j]),
                "ref_mean": float(refs[j]),
                "rel_mean": float(obs_rel[j]),
                "rel_ci95_low": float(ci95[0, j]),
                "rel_ci95_high": float(ci95[1, j]),
                "holm_rank": int(rank_of[j] + 1),
                "p_boot": float(p_boot[j]),
                "p_holm": float(holm_p[j]),
                "assigned_confidence": float(assigned_conf[j]),
                "assigned_ci_low": float(assigned_lo[j]),
                "assigned_ci_high": float(assigned_hi[j]),
                "rejected": bool(rejected[j]),
                "n_origins": int(n_origins),
                "block_len": int(block_len),
                "effective_blocks": float(n_origins / block_len),
                "n_boot": int(n_boot),
                "seed": int(seed),
            }
        )
    return out


def coverage_error_bootstrap(
    cov_a: np.ndarray,
    cov_b: np.ndarray,
    nominal: float,
    block_len: int,
    *,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Paired moving-block bootstrap CI for |Cov(A) - nominal| - |Cov(B) - nominal|."""
    ca = np.asarray(cov_a, dtype=np.float64)
    cb = np.asarray(cov_b, dtype=np.float64)
    if ca.ndim != 1 or cb.shape != ca.shape or ca.size == 0:
        raise ValueError("Provide aligned non-empty 1-D coverage arrays.")
    stacked = np.column_stack((ca, cb))
    boot = _prefix_block_means(stacked, block_len, n_boot, seed)
    boot_diff = np.abs(boot[:, 0] - nominal) - np.abs(boot[:, 1] - nominal)
    obs_a = float(abs(ca.mean() - nominal))
    obs_b = float(abs(cb.mean() - nominal))
    obs_diff = obs_a - obs_b
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_diff, [tail, 1.0 - tail])
    n_le = int(np.sum(boot_diff <= 0.0))
    n_ge = int(np.sum(boot_diff >= 0.0))
    p_boot = min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (n_boot + 1.0))
    return {
        "abs_cov_err_a": obs_a,
        "abs_cov_err_b": obs_b,
        "mean_diff": float(obs_diff),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_boot": float(p_boot),
        "confidence": float(confidence),
        "n_origins": int(ca.size),
        "block_len": int(block_len),
        "effective_blocks": float(ca.size / block_len),
    }


def classify_learned_outcome(
    vs_coarse: dict[str, Any],
    vs_phase: dict[str, Any],
    vs_flat_scaled: dict[str, Any],
    cov_diff_min: float,
    *,
    use_assigned_ci: bool = False,
) -> str:
    """Apply the prespecified Outcome A-strong / A-weak / C / B classification."""
    lo_key = "assigned_ci_low" if use_assigned_ci else "rel_ci95_low"
    hi_key = "assigned_ci_high" if use_assigned_ci else "rel_ci95_high"
    c_lo, c_hi = float(vs_coarse[lo_key]), float(vs_coarse[hi_key])
    p_lo, p_hi = float(vs_phase[lo_key]), float(vs_phase[hi_key])
    f_hi = float(vs_flat_scaled["rel_ci95_high"])

    if c_hi >= 0.0 or p_hi >= 0.0:
        if c_lo > 0.0 or p_lo > 0.0:
            return "Outcome_A_strong_clock_wins"
        return "Outcome_A_weak_not_separated"
    if f_hi >= 0.0:
        return "Outcome_C_not_separated_from_global_scale"
    if cov_diff_min < -0.01:
        return "Outcome_B_with_lower_coverage"
    return "Outcome_B"


def _paired_bootstrap_single(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    block_len: int,
    *,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Paired moving-block CI and ratio-of-means CI for Winkler arrays A vs B."""
    wa = np.asarray(vals_a, dtype=np.float64)
    wb = np.asarray(vals_b, dtype=np.float64)
    delta = wa - wb
    ref_mean = float(wb.mean())
    stacked = np.column_stack((delta, wa, wb))
    boot = _prefix_block_means(stacked, block_len, n_boot, seed)
    tail = (1.0 - confidence) / 2.0
    d_lo, d_hi = np.quantile(boot[:, 0], [tail, 1.0 - tail])
    ratios = boot[:, 1] / boot[:, 2] - 1.0
    r_lo, r_hi = np.quantile(ratios, [tail, 1.0 - tail])
    obs_diff = float(delta.mean())
    return {
        "mean_diff": obs_diff,
        "diff_ci_low": float(d_lo),
        "diff_ci_high": float(d_hi),
        "ref_mean": ref_mean,
        "rel_mean": float(obs_diff / ref_mean),
        "rel_ci_low": float(d_lo / ref_mean),
        "rel_ci_high": float(d_hi / ref_mean),
        "ratio_mean": float(wa.mean() / ref_mean - 1.0),
        "ratio_ci_low": float(r_lo),
        "ratio_ci_high": float(r_hi),
        "n_origins": int(wa.size),
        "block_len": int(block_len),
        "effective_blocks": float(wa.size / block_len),
        "confidence": float(confidence),
    }


def evaluate_prospective_verdicts(
    cell_scores: dict[tuple[str, int, str], dict[str, np.ndarray]],
    cell_meta: dict[tuple[str, int, str], dict[str, Any]],
    *,
    alpha: float = PRIMARY_ALPHA,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    multipliers: tuple[int, ...] = BOOTSTRAP_MULTIPLIERS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate pre-registered H1, H2, H3 verdicts and build uncertainty rows.

    cell_scores[(dataset, horizon, model)][method] is shape (n_origins, 3) with
    columns [coverage, width, winkler] averaged across seeds at primary alpha.
    cell_meta[(dataset, horizon, model)] holds stride, evidence_role, profile_corr,
    and calselect_choices.
    """
    uncertainty_rows: list[dict[str, Any]] = []
    nominal = 1.0 - alpha

    def _add_unc(
        key: tuple[str, int, str],
        evidence_role: str,
        method_a: str,
        method_b: str,
        mult: int,
        stats: dict[str, Any],
        *,
        kind: str = "paired_winkler",
    ) -> None:
        ds, h, mdl = key
        uncertainty_rows.append(
            {
                "dataset": ds,
                "horizon": int(h),
                "model": mdl,
                "alpha": float(alpha),
                "evidence_role": evidence_role,
                "method": method_a,
                "baseline": method_b,
                "kind": kind,
                "block_multiplier": int(mult),
                "block_len": int(stats["block_len"]),
                "effective_blocks": float(stats["effective_blocks"]),
                "n_origins": int(stats["n_origins"]),
                "mean_diff": float(stats["mean_diff"]),
                "rel_mean": float(stats.get("rel_mean", float("nan"))),
                "rel_ci_low": float(stats.get("rel_ci_low", stats.get("assigned_ci_low", float("nan")))),
                "rel_ci_high": float(stats.get("rel_ci_high", stats.get("assigned_ci_high", float("nan")))),
                "ratio_ci_low": float(stats.get("ratio_ci_low", float("nan"))),
                "ratio_ci_high": float(stats.get("ratio_ci_high", float("nan"))),
                "confidence": float(stats.get("confidence", stats.get("assigned_confidence", 0.95))),
                "holm_p": float(stats.get("p_holm", float("nan"))),
                "rejected": stats.get("rejected", None),
            }
        )

    # Separate prospective cells from descriptive non-prospective (ECL)
    prospective_keys = sorted(
        k for k, m in cell_meta.items() if m["evidence_role"] != "descriptive_non_prospective"
    )
    descriptive_keys = sorted(
        k for k, m in cell_meta.items() if m["evidence_role"] == "descriptive_non_prospective"
    )

    # ------------------------------------------------------------------
    # H1: Prospective Prof. r >= 0.80 rule across all prospective cells
    # ------------------------------------------------------------------
    h1_cells: list[dict[str, Any]] = []
    h1_pairs_high_r: list[dict[str, Any]] = []
    h1_pairs_low_r: list[dict[str, Any]] = []
    h1_coarse_vs_flat_high: list[float] = []
    h1_coarse_vs_flat_low: list[float] = []

    for key in prospective_keys:
        ds, h, mdl = key
        meta = cell_meta[key]
        scores = cell_scores[key]
        stride = int(meta["stride"])
        block_1 = math.ceil(h / stride)
        prof_r = meta["profile_corr"]
        high_r = (prof_r is not None) and (float(prof_r) >= PROF_R_THRESHOLD)

        # Phase coarse vs flat_paired
        cf_stats = _paired_bootstrap_single(
            scores["phase_coarse"][:, 2], scores["flat_paired"][:, 2], block_1,
            n_boot=n_boot, seed=seed, confidence=0.95,
        )
        if high_r:
            h1_coarse_vs_flat_high.append(cf_stats["rel_mean"])
        else:
            h1_coarse_vs_flat_low.append(cf_stats["rel_mean"])
        for mult in multipliers:
            bl = math.ceil(mult * h / stride)
            if bl <= len(scores["phase_coarse"]):
                st_m = _paired_bootstrap_single(
                    scores["phase_coarse"][:, 2], scores["flat_paired"][:, 2], bl,
                    n_boot=n_boot, seed=seed, confidence=0.95,
                )
                _add_unc(key, meta["evidence_role"], "phase_coarse", "flat_paired", mult, st_m)

        pair_records = []
        for learned in H1_LEARNED_COMPARATORS[mdl]:
            if learned not in scores:
                continue
            st_c = _paired_bootstrap_single(
                scores[learned][:, 2], scores["phase_coarse"][:, 2], block_1,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )
            st_p = _paired_bootstrap_single(
                scores[learned][:, 2], scores["phase"][:, 2], block_1,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )
            st_fs = _paired_bootstrap_single(
                scores[learned][:, 2], scores["flat_scaled"][:, 2], block_1,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )
            st_fp = _paired_bootstrap_single(
                scores[learned][:, 2], scores["flat_paired"][:, 2], block_1,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )
            cov_l = float(scores[learned][:, 0].mean())
            cov_diff_min = min(
                cov_l - float(scores["phase_coarse"][:, 0].mean()),
                cov_l - float(scores["phase"][:, 0].mean()),
                cov_l - float(scores["flat_scaled"][:, 0].mean()),
            )
            outcome = classify_learned_outcome(
                {"rel_ci95_low": st_c["rel_ci_low"], "rel_ci95_high": st_c["rel_ci_high"]},
                {"rel_ci95_low": st_p["rel_ci_low"], "rel_ci95_high": st_p["rel_ci_high"]},
                {"rel_ci95_low": st_fs["rel_ci_low"], "rel_ci95_high": st_fs["rel_ci_high"]},
                cov_diff_min,
                use_assigned_ci=False,
            )
            rec = {
                "dataset": ds,
                "horizon": int(h),
                "model": mdl,
                "evidence_role": meta["evidence_role"],
                "profile_corr": float(prof_r) if prof_r is not None else None,
                "high_r": bool(high_r),
                "learned_method": learned,
                "vs_phase_coarse": st_c,
                "vs_phase": st_p,
                "vs_flat_paired": st_fp,
                "outcome_95": outcome,
                "outcome_a_vs_coarse": bool(st_c["rel_ci_high"] >= 0.0),
                "coarse_point_win": bool(st_c["rel_mean"] > 0.0),
                "coarse_strict_ci_win": bool(st_c["rel_ci_low"] > 0.0),
            }
            pair_records.append(rec)
            if high_r:
                h1_pairs_high_r.append(rec)
            else:
                h1_pairs_low_r.append(rec)

            for mult in multipliers:
                bl = math.ceil(mult * h / stride)
                if bl <= len(scores[learned]):
                    for ctrl in ("phase_coarse", "phase", "flat_paired"):
                        sm = _paired_bootstrap_single(
                            scores[learned][:, 2], scores[ctrl][:, 2], bl,
                            n_boot=n_boot, seed=seed, confidence=0.95,
                        )
                        _add_unc(key, meta["evidence_role"], learned, ctrl, mult, sm)

        h1_cells.append(
            {
                "dataset": ds,
                "horizon": int(h),
                "model": mdl,
                "evidence_role": meta["evidence_role"],
                "profile_corr": float(prof_r) if prof_r is not None else None,
                "high_r": bool(high_r),
                "phase_coarse_vs_flat_paired": cf_stats,
                "learned_pairs": pair_records,
            }
        )

    def _summarize_h1_group(pairs: list[dict[str, Any]]) -> dict[str, Any]:
        n_total = len(pairs)
        if n_total == 0:
            return {"n_pairs": 0, "outcome_a_rate": None, "coarse_point_win_rate": None, "coarse_strict_ci_win_rate": None}
        n_oa = sum(int(p["outcome_a_vs_coarse"]) for p in pairs)
        n_pw = sum(int(p["coarse_point_win"]) for p in pairs)
        n_sw = sum(int(p["coarse_strict_ci_win"]) for p in pairs)
        return {
            "n_pairs": n_total,
            "n_outcome_a": n_oa,
            "outcome_a_rate": float(n_oa / n_total),
            "n_coarse_point_win": n_pw,
            "coarse_point_win_rate": float(n_pw / n_total),
            "n_coarse_strict_ci_win": n_sw,
            "coarse_strict_ci_win_rate": float(n_sw / n_total),
        }

    high_summary = _summarize_h1_group(h1_pairs_high_r)
    low_summary = _summarize_h1_group(h1_pairs_low_r)
    h1a_confirmed = (
        high_summary["n_pairs"] > 0
        and high_summary["outcome_a_rate"] == 1.0
        and high_summary["coarse_point_win_rate"] >= 0.80
    )
    if len(h1_pairs_low_r) == 0:
        h1b_status = "not_triggered_all_cells_high_r"
    else:
        mean_high = float(np.mean(h1_coarse_vs_flat_high)) if h1_coarse_vs_flat_high else float("nan")
        mean_low = float(np.mean(h1_coarse_vs_flat_low))
        h1b_ok = (mean_low > mean_high) and (low_summary["coarse_strict_ci_win_rate"] < 0.50)
        h1b_status = "confirmed" if h1b_ok else "refuted"

    h1_verdict = {
        "threshold": PROF_R_THRESHOLD,
        "n_prospective_cells": len(prospective_keys),
        "n_high_r_cells": sum(1 for c in h1_cells if c["high_r"]),
        "n_low_r_cells": sum(1 for c in h1_cells if not c["high_r"]),
        "high_r_summary": high_summary,
        "low_r_summary": low_summary,
        "traffic_independent_summary": _summarize_h1_group(
            [p for p in h1_pairs_high_r + h1_pairs_low_r if p["evidence_role"] == "prospective_independent"]
        ),
        "ettm_period96_summary": _summarize_h1_group(
            [p for p in h1_pairs_high_r + h1_pairs_low_r if p["evidence_role"] == "prospective_period96"]
        ),
        "h1a_status": "confirmed" if h1a_confirmed else ("not_triggered" if high_summary["n_pairs"] == 0 else "refuted"),
        "h1b_status": h1b_status,
        "cells": h1_cells,
    }

    # ------------------------------------------------------------------
    # H2: Prospective Multi-Family Confounding on Independent traffic H=96
    # ------------------------------------------------------------------
    h2_specs = [
        ("H2.1_hopcpt_dlinear", ("traffic", 96, "dlinear"), "hopcpt"),
        ("H2.2_rescp_dlinear", ("traffic", 96, "dlinear"), "rescp"),
        ("H2.3_state_cissn", ("traffic", 96, "cissn"), "state"),
    ]
    h2_families: dict[str, Any] = {}
    global_diffs: list[np.ndarray] = []
    global_refs: list[float] = []
    global_labels: list[str] = []
    h2_block_len: Optional[int] = None

    for fam_name, key, learned in h2_specs:
        if key not in cell_scores or learned not in cell_scores[key]:
            continue
        scores = cell_scores[key]
        meta = cell_meta[key]
        bl = math.ceil(key[1] / int(meta["stride"]))
        h2_block_len = bl
        w_m = scores[learned][:, 2]
        w_c = scores["phase_coarse"][:, 2]
        w_p = scores["phase"][:, 2]
        w_fs = scores["flat_scaled"][:, 2]
        w_fp = scores["flat_paired"][:, 2]

        # 2-control Holm step-down (97.5% -> 95.0%)
        pair_holm = holm_step_down(
            np.column_stack((w_m - w_c, w_m - w_p)),
            np.array([w_c.mean(), w_p.mean()], dtype=np.float64),
            bl,
            n_boot=n_boot,
            seed=seed,
            fwer=0.05,
            labels=[f"{learned}_minus_phase_coarse", f"{learned}_minus_phase"],
        )
        vs_fs = _paired_bootstrap_single(w_m, w_fs, bl, n_boot=n_boot, seed=seed, confidence=0.95)
        vs_fp = _paired_bootstrap_single(w_m, w_fp, bl, n_boot=n_boot, seed=seed, confidence=0.95)
        cov_m = float(scores[learned][:, 0].mean())
        cov_diff_min = min(
            cov_m - float(scores["phase_coarse"][:, 0].mean()),
            cov_m - float(scores["phase"][:, 0].mean()),
            cov_m - float(scores["flat_scaled"][:, 0].mean()),
        )
        outcome_holm = classify_learned_outcome(
            pair_holm[0], pair_holm[1],
            {"rel_ci95_low": vs_fs["rel_ci_low"], "rel_ci95_high": vs_fs["rel_ci_high"]},
            cov_diff_min,
            use_assigned_ci=True,
        )
        if outcome_holm == "Outcome_A_strong_clock_wins":
            verdict_str = "confounding_confirmed_strong_clock_wins"
        elif outcome_holm == "Outcome_A_weak_not_separated":
            verdict_str = "confounding_confirmed_weak_not_separated"
        elif outcome_holm.startswith("Outcome_B"):
            verdict_str = "confounding_refuted_outcome_b"
        else:
            verdict_str = "outcome_c_global_scale_sufficient"

        h2_families[fam_name] = {
            "cell": list(key),
            "learned_method": learned,
            "vs_phase_coarse_holm": pair_holm[0],
            "vs_phase_holm": pair_holm[1],
            "vs_flat_scaled_95": vs_fs,
            "vs_flat_paired_95": vs_fp,
            "outcome_holm": outcome_holm,
            "verdict": verdict_str,
        }
        _add_unc(key, meta["evidence_role"], learned, "phase_coarse", 1, pair_holm[0], kind="h2_holm_pair")
        _add_unc(key, meta["evidence_role"], learned, "phase", 1, pair_holm[1], kind="h2_holm_pair")
        global_diffs.append(w_m - w_c)
        global_refs.append(float(w_c.mean()))
        global_labels.append(fam_name)

    h2_global_holm = (
        holm_step_down(
            np.column_stack(global_diffs),
            np.asarray(global_refs, dtype=np.float64),
            h2_block_len,
            n_boot=n_boot,
            seed=seed,
            fwer=0.05,
            labels=global_labels,
        )
        if global_diffs and h2_block_len is not None
        else []
    )
    h2_verdict = {
        "scope": "traffic_h96_independent_only",
        "families": h2_families,
        "global_3family_holm_vs_phase_coarse": h2_global_holm,
    }

    # ------------------------------------------------------------------
    # H3: Constructive Validation (Phase full, CalSelect, Phase-ACI)
    # ------------------------------------------------------------------
    def _eval_h3_cell(key: tuple[str, int, str]) -> dict[str, Any]:
        scores = cell_scores[key]
        meta = cell_meta[key]
        bl = math.ceil(key[1] / int(meta["stride"]))

        # 3-family Holm on primary H3 endpoints:
        # (1) phase_full - phase, (2) calselect - flat_paired, (3) phase_aci - aci
        prim_pairs = [
            ("H3.1_phase_full_minus_phase", "phase_full", "phase"),
            ("H3.2_calselect_minus_flat_paired", "calselect", "flat_paired"),
            ("H3.3_phase_aci_minus_aci", "phase_aci", "aci"),
        ]
        prim_diffs = [scores[a][:, 2] - scores[b][:, 2] for _, a, b in prim_pairs]
        prim_refs = [float(scores[b][:, 2].mean()) for _, _, b in prim_pairs]
        prim_holm = holm_step_down(
            np.column_stack(prim_diffs),
            np.asarray(prim_refs, dtype=np.float64),
            bl,
            n_boot=n_boot,
            seed=seed,
            fwer=0.05,
            labels=[lbl for lbl, _, _ in prim_pairs],
        )
        for item, (_, a, b) in zip(prim_holm, prim_pairs):
            _add_unc(key, meta["evidence_role"], a, b, 1, item, kind="h3_holm_primary")

        # Paired Corollary-1 check (2-test Holm: phase_full - phase & phase_coarse_full - phase_coarse)
        cor1_holm = holm_step_down(
            np.column_stack(
                (
                    scores["phase_full"][:, 2] - scores["phase"][:, 2],
                    scores["phase_coarse_full"][:, 2] - scores["phase_coarse"][:, 2],
                )
            ),
            np.array(
                [float(scores["phase"][:, 2].mean()), float(scores["phase_coarse"][:, 2].mean())],
                dtype=np.float64,
            ),
            bl,
            n_boot=n_boot,
            seed=seed,
            fwer=0.05,
            labels=["phase_full_minus_phase", "phase_coarse_full_minus_phase_coarse"],
        )
        _add_unc(
            key, meta["evidence_role"], "phase_coarse_full", "phase_coarse", 1,
            cor1_holm[1], kind="h3_holm_cor1",
        )

        # Paired Phase-ACI vs Phase check: Winkler + absolute coverage error
        paci_vs_phase_w = _paired_bootstrap_single(
            scores["phase_aci"][:, 2], scores["phase"][:, 2], bl,
            n_boot=n_boot, seed=seed, confidence=0.95,
        )
        paci_vs_phase_cov = coverage_error_bootstrap(
            scores["phase_aci"][:, 0], scores["phase"][:, 0], nominal, bl,
            n_boot=n_boot, seed=seed, confidence=0.95,
        )
        _add_unc(key, meta["evidence_role"], "phase_aci", "phase", 1, paci_vs_phase_w, kind="h3_paci_vs_phase")

        # Secondary descriptive constructive checks (Proposition 2: phase_norm_revin, phase_norm_state)
        sec_checks: dict[str, Any] = {}
        if "phase_norm_revin" in scores:
            sec_checks["phase_norm_revin_minus_phase_coarse"] = _paired_bootstrap_single(
                scores["phase_norm_revin"][:, 2], scores["phase_coarse"][:, 2], bl,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )
        if "phase_norm_state" in scores and "phase_coarse_state" in scores:
            sec_checks["phase_norm_state_minus_phase_coarse_state"] = _paired_bootstrap_single(
                scores["phase_norm_state"][:, 2], scores["phase_coarse_state"][:, 2], bl,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )
            sec_checks["phase_norm_state_minus_phase_coarse"] = _paired_bootstrap_single(
                scores["phase_norm_state"][:, 2], scores["phase_coarse"][:, 2], bl,
                n_boot=n_boot, seed=seed, confidence=0.95,
            )

        # Multiplier sensitivity (m in {1, 2, 4}) for primary H3 pairs
        for mult in multipliers:
            bl_m = math.ceil(mult * key[1] / int(meta["stride"]))
            if bl_m <= len(scores["phase"]):
                for _, a, b in prim_pairs:
                    sm = _paired_bootstrap_single(
                        scores[a][:, 2], scores[b][:, 2], bl_m,
                        n_boot=n_boot, seed=seed, confidence=0.95,
                    )
                    _add_unc(key, meta["evidence_role"], a, b, mult, sm)

        return {
            "cell": list(key),
            "evidence_role": meta["evidence_role"],
            "calselect_choices": meta.get("calselect_choices", []),
            "primary_3family_holm": prim_holm,
            "corollary1_2test_holm": cor1_holm,
            "phase_aci_vs_phase_winkler_95": paci_vs_phase_w,
            "phase_aci_vs_phase_cov_err_95": paci_vs_phase_cov,
            "secondary_phase_norm": sec_checks,
            "verdicts": {
                "h3_1_phase_full_improves": bool(prim_holm[0]["assigned_ci_high"] < 0.0),
                "h3_1_phase_full_no_degradation": bool(prim_holm[0]["rel_ci95_low"] <= 0.0),
                "h3_2_calselect_beats_flat_paired": bool(prim_holm[1]["assigned_ci_high"] < 0.0),
                "h3_3_phase_aci_beats_aci": bool(prim_holm[2]["assigned_ci_high"] < 0.0),
                "h3_3_phase_aci_lowers_cov_err_vs_phase": bool(paci_vs_phase_cov["ci_high"] < 0.0),
            },
        }

    h3_traffic = {
        f"{k[0]}_h{k[1]}_{k[2]}": _eval_h3_cell(k)
        for k in prospective_keys
        if cell_meta[k]["evidence_role"] == "prospective_independent"
    }
    h3_ettm = {
        f"{k[0]}_h{k[1]}_{k[2]}": _eval_h3_cell(k)
        for k in prospective_keys
        if cell_meta[k]["evidence_role"] == "prospective_period96"
    }
    h3_verdict = {
        "traffic_independent_primary": h3_traffic,
        "ettm_period96_replication": h3_ettm,
    }

    # ------------------------------------------------------------------
    # Descriptive Non-Prospective ECL (strictly excluded from H1-H3)
    # ------------------------------------------------------------------
    descriptive_ecl: dict[str, Any] = {}
    for key in descriptive_keys:
        scores = cell_scores[key]
        meta = cell_meta[key]
        bl = math.ceil(key[1] / int(meta["stride"]))
        comparisons = {}
        for a, b in (
            ("hopcpt", "phase_coarse"),
            ("hopcpt", "phase"),
            ("hopcpt", "flat_paired"),
            ("rescp", "phase_coarse"),
            ("rescp", "phase"),
            ("rescp", "flat_paired"),
            ("revin_scaled", "phase_scaled"),
            ("phase_full", "phase"),
            ("phase_coarse_full", "phase_coarse"),
            ("calselect", "flat_paired"),
            ("phase_aci", "aci"),
            ("phase_aci", "phase"),
        ):
            if a in scores and b in scores:
                st = _paired_bootstrap_single(
                    scores[a][:, 2], scores[b][:, 2], bl, n_boot=n_boot, seed=seed, confidence=0.95
                )
                comparisons[f"{a}_minus_{b}"] = st
                _add_unc(key, meta["evidence_role"], a, b, 1, st, kind="descriptive_ecl")
        descriptive_ecl[f"{key[0]}_h{key[1]}_{key[2]}"] = {
            "evidence_role": "descriptive_non_prospective",
            "profile_corr": meta["profile_corr"],
            "calselect_choices": meta.get("calselect_choices", []),
            "comparisons_95": comparisons,
            "phase_aci_vs_phase_cov_err_95": coverage_error_bootstrap(
                scores["phase_aci"][:, 0], scores["phase"][:, 0], nominal, bl,
                n_boot=n_boot, seed=seed, confidence=0.95,
            ) if "phase_aci" in scores and "phase" in scores else None,
        }

    verdict = {
        "primary_alpha": float(alpha),
        "bootstrap": {"n_boot": int(n_boot), "seed": int(seed), "multipliers": list(multipliers)},
        "H1_prof_r_rule": h1_verdict,
        "H2_traffic_confounding": h2_verdict,
        "H3_constructive_methods": h3_verdict,
        "descriptive_non_prospective": descriptive_ecl,
    }
    return verdict, uncertainty_rows


# ---------------------------------------------------------------------------
# End-to-End Orchestration
# ---------------------------------------------------------------------------

def run_single_seed(
    spec: RunCellSpec,
    seed: int,
    output_root: Path,
    device: torch.device,
    *,
    alphas: tuple[float, ...] = ALPHAS,
    aci_gamma: float = ACI_GAMMA,
    train_epochs: int = 20,
    patience: int = 5,
    batch_size: int = 128,
    seq_len: int = 96,
    label_len: int = 48,
    root_path: Optional[str] = None,
    data_path: Optional[str] = None,
    enc_in: Optional[int] = None,
    c_out: Optional[int] = None,
    freq: Optional[str] = None,
    force: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train one (dataset, horizon, model, seed) run, verify structural validity, and score all calibrators."""
    rid = run_id_for(spec, seed)
    run_dir = output_root / "runs" / rid
    score_dir = output_root / "scores" / rid
    ckpt_dir = output_root / "checkpoints" / rid
    done_marker = run_dir / "run_summary.json"

    if done_marker.is_file() and not force:
        cached = json.loads(done_marker.read_text(encoding="utf-8"))
        if cached.get("structural_passed"):
            print(f"[resume] skipping completed {rid}")
            return cached["rows"], cached["diagnostic"]

    run_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    args = build_run_args(
        spec.dataset,
        spec.horizon,
        spec.model,
        seed,
        train_epochs=train_epochs,
        patience=patience,
        batch_size=batch_size,
        seq_len=seq_len,
        label_len=label_len,
        root_path=root_path,
        data_path=data_path,
        enc_in=enc_in,
        c_out=c_out,
        freq=freq,
        require_gpu=(device.type == "cuda"),
    )
    ds_spec = get_dataset_spec(spec.dataset)
    period = int(ds_spec["seasonal_period"])

    train_ds, train_loader_raw = get_data_loader(args, "train")
    val_ds, val_loader_raw = get_data_loader(args, "val")
    cal_ds, cal_loader_raw = get_data_loader(args, "cal")
    test_ds, _ = get_data_loader(args, "test")

    test_origins = np.arange(0, len(test_ds), spec.stride, dtype=np.int64)
    test_subset = Subset(test_ds, test_origins.tolist())
    test_loader_raw = DataLoader(
        test_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    train_loader = make_gpu_window_loader(train_ds, train_loader_raw, device)
    val_loader = make_gpu_window_loader(val_ds, val_loader_raw, device)
    cal_loader = make_gpu_window_loader(cal_ds, cal_loader_raw, device)
    test_loader = make_gpu_window_loader(test_ds, test_loader_raw, device)

    cal_origins = np.arange(len(cal_ds), dtype=np.int64)
    cal_phases = first_target_phases(cal_ds, vars(args), "cal", cal_origins, period)
    test_phases = first_target_phases(test_ds, vars(args), "test", test_origins, period)

    # Train with structural_passed enforcement and single retry per prespecification.
    sanity: dict[str, Any] = {"structural_passed": False}
    cal_ext: dict[str, np.ndarray] = {}
    test_ext: dict[str, np.ndarray] = {}
    history: list[dict[str, Any]] = []
    train_seconds = 0.0
    attempts = 0

    for attempt in (1, 2):
        attempts = attempt
        set_random_seed(seed, strict=True)
        attempt_ckpt = ckpt_dir if attempt == 1 else ckpt_dir / "retry2"
        if spec.model == "cissn":
            enc, head, revin, history, train_seconds = _train_cissn(
                args, period, train_loader, val_loader, attempt_ckpt, device
            )
            modules: dict[str, nn.Module] = {"encoder": enc, "head": head, "revin": revin}
        else:
            mdl, revin, history, train_seconds = _train_dlinear_or_patchtst(
                args, train_loader, val_loader, attempt_ckpt, device
            )
            modules = {"model": mdl, "revin": revin}

        cal_ext = _extract_split_arrays(
            spec.model, modules, cal_loader, device, args.pred_len, args.features, store_pred_true=False
        )
        test_ext = _extract_split_arrays(
            spec.model, modules, test_loader, device, args.pred_len, args.features, store_pred_true=True
        )
        sanity = check_forecast_sanity(
            preds=test_ext["pred"],
            trues=test_ext["true"],
            history=history,
            y_train=train_ds.data_y,
            seasonal_period=period,
            horizon=args.pred_len,
            total_epochs=args.train_epochs,
        )
        del modules
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if sanity["structural_passed"]:
            break

    _write_json(run_dir / "history.json", history)
    _write_json(run_dir / "sanity.json", sanity)

    if not sanity["structural_passed"]:
        diag = {
            "run_id": rid,
            "dataset": spec.dataset,
            "horizon": int(spec.horizon),
            "model": spec.model,
            "seed": int(seed),
            "evidence_role": spec.evidence_role,
            "structural_passed": False,
            "attempts": attempts,
            "excluded_structural": True,
        }
        _write_json(done_marker, {"structural_passed": False, "rows": [], "diagnostic": diag})
        return [], diag

    np.save(score_dir / "test_origins.npy", test_origins)
    np.save(score_dir / "test_phases.npy", test_phases)
    np.save(score_dir / "test_true_checksum.npy", np.array([float(test_ext["true"].sum(dtype=np.float64))]))

    conditioning, paired, _ = calibration_selection(len(cal_ext["residuals"]), stride=1)
    cal_diag = calendar_diagnostic(
        cal_ext["residuals"], cal_phases, conditioning, paired, period, groups=5, seed=0
    )
    _write_json(run_dir / "calendar_diagnostic.json", cal_diag)

    test_pred = test_ext["pred"]
    test_true = test_ext["true"]
    test_res = test_ext["residuals"]
    mae_val = float(np.sum(test_res, dtype=np.float64) / test_res.size)
    mse_val = float(mean_squared_error(test_true, test_pred))

    rows: list[dict[str, Any]] = []
    state_diag_extra: dict[str, Any] = {}

    widths_by_alpha, primary_meta = score_run_all_alphas(
        model_name=spec.model,
        alphas=alphas,
        period=period,
        n_clusters=5,
        seed=seed,
        aci_gamma=aci_gamma,
        horizon=args.pred_len,
        cal_x=cal_ext["x"],
        cal_revin_stats=cal_ext["revin_stats"],
        cal_residuals=cal_ext["residuals"],
        cal_phases=cal_phases,
        cal_states=cal_ext.get("states"),
        test_x=test_ext["x"],
        test_revin_stats=test_ext["revin_stats"],
        test_residuals=test_res,
        test_phases=test_phases,
        test_origins=test_origins,
        test_states=test_ext.get("states"),
        use_gpu=(device.type == "cuda"),
        gpu_device=device if device.type == "cuda" else None,
    )

    if "test_state_labels" in primary_meta:
        cluster_source = "cissn_state" if spec.model == "cissn" else "patchtst_kmeans"
        lbls = np.asarray(primary_meta["test_state_labels"])
    else:
        cluster_source = "revin_kmeans"
        lbls = np.asarray(primary_meta["test_revin_labels"])

    state_diag_extra = compute_within_step_diagnostics(
        cal_ext["residuals"][paired],
        test_res,
        test_phases,
        lbls,
        period,
        n_groups=5,
        cluster_source=cluster_source,
    )
    _write_json(run_dir / "within_step_diagnostics.json", state_diag_extra)

    if "aci_diagnostics_primary" in primary_meta:
        _write_json(run_dir / f"aci_diagnostics_alpha{PRIMARY_ALPHA}.json", primary_meta["aci_diagnostics_primary"])
    aci_sens_rows: list[dict[str, Any]] = []
    for rec in primary_meta.get("aci_sensitivity", []):
        aci_sens_rows.append(
            {
                "run_id": rid,
                "dataset": spec.dataset,
                "horizon": int(spec.horizon),
                "model": spec.model,
                "seed": int(seed),
                "evidence_role": spec.evidence_role,
                "stride": int(spec.stride),
                **rec,
            }
        )
    _write_json(run_dir / "aci_sensitivity.json", aci_sens_rows)

    expected_methods = methods_for_model(spec.model)
    for alpha in alphas:
        a = float(alpha)
        widths_map = widths_by_alpha[a]
        missing = [m for m in expected_methods if m not in widths_map]
        if missing:
            raise RuntimeError(f"Missing scored methods for {rid} alpha={a}: {missing}")

        for method in expected_methods:
            w = np.broadcast_to(widths_map[method], test_pred.shape)
            sv = check_structural_validity(test_pred, test_true, test_pred - w, test_pred + w)
            if not sv["passed"]:
                raise RuntimeError(f"Method {method} failed structural validity on {rid}: {sv['failures']}")
            per_origin, per_horizon = score_bounds(test_pred, test_true, w, a)
            np.save(score_dir / f"{method}_alpha{a}.npy", per_origin)
            np.save(score_dir / f"{method}_alpha{a}_horizon.npy", per_horizon)
            cov_m, width_m, wink_m = map(float, per_origin.mean(axis=0))
            n_cal_used = (
                primary_meta["n_cal_total"]
                if method in ("flat_full", "phase_full", "phase_coarse_full", "calselect")
                else primary_meta["n_q"]
            )
            rows.append(
                {
                    "run_id": rid,
                    "dataset": spec.dataset,
                    "horizon": int(spec.horizon),
                    "model": spec.model,
                    "seed": int(seed),
                    "alpha": a,
                    "method": method,
                    "evidence_role": spec.evidence_role,
                    "stride": int(spec.stride),
                    "n_origins": int(len(test_pred)),
                    "n_calibration": int(n_cal_used),
                    "nominal_coverage": float(1.0 - a),
                    "coverage": cov_m,
                    "absolute_coverage_error": float(abs(cov_m - (1.0 - a))),
                    "width": width_m,
                    "winkler": wink_m,
                    "miss": float(wink_m - width_m),
                    "mae": mae_val,
                    "mse": mse_val,
                    "aci_capped_cells": int(primary_meta.get("aci_capped", {}).get(a, {}).get(method, 0)),
                    "structural_passed": True,
                }
            )

    diag = {
        "run_id": rid,
        "dataset": spec.dataset,
        "horizon": int(spec.horizon),
        "model": spec.model,
        "seed": int(seed),
        "evidence_role": spec.evidence_role,
        "stride": int(spec.stride),
        "n_origins": int(len(test_pred)),
        "effective_blocks": float(len(test_pred) / math.ceil(spec.horizon / spec.stride)),
        "structural_passed": True,
        "attempts": attempts,
        "quality_flag_count": len(sanity.get("warnings", [])),
        "epochs_run": len(history),
        "best_val_loss": float(min(h["vali_loss"] for h in history)),
        "train_seconds": float(train_seconds),
        "mae": mae_val,
        "mse": mse_val,
        "calendar_status": cal_diag.get("status"),
        "profile_correlation": cal_diag.get("profile_correlation"),
        "equal_arc_share": cal_diag.get("equal_arc_share"),
        "kmeans_share": cal_diag.get("kmeans_share"),
        "random_group_reference": cal_diag.get("random_group_reference"),
        "calselect_choice": primary_meta.get("calselect_choice"),
        "hopcpt_beta": primary_meta.get("hopcpt_beta"),
        "rescp_beta": primary_meta.get("rescp_beta"),
        "flat_scale": primary_meta.get("flat_scale"),
        "aci_level_min": primary_meta.get("aci_diagnostics_primary", {}).get("aci_clipped", {}).get("level_min"),
        "aci_level_max": primary_meta.get("aci_diagnostics_primary", {}).get("aci_clipped", {}).get("level_max"),
        "aci_n_clipped_low": primary_meta.get("aci_diagnostics_primary", {}).get("aci_clipped", {}).get("n_clipped_low"),
        "aci_n_clipped_high": primary_meta.get("aci_diagnostics_primary", {}).get("aci_clipped", {}).get("n_clipped_high"),
        "phase_aci_level_min": primary_meta.get("aci_diagnostics_primary", {}).get("phase_aci_clipped", {}).get("level_min"),
        "phase_aci_level_max": primary_meta.get("aci_diagnostics_primary", {}).get("phase_aci_clipped", {}).get("level_max"),
        "phase_aci_n_clipped_low": primary_meta.get("aci_diagnostics_primary", {}).get("phase_aci_clipped", {}).get("n_clipped_low"),
        "phase_aci_n_clipped_high": primary_meta.get("aci_diagnostics_primary", {}).get("phase_aci_clipped", {}).get("n_clipped_high"),
        **state_diag_extra,
    }
    _write_json(
        done_marker,
        {"structural_passed": True, "rows": rows, "diagnostic": diag, "aci_sensitivity": aci_sens_rows},
    )

    del cal_ext, test_ext
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[done] {rid} | epochs={len(history)} | {train_seconds:.1f}s | "
        f"mse={mse_val:.4f} | prof_r={cal_diag.get('profile_correlation')}",
        flush=True,
    )
    return rows, diag


def aggregate_and_write_outputs(
    all_rows: list[dict[str, Any]],
    all_diags: list[dict[str, Any]],
    output_root: Path,
    specs: tuple[RunCellSpec, ...],
    *,
    n_boot: int = BOOTSTRAP_N_BOOT,
    boot_seed: int = BOOTSTRAP_SEED,
    multipliers: tuple[int, ...] = BOOTSTRAP_MULTIPLIERS,
) -> dict[str, Any]:
    """Aggregate runs into summary.csv, runs.csv, diagnostics.csv, uncertainty.csv, prospective_verdict.json."""
    runs_df = pd.DataFrame(all_rows)
    diags_df = pd.DataFrame(all_diags)
    runs_df.to_csv(output_root / "runs.csv", index=False)
    diags_df.to_csv(output_root / "diagnostics.csv", index=False)

    # Aggregate per-run ACI sensitivity records (clipped vs unclipped across eta grid).
    aci_sens_all: list[dict[str, Any]] = []
    for p in sorted((output_root / "runs").glob("*/aci_sensitivity.json")):
        aci_sens_all.extend(json.loads(p.read_text(encoding="utf-8")))
    if aci_sens_all:
        pd.DataFrame(aci_sens_all).to_csv(output_root / "aci_sensitivity.csv", index=False)

    if runs_df.empty:
        return {}

    summary_rows: list[dict[str, Any]] = []
    cell_scores_primary: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    cell_meta_primary: dict[tuple[str, int, str], dict[str, Any]] = {}

    spec_by_key = {(s.dataset, s.horizon, s.model): s for s in specs}

    for (ds, h, mdl, alpha), grp in runs_df.groupby(["dataset", "horizon", "model", "alpha"]):
        key = (str(ds), int(h), str(mdl))
        spec = spec_by_key[key]
        run_ids = sorted(grp["run_id"].unique())
        origins_list = [np.load(output_root / "scores" / r / "test_origins.npy") for r in run_ids]
        phases_list = [np.load(output_root / "scores" / r / "test_phases.npy") for r in run_ids]
        chk_list = [np.load(output_root / "scores" / r / "test_true_checksum.npy") for r in run_ids]
        for o, p, c in zip(origins_list[1:], phases_list[1:], chk_list[1:]):
            if not (np.array_equal(origins_list[0], o) and np.array_equal(phases_list[0], p)):
                raise ValueError(f"Origin/phase alignment mismatch across seeds in {key}.")
            if not np.allclose(chk_list[0], c, rtol=1e-6, atol=1e-6):
                raise ValueError(f"Target checksum mismatch across seeds in {key}.")

        method_arrays: dict[str, np.ndarray] = {}
        for method in methods_for_model(str(mdl)):
            arrs = [np.load(output_root / "scores" / r / f"{method}_alpha{alpha}.npy") for r in run_ids]
            mean_po = np.mean(arrs, axis=0)
            method_arrays[method] = mean_po
            cov_m, width_m, wink_m = map(float, mean_po.mean(axis=0))
            sub = grp[grp["method"] == method]
            summary_rows.append(
                {
                    "dataset": str(ds),
                    "horizon": int(h),
                    "model": str(mdl),
                    "alpha": float(alpha),
                    "method": method,
                    "evidence_role": spec.evidence_role,
                    "stride": int(spec.stride),
                    "n_seeds": int(len(run_ids)),
                    "n_origins": int(len(origins_list[0])),
                    "effective_blocks": float(len(origins_list[0]) / math.ceil(int(h) / int(spec.stride))),
                    "nominal_coverage": float(1.0 - float(alpha)),
                    "coverage": cov_m,
                    "absolute_coverage_error": float(abs(cov_m - (1.0 - float(alpha)))),
                    "width": width_m,
                    "winkler": wink_m,
                    "miss": float(wink_m - width_m),
                    "mae": float(sub["mae"].mean()),
                    "mse": float(sub["mse"].mean()),
                }
            )

        if math.isclose(float(alpha), PRIMARY_ALPHA, abs_tol=1e-9):
            cell_scores_primary[key] = method_arrays
            d_sub = diags_df[
                (diags_df["dataset"] == str(ds))
                & (diags_df["horizon"] == int(h))
                & (diags_df["model"] == str(mdl))
                & (diags_df["structural_passed"])
            ]
            prof_vals = d_sub["profile_correlation"].dropna().to_numpy(dtype=np.float64)
            cell_meta_primary[key] = {
                "stride": int(spec.stride),
                "evidence_role": spec.evidence_role,
                "profile_corr": float(prof_vals.mean()) if prof_vals.size else None,
                "calselect_choices": d_sub["calselect_choice"].tolist() if "calselect_choice" in d_sub else [],
            }

    pd.DataFrame(summary_rows).to_csv(output_root / "summary.csv", index=False)

    verdict, uncertainty_rows = evaluate_prospective_verdicts(
        cell_scores_primary,
        cell_meta_primary,
        alpha=PRIMARY_ALPHA,
        n_boot=n_boot,
        seed=boot_seed,
        multipliers=multipliers,
    )
    pd.DataFrame(uncertainty_rows).to_csv(output_root / "uncertainty.csv", index=False)
    _write_json(output_root / "prospective_verdict.json", verdict)
    return verdict


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prespec", type=Path, default=PRESPEC_DEFAULT_PATH)
    parser.add_argument("--expected-sha256", type=str, default=LOCKED_PRESPEC_SHA256)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--datasets", nargs="+", default=None, help="Optional subset filter of datasets.")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset filter of models.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--train-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-boot", type=int, default=BOOTSTRAP_N_BOOT)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if cached run_summary.json exists.")
    parser.add_argument("--verify-lock-only", action="store_true", help="Verify prespecification SHA-256 and exit.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    lock_report = verify_prespecification_lock(args.prespec, args.expected_sha256)
    if args.verify_lock_only:
        print(json.dumps(lock_report, indent=2))
        return

    device = select_device(require_gpu=args.require_gpu)
    output_root: Path = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    specs = tuple(
        s for s in DEFAULT_CELL_SPECS
        if (args.datasets is None or s.dataset in args.datasets)
        and (args.models is None or s.model in args.models)
    )
    if not specs:
        raise ValueError("No cells matched the requested filters.")

    # Verify every dataset checksum before running any training or scoring.
    dataset_checks = {
        ds: verify_dataset(ds, strict=True, require_exact_checksum=True)
        for ds in sorted({s.dataset for s in specs})
    }

    protocol = {
        "protocol_name": "cissn-prospective-confirmatory-20261224",
        "prespecification_lock": lock_report,
        "datasets": dataset_checks,
        "environment": environment_snapshot(device),
        "cells": [asdict(s) for s in specs],
        "seeds": list(args.seeds),
        "alphas": list(ALPHAS),
        "primary_alpha": PRIMARY_ALPHA,
        "aci_gamma": ACI_GAMMA,
        "bootstrap": {
            "n_boot": int(args.n_boot),
            "seed": BOOTSTRAP_SEED,
            "multipliers": list(BOOTSTRAP_MULTIPLIERS),
        },
        "training": {
            "train_epochs": int(args.train_epochs),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
        },
    }
    _write_json(output_root / "protocol.json", protocol)

    all_rows: list[dict[str, Any]] = []
    all_diags: list[dict[str, Any]] = []
    t_suite = time.time()

    for spec in specs:
        for seed in args.seeds:
            rows, diag = run_single_seed(
                spec,
                int(seed),
                output_root,
                device,
                alphas=ALPHAS,
                aci_gamma=ACI_GAMMA,
                train_epochs=args.train_epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                force=args.force,
            )
            all_rows.extend(rows)
            all_diags.append(diag)

    verdict = aggregate_and_write_outputs(
        all_rows,
        all_diags,
        output_root,
        specs,
        n_boot=args.n_boot,
        boot_seed=BOOTSTRAP_SEED,
        multipliers=BOOTSTRAP_MULTIPLIERS,
    )
    print(f"[suite complete] total_seconds={time.time() - t_suite:.1f}s | output={output_root}")
    print(
        json.dumps(
            {
                "H1a": verdict.get("H1_prof_r_rule", {}).get("h1a_status"),
                "H1b": verdict.get("H1_prof_r_rule", {}).get("h1b_status"),
                "H2": {
                    k: v["verdict"]
                    for k, v in verdict.get("H2_traffic_confounding", {}).get("families", {}).items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
