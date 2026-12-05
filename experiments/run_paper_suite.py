"""Paired post-hoc conformal comparisons from frozen publication checkpoints.

Run: python -m experiments.run_paper_suite --config experiments/paper_suite.yaml
Missing resources are recorded, never replaced by retraining or fabricated scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Subset

from cissn.baselines.flat_conformal import FlatConformal
from cissn.conformal.aci import adaptive_conformal_quantiles
from cissn.conformal.phase import PhaseConformal, phase_from_timestamps
from cissn.conformal.state_conditional import StateConditionalConformal, split_conformal_q_level
from cissn.data.data_loader import get_data_loader
from cissn.data.registry import get_dataset_spec
from cissn.evaluation.inference import _prefix_block_means
from cissn.evaluation.metrics import mean_squared_error, per_origin_interval_scores
from cissn.utils import select_device
from experiments.run_benchmark import Experiment, environment_snapshot, set_random_seed

SHARED_CACHE_FILES = (
    "cal_origins.npy",
    "cal_phases.npy",
    "cal_states.npy",
    "test_origins.npy",
    "test_phases.npy",
    "test_states.npy",
    "test_true.npy",
)

METRICS = ("coverage", "width", "winkler")
METHODS = ("flat_paired", "flat_full", "phase", "state", "phase_state", "aci",
           "phase_coarse", "phase_coarse_state", "flat_scaled")


def choose_flat_scale(cond_residuals, q, alpha, grid):
    """Minimise conditioning-half Winkler loss, breaking ties toward unit scale."""
    residuals = np.asarray(cond_residuals)
    q = np.asarray(q)
    grid = np.asarray(grid, dtype=float)
    if (residuals.ndim < 1 or residuals.size == 0 or not np.all(np.isfinite(residuals)) or np.any(residuals < 0)
            or not np.all(np.isfinite(q)) or np.any(q < 0) or not 0 < alpha < 1
            or grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid)) or np.any(grid <= 0)):
        raise ValueError("Provide finite non-negative residuals/quantiles and a positive scale grid.")
    q = np.broadcast_to(q, residuals.shape[1:])
    scaled_widths = [scale * q for scale in grid]
    totals = np.zeros(len(grid), dtype=np.float64)
    # Chunk origins on the outer loop so each calibration residual slice is read once.
    for start in range(0, len(residuals), 64):
        chunk = residuals[start:start + 64]
        for idx, widths in enumerate(scaled_widths):
            excess = np.maximum(chunk - widths, 0)
            totals[idx] += float(excess.sum(dtype=np.float64))
    best, best_loss = None, np.inf
    for idx, (scale, widths) in enumerate(zip(grid, scaled_widths)):
        loss = 2 * float(widths.mean()) + 2 / alpha * totals[idx] / residuals.size
        if loss < best_loss or (loss == best_loss and (abs(scale - 1), scale) < (abs(best - 1), best)):
            best, best_loss = float(scale), loss
    return best


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_sha256(path, sha_cache=None):
    resolved = Path(path).resolve()
    if sha_cache is None:
        return sha256(resolved)
    st = resolved.stat()
    key = (resolved, st.st_size, st.st_mtime_ns)
    digest = sha_cache.get(key)
    if digest is None:
        digest = sha256(resolved)
        sha_cache[key] = digest
    return digest


def _group_indices(keys: np.ndarray, n_groups: int) -> list[np.ndarray]:
    counts = np.bincount(keys, minlength=n_groups)
    order = np.argsort(keys, kind="stable")
    return np.split(order, np.cumsum(counts[:-1])) if n_groups > 1 else [order]


def calibration_selection(n, stride):
    if stride < 1:
        raise ValueError("Calibration stride must be positive.")
    selected = np.arange(0, n, stride, dtype=np.int64)
    conditioning, paired = Experiment._split_calibration_indices(selected)
    return conditioning, paired, np.arange(n, dtype=np.int64)


def fit_methods(residuals, states, phases, alpha, n_clusters, seed, stride, period, _context=None):
    """Fit without any test data; full flat includes unthinned calibration.

    Keep the state partition fixed across alpha so the alpha comparison changes
    quantile levels only. Its occupancy rule uses the original alpha=0.1.
    """
    if _context is None:
        conditioning, paired, full = calibration_selection(len(residuals), stride)
        cluster = StateConditionalConformal(alpha=0.1, n_clusters=n_clusters, random_state=seed)
        cluster.fit_partition(states[conditioning])
        cluster.alpha = alpha
        paired_states = states[paired]
        paired_residuals = np.asarray(residuals[paired])
        cond_residuals = residuals[conditioning]
        paired_phases = phases[paired]
        labels = cluster.assign_clusters(paired_states)
        cluster.calibrate(paired_states, paired_residuals, precomputed_labels=labels)
        flat = FlatConformal(alpha)
        flat.fit(paired_residuals)
        full_flat = FlatConformal(alpha)
        full_flat.fit(residuals if stride == 1 else residuals[full])
        phase = PhaseConformal(alpha, period).fit(
            paired_residuals, paired_phases, global_quantile=flat.quantile_
        )
        groups = cluster.kmeans.n_clusters
        cross = PhaseConformal(alpha, period).fit(
            paired_residuals,
            paired_phases,
            labels,
            groups,
            global_quantile=flat.quantile_,
            precomputed_phase_quantiles=phase.phase_quantiles_,
        )
        phase_map = np.arange(period) * groups // period
        coarse_phases = phase_map[paired_phases]
        coarse = PhaseConformal(alpha, groups).fit(
            paired_residuals, coarse_phases, global_quantile=flat.quantile_
        )
        coarse_cross = PhaseConformal(alpha, groups).fit(
            paired_residuals,
            coarse_phases,
            labels,
            groups,
            global_quantile=flat.quantile_,
            precomputed_phase_quantiles=coarse.phase_quantiles_,
        )
        scale = choose_flat_scale(cond_residuals, flat.quantile_, alpha, np.arange(80, 121, 2) / 100)
    else:
        conditioning = _context["conditioning"]
        paired = _context["paired"]
        full = _context["full"]
        base_cluster = _context["base_cluster"]
        cluster = StateConditionalConformal(alpha=alpha, n_clusters=n_clusters, random_state=seed)
        cluster.kmeans = base_cluster.kmeans
        cluster.scaler = base_cluster.scaler
        cluster.partition_fitted = True
        paired_states = _context["paired_states"]
        paired_residuals = _context["paired_residuals"]
        cond_residuals = _context["cond_residuals"]
        paired_phases = _context["paired_phases"]
        labels = _context["paired_labels"]
        cluster.calibrate(paired_states, paired_residuals, precomputed_labels=labels)
        ordered_paired = _context["ordered_paired"]
        n_p = len(paired_residuals)
        q_lv = split_conformal_q_level(n_p, alpha)
        idx_q = min(int(np.ceil((n_p - 1) * q_lv)), n_p - 1)
        flat = FlatConformal(alpha)
        flat.quantile_ = ordered_paired[idx_q]
        flat.calibrated = True
        full_flat = FlatConformal(alpha)
        full_flat.fit(residuals if stride == 1 else residuals[full])
        groups = cluster.kmeans.n_clusters
        phase_groups = _context["phase_groups"]
        cross_groups = _context["cross_groups"]
        phase = PhaseConformal(alpha, period).fit(
            paired_residuals,
            paired_phases,
            global_quantile=flat.quantile_,
            grouped_indices=phase_groups,
            _skip_score_validation=True,
        )
        cross = PhaseConformal(alpha, period).fit(
            paired_residuals,
            paired_phases,
            labels,
            groups,
            global_quantile=flat.quantile_,
            precomputed_phase_quantiles=phase.phase_quantiles_,
            grouped_indices=(phase_groups, cross_groups),
            _skip_score_validation=True,
        )
        phase_map = _context["phase_map"]
        coarse_phases = _context["coarse_phases"]
        coarse_groups = _context["coarse_groups"]
        coarse_cross_groups = _context["coarse_cross_groups"]
        coarse = PhaseConformal(alpha, groups).fit(
            paired_residuals,
            coarse_phases,
            global_quantile=flat.quantile_,
            grouped_indices=coarse_groups,
            _skip_score_validation=True,
        )
        coarse_cross = PhaseConformal(alpha, groups).fit(
            paired_residuals,
            coarse_phases,
            labels,
            groups,
            global_quantile=flat.quantile_,
            precomputed_phase_quantiles=coarse.phase_quantiles_,
            grouped_indices=(coarse_groups, coarse_cross_groups),
            _skip_score_validation=True,
        )
        scale = choose_flat_scale(cond_residuals, flat.quantile_, alpha, np.arange(80, 121, 2) / 100)
    return {"cluster": cluster, "flat_paired": flat, "flat_full": full_flat, "phase": phase, "phase_state": cross,
            "phase_coarse": coarse, "phase_coarse_state": coarse_cross, "phase_map": phase_map,
            "flat_scale": scale,
            "conditioning_indices": conditioning, "paired_indices": paired, "full_indices": full}


def method_widths(method, fitted, phases, labels, residuals, errors, origins, horizon, alpha, gamma, *,
                  ordered_paired_residuals=None, aci_clip_alpha=True):
    """Dispatch explicitly so a newly registered method cannot silently become ACI."""
    capped = 0
    if method in ("flat_paired", "flat_full"):
        widths = fitted[method].quantile_
    elif method == "flat_scaled":
        widths = fitted["flat_scale"] * fitted["flat_paired"].quantile_
    elif method == "state":
        cluster = fitted["cluster"]
        table = np.stack([cluster.quantiles[k] for k in range(cluster.kmeans.n_clusters)], axis=0)
        widths = table[labels]
    elif method == "phase":
        widths = fitted[method].half_widths(phases)
    elif method == "phase_state":
        widths = fitted[method].half_widths(phases, labels)
    elif method == "phase_coarse":
        widths = fitted[method].half_widths(fitted["phase_map"][phases])
    elif method == "phase_coarse_state":
        widths = fitted[method].half_widths(fitted["phase_map"][phases], labels)
    elif method == "aci":
        cal_res = ordered_paired_residuals if ordered_paired_residuals is not None else residuals[fitted["paired_indices"]]
        widths, capped = adaptive_conformal_quantiles(
            cal_res, errors, origins, horizon, alpha, gamma,
            ordered_calibration_scores=ordered_paired_residuals,
            clip_alpha=aci_clip_alpha,
        )
    else:
        raise ValueError(f"Unknown interval method: {method}")
    return np.broadcast_to(widths, errors.shape), capped


def calendar_diagnostic(residuals, phases, conditioning, paired, period, groups, seed=0):
    """Compare phase partitions on the later calibration half, without test inputs.

    Profiles average channels but retain horizon steps. Shares are between-phase
    variance explained on the later half; K-means labels use the earlier half.
    Missing phases and zero variance make these quantities unidentified.
    """
    profiles, counts = [], []
    for indices in (conditioning, paired):
        profile = []
        count = np.bincount(phases[indices], minlength=period)
        counts.append(count.tolist())
        if np.any(count == 0):
            return {"status": "missing_calibration_phases", "phase_counts": counts, "period": period}
        for phase in range(period):
            selected = indices[phases[indices] == phase]
            total = np.zeros(residuals.shape[1], dtype=np.float64)
            for start in range(0, len(selected), 64):
                total += residuals[selected[start:start + 64]].sum(axis=(0, 2), dtype=np.float64)
            profile.append(total / (len(selected) * residuals.shape[2]))
        profiles.append(np.asarray(profile))
    early, late = profiles
    total_variance = float(np.square(late - late.mean(axis=0)).sum())
    if total_variance == 0 or period < 2:
        return {"status": "zero_phase_variance", "phase_counts": counts, "period": period}

    def share(labels):
        within = sum(float(np.square(late[labels == k] - late[labels == k].mean(axis=0)).sum())
                     for k in np.unique(labels))
        return 1 - within / total_variance

    arcs = np.arange(period) * groups // period
    learned = KMeans(n_clusters=min(groups, period), n_init=10, random_state=seed).fit_predict(early)
    ranked = np.empty(period, dtype=int)
    ranked[np.argsort(early.mean(axis=1), kind="stable")] = arcs
    # Remove the shared horizon trend; correlation must measure phase structure.
    early_phase, late_phase = early - early.mean(axis=0), late - late.mean(axis=0)
    correlation = (float(np.corrcoef(early_phase.ravel(), late_phase.ravel())[0, 1])
                   if early_phase.std() > 0 and late_phase.std() > 0 else None)
    variations = []
    for profile in profiles:
        means = profile.mean(axis=0)
        variations.append(float(np.mean(np.divide(profile.std(axis=0), means,
                                                 out=np.zeros_like(means), where=means != 0))))
    return {"status": "ok", "period": period, "groups": groups, "phase_counts": counts,
            "phase_variation_per_step": variations, "profile_correlation": correlation,
            "equal_arc_share": share(arcs), "ranked_level_share": share(ranked),
            "kmeans_share": share(learned), "random_group_reference": (min(groups, period) - 1) / (period - 1),
            "early_profile": early.tolist(), "late_profile": late.tolist(),
            "correlation_definition": "flattened_profiles_centred_over_phases_at_each_step",
            "kmeans_phase_labels": learned.tolist(), "role": "calibration_only_descriptive"}


def score_bounds(pred, true, widths, alpha):
    if pred.ndim == 3 and true.shape == pred.shape:
        w_bc = np.broadcast_to(widths, pred.shape)
        t_len, h_len, c_len = pred.shape
        per_origin = np.empty((t_len, 3), dtype=np.float64)
        h_cov = np.zeros(h_len, dtype=np.int64)
        h_w = np.zeros(h_len, dtype=np.float64)
        h_s = np.zeros(h_len, dtype=np.float64)
        inv_alpha2 = 2.0 / alpha
        for start in range(0, t_len, 128):
            stop = min(start + 128, t_len)
            p = pred[start:stop]
            t = true[start:stop]
            w = w_bc[start:stop]
            lo = p - w
            hi = p + w
            width = hi - lo
            cov = (t >= lo) & (t <= hi)
            score = width + inv_alpha2 * (np.maximum(lo - t, 0) + np.maximum(t - hi, 0))
            per_origin[start:stop, 0] = cov.mean(axis=(1, 2))
            per_origin[start:stop, 1] = width.mean(axis=(1, 2))
            per_origin[start:stop, 2] = score.mean(axis=(1, 2))
            h_cov += cov.sum(axis=(0, 2))
            h_w += width.sum(axis=(0, 2), dtype=np.float64)
            h_s += score.sum(axis=(0, 2), dtype=np.float64)
        denom = t_len * c_len
        per_horizon = np.column_stack((h_cov / denom, h_w / denom, h_s / denom))
        return per_origin, per_horizon

    lower, upper = pred - widths, pred + widths
    per_origin = per_origin_interval_scores(lower, upper, true, alpha)
    # Preserve each horizon's cellwise means without storing all intervals.
    per_horizon = np.stack([
        ((true >= lower) & (true <= upper)).mean(axis=(0, 2)),
        (upper - lower).mean(axis=(0, 2)),
        ((upper - lower) + 2 / alpha * (np.maximum(lower - true, 0) + np.maximum(true - upper, 0))).mean(axis=(0, 2)),
    ], axis=1)
    return per_origin, per_horizon


def assert_aligned(left_origins, right_origins, left_targets, right_targets):
    if not np.array_equal(left_origins, right_origins) or not np.array_equal(left_targets, right_targets):
        raise ValueError("Paired forecasts must have identical origins and targets.")


def first_target_phases(dataset, config, flag, origins, period):
    if hasattr(dataset, "_raw_dates"):
        return phase_from_timestamps(dataset._raw_dates[dataset.seq_len + origins], period)
    path = Path(config["root_path"]) / config["data_path"]
    if config["data"] == "solar":
        with path.open("rb") as stream:
            n = sum(1 for _ in stream)
        dates = pd.date_range("2006-01-01", periods=n, freq="10min")
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"]))
    borders, _ = dataset._get_borders(pd.DataFrame(index=np.arange(len(dates))))
    split_index = dataset._resolve_split_index(len(borders))
    positions = borders[split_index] + dataset.seq_len + origins
    return phase_from_timestamps(dates[positions], period)


def inventory(settings):
    runs = []
    for file in sorted(Path(settings["results_root"]).glob("*/config.json")):
        config = json.loads(file.read_text(encoding="utf-8"))
        if (config.get("data") in settings["datasets"] and config.get("pred_len") in settings["horizons"]
                and config.get("seed") in settings["seeds"] and config.get("revin")):
            model = "cissn" if config.get("architecture") == "legacy" else config.get("model")
            if model in settings["models"]:
                runs.append((file.parent, config, model))
    return runs


def prepare_cache(run, config, model, encoder_run, settings, sha_cache=None):
    """Stream predictions/residuals to disk; reuse only matching complete caches."""
    from experiments.run_baseline import build_single_model, load_single_checkpoint, load_revin_checkpoint
    from cissn.models.revin import RevIN

    ckpt_root = Path(settings["checkpoints_root"])
    encoder_dir = ckpt_root / encoder_run.name
    point_dir = ckpt_root / run.name
    encoder_weights = [encoder_dir / "checkpoint.pth", encoder_dir / "checkpoint_head.pth", encoder_dir / "checkpoint_revin.pth"]
    weights = list(encoder_weights)
    if model != "cissn":
        weights += [point_dir / "checkpoint.pth", point_dir / "checkpoint_revin.pth"]
    missing = [str(p) for p in weights if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen weights: " + ", ".join(missing))
    encoder_config = json.loads((encoder_run / "config.json").read_text(encoding="utf-8"))
    for field in ("data", "pred_len", "seq_len", "features", "cal_fraction", "root_path", "data_path"):
        if config[field] != encoder_config[field]:
            raise ValueError(f"Point forecaster and state encoder disagree on {field}.")
    stride = settings["test_strides"][config["data"]]
    inference_batch_size = min(settings["batch_size"], config["batch_size"], encoder_config["batch_size"])
    provenance = {"config": config, "encoder_config": encoder_config, "test_stride": stride,
                  "inference_batch_size": inference_batch_size,
                  "weights_sha256": {str(p): cached_sha256(p, sha_cache) for p in weights},
                  "dataset_sha256": cached_sha256(Path(config["root_path"]) / config["data_path"], sha_cache),
                  "source_sha256": {str(p): cached_sha256(p, sha_cache) for p in (
                      Path(__file__), Path("cissn/data/dataset.py"), Path("experiments/run_benchmark.py"),
                      Path("experiments/run_baseline.py"), *sorted(Path("cissn/models").glob("*.py")))}}
    expected = encoder_config.get("protocol", {}).get("dataset", {}).get("actual_sha256")
    if expected and provenance["dataset_sha256"] != expected:
        raise ValueError("Dataset bytes differ from the frozen encoder run.")
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    cache = Path(settings["output_root"]) / "cache" / run.name
    meta_file = cache / "metadata.json"
    if meta_file.exists() and json.loads(meta_file.read_text(encoding="utf-8"))["fingerprint"] == fingerprint:
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    args = Namespace(**{**encoder_config, "batch_size": inference_batch_size, "num_workers": 0, "no_progress": True,
                        "evidence_role": "descriptive", "require_gpu": False})
    set_random_seed(int(config["seed"]), strict=True)
    period = get_dataset_spec(config["data"])["seasonal_period"]

    encoder_cache = Path(settings["output_root"]) / "cache" / encoder_run.name
    encoder_weight_keys = [str(p) for p in encoder_weights]
    reuse_encoder = False
    if model != "cissn" and encoder_run != run:
        enc_meta_file = encoder_cache / "metadata.json"
        if enc_meta_file.is_file() and all((encoder_cache / name).is_file() for name in SHARED_CACHE_FILES):
            enc_prov = json.loads(enc_meta_file.read_text(encoding="utf-8")).get("provenance", {})
            enc_weights = enc_prov.get("weights_sha256", {})
            reuse_encoder = (
                enc_prov.get("encoder_config") == encoder_config
                and enc_prov.get("test_stride") == stride
                and enc_prov.get("inference_batch_size") == inference_batch_size
                and all(enc_weights.get(k) == provenance["weights_sha256"][k] for k in encoder_weight_keys)
                and enc_prov.get("dataset_sha256") == provenance["dataset_sha256"]
                and enc_prov.get("source_sha256") == provenance["source_sha256"]
            )

    f_dim = -1 if config["features"] == "MS" else 0
    if reuse_encoder:
        device = select_device(require_gpu=False)
        point_args = Namespace(**config)
        point_model = build_single_model(point_args).to(device)
        point_revin = RevIN(config["enc_in"]).to(device) if config.get("revin") else None
        load_single_checkpoint(point_dir, point_model, device)
        load_revin_checkpoint(point_revin, point_dir, device)
        point_model.eval()
        if point_revin is not None:
            point_revin.eval()
        for name in SHARED_CACHE_FILES:
            src, dst = encoder_cache / name, cache / name
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        for flag in ("cal", "test"):
            dataset, _ = get_data_loader(args, flag)
            origins = np.arange(0, len(dataset), 1 if flag == "cal" else stride, dtype=np.int64)
            loader = DataLoader(Subset(dataset, origins.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
            arrays, offset = {}, 0
            with torch.no_grad():
                for x, y, _, _ in loader:
                    point_input = x.to(device, dtype=torch.float32, non_blocking=True)
                    target = y.to(device, dtype=torch.float32, non_blocking=True)[:, -config["pred_len"]:, f_dim:]
                    if point_revin is not None:
                        point_input = point_revin(point_input, "norm")
                    pred = point_model(point_input)
                    if point_revin is not None:
                        pred = point_revin(pred, "denorm")
                    pred = pred[:, -config["pred_len"]:, f_dim:]
                    values = {"residuals": (pred - target).abs().cpu().numpy()}
                    if flag == "test":
                        values["pred"] = pred.cpu().numpy()
                    for name, value in values.items():
                        if name not in arrays:
                            arrays[name] = np.lib.format.open_memmap(
                                cache / f"{flag}_{name}.npy", mode="w+", dtype=value.dtype,
                                shape=(len(origins), *value.shape[1:]),
                            )
                        arrays[name][offset:offset + len(value)] = value
                    offset += len(x)
            for value in arrays.values():
                value.flush()
            if offset != len(origins):
                raise RuntimeError("Prediction cache is incomplete.")
        write_json(meta_file, {"fingerprint": fingerprint, "provenance": provenance, "period": period,
                              "environment": environment_snapshot(device)})
        return cache

    exp = Experiment(args)
    exp._load_checkpoint(encoder_dir)
    exp._set_train_mode(False)
    point_model, point_revin = None, None
    if model != "cissn":
        point_args = Namespace(**config)
        point_model = build_single_model(point_args).to(exp.device)
        point_revin = RevIN(config["enc_in"]).to(exp.device) if config.get("revin") else None
        load_single_checkpoint(point_dir, point_model, exp.device)
        load_revin_checkpoint(point_revin, point_dir, exp.device)
        point_model.eval()
        if point_revin is not None:
            point_revin.eval()
    for flag in ("cal", "test"):
        dataset, _ = exp._get_data(flag)
        origins = np.arange(0, len(dataset), 1 if flag == "cal" else stride, dtype=np.int64)
        loader = DataLoader(Subset(dataset, origins.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
        np.save(cache / f"{flag}_origins.npy", origins)
        np.save(cache / f"{flag}_phases.npy", first_target_phases(dataset, config, flag, origins, period))
        arrays, offset = {}, 0
        with torch.no_grad():
            for x, y, _, _ in loader:
                if point_model is not None:
                    bx = x.to(exp.device, dtype=torch.float32, non_blocking=True)
                    by = y.to(exp.device, dtype=torch.float32, non_blocking=True)
                    enc_in = exp.revin(bx, "norm") if getattr(exp, "revin", None) is not None else bx
                    state = exp.model(enc_in)
                    target = by[:, -config["pred_len"]:, f_dim:]
                    point_input = bx
                    if point_revin is not None:
                        point_input = point_revin(point_input, "norm")
                    pred = point_model(point_input)
                    if point_revin is not None:
                        pred = point_revin(pred, "denorm")
                    pred = pred[:, -config["pred_len"]:, f_dim:]
                else:
                    state, pred, target = exp._forward_and_slice(x, y)
                values = {"states": state.cpu().numpy(), "residuals": (pred - target).abs().cpu().numpy()}
                if flag == "test":
                    values.update(pred=pred.cpu().numpy(), true=target.cpu().numpy())
                for name, value in values.items():
                    if name not in arrays:
                        arrays[name] = np.lib.format.open_memmap(cache / f"{flag}_{name}.npy", mode="w+", dtype=value.dtype,
                                                              shape=(len(origins), *value.shape[1:]))
                    arrays[name][offset:offset + len(value)] = value
                offset += len(x)
        for value in arrays.values():
            value.flush()
        if offset != len(origins):
            raise RuntimeError("Prediction cache is incomplete.")
    write_json(meta_file, {"fingerprint": fingerprint, "provenance": provenance, "period": period,
                          "environment": environment_snapshot(exp.device)})
    return cache


def _conditional_residual_info(clusters: np.ndarray, resid_bins: np.ndarray, strata: np.ndarray) -> dict[str, float]:
    """Empirical conditional mutual information I(C; R | S) / H(R | S) and stratum-weighted AMI."""
    n_tot = len(clusters)
    if n_tot == 0:
        return {"cond_mi": 0.0, "cond_entropy": 0.0, "cond_mi_norm": 0.0, "cond_ami": 0.0}
    cond_mi = 0.0
    cond_h = 0.0
    cond_ami = 0.0
    ami_weight = 0.0
    for s_val in np.unique(strata):
        mask = strata == s_val
        w = float(mask.sum()) / n_tot
        cs = clusters[mask]
        rs = resid_bins[mask]
        _, r_counts = np.unique(rs, return_counts=True)
        pr = r_counts / len(rs)
        h_r = float(-np.sum(pr * np.log(pr)))
        cond_h += w * h_r
        mi_s = 0.0
        for c_val in np.unique(cs):
            mc = cs == c_val
            pc = float(mc.mean())
            for r_val in np.unique(rs):
                pcr = float(np.mean(mc & (rs == r_val)))
                if pcr > 0.0:
                    prv = float(np.mean(rs == r_val))
                    mi_s += pcr * math.log(pcr / (pc * prv))
        cond_mi += w * mi_s
        if len(cs) >= 2 and len(np.unique(cs)) > 1 and len(np.unique(rs)) > 1:
            cond_ami += w * float(adjusted_mutual_info_score(cs, rs))
            ami_weight += w
    return {
        "cond_mi": float(cond_mi),
        "cond_entropy": float(cond_h),
        "cond_mi_norm": float(cond_mi / cond_h) if cond_h > 0.0 else 0.0,
        "cond_ami": float(cond_ami / ami_weight) if ami_weight > 0.0 else 0.0,
    }


def diagnostics(fitted, cal_states, cal_residuals, phases, test_states, test_residuals, test_phases):
    cluster = fitted["cluster"]
    paired = fitted["paired_indices"]
    cal_labels = cluster.assign_clusters(cal_states[paired])
    labels = cluster.assign_clusters(test_states)
    cal_paired = np.asarray(cal_residuals[paired])
    # Legacy origin-mean residual tertiles (averages across all H steps; retained for auditability).
    scale = cal_paired.mean(axis=(1, 2))
    edges = np.quantile(scale, [1 / 3, 2 / 3])
    test_scale = test_residuals.mean(axis=(1, 2))
    origin_mean_resid_nmi = float(normalized_mutual_info_score(labels, np.digitize(test_scale, edges)))

    # Step-aligned residual-regime NMI avoiding multi-day horizon pooling:
    # (1) h = 1 (aligned directly with first-target phase p), and
    # (2) mean across all steps h in {1, ..., H}.
    cal_step = cal_paired.mean(axis=2)          # (n_paired, H)
    test_step = test_residuals.mean(axis=2)     # (n_test, H)
    h1_edges = np.quantile(cal_step[:, 0], [1 / 3, 2 / 3])
    test_h1_bins = np.digitize(test_step[:, 0], h1_edges)
    first_step_resid_nmi = float(normalized_mutual_info_score(labels, test_h1_bins))
    phase_first_step_resid_nmi = float(normalized_mutual_info_score(test_phases, test_h1_bins))
    coarse_test_phases = fitted["phase_map"][test_phases]
    coarse_phase_first_step_resid_nmi = float(normalized_mutual_info_score(coarse_test_phases, test_h1_bins))

    step_nmis = []
    for h in range(cal_step.shape[1]):
        eh = np.quantile(cal_step[:, h], [1 / 3, 2 / 3])
        step_nmis.append(float(normalized_mutual_info_score(labels, np.digitize(test_step[:, h], eh))))
    mean_step_resid_nmi = float(np.mean(step_nmis))

    # Residual-regime information conditioned on phase (coarse 5-group avoids sparse-bin MI bias;
    # exact-phase AMI controls finite-sample chance alignment).
    cond_coarse = _conditional_residual_info(labels, test_h1_bins, coarse_test_phases)
    cond_phase = _conditional_residual_info(labels, test_h1_bins, test_phases)

    table = np.zeros((cluster.kmeans.n_clusters, fitted["phase"].period), dtype=int)
    np.add.at(table, (labels, test_phases), 1)
    groups = []
    for k in range(cluster.kmeans.n_clusters):
        r = test_residuals[labels == k]
        groups.append({"cluster": k, "n_origins": len(r),
                       "residual_quantiles": np.quantile(r, [0.1, 0.5, 0.9]).tolist() if len(r) else [],
                       "horizon_mean_residual": r.mean(axis=(0, 2)).tolist() if len(r) else [],
                       "channel_mean_residual": r.mean(axis=(0, 1)).tolist() if len(r) else []})
    return {"calibration_cluster_counts": np.bincount(cal_labels, minlength=cluster.kmeans.n_clusters).tolist(),
            "test_cluster_counts": np.bincount(labels, minlength=cluster.kmeans.n_clusters).tolist(),
            "cluster_phase_counts": table.tolist(),
            "cluster_phase_nmi": float(normalized_mutual_info_score(labels, test_phases)),
            "cluster_residual_regime_nmi": origin_mean_resid_nmi,
            "origin_mean_resid_nmi": origin_mean_resid_nmi,
            "first_step_resid_nmi": first_step_resid_nmi,
            "mean_step_resid_nmi": mean_step_resid_nmi,
            "phase_first_step_resid_nmi": phase_first_step_resid_nmi,
            "coarse_phase_first_step_resid_nmi": coarse_phase_first_step_resid_nmi,
            "cond_phase_resid_mi_norm": cond_phase["cond_mi_norm"],
            "cond_phase_resid_ami": cond_phase["cond_ami"],
            "cond_coarse_phase_resid_mi_norm": cond_coarse["cond_mi_norm"],
            "cond_coarse_phase_resid_ami": cond_coarse["cond_ami"],
            "residual_regime_edges_from_calibration": edges.tolist(),
            "first_step_residual_edges_from_calibration": h1_edges.tolist(),
            "groups": groups,
            "role": "descriptive_test_diagnostic_not_selection"}


def reproduction_report(saved, new, cells_per_origin):
    """Compare frozen scores across devices, accounting for discrete coverage.

    A float32 interval boundary can move across one target on CPU versus CUDA.
    Coverage therefore has a one-cell absolute tolerance; continuous scores
    retain the original relative tolerance, without an absolute allowance.
    """
    saved, new = np.asarray(saved, dtype=np.float64), np.asarray(new, dtype=np.float64)
    if (saved.shape != new.shape or saved.ndim != 2 or saved.shape[1] != len(METRICS)
            or not len(saved) or cells_per_origin < 1
            or not np.all(np.isfinite(saved)) or not np.all(np.isfinite(new))):
        raise ValueError("Frozen reproduction requires matching finite nonempty score arrays and positive cell count.")
    absolute = np.abs(new - saved)
    denominator = np.maximum(np.abs(saved), 1e-8)
    relative = absolute / denominator
    relative_tolerance = 1e-4
    # Only absorb arithmetic roundoff in the one-cell coverage difference.
    coverage_tolerance = 1 / cells_per_origin + 1e-12
    allowed = relative_tolerance * denominator
    allowed[:, 0] = np.maximum(allowed[:, 0], coverage_tolerance)
    metrics = {
        metric: {"max_absolute_drift": float(absolute[:, column].max()),
                 "max_relative_drift": float(relative[:, column].max()),
                 "passed": bool(np.all(absolute[:, column] <= allowed[:, column]))}
        for column, metric in enumerate(METRICS)
    }
    return {"n_common_origins": len(saved), "max_relative_drift": float(relative.max()),
            "relative_tolerance": relative_tolerance, "coverage_absolute_tolerance": coverage_tolerance,
            "cells_per_origin": int(cells_per_origin), "metrics": metrics,
            "passed": all(result["passed"] for result in metrics.values())}


def score_cache(cache, config, settings, model):
    arrays = {name: np.load(cache / f"{name}.npy", mmap_mode="r") for name in (
        "cal_states", "cal_residuals", "cal_phases", "test_states", "test_pred", "test_true", "test_phases", "test_origins")}
    out = Path(settings["output_root"]) / "scores" / cache.name
    out.mkdir(parents=True, exist_ok=True)
    residuals = arrays["cal_residuals"]
    pred, true = arrays["test_pred"], arrays["test_true"]

    n_clusters = int(config.get("n_clusters", 5))
    seed = int(config["seed"])
    stride = int(config.get("calibration_stride", 1))
    period = get_dataset_spec(config["data"])["seasonal_period"]

    conditioning, paired, full = calibration_selection(len(residuals), stride)
    base_cluster = StateConditionalConformal(alpha=0.1, n_clusters=n_clusters, random_state=seed)
    base_cluster.fit_partition(arrays["cal_states"][conditioning])
    paired_states = np.asarray(arrays["cal_states"][paired])
    paired_labels = base_cluster.assign_clusters(paired_states)
    labels = base_cluster.assign_clusters(arrays["test_states"])
    paired_residuals = np.asarray(residuals[paired])
    if paired_residuals.ndim < 1 or paired_residuals.shape[0] == 0 or not np.all(np.isfinite(paired_residuals)) or np.any(paired_residuals < 0):
        raise ValueError("Residuals must be finite, non-negative, and non-empty.")
    cond_residuals = np.asarray(residuals[conditioning])
    paired_phases = np.asarray(arrays["cal_phases"][paired])
    ordered_paired = np.sort(paired_residuals, axis=0)

    groups = base_cluster.kmeans.n_clusters
    phase_map = np.arange(period) * groups // period
    coarse_phases = phase_map[paired_phases]
    phase_groups = _group_indices(paired_phases, period)
    cross_groups = _group_indices(
        paired_phases.astype(np.int64, copy=False) * groups + paired_labels.astype(np.int64, copy=False),
        period * groups,
    )
    coarse_groups = _group_indices(coarse_phases, groups)
    coarse_cross_groups = _group_indices(
        coarse_phases.astype(np.int64, copy=False) * groups + paired_labels.astype(np.int64, copy=False),
        groups * groups,
    )
    fit_ctx = {
        "conditioning": conditioning,
        "paired": paired,
        "full": full,
        "base_cluster": base_cluster,
        "paired_states": paired_states,
        "paired_residuals": paired_residuals,
        "cond_residuals": cond_residuals,
        "paired_phases": paired_phases,
        "paired_labels": paired_labels,
        "ordered_paired": ordered_paired,
        "phase_map": phase_map,
        "coarse_phases": coarse_phases,
        "phase_groups": phase_groups,
        "cross_groups": cross_groups,
        "coarse_groups": coarse_groups,
        "coarse_cross_groups": coarse_cross_groups,
    }

    test_errors = np.abs(pred - true)
    mae_val = float(test_errors.mean()) if pred.size <= 32_000_000 else float(np.sum(test_errors, dtype=np.float64) / pred.size)
    mse_val = float(np.square(pred - true).mean()) if pred.size <= 32_000_000 else mean_squared_error(true, pred)

    rows = []
    for alpha in settings["alphas"]:
        fitted = fit_methods(
            residuals, arrays["cal_states"], arrays["cal_phases"], alpha,
            n_clusters, seed, stride, period, _context=fit_ctx,
        )
        cluster = fitted["cluster"]
        phase, cross = fitted["phase"], fitted["phase_state"]
        stats = {"phase": phase.stats(), "phase_state": cross.stats(),
                 "phase_coarse": fitted["phase_coarse"].stats(),
                 "phase_coarse_state": fitted["phase_coarse_state"].stats(),
                 "coarse_groups": cluster.kmeans.n_clusters, "phase_to_group": fitted["phase_map"].tolist(),
                 "flat_scale": fitted["flat_scale"],
                 "state_counts": cluster.cluster_sizes_, "state_fallbacks": cluster.cluster_fallbacks_,
                 "conditioning_indices": fitted["conditioning_indices"].tolist(),
                 "paired_indices": fitted["paired_indices"].tolist(), "n_full": len(fitted["full_indices"])}
        if alpha == 0.1:
            write_json(out / "calendar_diagnostic.json", calendar_diagnostic(
                residuals, arrays["cal_phases"], fitted["conditioning_indices"], fitted["paired_indices"],
                phase.period, cluster.kmeans.n_clusters))
            write_json(out / "diagnostics.json", diagnostics(fitted, arrays["cal_states"], residuals, arrays["cal_phases"],
                       arrays["test_states"], test_errors, arrays["test_phases"]))
        write_json(out / f"calibration_alpha{alpha}.json", stats)
        repro_scores = {}
        for method in METHODS:
            if method == "aci":
                cal_res = ordered_paired
                widths, aci_diag = adaptive_conformal_quantiles(
                    cal_res, test_errors, arrays["test_origins"], config["pred_len"],
                    alpha, settings["aci_gamma"], ordered_calibration_scores=ordered_paired,
                    clip_alpha=settings.get("aci_clip_alpha", True), return_diagnostics=True,
                )
                widths = np.broadcast_to(widths, test_errors.shape)
                capped = int(aci_diag["n_capped"])
                write_json(out / f"aci_diagnostics_alpha{alpha}.json", aci_diag)
            else:
                widths, capped = method_widths(
                    method, fitted, arrays["test_phases"], labels, residuals,
                    test_errors, arrays["test_origins"], config["pred_len"],
                    alpha, settings["aci_gamma"], ordered_paired_residuals=ordered_paired,
                    aci_clip_alpha=settings.get("aci_clip_alpha", True),
                )
            per_origin, per_horizon = score_bounds(pred, true, widths, alpha)
            np.save(out / f"{method}_alpha{alpha}.npy", per_origin)
            np.save(out / f"{method}_alpha{alpha}_horizon.npy", per_horizon)
            if alpha == 0.1 and model == "cissn" and method in ("state", "flat_paired"):
                repro_scores[method] = per_origin
            row = {"run": cache.name, "dataset": config["data"], "horizon": config["pred_len"], "model": model,
                   "seed": config["seed"], "alpha": alpha, "method": method, "stride": settings["test_strides"][config["data"]],
                   "n_origins": len(pred), "nominal_coverage": 1 - alpha, "aci_capped_cells": capped,
                   "n_calibration": len(fitted["full_indices"] if method == "flat_full" else fitted["paired_indices"]),
                   "mae": mae_val, "mse": mse_val}
            row.update(zip(METRICS, map(float, per_origin.mean(axis=0))))
            row["absolute_coverage_error"] = abs(row["coverage"] - (1 - alpha))
            rows.append(row)
        # Reproduce the old paired result where the origins match the publication.
        original = Path(settings["results_root"]) / cache.name
        if alpha == 0.1 and model == "cissn":
            original_origins = np.load(original / "test_origin_indices.npy")
            positions = np.searchsorted(arrays["test_origins"], original_origins)
            valid = positions < len(pred)
            valid[valid] &= arrays["test_origins"][positions[valid]] == original_origins[valid]
            for method, filename in (("state", "per_origin_interval_metrics.npy"), ("flat_paired", "per_origin_interval_flat_cp_metrics.npy")):
                if np.any(valid):
                    saved = np.load(original / filename)[valid]
                    new = repro_scores[method][positions[valid]]
                    report = reproduction_report(saved, new, math.prod(pred.shape[1:]))
                    write_json(out / f"reproduction_{method}.json", report)
                    if not report["passed"]:
                        failed = [metric for metric, result in report["metrics"].items() if not result["passed"]]
                        raise ValueError(f"Frozen reload failed to reproduce {cache.name}: {method} "
                                         f"metrics={failed}, drift={report['max_relative_drift']}; "
                                         f"read {out / f'reproduction_{method}.json'}.")
    del paired_residuals, ordered_paired, cond_residuals, test_errors, paired_states, paired_phases, paired_labels
    return rows


def summarize(rows, settings):
    root = Path(settings["output_root"])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    frame.to_csv(root / "runs.csv", index=False)
    summaries, uncertainty, phase_rows = [], [], []
    n_boot = settings["bootstrap"]["n_boot"]
    boot_seed = settings["bootstrap"]["seed"]
    confidence = settings["bootstrap"]["confidence"]
    tail = (1.0 - confidence) / 2.0
    multipliers = settings["bootstrap"]["multipliers"]
    for key, group in frame.groupby(["dataset", "horizon", "model", "alpha"]):
        dataset, horizon, model, alpha = key
        run_names = sorted(group.run.unique())
        origins = [np.load(root / "cache" / name / "test_origins.npy") for name in run_names]
        phases = [np.load(root / "cache" / name / "test_phases.npy") for name in run_names]
        if any(not np.array_equal(origins[0], o) for o in origins[1:]) or any(not np.array_equal(phases[0], p) for p in phases[1:]):
            raise ValueError("Seeds have different forecast origins or phases.")
        reference_targets = np.load(root / "cache" / run_names[0] / "test_true.npy", mmap_mode="r")
        for name, origin in zip(run_names[1:], origins[1:]):
            targets = np.load(root / "cache" / name / "test_true.npy", mmap_mode="r")
            assert_aligned(origins[0], origin, reference_targets, targets)
        values = {method: np.mean([np.load(root / "scores" / name / f"{method}_alpha{alpha}.npy") for name in run_names], axis=0) for method in METHODS}
        base = {"dataset": dataset, "horizon": int(horizon), "model": model, "alpha": float(alpha),
                "n_seeds": len(run_names), "n_origins": len(origins[0])}
        for method, scores in values.items():
            means = scores.mean(axis=0)
            summaries.append({**base, "method": method, **dict(zip(METRICS, means.tolist())),
                              "nominal_coverage": 1 - alpha, "absolute_coverage_error": float(abs(means[0] - (1 - alpha))),
                              "mae": float(group[group.method == method].mae.mean()), "mse": float(group[group.method == method].mse.mean())})
        pairs = [("state", baseline) for baseline in METHODS if baseline != "state"]
        pairs.append(("phase_coarse_state", "phase_coarse"))
        pair_deltas = []
        for method, baseline in pairs:
            delta = values[method] - values[baseline]
            delta = np.column_stack((delta, delta[:, 2] - delta[:, 1]))
            pair_deltas.append(delta)
        n_origins = len(origins[0])
        stride_val = settings["test_strides"][dataset]
        state_winkler = values["state"][:, 2]
        flat_winkler = values["flat_paired"][:, 2]

        boot_bounds_by_mult = {}
        ratio_by_mult = {}
        method_bounds = None
        diff_stack = np.hstack(pair_deltas)  # (n_origins, 40)
        method_stack = np.hstack([values[m] for m in METHODS])  # (n_origins, 27)
        for multiplier in multipliers:
            block = math.ceil(multiplier * horizon / stride_val)
            if block > n_origins:
                continue
            if np.any(flat_winkler <= 0) or not np.all(np.isfinite(state_winkler)) or not np.all(np.isfinite(flat_winkler)):
                raise ValueError("Provide aligned finite one-dimensional scores with positive flat scores.")
            cols = [diff_stack, state_winkler[:, None], flat_winkler[:, None]]
            if multiplier == 1 and method_bounds is None:
                cols.append(method_stack)
            stacked = np.hstack(cols)
            means_boot = _prefix_block_means(stacked, block, n_boot, boot_seed)
            n_diff_cols = diff_stack.shape[1]
            boot_bounds_by_mult[multiplier] = np.quantile(means_boot[:, :n_diff_cols], [tail, 1.0 - tail], axis=0)
            ratios = means_boot[:, n_diff_cols] / means_boot[:, n_diff_cols + 1] - 1.0
            r_lo, r_hi = np.quantile(ratios, [tail, 1.0 - tail])
            ratio_by_mult[multiplier] = {
                "mean": float(state_winkler.mean() / flat_winkler.mean() - 1.0),
                "ci_low": float(r_lo),
                "ci_high": float(r_hi),
                "n_origins": n_origins,
                "block_len": int(block),
                "n_boot": int(n_boot),
                "seed": int(boot_seed),
                "confidence": float(confidence),
            }
            if multiplier == 1 and method_bounds is None:
                method_bounds = np.quantile(means_boot[:, n_diff_cols + 2:], [tail, 1.0 - tail], axis=0)

        if method_bounds is None:
            block_1 = math.ceil(horizon / stride_val)
            if block_1 <= n_origins:
                means_1 = _prefix_block_means(method_stack, block_1, n_boot, boot_seed)
                method_bounds = np.quantile(means_1, [tail, 1.0 - tail], axis=0)

        for pair_idx, (method, baseline) in enumerate(pairs):
            delta = pair_deltas[pair_idx]
            col_offset = pair_idx * 4
            for multiplier in multipliers:
                block = math.ceil(multiplier * horizon / stride_val)
                bounds_m = boot_bounds_by_mult.get(multiplier)
                for column, metric in enumerate((*METRICS, "miss")):
                    mean_val = float(delta[:, column].mean())
                    record = {**base, "baseline": baseline, "metric": metric, "block_multiplier": multiplier,
                              "block_len": block, "effective_blocks": n_origins / block, "mean": mean_val}
                    if method != "state":
                        record.update(kind="nested", method=method)
                    if bounds_m is None:
                        record.update(ci_low=None, ci_high=None, status="block_longer_than_series")
                    else:
                        j = col_offset + column
                        record.update(
                            mean=mean_val,
                            ci_low=float(bounds_m[0, j]),
                            ci_high=float(bounds_m[1, j]),
                            n_origins=int(n_origins),
                            block_len=int(block),
                            n_boot=int(n_boot),
                            seed=int(boot_seed),
                            confidence=float(confidence),
                            status="descriptive_fewer_than_10_blocks" if n_origins / block < 10 else "descriptive",
                        )
                    uncertainty.append(record)
                if method == "state" and baseline == "flat_paired" and multiplier in ratio_by_mult:
                    uncertainty.append({**base, "baseline": baseline, "metric": "winkler", "kind": "ratio_of_means",
                                        "block_multiplier": multiplier, **ratio_by_mult[multiplier]})
            for phase in np.unique(phases[0]):
                mask = phases[0] == phase
                for column, metric in enumerate(METRICS):
                    phase_rows.append({**base, "baseline": baseline, "method": method, "metric": metric, "phase": int(phase),
                                       "n_origins_phase": int(mask.sum()), "state_minus_baseline": float(delta[mask, column].mean())})
        # Separate CIs for individual metrics use the same chronological blocks.
        block_1 = math.ceil(horizon / stride_val)
        if block_1 <= n_origins and method_bounds is not None:
            for m_idx, method in enumerate(METHODS):
                scores = values[method]
                m_offset = m_idx * len(METRICS)
                for column, metric in enumerate(METRICS):
                    j = m_offset + column
                    ci = {
                        "mean": float(scores[:, column].mean()),
                        "ci_low": float(method_bounds[0, j]),
                        "ci_high": float(method_bounds[1, j]),
                        "n_origins": int(n_origins),
                        "block_len": int(block_1),
                        "n_boot": int(n_boot),
                        "seed": int(boot_seed),
                        "confidence": float(confidence),
                    }
                    uncertainty.append({**base, "baseline": method, "metric": metric, "kind": "method_mean", "block_multiplier": 1, **ci})
    pd.DataFrame(summaries).to_csv(root / "summary.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(root / "uncertainty.csv", index=False)
    pd.DataFrame(phase_rows).to_csv(root / "phase_effects.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "protocol.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    sha_cache = {}
    source_paths = [*sorted(Path("cissn").rglob("*.py")), Path(__file__), args.config]
    write_json(root / "analysis_manifest.json", {"command": sys.argv, "settings": settings,
        "source_sha256": {str(p): cached_sha256(p, sha_cache) for p in source_paths},
        "environment": environment_snapshot(torch.device("cuda" if torch.cuda.is_available() else "cpu"))})
    runs = inventory(settings)
    encoders = {(c["data"], c["pred_len"], c["seed"]): run for run, c, m in runs if m == "cissn"}
    ordered_runs = sorted(
        runs,
        key=lambda item: (
            (item[1]["data"], int(item[1]["pred_len"]), int(item[1]["seed"])),
            0 if item[2] == "cissn" else 1,
            item[0].name,
        ),
    )
    records, rows = [], []
    for run, config, model in ordered_runs:
        key = (config["data"], config["pred_len"], config["seed"])
        record = {"run": run.name, "dataset": config["data"], "horizon": config["pred_len"], "model": model, "seed": config["seed"]}
        try:
            if key not in encoders:
                raise FileNotFoundError("No matched CISSN state-encoder run.")
            required = [Path(settings["checkpoints_root"]) / encoders[key].name / name for name in ("checkpoint.pth", "checkpoint_head.pth", "checkpoint_revin.pth")]
            if model != "cissn":
                required += [Path(settings["checkpoints_root"]) / run.name / name for name in ("checkpoint.pth", "checkpoint_revin.pth")]
            missing = [str(p) for p in required if not p.is_file()]
            if missing:
                raise FileNotFoundError("Missing frozen weights: " + ", ".join(missing))
            record["status"] = "ready"
            if not args.inventory_only:
                print(f"Scoring {run.name}", flush=True)
                cache = prepare_cache(run, config, model, encoders[key], settings, sha_cache=sha_cache)
                rows.extend(score_cache(cache, config, settings, model))
                record["status"] = "completed"
        except FileNotFoundError as error:
            record.update(status="blocked", reason=str(error))
        except Exception as error:
            record.update(status="failed", reason=f"{type(error).__name__}: {error}")
            records.append(record)
            write_json(root / "inventory.json", records)
            raise
        records.append(record)
        write_json(root / "inventory.json", records)
    summarize(rows, settings)
    print(f"Runs: {len(records)}, completed: {sum(r['status'] == 'completed' for r in records)}, blocked: {sum(r['status'] == 'blocked' for r in records)}")


if __name__ == "__main__":
    main(sys.argv[1:])
