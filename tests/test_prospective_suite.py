"""Unit and end-to-end tests for the prospective confirmatory study suite.

Uses only artificial arrays and tiny temporary CSVs (never opens real test splits).
Verifies SHA-256 lock enforcement, strict zero test-label leakage across every
calibrator, exact Holm-Bonferroni step-down and H1-H3 verdict logic, and full
CPU end-to-end training + scoring + artifact aggregation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cissn.conformal.localized import (
    HopCPTLocalizedConformal,
    ReservoirLocalizedConformal,
    extract_revin_stats,
)
from experiments import run_prospective_suite as rps


def test_prespecification_sha256_lock(tmp_path: Path) -> None:
    """Real prespecification passes lock; any 1-byte edit or missing file aborts."""
    report = rps.verify_prespecification_lock(
        rps.PRESPEC_DEFAULT_PATH, rps.LOCKED_PRESPEC_SHA256
    )
    assert report["verified"] is True
    assert report["actual_sha256"] == rps.LOCKED_PRESPEC_SHA256

    tampered = tmp_path / "tampered.md"
    raw = rps.PRESPEC_DEFAULT_PATH.read_bytes()
    tampered.write_bytes(raw + b" ")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        rps.verify_prespecification_lock(tampered, rps.LOCKED_PRESPEC_SHA256)

    with pytest.raises(RuntimeError, match="not found"):
        rps.verify_prespecification_lock(tmp_path / "missing.md", rps.LOCKED_PRESPEC_SHA256)


@pytest.mark.parametrize("model_name", ["dlinear", "cissn", "patchtst"])
def test_zero_test_leakage_and_delayed_aci_causality(model_name: str) -> None:
    """All split/full/localized calibrators ignore test labels; ACI respects lag H."""
    rng = np.random.default_rng(7)
    n_cal, n_test, seq_len, horizon, n_ch = 96, 24, 16, 4, 3
    period = 8

    cal_phases = np.arange(n_cal, dtype=np.int64) % period
    test_phases = np.arange(n_test, dtype=np.int64) % period
    test_origins = np.arange(n_test, dtype=np.int64) * 3

    phase_amp = 1.0 + 1.5 * (np.sin(2.0 * np.pi * np.arange(period) / period) > 0).astype(np.float64)
    cal_x = rng.normal(size=(n_cal, seq_len, n_ch)).astype(np.float32)
    test_x = rng.normal(size=(n_test, seq_len, n_ch)).astype(np.float32)
    cal_revin = extract_revin_stats(cal_x).astype(np.float32)
    test_revin = extract_revin_stats(test_x).astype(np.float32)

    cal_res = np.abs(rng.normal(size=(n_cal, horizon, n_ch))) * phase_amp[cal_phases, None, None]
    test_res_a = np.abs(rng.normal(size=(n_test, horizon, n_ch))) * phase_amp[test_phases, None, None]
    # Radical perturbation to all test labels: only delayed ACI after lag H may change.
    test_res_b = test_res_a.copy()
    test_res_b[2:] = test_res_b[2:] * 500.0 + 100.0

    state_dim = 5 if model_name == "cissn" else 12
    cal_states = None if model_name == "dlinear" else rng.normal(size=(n_cal, state_dim)).astype(np.float32)
    test_states = None if model_name == "dlinear" else rng.normal(size=(n_test, state_dim)).astype(np.float32)

    kwargs = dict(
        model_name=model_name,
        alphas=(0.10,),
        period=period,
        n_clusters=4,
        seed=42,
        aci_gamma=0.005,
        horizon=horizon,
        cal_x=cal_x,
        cal_revin_stats=cal_revin,
        cal_residuals=cal_res.astype(np.float32),
        cal_phases=cal_phases,
        cal_states=cal_states,
        test_x=test_x,
        test_revin_stats=test_revin,
        test_phases=test_phases,
        test_origins=test_origins,
        test_states=test_states,
        use_gpu=False,
        rescp_seeds=(0, 1),
    )
    widths_a, meta_a = rps.score_run_all_alphas(test_residuals=test_res_a.astype(np.float32), **kwargs)
    widths_b, meta_b = rps.score_run_all_alphas(test_residuals=test_res_b.astype(np.float32), **kwargs)

    expected = set(rps.methods_for_model(model_name))
    assert set(widths_a[0.10].keys()) == expected

    for method in expected:
        wa = widths_a[0.10][method]
        wb = widths_b[0.10][method]
        assert np.all(np.isfinite(wa)) and np.all(wa >= 0.0)
        if method in ("aci", "phase_aci"):
            # Perturbation starts at index 2 (origin 6); origin 6 + H(4) = 10 > origin 9 (idx 3),
            # so indices 0, 1, 2, 3 must remain strictly identical before feedback arrives!
            np.testing.assert_allclose(wa[:4], wb[:4], rtol=0.0, atol=0.0)
        else:
            np.testing.assert_allclose(wa, wb, rtol=0.0, atol=0.0)

    # Verify exact parity of fast HopCPT and ResCP paths against localized.py reference classes.
    if model_name == "dlinear":
        cond = np.arange(0, n_cal // 2)
        paired = np.arange(n_cal // 2, n_cal)
        ref_hop = HopCPTLocalizedConformal(alpha=0.10).fit(cal_x[cond], cal_res[cond]).calibrate(
            cal_x[paired], cal_res[paired]
        )
        assert meta_a["hopcpt_beta"] == ref_hop.beta_
        np.testing.assert_allclose(widths_a[0.10]["hopcpt"], ref_hop.half_widths(test_x), rtol=1e-6, atol=1e-6)
        ref_res_w = np.mean(
            [
                ReservoirLocalizedConformal(alpha=0.10, seed=s).fit(cal_x[cond], cal_res[cond]).calibrate(
                    cal_x[paired], cal_res[paired]
                ).half_widths(test_x)
                for s in (0, 1)
            ],
            axis=0,
        )
        np.testing.assert_allclose(widths_a[0.10]["rescp"], ref_res_w, rtol=1e-6, atol=1e-6)

    # Verify ACI sensitivity grid covers clipped & unclipped across all 3 etas for both methods.
    sens = meta_a["aci_sensitivity"]
    assert len(sens) == len(rps.ACI_SENSITIVITY_ETAS) * 2 * 2
    assert {r["method"] for r in sens} == {"aci", "phase_aci"}
    assert {r["clip_alpha"] for r in sens} == {True, False}
    for r in sens:
        for k in ("level_min", "level_max", "n_clipped_low", "n_clipped_high", "n_capped"):
            assert k in r

    # Verify within-step residual NMI / conditional AMI diagnostics are finite.
    lbls = meta_a["test_state_labels"] if "test_state_labels" in meta_a else meta_a["test_revin_labels"]
    wdiag = rps.compute_within_step_diagnostics(
        cal_res[n_cal // 2 :], test_res_a, test_phases, lbls, period, 4, cluster_source=model_name
    )
    for k in (
        "cluster_phase_nmi",
        "origin_mean_resid_nmi",
        "first_step_resid_nmi",
        "mean_step_resid_nmi",
        "cond_phase_resid_ami",
        "cond_coarse_phase_resid_ami",
    ):
        assert np.isfinite(wdiag[k])


def test_holm_step_down_and_verdict_engine() -> None:
    """Verify exact 2-test and 3-test Holm step-down CIs and H1/H2/H3 verdict logic."""
    rng = np.random.default_rng(123)
    n = 120
    refs2 = np.array([10.0, 10.0])

    # Case 1 (m=2): test 0 strongly negative, test 1 noise around zero -> confidences 0.975 and 0.95.
    strong = rng.normal(-2.0, 0.3, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    res_pass = rps.holm_step_down(np.column_stack((strong, noise)), refs2, block_len=4, n_boot=600, seed=0)
    assert res_pass[0]["rejected"] is True
    assert np.isclose(res_pass[0]["assigned_confidence"], 0.975)
    assert res_pass[1]["rejected"] is False
    assert np.isclose(res_pass[1]["assigned_confidence"], 0.95)

    # Case 2 (m=2): both noise -> stops at rank 1, BOTH assigned 0.975!
    noise2 = rng.normal(0.0, 1.0, size=n)
    res_stop = rps.holm_step_down(np.column_stack((noise, noise2)), refs2, block_len=4, n_boot=600, seed=0)
    assert all(not r["rejected"] for r in res_stop)
    assert all(np.isclose(r["assigned_confidence"], 0.975) for r in res_stop)

    # Case 3 (m=3): all three strongly separated -> step-down assigns 1-0.05/3, 0.975, 0.95.
    s3 = np.column_stack(
        (
            rng.normal(-3.0, 0.2, size=n),
            rng.normal(-2.0, 0.2, size=n),
            rng.normal(-1.5, 0.2, size=n),
        )
    )
    res3 = rps.holm_step_down(s3, np.array([10.0, 10.0, 10.0]), block_len=4, n_boot=600, seed=0)
    assert all(r["rejected"] for r in res3)
    assigned_sorted = sorted(r["assigned_confidence"] for r in res3)
    np.testing.assert_allclose(assigned_sorted, [0.95, 0.975, 1.0 - 0.05 / 3.0], atol=1e-12)
    by_rank = sorted(res3, key=lambda r: r["holm_rank"])
    assert by_rank[0]["p_holm"] <= by_rank[1]["p_holm"] <= by_rank[2]["p_holm"] <= 1.0

    # Verdict engine check: H1a confirmed, H1b not_triggered, H2 strong clock wins, H3 constructive wins,
    # and descriptive ECL strictly excluded from H1/H2/H3.
    def _make_cell(w_flat: float, w_coarse: float, w_phase: float, w_full: float, w_learned: float,
                   w_aci: float, w_paci: float, cov_phase: float = 0.84, cov_paci: float = 0.90) -> dict[str, np.ndarray]:
        def arr(cov: float, w: float) -> np.ndarray:
            c = np.full(n, cov) + rng.normal(0.0, 0.005, size=n)
            wk = np.full(n, w) + rng.normal(0.0, 0.05, size=n)
            return np.column_stack((c, wk * 0.7, wk))
        return {
            "flat_paired": arr(0.88, w_flat),
            "flat_full": arr(0.89, w_flat - 0.05),
            "flat_scaled": arr(0.88, w_flat - 0.02),
            "phase_coarse": arr(0.89, w_coarse),
            "phase": arr(cov_phase, w_phase),
            "phase_full": arr(0.89, w_full),
            "phase_coarse_full": arr(0.89, w_coarse - 0.15),
            "calselect": arr(0.89, w_full),
            "hopcpt": arr(0.88, w_learned),
            "rescp": arr(0.88, w_learned + 0.05),
            "state": arr(0.88, w_learned),
            "phase_coarse_state": arr(0.88, w_coarse + 0.10),
            "phase_norm_revin": arr(0.89, w_coarse - 0.05),
            "phase_norm_state": arr(0.89, w_coarse - 0.05),
            "aci": arr(0.90, w_aci),
            "phase_aci": arr(cov_paci, w_paci),
        }

    cell_scores = {
        ("traffic", 96, "dlinear"): _make_cell(10.0, 8.5, 8.6, 8.2, 9.4, 9.2, 8.3),
        ("traffic", 96, "cissn"): _make_cell(10.0, 8.5, 8.6, 8.2, 9.5, 9.2, 8.3),
        # Non-prospective ECL with opposite values must NOT pollute H1/H2/H3!
        ("ECL", 336, "dlinear"): _make_cell(10.0, 12.0, 12.0, 12.5, 7.0, 8.0, 11.0),
    }
    cell_meta = {
        ("traffic", 96, "dlinear"): {"stride": 23, "evidence_role": "prospective_independent", "profile_corr": 0.92, "calselect_choices": ["phase_full"]},
        ("traffic", 96, "cissn"): {"stride": 23, "evidence_role": "prospective_independent", "profile_corr": 0.91, "calselect_choices": ["phase_full"]},
        ("ECL", 336, "dlinear"): {"stride": 23, "evidence_role": "descriptive_non_prospective", "profile_corr": 0.20, "calselect_choices": ["flat_full"]},
    }
    verdict, unc_rows = rps.evaluate_prospective_verdicts(cell_scores, cell_meta, n_boot=400, seed=0)
    assert verdict["H1_prof_r_rule"]["n_prospective_cells"] == 2  # ECL excluded!
    assert verdict["H1_prof_r_rule"]["h1a_status"] == "confirmed"
    assert verdict["H1_prof_r_rule"]["h1b_status"] == "not_triggered_all_cells_high_r"
    for fam in ("H2.1_hopcpt_dlinear", "H2.2_rescp_dlinear", "H2.3_state_cissn"):
        assert verdict["H2_traffic_confounding"]["families"][fam]["verdict"] == "confounding_confirmed_strong_clock_wins"
    h3_dl = verdict["H3_constructive_methods"]["traffic_independent_primary"]["traffic_h96_dlinear"]["verdicts"]
    assert h3_dl["h3_1_phase_full_improves"] is True
    assert h3_dl["h3_2_calselect_beats_flat_paired"] is True
    assert h3_dl["h3_3_phase_aci_beats_aci"] is True
    assert h3_dl["h3_3_phase_aci_lowers_cov_err_vs_phase"] is True
    assert "ECL_h336_dlinear" in verdict["descriptive_non_prospective"]
    assert len(unc_rows) > 0


def test_end_to_end_synthetic_prospective_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train dlinear, cissn, and patchtst on a tiny synthetic CSV and aggregate all outputs."""
    monkeypatch.setenv("CISSN_SKIP_DATA_VERIFY", "1")
    rng = np.random.default_rng(11)
    n_rows = 480
    dates = pd.date_range("2020-01-01", periods=n_rows, freq="h")
    t = np.arange(n_rows, dtype=np.float64)
    # Periodic daily signal with phase-dependent noise amplitude so Prof. r is defined.
    amp = 0.2 + 0.5 * (np.sin(2.0 * np.pi * t / 24.0) > 0)
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "c0": np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, amp),
            "c1": np.cos(2.0 * np.pi * t / 24.0) + rng.normal(0.0, amp),
            "OT": 0.5 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, amp),
        }
    )
    csv_path = tmp_path / "tiny_traffic.csv"
    df.to_csv(csv_path, index=False)

    out_root = tmp_path / "prospective_out"
    device = torch.device("cpu")
    specs = (
        rps.RunCellSpec("traffic", 8, "dlinear", 5, "prospective_independent"),
        rps.RunCellSpec("traffic", 8, "cissn", 5, "prospective_independent"),
        rps.RunCellSpec("traffic", 8, "patchtst", 5, "prospective_period96"),
    )
    all_rows, all_diags = [], []
    for spec in specs:
        rows, diag = rps.run_single_seed(
            spec,
            seed=42,
            output_root=out_root,
            device=device,
            alphas=(0.10,),
            train_epochs=2,
            patience=2,
            batch_size=32,
            seq_len=24,
            label_len=12,
            root_path=str(tmp_path),
            data_path=csv_path.name,
            enc_in=3,
            c_out=3,
            freq="h",
        )
        assert diag["structural_passed"] is True
        assert len(rows) == len(rps.methods_for_model(spec.model))
        all_rows.extend(rows)
        all_diags.append(diag)

    verdict = rps.aggregate_and_write_outputs(
        all_rows, all_diags, out_root, specs, n_boot=200, boot_seed=0, multipliers=(1, 2)
    )
    for fname in (
        "runs.csv",
        "summary.csv",
        "diagnostics.csv",
        "uncertainty.csv",
        "aci_sensitivity.csv",
        "prospective_verdict.json",
    ):
        fpath = out_root / fname
        assert fpath.is_file() and fpath.stat().st_size > 0
    parsed = json.loads((out_root / "prospective_verdict.json").read_text(encoding="utf-8"))
    assert parsed["H1_prof_r_rule"]["n_prospective_cells"] == 3
    assert set(verdict["H3_constructive_methods"]["traffic_independent_primary"]) == {
        "traffic_h8_dlinear",
        "traffic_h8_cissn",
    }
