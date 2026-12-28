"""Unit tests for Milestone 3 functional topography, dimensionality, OOD, and plotting."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.analysis.functional import morans_i, participation_ratio
from src.analysis.ood import generate_conflict_trials
from src.models import SpatialGrid3D
from src.tasks import EvidencePriorConfig, evaluate_bayes_observer, generate_trials


def test_morans_i_gradient_random_and_constant() -> None:
    grid = SpatialGrid3D(shape=(5, 4, 4), inhibitory_fraction=0.20)
    d = grid.distance_matrix
    rng = np.random.default_rng(123)

    # Smooth 3D spatial gradient must have strongly positive I and z > 3.0.
    grad_vals = grid.coords[:, 0] + 0.6 * grid.coords[:, 1] + 0.4 * grid.coords[:, 2]
    res_grad = morans_i(grad_vals, d, sigma_s=1.5, n_perms=500, rng=rng)
    assert res_grad["I"] > 0.4
    assert res_grad["z_score"] > 3.0
    assert res_grad["p_value"] < 0.01

    # Shuffled values must look spatially random (expected I ~ 0, |z| < 2.5).
    shuffled = rng.permutation(grad_vals)
    res_rand = morans_i(shuffled, d, sigma_s=1.5, n_perms=500, rng=rng)
    assert abs(res_rand["I"]) < 0.25
    assert abs(res_rand["z_score"]) < 2.5

    # Constant / zero-variance array must return cleanly without NaN/ZeroDivision.
    const_vals = np.full(grid.n_neurons, 3.14, dtype=np.float64)
    res_const = morans_i(const_vals, d, sigma_s=1.5, n_perms=100, rng=rng)
    assert res_const["I"] == 0.0
    assert res_const["z_score"] == 0.0
    assert res_const["p_value"] == 1.0


def test_participation_ratio_exact_synthetic_cases() -> None:
    rng = np.random.default_rng(7)
    # Rank-1 activity across (B, T, N).
    u = rng.normal(size=(40, 10, 1))
    v = rng.normal(size=(1, 1, 25))
    rank1 = u * v
    assert participation_ratio(rank1) == pytest.approx(1.0, rel=1e-6)

    # Exact isotropic k-dimensional variance via orthonormal basis.
    k = 6
    q, _ = np.linalg.qr(rng.normal(size=(25, k)))
    # Construct sample matrix whose centered covariance has exactly k equal positive eigenvalues.
    # Deterministic orthogonal columns guarantee zero finite-sample eigenvalue spread.
    eye_block = np.eye(k)
    samples = np.vstack([eye_block, -eye_block]) @ q.T  # shape (2k, 25), zero mean
    assert participation_ratio(samples) == pytest.approx(float(k), rel=1e-6)

    # Scale invariance for very small variance signals.
    assert participation_ratio(samples * 1e-4) == pytest.approx(float(k), rel=1e-5)

    # Silent matrix returns 0.0 safely.
    assert participation_ratio(np.zeros((10, 5, 8))) == 0.0


def test_ood_task_variants_and_extreme_prior_bayes_calibration() -> None:
    rng = np.random.default_rng(2027)

    # Extended delay_steps=30 -> T = 5 + 15 + 30 + 5 = 55; readout is last 5 steps.
    cfg_del = EvidencePriorConfig(delay_steps=30)
    b_del = generate_trials(cfg_del, 512, rng)
    assert b_del.inputs.shape == (512, 55, 4)
    assert cfg_del.readout_slice == slice(50, 55)
    np.testing.assert_array_equal(b_del.inputs[:, cfg_del.delay_slice, :], 0.0)
    np.testing.assert_array_equal(b_del.inputs[:, cfg_del.readout_slice, :], 0.0)
    ev_del = evaluate_bayes_observer(b_del, cfg_del)
    assert np.isfinite(float(ev_del["bce_bits"]))

    # High sensory noise obs_std=2.5.
    cfg_noise = EvidencePriorConfig(obs_std=2.5)
    b_noise = generate_trials(cfg_noise, 512, rng)
    ev_noise = evaluate_bayes_observer(b_noise, cfg_noise)
    assert 0.0 < float(ev_noise["accuracy"]) < 1.0
    assert np.isfinite(float(ev_noise["bce_bits"]))

    # Extreme unseen priors (0.05, 0.95): verify empirical calibration holds!
    cfg_ext = EvidencePriorConfig(prior_levels=(0.05, 0.95))
    b_ext = generate_trials(cfg_ext, 40_000, rng)
    ev_ext = evaluate_bayes_observer(b_ext, cfg_ext)
    probs = np.asarray(ev_ext["probs"], dtype=np.float64)
    targets = b_ext.targets.astype(np.float64)
    edges = np.linspace(0.0, 1.0, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if int(np.sum(mask)) >= 300:
            assert abs(float(np.mean(probs[mask])) - float(np.mean(targets[mask]))) < 0.03

    # Conflict generator: every target strictly opposes prior cue.
    b_conf = generate_conflict_trials(512, rng)
    assert np.all((b_conf.priors > 0.5) == (b_conf.targets == 0.0))
    assert set(np.unique(np.round(b_conf.coherences.astype(np.float64), 2))) == {0.25, 0.45, 0.75}


def test_plot_milestone3_pytorch_free_from_cached_artifacts(tmp_path: Path) -> None:
    variants = ("dense", "l1", "dale", "se", "se_dale")
    topo_csv = tmp_path / "topo.csv"
    decay_csv = tmp_path / "decay.csv"
    ood_csv = tmp_path / "ood.csv"
    s0_npz = tmp_path / "seed0_maps.npz"

    with topo_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "variant", "seed",
                "moran_z_prior", "moran_z_evid", "moran_z_choice",
                "pr_prior_cue", "pr_evidence", "pr_delay", "pr_readout",
                "abs_beta_evid_E", "abs_beta_evid_I",
                "abs_beta_choice_E", "abs_beta_choice_I",
            ],
        )
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                w.writerow({
                    "variant": v, "seed": s,
                    "moran_z_prior": 2.5 if "se" in v else 0.1,
                    "moran_z_evid": 3.0 if "se" in v else -0.2,
                    "moran_z_choice": 2.2 if "se" in v else 0.3,
                    "pr_prior_cue": 1.8, "pr_evidence": 4.2, "pr_delay": 3.0, "pr_readout": 2.4,
                    "abs_beta_evid_E": 0.35, "abs_beta_evid_I": 0.42,
                    "abs_beta_choice_E": 0.48, "abs_beta_choice_I": 0.56,
                })

    with decay_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "bin_idx", "bin_mean_dist", "mean_abs_corr"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for b in range(7):
                    w.writerow({
                        "variant": v, "seed": s, "bin_idx": b,
                        "bin_mean_dist": 1.0 + 0.7 * b,
                        "mean_abs_corr": 0.4 * np.exp(-0.3 * b) if "se" in v else 0.2,
                    })

    with ood_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "ood_type", "condition_name", "param_value", "gap_bits"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for ns in (0.5, 1.0, 1.5, 2.0, 2.5):
                    w.writerow({"variant": v, "seed": s, "ood_type": "ood1_noise", "condition_name": f"obs_std={ns:.1f}", "param_value": ns, "gap_bits": 0.01 * abs(ns - 1.0) + 0.003})
                for dl in (5, 10, 20, 35, 50):
                    w.writerow({"variant": v, "seed": s, "ood_type": "ood2_delay", "condition_name": f"delay={dl}", "param_value": dl, "gap_bits": 0.001 * dl})
                for ri, cname in enumerate(("in_dist", "conflict", "extreme_prior")):
                    w.writerow({"variant": v, "seed": s, "ood_type": "ood3_shift", "condition_name": cname, "param_value": ri, "gap_bits": 0.003 + 0.015 * ri})

    grid = SpatialGrid3D((5, 4, 4), 0.20)
    rng = np.random.default_rng(2)
    payload = {"coords": grid.coords, "is_inhibitory": grid.is_inhibitory}
    for v in ("l1", "se_dale"):
        payload[f"{v}_beta_choice"] = rng.normal(scale=0.4, size=80)
        payload[f"{v}_active_mask"] = rng.random(80) > 0.15
        payload[f"{v}_moran_z_choice"] = np.float64(2.8 if v == "se_dale" else 0.1)
    np.savez(s0_npz, **payload)

    out_t = tmp_path / "m3_functional_topography.png"
    out_o = tmp_path / "m3_ood_uncertainty.png"
    # Verify running in a fresh subprocess does not import torch at all.
    code = (
        "import sys; "
        "from pathlib import Path; "
        "from src.experiments.plot_milestone3 import plot_functional_topography, plot_ood_uncertainty; "
        f"plot_functional_topography(Path({str(topo_csv)!r}), Path({str(decay_csv)!r}), Path({str(s0_npz)!r}), Path({str(out_t)!r})); "
        f"plot_ood_uncertainty(Path({str(ood_csv)!r}), Path({str(out_o)!r})); "
        "assert 'torch' not in sys.modules, 'torch must not be imported by plot_milestone3!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_t.exists() and out_t.stat().st_size > 10_000
    assert out_o.exists() and out_o.stat().st_size > 10_000
