"""Unit tests for Milestone 5 Linear CKA, DSA Procrustes, running Bayes odds, and plotting."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from src.analysis.similarity import (
    dsa_procrustes_distance_matrix,
    eigenvalue_spectrum_distance_matrix,
    fit_autonomous_dmd,
    linear_cka,
    normalize_dsa_matrix,
    running_bayes_log_odds,
)
from src.tasks import EvidencePriorConfig, bayes_posterior_right, generate_trials


def test_linear_cka_rotation_scaling_and_independence() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 15))
    q, _ = np.linalg.qr(rng.normal(size=(15, 15)))
    x_rot_scaled = 3.7 * (x @ q) + 1.25  # rotation + isotropic scaling + shift

    assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-6)
    assert linear_cka(x, x_rot_scaled) == pytest.approx(1.0, abs=1e-5)

    y_indep = rng.normal(size=(200, 20))
    assert linear_cka(x, y_indep) < 0.35

    # Degenerate zero-variance matrix returns 0.0 cleanly.
    assert linear_cka(np.zeros((50, 10)), x[:50]) == 0.0


def test_dsa_procrustes_invariance_over_full_orthogonal_group_and_regime_separation() -> None:
    rng = np.random.default_rng(7)
    d = 6
    # Stable oscillatory operator.
    theta = 0.35
    a_osc = np.eye(d) * 0.90
    a_osc[:2, :2] = 0.92 * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    # Proper rotation Q_+ in SO(d) (det = +1).
    q_pos, _ = np.linalg.qr(rng.normal(size=(d, d)))
    if np.linalg.det(q_pos) < 0:
        q_pos[:, 0] *= -1.0
    assert np.linalg.det(q_pos) == pytest.approx(1.0, abs=1e-6)
    a_rot = q_pos @ a_osc @ q_pos.T

    # Improper rotation / reflection Q_- in O(d)\SO(d) (det = -1).
    q_neg = q_pos.copy()
    q_neg[:, 0] *= -1.0
    assert np.linalg.det(q_neg) == pytest.approx(-1.0, abs=1e-6)
    a_refl = q_neg @ a_osc @ q_neg.T

    # Distinct regime: strong decay & near-unit line integrator.
    a_decay = 0.35 * np.eye(d)
    a_integ = 0.99 * np.eye(d)

    ops = np.stack([a_osc, a_rot, a_refl, a_decay, a_integ], axis=0)
    d_mat = dsa_procrustes_distance_matrix(ops, n_restarts=8, n_steps=300, lr=0.08, seed=11)

    np.testing.assert_array_equal(np.diag(d_mat), 0.0)
    np.testing.assert_allclose(d_mat, d_mat.T, atol=1e-12)
    assert d_mat[0, 1] < 1e-2, f"SO(d) invariance failed: {d_mat[0, 1]}"
    assert d_mat[0, 2] < 1e-2, f"O(d) reflection invariance failed: {d_mat[0, 2]}"
    # Distinct dynamical regimes must be far apart.
    assert d_mat[0, 3] > 0.5
    assert d_mat[3, 4] > 0.5

    d_norm = normalize_dsa_matrix(d_mat, ops)
    assert np.all(np.isfinite(d_norm))
    spec = eigenvalue_spectrum_distance_matrix(ops)
    assert spec[0, 1] < 1e-6 and spec[0, 2] < 1e-6 and spec[3, 4] > 0.5

    # Quick DMD sanity test on a stable synthetic linear trajectory.
    x0 = rng.normal(size=(64, d))
    traj = np.zeros((64, 20, d))
    traj[:, 0, :] = x0
    for t in range(1, 20):
        traj[:, t, :] = traj[:, t - 1, :] @ a_osc.T
    dmd = fit_autonomous_dmd(traj, n_pcs=6, n_delays=2, ridge=1e-5)
    assert dmd["r2_dmd"] > 0.99
    assert dmd["lam1_mag"] == pytest.approx(0.92, abs=0.03)


def test_running_bayes_log_odds_matches_full_posterior() -> None:
    cfg = EvidencePriorConfig()
    batch = generate_trials(cfg, 512, np.random.default_rng(101))
    l_seq = running_bayes_log_odds(batch, cfg)
    assert l_seq.shape == (512, 30)

    # Prior cue window holds pure log(p / (1 - p)).
    expected_prior_odds = np.log(batch.priors.astype(np.float64) / (1.0 - batch.priors.astype(np.float64)))
    for t in range(cfg.prior_cue_steps):
        np.testing.assert_allclose(l_seq[:, t], expected_prior_odds, atol=1e-12)

    # End of evidence (t = 19) must match full-trial bayes_posterior_right to 1e-6.
    p_full = bayes_posterior_right(batch.evidence_streams, batch.priors, cfg)
    np.testing.assert_allclose(expit(l_seq[:, 19]), p_full, atol=1e-6)

    # Delay and readout windows hold L_19 constant.
    for t in range(20, 30):
        np.testing.assert_array_equal(l_seq[:, t], l_seq[:, 19])


def test_plot_milestone5_pytorch_free_from_cached_artifacts(tmp_path: Path) -> None:
    variants = ("dense", "l1", "dale", "se", "se_dale")
    m_variants = [v for v in variants for _ in (0, 1)]
    m = len(m_variants)
    rng = np.random.default_rng(3)

    cka = np.eye(m)
    dsa = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            same = m_variants[i] == m_variants[j]
            cka[i, j] = cka[j, i] = 0.9 if same else float(rng.uniform(0.65, 0.85))
            dsa[i, j] = dsa[j, i] = 0.08 if same else float(rng.uniform(0.18, 0.45))

    sim_npz = tmp_path / "sim.npz"
    np.savez(sim_npz, variants=np.asarray(m_variants), cka_delay20=cka, dsa_delay20=dsa)

    dmd_csv = tmp_path / "dmd.csv"
    with dmd_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "lam1_mag"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                w.writerow({"variant": v, "seed": s, "lam1_mag": 0.995 + 0.005 * s})

    curve_csv = tmp_path / "curve.csv"
    with curve_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "t", "r2"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for t in range(30):
                    w.writerow({"variant": v, "seed": s, "t": t, "r2": 0.85 + 0.004 * min(t, 20)})

    out_fig = tmp_path / "m5_cka_vs_dsa.png"
    code = (
        "import sys; from pathlib import Path; "
        "from src.experiments.plot_milestone5 import plot_cka_vs_dsa; "
        f"plot_cka_vs_dsa(Path({str(sim_npz)!r}), Path({str(dmd_csv)!r}), Path({str(curve_csv)!r}), Path({str(out_fig)!r})); "
        "assert 'torch' not in sys.modules, 'torch must not be imported by plot_milestone5!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_fig.exists() and out_fig.stat().st_size > 10_000
