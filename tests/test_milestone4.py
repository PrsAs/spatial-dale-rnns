"""Unit tests for Milestone 4 perturbation engine, lesion selection, and PyTorch-free plotting."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.functional import collect_trajectories
from src.analysis.perturbations import (
    fit_psychometric_weights,
    rank_nodes_by_strength,
    run_perturbed_forward,
    select_focal_epicenters,
    select_focal_sphere_indices,
)
from src.models import ConstrainedLeakyRNN, RNNConfig, SpatialGrid3D
from src.tasks import EvidencePriorConfig, generate_trials


def test_run_perturbed_forward_matches_baseline_and_total_silencing() -> None:
    torch.set_num_threads(1)
    task_cfg = EvidencePriorConfig()
    batch = generate_trials(task_cfg, 32, np.random.default_rng(77))
    model = ConstrainedLeakyRNN(RNNConfig(variant="se_dale", lambda_reg=1.0, seed=13))
    w_before = model.effective_W_rec().detach().clone()

    # Exact match with collect_trajectories at noise_std=0.0, silenced_mask=None.
    _, probs_ref, logits_ref = collect_trajectories(
        model, batch, task_config=task_cfg, noise_std=0.0, return_logits=True
    )
    res_base = run_perturbed_forward(
        model,
        batch.inputs,
        silenced_mask=None,
        noise_std=0.0,
        readout_slice=task_cfg.readout_slice,
        delay_slice=task_cfg.delay_slice,
        return_delay_rates=True,
    )
    np.testing.assert_allclose(res_base["logits"], logits_ref, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(res_base["probs"], probs_ref, rtol=0.0, atol=1e-6)
    assert res_base["delay_rates"].shape == (32, 5, 80)

    # Deterministic paired noise reproducibility.
    n1 = run_perturbed_forward(model, batch.inputs, noise_std=0.25, rng_seed=99)
    n2 = run_perturbed_forward(model, batch.inputs, noise_std=0.25, rng_seed=99)
    np.testing.assert_array_equal(n1["logits"], n2["logits"])

    # Silencing ALL neurons gives zero rates and exact readout bias b_out.
    all_silenced = np.ones(model.n_neurons, dtype=bool)
    res_zero = run_perturbed_forward(model, batch.inputs, silenced_mask=all_silenced, noise_std=0.3)
    assert res_zero["mean_rate"] == 0.0
    assert res_zero["max_rate"] == 0.0
    expected_bias = float(model.b_out.detach().cpu().item())
    np.testing.assert_allclose(res_zero["logits"], expected_bias, atol=1e-7)

    # Confirm model weights were never mutated.
    torch.testing.assert_close(model.effective_W_rec(), w_before, rtol=0.0, atol=0.0)


def test_fit_psychometric_weights_exact_recovery() -> None:
    cfg = EvidencePriorConfig()
    batch = generate_trials(cfg, 1024, np.random.default_rng(12))
    p = batch.priors.astype(np.float64)
    total_ev = np.sum(batch.evidence_streams.astype(np.float64), axis=1)
    true_bias, true_wp, true_we = -0.35, 1.15, 0.42
    logits = true_bias + true_wp * np.log(p / (1.0 - p)) + true_we * total_ev

    fit = fit_psychometric_weights(p, batch.evidence_streams, logits)
    assert fit["b_bias"] == pytest.approx(true_bias, abs=1e-10)
    assert fit["w_prior"] == pytest.approx(true_wp, abs=1e-10)
    assert fit["w_evid"] == pytest.approx(true_we, abs=1e-10)
    assert fit["r2"] > 0.9999


def test_focal_sphere_and_hub_ranking_selection() -> None:
    grid = SpatialGrid3D((5, 4, 4), 0.20)
    d = grid.distance_matrix

    epicenters = select_focal_epicenters(d, n_centers=20)
    assert len(epicenters) == 20
    assert len(np.unique(epicenters)) == 20

    for ep in epicenters[:5]:
        sphere = select_focal_sphere_indices(d, int(ep), k=16)
        assert len(sphere) == 16
        assert int(sphere[0]) == int(ep)
        # All chosen neurons must be at distance <= every non-chosen neuron.
        outside = np.setdiff1d(np.arange(grid.n_neurons), sphere)
        assert float(np.max(d[ep, sphere])) <= float(np.min(d[ep, outside])) + 1e-12

    # Synthetic hub ranking check.
    w = np.zeros((8, 8), dtype=np.float64)
    w[3, :] = 1.0  # node 3 is a strong outgoing-target/incoming hub
    w[:, 5] = 2.0  # node 5 is the strongest presynaptic hub
    np.fill_diagonal(w, 100.0)  # huge diagonal must be ignored!
    ranked = rank_nodes_by_strength(w)
    assert ranked[0] == 5
    assert ranked[1] == 3


def test_plot_milestone4_pytorch_free_from_cached_csvs(tmp_path: Path) -> None:
    variants = ("dense", "l1", "dale", "se", "se_dale")
    noise_csv = tmp_path / "m4_noise.csv"
    hub_csv = tmp_path / "m4_hub.csv"
    ei_csv = tmp_path / "m4_ei.csv"
    stroke_csv = tmp_path / "m4_stroke.csv"

    with noise_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "noise_std", "gap_to_bayes_bits"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for ns in (0.0, 0.05, 0.15, 0.30, 0.50, 0.80, 1.20):
                    w.writerow({"variant": v, "seed": s, "noise_std": ns, "gap_to_bayes_bits": 0.002 + 0.1 * ns * ns})

    with hub_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "lesion_type", "lesion_frac", "delta_bce_bits"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for lt in ("random", "hub"):
                    for fr in (0.0, 0.1, 0.2, 0.3, 0.5):
                        mult = 2.0 if lt == "hub" else 1.0
                        w.writerow({"variant": v, "seed": s, "lesion_type": lt, "lesion_frac": fr, "delta_bce_bits": mult * fr * 0.4})

    with ei_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "cell_type", "k", "delta_bce_bits", "mean_rate"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for ct in ("inhibitory", "excitatory"):
                    for k in (0, 4, 8, 12, 16):
                        rate = 0.2 * (10.0 ** (k / 8.0)) if (v in ("dale", "se_dale") and ct == "inhibitory") else 0.2
                        w.writerow({"variant": v, "seed": s, "cell_type": ct, "k": k, "delta_bce_bits": 0.02 * k, "mean_rate": rate})

    with stroke_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["variant", "seed", "k", "lesion_type", "delta_bce_bits", "abs_bias", "dissociation_index"],
        )
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for k in (8, 16, 24):
                    for lt in ("focal", "scattered"):
                        for mid in range(5):
                            w.writerow({
                                "variant": v, "seed": s, "k": k, "lesion_type": lt,
                                "delta_bce_bits": 0.01 * k + 0.005 * mid,
                                "abs_bias": 0.15, "dissociation_index": 0.12,
                            })

    out_n = tmp_path / "m4_noise_and_hub_vulnerability.png"
    out_s = tmp_path / "m4_focal_stroke_lesions.png"
    code = (
        "import sys; from pathlib import Path; "
        "from src.experiments.plot_milestone4 import plot_noise_and_hub_vulnerability, plot_focal_stroke_lesions; "
        f"plot_noise_and_hub_vulnerability(Path({str(noise_csv)!r}), Path({str(hub_csv)!r}), Path({str(ei_csv)!r}), Path({str(out_n)!r})); "
        f"plot_focal_stroke_lesions(Path({str(stroke_csv)!r}), Path({str(out_s)!r})); "
        "assert 'torch' not in sys.modules, 'torch must not be imported by plot_milestone4!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_n.exists() and out_n.stat().st_size > 10_000
    assert out_s.exists() and out_s.stat().st_size > 10_000
