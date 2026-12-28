"""Unit tests for Milestone 1.5 refinements and Milestone 2 topology suite."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.topology import (
    binary_clustering,
    characteristic_path_length,
    distance_decay_profile,
    ei_weighted_distances,
    extract_weight_graph,
    louvain_modularity,
    maslov_sneppen_rewire,
    module_spatial_compactness,
    small_worldness,
    strength_gini,
    weighted_clustering_onnela,
)
from src.experiments.plot_milestone2 import (
    plot_brainlike_topology,
    plot_wiring_pareto_sweep,
)
from src.models import (
    ConstrainedLeakyRNN,
    RNNConfig,
    SpatialGrid3D,
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from src.tasks import EvidencePriorConfig, generate_trials


def _make_modular_ring_lattice(n_modules: int = 4, mod_size: int = 12, seed: int = 7) -> np.ndarray:
    """Create a modular ring-lattice with dense local cliques and sparse shortcuts."""
    n = n_modules * mod_size
    b = np.zeros((n, n), dtype=np.float64)
    for m in range(n_modules):
        start = m * mod_size
        # Connect each node to 3 nearest neighbors on each side within its module.
        for local in range(mod_size):
            u = start + local
            for step in (1, 2, 3):
                v = start + (local + step) % mod_size
                b[u, v] = b[v, u] = 1.0
    # Add 2 weak inter-module ring bridges per adjacent module pair.
    rng = np.random.default_rng(seed)
    for m in range(n_modules):
        next_m = (m + 1) % n_modules
        for _ in range(2):
            u = m * mod_size + int(rng.integers(0, mod_size))
            v = next_m * mod_size + int(rng.integers(0, mod_size))
            b[u, v] = b[v, u] = 1.0
    return b


def _make_erdos_renyi(n: int = 48, p: float = 0.2, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    upper = (rng.random((n, n)) < p).astype(np.float64)
    upper = np.triu(upper, k=1)
    return upper + upper.T


def test_maslov_sneppen_preserves_degree_sequence_and_invariants() -> None:
    b = _make_modular_ring_lattice(n_modules=4, mod_size=10, seed=3)
    rng = np.random.default_rng(42)
    b_null = maslov_sneppen_rewire(b, rng, n_swaps_factor=10)

    assert b_null.shape == b.shape
    np.testing.assert_array_equal(np.diag(b_null), 0.0)
    np.testing.assert_array_equal(b_null, b_null.T)
    assert set(np.unique(b_null)).issubset({0.0, 1.0})
    assert float(b_null.sum()) == float(b.sum())
    np.testing.assert_array_equal(b_null.sum(axis=1), b.sum(axis=1))
    # Confirm rewiring actually modified edge positions.
    assert not np.array_equal(b_null, b)


def test_synthetic_small_world_and_modularity_benchmarks() -> None:
    rng = np.random.default_rng(1234)

    b_mod = _make_modular_ring_lattice(n_modules=4, mod_size=12, seed=7)
    sw_mod = small_worldness(b_mod, rng, n_nulls=15, n_swaps_factor=10)
    q_mod, _ = louvain_modularity(b_mod, rng, n_restarts=10)
    assert sw_mod["sigma"] > 1.3
    assert q_mod > 0.4
    assert weighted_clustering_onnela(b_mod) == pytest.approx(binary_clustering(b_mod), abs=1e-12)

    b_er = _make_erdos_renyi(n=48, p=0.2, seed=11)
    sw_er = small_worldness(b_er, rng, n_nulls=15, n_swaps_factor=10)
    q_er, _ = louvain_modularity(b_er, rng, n_restarts=10)
    assert 0.7 < sw_er["sigma"] < 1.3
    assert q_er < 0.25

    # Disconnected sparse graph should never crash with inf/ZeroDivision.
    b_sparse = np.zeros((10, 10), dtype=np.float64)
    b_sparse[0, 1] = b_sparse[1, 0] = 1.0
    l_val, lcc_frac = characteristic_path_length(b_sparse)
    assert np.isfinite(l_val) and lcc_frac == pytest.approx(0.2)


def test_spatial_compactness_and_ei_distance_decomposition() -> None:
    grid = SpatialGrid3D(shape=(5, 4, 4), inhibitory_fraction=0.20)
    x_coords = grid.coords[:, 0]

    # Contiguous spatial split along x must be strongly compact (< 0.7).
    half_labels = (x_coords >= 2.5).astype(np.int64)
    c_local = module_spatial_compactness(half_labels, grid.distance_matrix)
    assert c_local < 0.7

    # Shuffled community labels must be near spatial randomness (~1.0).
    rng = np.random.default_rng(99)
    shuffled = rng.permutation(half_labels)
    c_rand = module_spatial_compactness(shuffled, grid.distance_matrix)
    assert 0.9 < c_rand < 1.1

    # Synthetic weight matrix checking exact presynaptic-column / postsynaptic-row convention.
    w = np.zeros((grid.n_neurons, grid.n_neurons), dtype=np.float64)
    e0, e1 = int(grid.excitatory_indices[0]), int(grid.excitatory_indices[1])
    i0, i1 = int(grid.inhibitory_indices[0]), int(grid.inhibitory_indices[1])
    dn = grid.distance_matrix_norm

    w[e1, e0] = 2.0   # E -> E
    w[i0, e0] = 3.0   # E -> I (target i0 row, source e0 col)
    w[e0, i0] = -4.0  # I -> E (target e0 row, source i0 col)
    w[i1, i0] = -5.0  # I -> I

    decomp = ei_weighted_distances(w, dn, grid.is_inhibitory)
    assert decomp["w_dist_EE"] == pytest.approx(float(dn[e1, e0]), abs=1e-12)
    assert decomp["w_dist_EI"] == pytest.approx(float(dn[i0, e0]), abs=1e-12)
    assert decomp["w_dist_IE"] == pytest.approx(float(dn[e0, i0]), abs=1e-12)
    assert decomp["w_dist_II"] == pytest.approx(float(dn[i1, i0]), abs=1e-12)
    expected_all = (2.0 * dn[e1, e0] + 3.0 * dn[i0, e0] + 4.0 * dn[e0, i0] + 5.0 * dn[i1, i0]) / 14.0
    assert decomp["w_dist_all"] == pytest.approx(float(expected_all), abs=1e-12)

    # Check top_k extraction matches exact directed edge budget and strength Gini.
    rng2 = np.random.default_rng(7)
    w_rand = rng2.normal(size=(80, 80))
    np.fill_diagonal(w_rand, 0.0)
    g_topk = extract_weight_graph(w_rand, mode="top_k", top_k_density=0.15)
    n_expected = int(round(0.15 * 80 * 79))
    assert int(np.sum(g_topk["A_dir"] > 0.0)) == n_expected
    np.testing.assert_array_equal(np.diag(g_topk["B"]), 0.0)
    np.testing.assert_array_equal(g_topk["B"], g_topk["B"].T)
    assert 0.0 <= strength_gini(g_topk["A_sym"]) <= 1.0

    decay = distance_decay_profile(w_rand, grid.distance_matrix, n_bins=7)
    assert len(decay["bin_centers"]) == 7
    assert int(np.sum(decay["counts"])) == 80 * 79


def test_checkpoint_roundtrip_and_non_negative_dale_zero(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    task_cfg = EvidencePriorConfig()
    model = ConstrainedLeakyRNN(RNNConfig(variant="se_dale", lambda_reg=0.1, seed=21))
    train_model(
        model,
        task_cfg,
        TrainConfig(steps=15, batch_size=32, lr=4e-3, use_cosine_lr=True, lr_min_ratio=0.05, eval_interval=15, seed=21),
    )

    viol_str = f"{model.max_dale_violation():.2e}"
    assert viol_str == "0.00e+00"

    ckpt_path = tmp_path / "m2_se_dale_seed21.pt"
    save_checkpoint(ckpt_path, model, extra_meta={"tag": "unit_test", "seed": 21})
    loaded, meta = load_checkpoint(ckpt_path)

    assert meta["tag"] == "unit_test"
    assert loaded.config == model.config
    assert loaded.max_dale_violation() == 0.0
    np.testing.assert_array_equal(loaded.grid.inhibitory_indices, model.grid.inhibitory_indices)

    batch = generate_trials(task_cfg, 16, np.random.default_rng(55))
    x = torch.from_numpy(batch.inputs)
    model.eval()
    with torch.no_grad():
        logits_orig, rates_orig = model(x, noise_std=0.0)
        logits_load, rates_load = loaded(x, noise_std=0.0)
    torch.testing.assert_close(logits_orig, logits_load, rtol=0.0, atol=0.0)
    torch.testing.assert_close(rates_orig, rates_load, rtol=0.0, atol=0.0)


def test_plot_milestone2_runs_from_cached_artifacts(tmp_path: Path) -> None:
    variants = ("dense", "l1", "dale", "se", "se_dale")
    sweep_csv = tmp_path / "sweep.csv"
    ens_csv = tmp_path / "ens.csv"
    decay_csv = tmp_path / "decay.csv"
    s0_npz = tmp_path / "seed0.npz"

    with sweep_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "lambda_reg", "sparsity", "gap_bits", "w_dist_norm"])
        w.writeheader()
        for v in ("dense", "dale"):
            w.writerow({"variant": v, "lambda_reg": 0.0, "sparsity": 0.02, "gap_bits": 0.005, "w_dist_norm": 1.0})
        for v in ("l1", "se", "se_dale"):
            for i, lam in enumerate((0.1, 1.0, 3.0)):
                w.writerow({
                    "variant": v,
                    "lambda_reg": lam,
                    "sparsity": 0.3 + 0.25 * i,
                    "gap_bits": 0.005 + 0.006 * i,
                    "w_dist_norm": 1.0 - (0.01 if v == "l1" else 0.12) * (i + 1),
                })

    with ens_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "variant", "seed", "sparsity", "gap_bits", "w_dist_norm",
                "w_dist_EE", "w_dist_EI", "w_dist_IE", "w_dist_II",
                "Q_topk", "sigma_topk", "compactness_topk", "gini_topk",
            ],
        )
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                w.writerow({
                    "variant": v, "seed": s, "sparsity": 0.7 if v in ("l1", "se", "se_dale") else 0.05,
                    "gap_bits": 0.01, "w_dist_norm": 0.8 if "se" in v else 1.0,
                    "w_dist_EE": 0.75, "w_dist_EI": 0.85, "w_dist_IE": 0.90, "w_dist_II": 0.80,
                    "Q_topk": 0.35 + 0.05 * s, "sigma_topk": 1.4 if "se" in v else 1.02,
                    "compactness_topk": 0.7 if "se" in v else 1.0, "gini_topk": 0.3,
                })

    with decay_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "bin_idx", "bin_mean_dist", "mean_abs_weight"])
        w.writeheader()
        for v in variants:
            for s in (0, 1):
                for b in range(7):
                    d = 1.0 + 0.7 * b
                    w.writerow({
                        "variant": v, "seed": s, "bin_idx": b,
                        "bin_mean_dist": d, "mean_abs_weight": 0.05 * np.exp(-0.5 * b) if "se" in v else 0.02,
                    })

    grid = SpatialGrid3D((5, 4, 4), 0.20)
    rng = np.random.default_rng(1)
    payload = {"coords": grid.coords, "is_inhibitory": grid.is_inhibitory}
    for v in ("l1", "se_dale"):
        w_mat = rng.normal(scale=0.05, size=(80, 80))
        np.fill_diagonal(w_mat, 0.0)
        payload[f"{v}_W_rec"] = w_mat
        payload[f"{v}_labels_topk"] = (grid.coords[:, 0] >= 2).astype(np.int64)
        payload[f"{v}_Q_topk"] = np.float64(0.35)
        payload[f"{v}_w_dist_norm"] = np.float64(0.8 if v == "se_dale" else 1.0)
    np.savez(s0_npz, **payload)

    out_p = tmp_path / "m2_wiring_pareto_sweep.png"
    out_t = tmp_path / "m2_brainlike_topology.png"
    plot_wiring_pareto_sweep(sweep_csv, ens_csv, out_p)
    plot_brainlike_topology(ens_csv, decay_csv, s0_npz, out_t)

    assert out_p.exists() and out_p.stat().st_size > 10_000
    assert out_t.exists() and out_t.stat().st_size > 10_000
