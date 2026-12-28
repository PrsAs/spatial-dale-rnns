"""Comprehensive unit and smoke tests for Milestone 1 of spatial-dale-rnns."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import expit, logsumexp

from src.models import (
    MODEL_VARIANTS,
    ConstrainedLeakyRNN,
    RNNConfig,
    SpatialGrid3D,
    TrainConfig,
    evaluate_model,
    train_model,
)
from src.tasks import (
    EvidencePriorConfig,
    bayes_posterior_right,
    binary_cross_entropy,
    compute_psychometric_curves,
    evaluate_bayes_observer,
    generate_trials,
)


def _evidence_only_probs(
    evidence_streams: np.ndarray,
    config: EvidencePriorConfig,
) -> np.ndarray:
    """Naive observer that ignores prior cues (assumes fixed p_prior = 0.5)."""
    neutral_priors = np.full(evidence_streams.shape[0], 0.5, dtype=np.float64)
    return bayes_posterior_right(evidence_streams, neutral_priors, config)


def test_task_reproducibility_and_encoding_invariants() -> None:
    cfg = EvidencePriorConfig()
    b1 = generate_trials(cfg, 256, np.random.default_rng(123))
    b2 = generate_trials(cfg, 256, np.random.default_rng(123))

    np.testing.assert_array_equal(b1.inputs, b2.inputs)
    np.testing.assert_array_equal(b1.targets, b2.targets)
    np.testing.assert_array_equal(b1.coherences, b2.coherences)
    np.testing.assert_array_equal(b1.priors, b2.priors)
    np.testing.assert_array_equal(b1.evidence_streams, b2.evidence_streams)

    # Exact shapes and step windows.
    assert b1.inputs.shape == (256, 30, 4)
    assert b1.evidence_streams.shape == (256, 15)
    assert set(np.unique(b1.targets)).issubset({0.0, 1.0})

    # Prior cue window: u2 = p_prior, u3 = 1 - p_prior, evidence channels = 0.
    prior_win = b1.inputs[:, cfg.prior_cue_slice, :]
    np.testing.assert_array_equal(prior_win[:, :, 0], 0.0)
    np.testing.assert_array_equal(prior_win[:, :, 1], 0.0)
    np.testing.assert_array_equal(
        prior_win[:, :, 2],
        np.broadcast_to(b1.priors[:, None], (256, cfg.prior_cue_steps)),
    )
    np.testing.assert_allclose(
        prior_win[:, :, 3],
        np.broadcast_to(1.0 - b1.priors[:, None], (256, cfg.prior_cue_steps)),
        atol=1e-7,
    )

    # Prior channels MUST be identically 0.0 after t = 4.
    np.testing.assert_array_equal(b1.inputs[:, 5:, 2:], 0.0)

    # Evidence window: lossless non-negative opponent encoding u0 - u1 == s_t.
    ev_win = b1.inputs[:, cfg.evidence_slice, :]
    u0, u1 = ev_win[:, :, 0], ev_win[:, :, 1]
    assert np.all(u0 >= 0.0)
    assert np.all(u1 >= 0.0)
    assert np.all((u0 == 0.0) | (u1 == 0.0))
    np.testing.assert_array_equal(u0 - u1, b1.evidence_streams)

    # Delay and readout windows: all 4 input channels identically 0.0.
    np.testing.assert_array_equal(b1.inputs[:, cfg.delay_slice, :], 0.0)
    np.testing.assert_array_equal(b1.inputs[:, cfg.readout_slice, :], 0.0)


def test_bayes_observer_exactness_calibration_and_dominance() -> None:
    cfg = EvidencePriorConfig()
    rng = np.random.default_rng(2026)
    batch = generate_trials(cfg, 60_000, rng)
    result = evaluate_bayes_observer(batch, cfg)

    probs = np.asarray(result["probs"], dtype=np.float64)
    targets = batch.targets.astype(np.float64)

    # Cross-check vectorized formula against explicit per-trial logsumexp loop on a subset.
    cohs = np.asarray(cfg.coherence_levels, dtype=np.float64)
    m = cfg.evidence_steps
    var = cfg.obs_std**2
    for i in range(25):
        s_sum = float(np.sum(batch.evidence_streams[i].astype(np.float64)))
        ll_pos = [(c * s_sum - 0.5 * m * c**2) / var for c in cohs]
        ll_neg = [(-c * s_sum - 0.5 * m * c**2) / var for c in cohs]
        p = float(batch.priors[i])
        odds = np.log(p / (1.0 - p)) + logsumexp(ll_pos) - logsumexp(ll_neg)
        assert probs[i] == pytest.approx(float(expit(odds)), abs=1e-12)

    # Empirical calibration check across posterior probability bins.
    edges = np.linspace(0.0, 1.0, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        assert int(np.sum(mask)) >= 500
        mean_pred = float(np.mean(probs[mask]))
        mean_emp = float(np.mean(targets[mask]))
        # Standard error <= 0.5 / sqrt(n) ~ 0.022; 0.025 gives generous >3-sigma margin.
        assert abs(mean_pred - mean_emp) < 0.025

    # Exact Bayes observer must strictly beat evidence-only and prior-only observers on BCE.
    bayes_bits = float(result["bce_bits"])
    ev_only_bits = binary_cross_entropy(targets, _evidence_only_probs(batch.evidence_streams, cfg))[1]
    prior_only_bits = binary_cross_entropy(targets, batch.priors)[1]
    assert bayes_bits < ev_only_bits - 0.02
    assert bayes_bits < prior_only_bits - 0.05

    # Psychometric helper groups by all 3 prior levels and orders coherences cleanly.
    curves = compute_psychometric_curves(batch.signed_coherences, batch.priors, probs)
    assert set(curves.keys()) == {0.2, 0.5, 0.8}
    for p_level, curve in curves.items():
        assert len(curve["signed_coherences"]) == 9
        assert np.all(np.diff(curve["signed_coherences"]) > 0.0)
        assert np.all(np.diff(curve["mean_prob"]) > 0.0)  # strictly monotone with signed coherence
    # At zero coherence, higher prior must produce higher P(choose right).
    zero_idx = 4
    assert curves[0.2]["mean_prob"][zero_idx] < curves[0.5]["mean_prob"][zero_idx] < curves[0.8]["mean_prob"][zero_idx]


def test_spatial_grid_geometry_and_stratified_ei() -> None:
    grid = SpatialGrid3D(shape=(5, 4, 4), inhibitory_fraction=0.20)
    assert grid.n_neurons == 80
    assert grid.n_excitatory == 64
    assert grid.n_inhibitory == 16
    assert grid.coords.shape == (80, 3)

    d = grid.distance_matrix
    assert d.shape == (80, 80)
    np.testing.assert_array_equal(np.diag(d), 0.0)
    np.testing.assert_allclose(d, d.T, atol=1e-12)
    assert np.all(d[grid.offdiag_mask] > 0.0)
    assert np.mean(grid.distance_matrix_norm[grid.offdiag_mask]) == pytest.approx(1.0, abs=1e-12)

    # Disjoint E/I partition with exact Dale mask columns.
    assert len(np.intersect1d(grid.excitatory_indices, grid.inhibitory_indices)) == 0
    assert np.all(grid.dale_sign_mask[:, grid.excitatory_indices] == 1.0)
    assert np.all(grid.dale_sign_mask[:, grid.inhibitory_indices] == -1.0)
    np.testing.assert_array_equal(np.diag(grid.no_self_mask), 0.0)
    assert np.all(grid.no_self_mask[grid.offdiag_mask] == 1.0)

    # Stratified check: inhibitory neurons must span all x, y, and z layers (not clumped).
    inh_coords = grid.coords[grid.inhibitory_indices].astype(int)
    for axis, size in enumerate(grid.shape):
        counts = np.bincount(inh_coords[:, axis], minlength=size)
        assert np.all(counts >= 2), f"Inhibitory neurons clumped on axis {axis}: {counts}"

    # Minimum pairwise distance between inhibitory neurons must exceed nearest neighbor (1.0).
    d_ii = d[np.ix_(grid.inhibitory_indices, grid.inhibitory_indices)]
    assert float(np.min(d_ii[d_ii > 0.0])) > 1.0

    # E and I populations must have matched mean outgoing distance (no boundary/corner confound).
    dn = grid.distance_matrix_norm
    mean_d_e = float(np.mean([dn[:, j][grid.offdiag_mask[:, j]].mean() for j in grid.excitatory_indices]))
    mean_d_i = float(np.mean([dn[:, j][grid.offdiag_mask[:, j]].mean() for j in grid.inhibitory_indices]))
    assert abs(mean_d_i - mean_d_e) < 0.01


def test_model_reproducibility_and_dale_zero_diag_after_adam_steps() -> None:
    torch.set_num_threads(1)
    task_cfg = EvidencePriorConfig()

    # Exact forward reproducibility given identical seed.
    batch = generate_trials(task_cfg, 16, np.random.default_rng(77))
    x = torch.from_numpy(batch.inputs)

    m1 = ConstrainedLeakyRNN(RNNConfig(variant="se_dale", lambda_reg=1e-2, seed=99))
    m2 = ConstrainedLeakyRNN(RNNConfig(variant="se_dale", lambda_reg=1e-2, seed=99))
    torch.manual_seed(99)
    out1, r1 = m1(x)
    torch.manual_seed(99)
    out2, r2 = m2(x)
    torch.testing.assert_close(out1, out2)
    torch.testing.assert_close(r1, r2)

    # Verify E/I balanced Dale initialization stays within spectral radius bound.
    for variant in ("dale", "se_dale"):
        m_init = ConstrainedLeakyRNN(RNNConfig(variant=variant, seed=42))
        assert m_init.spectral_radius() <= 1.05 + 1e-6
        assert m_init.max_dale_violation() == 0.0

    # Strict Dale's law and zero-diagonal invariants after 20 Adam steps.
    for variant in ("dale", "se_dale"):
        cfg = RNNConfig(variant=variant, lambda_reg=1e-2, seed=11)
        model = ConstrainedLeakyRNN(cfg)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        rng = np.random.default_rng(11)
        torch.manual_seed(11)

        model.train()
        for _ in range(20):
            tb = generate_trials(task_cfg, 32, rng)
            opt.zero_grad(set_to_none=True)
            logits, rates = model(torch.from_numpy(tb.inputs))
            targets_t = torch.from_numpy(tb.targets)[:, None].expand(-1, task_cfg.readout_steps)
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits[:, task_cfg.readout_slice], targets_t
                )
                + model.structural_loss()
                + model.rate_loss(rates)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.project_constraints()

        w_eff = model.effective_W_rec().detach().numpy()
        np.testing.assert_array_equal(np.diag(w_eff), 0.0)
        assert np.all(w_eff[:, model.grid.excitatory_indices] >= 0.0)
        assert np.all(w_eff[:, model.grid.inhibitory_indices] <= 0.0)
        assert model.max_dale_violation() == 0.0


def test_spatial_wiring_penalty_gradient_prefers_short_edges() -> None:
    torch.set_num_threads(1)
    for variant in ("se", "se_dale"):
        model = ConstrainedLeakyRNN(RNNConfig(variant=variant, lambda_reg=0.1, seed=5))
        with torch.no_grad():
            model.W_rec_raw.fill_(0.05)
            model.project_constraints()

        loss = model.structural_loss()
        loss.backward()
        grad = model.W_rec_raw.grad.detach().numpy()
        dist = model.grid.distance_matrix

        # Find a near and a far off-diagonal pair; ensure both columns are positive-signed
        # so dL/dW_raw directly equals dL/d|W_eff|.
        exc_cols = model.grid.excitatory_indices
        i_ref = int(exc_cols[0])
        other_exc = exc_cols[exc_cols != i_ref]
        j_near = int(other_exc[np.argmin(dist[i_ref, other_exc])])
        j_far = int(other_exc[np.argmax(dist[i_ref, other_exc])])

        assert dist[i_ref, j_far] > dist[i_ref, j_near]
        assert grad[i_ref, j_far] > grad[i_ref, j_near] > 0.0
        assert (grad[i_ref, j_far] / grad[i_ref, j_near]) == pytest.approx(
            dist[i_ref, j_far] / dist[i_ref, j_near], rel=1e-5
        )


@pytest.mark.parametrize("variant", MODEL_VARIANTS)
def test_smoke_training_all_variants(variant: str) -> None:
    torch.set_num_threads(1)
    task_cfg = EvidencePriorConfig()
    lam = 1e-2 if variant in ("l1", "se", "se_dale") else 0.0
    model = ConstrainedLeakyRNN(RNNConfig(variant=variant, lambda_reg=lam, seed=42))
    val_batch = generate_trials(task_cfg, 256, np.random.default_rng(500))
    history = train_model(
        model,
        task_cfg,
        TrainConfig(steps=40, batch_size=64, lr=5e-3, eval_interval=20, seed=42),
        val_batch=val_batch,
    )
    metrics = evaluate_model(model, val_batch, task_cfg)

    assert np.all(np.isfinite(history.train_total_loss))
    assert np.all(np.isfinite(history.val_bce_bits))
    assert history.val_bce_bits[-1] < history.val_bce_bits[0]
    assert np.isfinite(metrics["bce_bits"])
    np.testing.assert_array_equal(np.diag(model.effective_W_rec().detach().numpy()), 0.0)
    if variant in ("dale", "se_dale"):
        assert metrics["max_dale_violation"] == 0.0
