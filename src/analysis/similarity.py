"""Representational (Linear CKA), dynamical (Hankel DMD + DSA), and normative Bayes alignment."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, silhouette_score

from src.tasks.evidence_prior import EvidencePriorConfig, TrialBatch


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute debiased-free Linear CKA = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2:
        raise ValueError(f"Expected 2D arrays (M, N), got {xa.shape} and {ya.shape}.")
    if xa.shape[0] != ya.shape[0]:
        raise ValueError(f"Sample count mismatch: {xa.shape[0]} vs {ya.shape[0]}.")

    xc = xa - xa.mean(axis=0, keepdims=True)
    yc = ya - ya.mean(axis=0, keepdims=True)

    ytx = yc.T @ xc
    xtx = xc.T @ xc
    yty = yc.T @ yc

    hsic_xy = float(np.sum(ytx * ytx))
    hsic_xx = float(np.sum(xtx * xtx))
    hsic_yy = float(np.sum(yty * yty))

    denom = float(np.sqrt(hsic_xx * hsic_yy))
    if denom <= 1e-24:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def fit_autonomous_dmd(
    rates_delay: np.ndarray,
    n_pcs: int = 5,
    n_delays: int = 2,
    ridge: float = 1e-4,
) -> dict[str, Any]:
    """Fit trial-respecting Hankel DMD operator A on autonomous delay trajectories (B, T, N)."""
    r = np.asarray(rates_delay, dtype=np.float64)
    if r.ndim != 3:
        raise ValueError(f"Expected 3D array (B, T_aut, N), got {r.shape}.")
    batch_size, t_aut, n_neurons = r.shape
    if t_aut <= n_delays:
        raise ValueError(f"T_aut ({t_aut}) must exceed n_delays ({n_delays}).")

    flat = r.reshape(-1, n_neurons)
    flat_c = flat - flat.mean(axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(flat_c, full_matrices=False)
    s2 = s_vals * s_vals
    tot_var = float(np.sum(s2))
    k_eff = min(n_pcs, vt.shape[0])
    explained_var = float(np.sum(s2[:k_eff]) / tot_var) if tot_var > 1e-18 else 0.0

    proj = (flat_c @ vt[:k_eff].T).reshape(batch_size, t_aut, k_eff)

    # Trial-respecting Hankel delay embedding (never crosses trial boundaries).
    t_eff = t_aut - n_delays + 1
    hankel = np.concatenate(
        [proj[:, lag : lag + t_eff, :] for lag in range(n_delays)],
        axis=-1,
    )  # (B, t_eff, d)
    d = hankel.shape[2]

    x_t = hankel[:, :-1, :].reshape(-1, d)
    x_next = hankel[:, 1:, :].reshape(-1, d)

    # Intercept-corrected (affine) DMD: center X_t and X_{t+1} separately so a nonzero
    # global mean shift never induces a spurious |lam|=1.0 eigenvalue in Hankel embeddings,
    # while preserving trial-varying line-attractor modes (|lam|=1.0 when real).
    xt_mean = x_t.mean(axis=0, keepdims=True)
    xn_mean = x_next.mean(axis=0, keepdims=True)
    xt_c = x_t - xt_mean
    xn_c = x_next - xn_mean

    gram = xt_c.T @ xt_c + ridge * np.eye(d, dtype=np.float64)
    cross = xn_c.T @ xt_c
    # Solve (x_{t+1} - mu_{t+1}) = A (x_t - mu_t) in ridge least-squares sense.
    a_op = np.linalg.solve(gram.T, cross.T).T

    pred = xt_c @ a_op.T + xn_mean
    ss_res = float(np.sum((x_next - pred) ** 2))
    ss_tot = float(np.sum(xn_c * xn_c))
    r2_dmd = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 0.0

    eigs = np.linalg.eigvals(a_op)
    order = np.argsort(-np.abs(eigs))
    eigs_sorted = eigs[order]
    eig_mags = np.abs(eigs_sorted)
    lam1_mag = float(eig_mags[0]) if len(eig_mags) > 0 else 0.0
    lam2_mag = float(eig_mags[1]) if len(eig_mags) > 1 else 0.0

    return {
        "A": a_op,
        "eigs": eigs_sorted,
        "eig_mags": eig_mags,
        "lam1_mag": lam1_mag,
        "lam2_mag": lam2_mag,
        "max_unstable_excess": float(max(0.0, lam1_mag - 1.0)),
        "r2_dmd": r2_dmd,
        "explained_var": explained_var,
    }


def dsa_procrustes_distance_matrix(
    operators: np.ndarray,
    n_restarts: int = 4,
    n_steps: int = 250,
    lr: float = 0.08,
    seed: int = 0,
) -> np.ndarray:
    """Compute symmetric orthogonal Procrustes DSA matrix min_{C in O(d)} ||A_i - C A_j C^T||_F.

    Batches all unique upper-triangular pairs in PyTorch and searches both connected
    components of O(d): det(C) = +1 (SO(d)) and det(C) = -1 (S @ SO(d)).
    """
    ops_np = np.asarray(operators, dtype=np.float64)
    if ops_np.ndim != 3 or ops_np.shape[1] != ops_np.shape[2]:
        raise ValueError(f"Expected operators of shape (M, d, d), got {ops_np.shape}.")
    m, d, _ = ops_np.shape
    dist = np.zeros((m, m), dtype=np.float64)
    if m < 2:
        return dist

    iu, iv = np.triu_indices(m, k=1)
    n_pairs = len(iu)

    a_i = torch.from_numpy(ops_np[iu].astype(np.float32))  # (P, d, d)
    a_j = torch.from_numpy(ops_np[iv].astype(np.float32))  # (P, d, d)

    # Fixed reflection matrix S = diag(-1, 1, ..., 1) covering det(C) = -1 component.
    s_vec = torch.ones(d, dtype=torch.float32)
    s_vec[0] = -1.0
    s_mat = torch.diag(s_vec).unsqueeze(0)  # (1, d, d)

    best_dists = torch.full((n_pairs,), float("inf"), dtype=torch.float32)
    n_runs = max(2, int(n_restarts))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for r_idx in range(n_runs):
        use_reflection = (r_idx % 2 == 1)
        init_scale = 0.05 if r_idx < 2 else 0.75
        raw_k = torch.randn((n_pairs, d, d), generator=gen, dtype=torch.float32) * init_scale
        k_param = torch.nn.Parameter(raw_k)
        opt = torch.optim.Adam([k_param], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)

        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            skew = 0.5 * (k_param - k_param.transpose(-1, -2))
            c = torch.linalg.matrix_exp(skew)
            if use_reflection:
                c = torch.matmul(s_mat, c)
            diff = a_i - torch.matmul(torch.matmul(c, a_j), c.transpose(-1, -2))
            frob_sq = torch.sum(diff * diff, dim=(-2, -1))
            loss = torch.sum(frob_sq)
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            skew = 0.5 * (k_param - k_param.transpose(-1, -2))
            c = torch.linalg.matrix_exp(skew)
            if use_reflection:
                c = torch.matmul(s_mat, c)
            diff = a_i - torch.matmul(torch.matmul(c, a_j), c.transpose(-1, -2))
            d_run = torch.sqrt(torch.sum(diff * diff, dim=(-2, -1)).clamp_min(0.0))
            best_dists = torch.minimum(best_dists, d_run)

    vals = best_dists.numpy().astype(np.float64)
    dist[iu, iv] = vals
    dist[iv, iu] = vals
    return dist


def normalize_dsa_matrix(d_dsa: np.ndarray, operators: np.ndarray) -> np.ndarray:
    """Normalize DSA distances by geometric mean Frobenius norms sqrt(||A_i||_F ||A_j||_F)."""
    d = np.asarray(d_dsa, dtype=np.float64)
    ops = np.asarray(operators, dtype=np.float64)
    norms = np.array([float(np.linalg.norm(a, ord="fro")) for a in ops], dtype=np.float64)
    denom = np.sqrt(norms[:, None] * norms[None, :])
    out = np.where(denom > 1e-12, d / np.where(denom > 1e-12, denom, 1.0), 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def eigenvalue_spectrum_distance_matrix(operators: np.ndarray) -> np.ndarray:
    """Exact Hungarian-matched complex eigenvalue spectrum distance matrix."""
    ops = np.asarray(operators, dtype=np.float64)
    m = ops.shape[0]
    eigs_list = [np.linalg.eigvals(ops[i]) for i in range(m)]
    dist = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        ei = eigs_list[i]
        for j in range(i + 1, m):
            ej = eigs_list[j]
            cost = np.abs(ei[:, None] - ej[None, :])
            ri, ci = linear_sum_assignment(cost)
            val = float(np.sqrt(np.sum(cost[ri, ci] ** 2)))
            dist[i, j] = dist[j, i] = val
    return dist


def running_bayes_log_odds(
    batch: TrialBatch,
    config: EvidencePriorConfig,
) -> np.ndarray:
    """Compute exact marginal Bayesian log-posterior-odds L_t of shape (B, T)."""
    n_trials = batch.batch_size
    t_total = config.total_steps
    ev_slice = config.evidence_slice
    cohs = np.asarray(config.coherence_levels, dtype=np.float64)
    obs_var = float(config.obs_std) ** 2

    prior = np.asarray(batch.priors, dtype=np.float64)
    if np.any((prior <= 0.0) | (prior >= 1.0)):
        raise ValueError("priors must lie strictly in (0, 1).")
    log_prior_odds = np.log(prior / (1.0 - prior))

    ev = np.asarray(batch.evidence_streams, dtype=np.float64)
    cum_ev = np.cumsum(ev, axis=1)  # (B, M)

    log_odds = np.empty((n_trials, t_total), dtype=np.float64)
    # Prior cue window holds pure prior log-odds.
    log_odds[:, config.prior_cue_slice] = log_prior_odds[:, None]

    # Evidence window updates exact marginal posterior at each incoming sample.
    for offset in range(config.evidence_steps):
        m = float(offset + 1)
        s_m = cum_ev[:, offset : offset + 1]  # (B, 1)
        quad = 0.5 * m * (cohs[None, :] ** 2)
        ll_pos = (s_m * cohs[None, :] - quad) / obs_var
        ll_neg = (-s_m * cohs[None, :] - quad) / obs_var
        log_odds[:, ev_slice.start + offset] = (
            log_prior_odds + logsumexp(ll_pos, axis=1) - logsumexp(ll_neg, axis=1)
        )

    # Delay and readout windows hold final evidence posterior constant.
    log_odds[:, ev_slice.stop :] = log_odds[:, ev_slice.stop - 1 : ev_slice.stop]
    return log_odds


def bayes_linear_decoding_r2(
    rates: np.ndarray,
    log_odds: np.ndarray,
    alpha: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Compute held-out Ridge R^2(t) decoding running exact Bayes log-odds from population rates."""
    r = np.asarray(rates, dtype=np.float64)
    y = np.asarray(log_odds, dtype=np.float64)
    b, t_len, _ = r.shape
    perm = np.random.default_rng(seed).permutation(b)
    split = b // 2
    tr_idx, te_idx = perm[:split], perm[split:]

    r2_curve = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        y_te = y[te_idx, t]
        if np.std(y_te) < 1e-12:
            r2_curve[t] = 0.0
            continue
        reg = Ridge(alpha=alpha)
        reg.fit(r[tr_idx, t, :], y[tr_idx, t])
        pred = reg.predict(r[te_idx, t, :])
        r2_curve[t] = float(r2_score(y_te, pred))
    return r2_curve


def within_between_separability(
    dist_mat: np.ndarray,
    variants: list[str],
) -> dict[str, float]:
    """Compute mean within/between dissimilarity, ratio, and silhouette score."""
    d = np.asarray(dist_mat, dtype=np.float64).copy()
    np.fill_diagonal(d, 0.0)
    m = len(variants)
    iu, iv = np.triu_indices(m, k=1)
    same = np.array([variants[i] == variants[j] for i, j in zip(iu, iv)], dtype=bool)
    vals = d[iu, iv]
    mean_within = float(np.mean(vals[same])) if np.any(same) else float("nan")
    mean_between = float(np.mean(vals[~same])) if np.any(~same) else float("nan")
    ratio = float(mean_between / mean_within) if (np.isfinite(mean_within) and mean_within > 1e-12) else float("nan")

    unique_v = sorted(set(variants))
    if len(unique_v) >= 2 and np.any(same):
        lbl_map = {v: i for i, v in enumerate(unique_v)}
        labels = np.array([lbl_map[v] for v in variants], dtype=np.int64)
        sil = float(silhouette_score(d, labels, metric="precomputed"))
    else:
        sil = float("nan")

    return {
        "mean_within": mean_within,
        "mean_between": mean_between,
        "separability_ratio": ratio,
        "silhouette": sil,
    }


def architecture_mean_matrix(
    mat: np.ndarray,
    variants: list[str],
    variant_order: tuple[str, ...],
    exclude_diag_within: bool = True,
) -> np.ndarray:
    """Aggregate an (M, M) matrix into a (V, V) architecture-averaged matrix."""
    arr = np.asarray(mat, dtype=np.float64)
    v_len = len(variant_order)
    out = np.zeros((v_len, v_len), dtype=np.float64)
    var_arr = np.asarray(variants)
    for i, vi in enumerate(variant_order):
        idx_i = np.flatnonzero(var_arr == vi)
        for j, vj in enumerate(variant_order):
            idx_j = np.flatnonzero(var_arr == vj)
            block = arr[np.ix_(idx_i, idx_j)]
            if i == j and exclude_diag_within and len(idx_i) > 1:
                mask = ~np.eye(len(idx_i), dtype=bool)
                out[i, j] = float(np.mean(block[mask]))
            else:
                out[i, j] = float(np.mean(block))
    return out
