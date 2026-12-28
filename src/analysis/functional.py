"""Functional selectivity, 3D spatial topography (Moran's I), and dimensionality metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import spearmanr

from src.models.constrained_rnn import ConstrainedLeakyRNN
from src.tasks.evidence_prior import EvidencePriorConfig, TrialBatch


def get_phase_slices(task_config: EvidencePriorConfig) -> dict[str, slice]:
    """Return canonical trial phase slices (plus late_evidence window t=12..19)."""
    ev = task_config.evidence_slice
    late_start = ev.start + (ev.stop - ev.start) // 2  # 5 + 7 = 12 for default M=15
    return {
        "prior_cue": task_config.prior_cue_slice,
        "evidence": ev,
        "late_evidence": slice(late_start, ev.stop),
        "delay": task_config.delay_slice,
        "readout": task_config.readout_slice,
        "evid_delay": slice(ev.start, task_config.delay_slice.stop),
    }


def collect_trajectories(
    model: ConstrainedLeakyRNN,
    batch: TrialBatch,
    task_config: EvidencePriorConfig | None = None,
    noise_std: float = 0.0,
    return_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run controlled forward pass returning (rates (B,T,N), probs (B,)[, mean_logits (B,)])."""
    readout_slice = (
        task_config.readout_slice if task_config is not None else slice(-5, None)
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            inputs_t = torch.from_numpy(batch.inputs)
            logits, rates = model(inputs_t, noise_std=noise_std)
            mean_logits = logits[:, readout_slice].mean(dim=1)
            rates_np = rates.cpu().numpy().astype(np.float64)
            mean_logits_np = mean_logits.cpu().numpy().astype(np.float64)
    finally:
        if was_training:
            model.train()
    probs_np = expit(mean_logits_np)
    if return_logits:
        return rates_np, probs_np, mean_logits_np
    return rates_np, probs_np


def _standardize_columns(x: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    valid = (std.squeeze(0) >= eps)
    x_std = np.zeros_like(x, dtype=np.float64)
    if np.any(valid):
        x_std[:, valid] = (x[:, valid] - mean[:, valid]) / std[:, valid]
    return x_std, valid


def _standardized_ols(
    predictors: np.ndarray,
    responses: np.ndarray,
    std_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardized OLS slopes (P, N) with near-silent neurons cleanly set to 0.0."""
    x_std, _ = _standardize_columns(np.asarray(predictors, dtype=np.float64), eps=1e-12)
    y = np.asarray(responses, dtype=np.float64)
    y_std, active = _standardize_columns(y, eps=std_eps)

    n_pred = x_std.shape[1]
    n_neurons = y.shape[1]
    betas = np.zeros((n_pred, n_neurons), dtype=np.float64)
    if np.any(active):
        coef, *_ = np.linalg.lstsq(x_std, y_std[:, active], rcond=None)
        betas[:, active] = coef
    return betas, active


def compute_neuron_selectivity(
    rates: np.ndarray,
    batch: TrialBatch,
    probs: np.ndarray,
    task_config: EvidencePriorConfig,
    is_inhibitory: np.ndarray,
    mixed_thresh: float = 0.15,
    std_eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute phase-matched and joint neuron-level selectivity, MSI, and E/I summaries."""
    phases = get_phase_slices(task_config)
    inh = np.asarray(is_inhibitory, dtype=bool)
    exc = ~inh

    prior_c = (batch.priors.astype(np.float64) - 0.5)[:, None]
    cum_ev = np.sum(batch.evidence_streams.astype(np.float64), axis=1, keepdims=True)
    choice_b = (np.asarray(probs, dtype=np.float64) >= 0.5).astype(np.float64)[:, None]

    x_prior = prior_c
    x_choice = choice_b
    x_pe = np.hstack([prior_c, cum_ev])
    x_joint = np.hstack([prior_c, cum_ev, choice_b])

    r_cue = rates[:, phases["prior_cue"], :].mean(axis=1)
    r_late_ev = rates[:, phases["late_evidence"], :].mean(axis=1)
    r_delay = rates[:, phases["delay"], :].mean(axis=1)
    r_readout = rates[:, phases["readout"], :].mean(axis=1)

    # Overall active mask across task-engaged epochs (evidence + delay + readout).
    r_active_ref = rates[:, phases["evidence"].start : phases["readout"].stop, :]
    active_all = r_active_ref.reshape(-1, rates.shape[2]).std(axis=0) >= std_eps

    # Phase-matched regressions.
    b_cue, act_cue = _standardized_ols(x_prior, r_cue, std_eps=std_eps)
    beta_prior_cue = b_cue[0]

    b_late_pe, act_late = _standardized_ols(x_pe, r_late_ev, std_eps=std_eps)
    beta_prior_late_ev = b_late_pe[0]
    beta_evid_late = b_late_pe[1]

    b_delay_pe, act_delay = _standardized_ols(x_pe, r_delay, std_eps=std_eps)
    beta_prior_delay = b_delay_pe[0]
    beta_evid_delay = b_delay_pe[1]

    b_readout, act_readout = _standardized_ols(x_choice, r_readout, std_eps=std_eps)
    beta_choice_readout = b_readout[0]

    # Joint 3-predictor regressions (prior, cum_evidence, choice).
    b_late_joint, _ = _standardized_ols(x_joint, r_late_ev, std_eps=std_eps)
    b_delay_joint, _ = _standardized_ols(x_joint, r_delay, std_eps=std_eps)

    def _msi_stats(bp: np.ndarray, be: np.ndarray, act: np.ndarray) -> tuple[float, float, np.ndarray]:
        msi_vec = (2.0 * np.abs(bp) * np.abs(be)) / (bp * bp + be * be + 1e-12)
        if not np.any(act):
            return 0.0, 0.0, msi_vec
        mean_msi = float(np.mean(msi_vec[act]))
        mixed_frac = float(np.mean((np.abs(bp[act]) > mixed_thresh) & (np.abs(be[act]) > mixed_thresh)))
        return mean_msi, mixed_frac, msi_vec

    msi_delay, mixed_frac_delay, msi_vec_delay = _msi_stats(
        beta_prior_delay, beta_evid_delay, act_delay
    )
    msi_late_ev, mixed_frac_late_ev, _ = _msi_stats(
        beta_prior_late_ev, beta_evid_late, act_late
    )

    mean_rate_per_neuron = rates.mean(axis=(0, 1))

    def _subpop_mean(arr: np.ndarray, mask: np.ndarray) -> float:
        return float(np.mean(arr[mask])) if np.any(mask) else float("nan")

    return {
        "beta_prior_cue": beta_prior_cue,
        "beta_prior_delay": beta_prior_delay,
        "beta_evid_delay": beta_evid_delay,
        "beta_prior_late_ev": beta_prior_late_ev,
        "beta_evid_late": beta_evid_late,
        "beta_choice_readout": beta_choice_readout,
        "abs_beta_choice_readout": np.abs(beta_choice_readout),
        "beta_prior_delay_joint": b_delay_joint[0],
        "beta_evid_delay_joint": b_delay_joint[1],
        "beta_choice_delay_joint": b_delay_joint[2],
        "beta_prior_late_joint": b_late_joint[0],
        "beta_evid_late_joint": b_late_joint[1],
        "beta_choice_late_joint": b_late_joint[2],
        "msi_vec_delay": msi_vec_delay,
        "active_mask": active_all,
        "active_mask_cue": act_cue,
        "active_mask_late_ev": act_late,
        "active_mask_delay": act_delay,
        "active_mask_readout": act_readout,
        "active_fraction": float(np.mean(active_all)),
        "active_fraction_E": _subpop_mean(active_all.astype(np.float64), exc),
        "active_fraction_I": _subpop_mean(active_all.astype(np.float64), inh),
        "msi_delay": msi_delay,
        "mixed_frac_delay": mixed_frac_delay,
        "msi_late_ev": msi_late_ev,
        "mixed_frac_late_ev": mixed_frac_late_ev,
        "abs_beta_prior_E": _subpop_mean(np.abs(beta_prior_delay), exc),
        "abs_beta_prior_I": _subpop_mean(np.abs(beta_prior_delay), inh),
        "abs_beta_evid_E": _subpop_mean(np.abs(beta_evid_late), exc),
        "abs_beta_evid_I": _subpop_mean(np.abs(beta_evid_late), inh),
        "abs_beta_choice_E": _subpop_mean(np.abs(beta_choice_readout), exc),
        "abs_beta_choice_I": _subpop_mean(np.abs(beta_choice_readout), inh),
        "mean_rate_E": _subpop_mean(mean_rate_per_neuron, exc),
        "mean_rate_I": _subpop_mean(mean_rate_per_neuron, inh),
        "mean_rate_all": float(np.mean(mean_rate_per_neuron)),
    }


def morans_i(
    values: np.ndarray,
    d_raw: np.ndarray,
    sigma_s: float = 1.5,
    n_perms: int = 500,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Compute Gaussian-kernel Moran's I with vectorized permutation null."""
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(d_raw, dtype=np.float64)
    n = v.shape[0]
    if d.shape != (n, n) or v.ndim != 1:
        raise ValueError(f"Incompatible shapes: values={v.shape}, d_raw={d.shape}.")
    if sigma_s <= 0.0:
        raise ValueError(f"sigma_s must be positive, got {sigma_s}.")

    w = np.exp(-(d * d) / (2.0 * sigma_s * sigma_s))
    np.fill_diagonal(w, 0.0)
    s0 = float(np.sum(w))
    z = v - float(np.mean(v))
    denom = float(np.dot(z, z))

    if n < 2 or s0 <= 0.0 or denom <= 1e-15:
        return {
            "I": 0.0,
            "I_null_mean": 0.0,
            "I_null_std": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
        }

    scale = float(n) / (s0 * denom)
    i_obs = float(scale * np.dot(z, w @ z))

    if n_perms <= 0:
        return {
            "I": i_obs,
            "I_null_mean": float("nan"),
            "I_null_std": float("nan"),
            "z_score": float("nan"),
            "p_value": float("nan"),
        }

    gen = rng if rng is not None else np.random.default_rng(0)
    z_perms = gen.permuted(np.broadcast_to(z, (n_perms, n)).copy(), axis=1)
    i_null = scale * np.sum((z_perms @ w) * z_perms, axis=1)

    null_mean = float(np.mean(i_null))
    null_std = float(np.std(i_null, ddof=1)) if n_perms > 1 else 0.0
    z_score = float((i_obs - null_mean) / null_std) if null_std > 1e-15 else 0.0
    exceed = int(np.sum(np.abs(i_null - null_mean) >= abs(i_obs - null_mean) - 1e-15))
    p_value = float((1 + exceed) / (n_perms + 1))

    return {
        "I": i_obs,
        "I_null_mean": null_mean,
        "I_null_std": null_std,
        "z_score": z_score,
        "p_value": p_value,
    }


def functional_distance_decay(
    rates: np.ndarray,
    d_raw: np.ndarray,
    task_config: EvidencePriorConfig | None = None,
    n_bins: int = 7,
    std_eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute pairwise Pearson correlation vs. 3D Euclidean distance over active neurons."""
    if task_config is not None:
        s = get_phase_slices(task_config)["evid_delay"]
    else:
        s = slice(5, 25)
    r_flat = np.asarray(rates[:, s, :], dtype=np.float64).reshape(-1, rates.shape[2])
    d = np.asarray(d_raw, dtype=np.float64)
    n = d.shape[0]
    offdiag = ~np.eye(n, dtype=bool)
    edges = np.linspace(float(d[offdiag].min()), float(d[offdiag].max()), n_bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    stds = r_flat.std(axis=0)
    active_idx = np.flatnonzero(stds >= std_eps)
    n_active = len(active_idx)

    bin_mean_dist = np.full(n_bins, np.nan, dtype=np.float64)
    mean_abs_corr = np.full(n_bins, np.nan, dtype=np.float64)
    sem_abs_corr = np.full(n_bins, np.nan, dtype=np.float64)
    mean_corr = np.full(n_bins, np.nan, dtype=np.float64)
    sem_corr = np.full(n_bins, np.nan, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    if n_active < 2:
        return {
            "bin_edges": edges,
            "bin_centers": bin_centers,
            "bin_mean_dist": bin_mean_dist,
            "mean_abs_corr": mean_abs_corr,
            "sem_abs_corr": sem_abs_corr,
            "mean_corr": mean_corr,
            "sem_corr": sem_corr,
            "counts": counts,
            "spearman_rho_abs": 0.0,
            "spearman_p_abs": 1.0,
            "spearman_rho_signed": 0.0,
            "spearman_p_signed": 1.0,
            "n_active": n_active,
        }

    r_act = r_flat[:, active_idx]
    r_act = (r_act - r_act.mean(axis=0, keepdims=True)) / r_act.std(axis=0, keepdims=True)
    corr_mat = (r_act.T @ r_act) / float(r_act.shape[0])
    corr_mat = np.clip(corr_mat, -1.0, 1.0)
    d_act = d[np.ix_(active_idx, active_idx)]

    iu, iv = np.triu_indices(n_active, k=1)
    d_pairs = d_act[iu, iv]
    c_pairs = corr_mat[iu, iv]
    abs_c_pairs = np.abs(c_pairs)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (d_pairs >= lo) & (d_pairs < hi if b < n_bins - 1 else d_pairs <= hi)
        cnt = int(np.sum(mask))
        counts[b] = cnt
        if cnt == 0:
            continue
        bin_mean_dist[b] = float(np.mean(d_pairs[mask]))
        cv = c_pairs[mask]
        acv = abs_c_pairs[mask]
        mean_corr[b] = float(np.mean(cv))
        sem_corr[b] = float(np.std(cv, ddof=1) / np.sqrt(cnt)) if cnt > 1 else 0.0
        mean_abs_corr[b] = float(np.mean(acv))
        sem_abs_corr[b] = float(np.std(acv, ddof=1) / np.sqrt(cnt)) if cnt > 1 else 0.0

    if np.std(abs_c_pairs) == 0.0 or np.std(d_pairs) == 0.0:
        rho_abs, p_abs = 0.0, 1.0
    else:
        res_abs = spearmanr(d_pairs, abs_c_pairs)
        rho_abs, p_abs = float(res_abs.statistic), float(res_abs.pvalue)

    if np.std(c_pairs) == 0.0 or np.std(d_pairs) == 0.0:
        rho_sgn, p_sgn = 0.0, 1.0
    else:
        res_sgn = spearmanr(d_pairs, c_pairs)
        rho_sgn, p_sgn = float(res_sgn.statistic), float(res_sgn.pvalue)

    return {
        "bin_edges": edges,
        "bin_centers": bin_centers,
        "bin_mean_dist": bin_mean_dist,
        "mean_abs_corr": mean_abs_corr,
        "sem_abs_corr": sem_abs_corr,
        "mean_corr": mean_corr,
        "sem_corr": sem_corr,
        "counts": counts,
        "spearman_rho_abs": rho_abs,
        "spearman_p_abs": p_abs,
        "spearman_rho_signed": rho_sgn,
        "spearman_p_signed": p_sgn,
        "n_active": n_active,
    }


def participation_ratio(rates_phase: np.ndarray) -> float:
    """Compute scale-invariant intrinsic dimensionality PR = (sum lam)^2 / sum(lam^2)."""
    arr = np.asarray(rates_phase, dtype=np.float64)
    if arr.ndim == 3:
        x = arr.reshape(-1, arr.shape[2])
    elif arr.ndim == 2:
        x = arr
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")

    if x.shape[0] < 2 or x.shape[1] == 0:
        return 0.0

    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / float(x.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    eigvals = np.linalg.eigvalsh(cov)
    lam_pos = eigvals[eigvals > 0.0]
    if len(lam_pos) == 0:
        return 0.0
    lam_max = float(np.max(lam_pos))
    if lam_max <= 1e-18:
        return 0.0
    lam_n = lam_pos / lam_max
    s1 = float(np.sum(lam_n))
    s2 = float(np.sum(lam_n * lam_n))
    return float((s1 * s1) / (s2 + 1e-12))


def phase_participation_ratios(
    rates: np.ndarray,
    task_config: EvidencePriorConfig,
) -> dict[str, float]:
    """Compute participation ratio separately for all 4 trial phases."""
    phases = get_phase_slices(task_config)
    return {
        f"pr_{name}": participation_ratio(rates[:, phases[name], :])
        for name in ("prior_cue", "evidence", "delay", "readout")
    }
