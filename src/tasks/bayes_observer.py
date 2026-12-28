"""Exact analytical Bayesian ideal observer for the cued-prior 2AFC task."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp

from src.tasks.evidence_prior import EvidencePriorConfig, TrialBatch

_LN2 = float(np.log(2.0))


def bayes_log_posterior_odds(
    evidence_streams: np.ndarray,
    priors: np.ndarray,
    config: EvidencePriorConfig,
) -> np.ndarray:
    """Compute exact log posterior odds log(P(y=1|s,p) / P(y=0|s,p)) in float64.

    Because coherence c is drawn uniformly from discrete levels {c_1, ..., c_K}
    and observations are i.i.d. Gaussian N(+-c, obs_std^2), S = sum_t s_t is a
    sufficient statistic for the marginalized likelihood ratio.
    """
    evidence = np.asarray(evidence_streams, dtype=np.float64)
    prior = np.asarray(priors, dtype=np.float64)
    if evidence.ndim != 2:
        raise ValueError(f"evidence_streams must be 2D (B, M), got shape {evidence.shape}.")
    if prior.shape != (evidence.shape[0],):
        raise ValueError(
            f"priors must have shape ({evidence.shape[0]},), got {prior.shape}."
        )
    if np.any((prior <= 0.0) | (prior >= 1.0)):
        raise ValueError("priors must lie strictly in (0, 1).")

    n_samples = evidence.shape[1]
    obs_var = float(config.obs_std) ** 2
    cohs = np.asarray(config.coherence_levels, dtype=np.float64)

    total_evidence = np.sum(evidence, axis=1, keepdims=True)  # (B, 1)
    quad_penalty = 0.5 * n_samples * (cohs[None, :] ** 2)     # (1, K)

    ll_pos = (total_evidence * cohs[None, :] - quad_penalty) / obs_var
    ll_neg = (-total_evidence * cohs[None, :] - quad_penalty) / obs_var

    log_prior_odds = np.log(prior / (1.0 - prior))
    return log_prior_odds + logsumexp(ll_pos, axis=1) - logsumexp(ll_neg, axis=1)


def bayes_posterior_right(
    evidence_streams: np.ndarray,
    priors: np.ndarray,
    config: EvidencePriorConfig,
) -> np.ndarray:
    """Compute exact marginal posterior probability P(target=1 | evidence_streams, priors)."""
    return expit(bayes_log_posterior_odds(evidence_streams, priors, config))


def binary_cross_entropy_from_logits(
    targets: np.ndarray,
    logits: np.ndarray,
) -> tuple[float, float]:
    """Compute numerically stable mean BCE in (nats, bits/trial) from logits."""
    y = np.asarray(targets, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    bce_nats = float(np.mean(np.logaddexp(0.0, z) - y * z))
    return bce_nats, bce_nats / _LN2


def binary_cross_entropy(
    targets: np.ndarray,
    probs: np.ndarray,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Compute mean binary cross-entropy in (nats, bits/trial) from probabilities."""
    y = np.asarray(targets, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    bce_nats = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return bce_nats, bce_nats / _LN2


def compute_psychometric_curves(
    signed_coherences: np.ndarray,
    priors: np.ndarray,
    probs: np.ndarray,
    round_decimals: int = 6,
) -> dict[float, dict[str, np.ndarray]]:
    """Aggregate mean P(choose right) vs. signed coherence grouped by prior level."""
    sc = np.round(np.asarray(signed_coherences, dtype=np.float64), round_decimals)
    sc = np.where(sc == 0.0, 0.0, sc)
    pr = np.round(np.asarray(priors, dtype=np.float64), round_decimals)
    pv = np.asarray(probs, dtype=np.float64)

    if not (sc.shape == pr.shape == pv.shape and sc.ndim == 1):
        raise ValueError(
            f"Expected matching 1D arrays, got {sc.shape}, {pr.shape}, {pv.shape}."
        )

    curves: dict[float, dict[str, np.ndarray]] = {}
    for p_level in np.unique(pr):
        p_mask = pr == p_level
        sc_sub = sc[p_mask]
        pv_sub = pv[p_mask]
        unique_sc = np.unique(sc_sub)

        means = np.empty(len(unique_sc), dtype=np.float64)
        sems = np.empty(len(unique_sc), dtype=np.float64)
        counts = np.empty(len(unique_sc), dtype=np.int64)
        for i, c_val in enumerate(unique_sc):
            vals = pv_sub[sc_sub == c_val]
            n = len(vals)
            counts[i] = n
            means[i] = float(np.mean(vals))
            sems[i] = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

        curves[float(p_level)] = {
            "signed_coherences": unique_sc,
            "mean_prob": means,
            "sem_prob": sems,
            "counts": counts,
        }
    return curves


def evaluate_bayes_observer(
    batch: TrialBatch,
    config: EvidencePriorConfig,
) -> dict[str, float | np.ndarray | dict[float, dict[str, np.ndarray]]]:
    """Evaluate the exact analytical Bayesian ideal observer on a trial batch."""
    log_odds = bayes_log_posterior_odds(batch.evidence_streams, batch.priors, config)
    p_right = expit(log_odds)
    preds = (p_right >= 0.5).astype(np.float64)
    accuracy = float(np.mean(preds == batch.targets.astype(np.float64)))
    bce_nats, bce_bits = binary_cross_entropy_from_logits(batch.targets, log_odds)
    psychometric = compute_psychometric_curves(batch.signed_coherences, batch.priors, p_right)

    return {
        "accuracy": accuracy,
        "bce_nats": bce_nats,
        "bce_bits": bce_bits,
        "probs": p_right,
        "log_odds": log_odds,
        "psychometric": psychometric,
    }
