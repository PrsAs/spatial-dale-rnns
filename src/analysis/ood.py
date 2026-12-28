"""Zero-shot out-of-distribution uncertainty evaluation against the exact Bayes observer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit

from src.analysis.functional import collect_trajectories
from src.models.constrained_rnn import ConstrainedLeakyRNN
from src.tasks.bayes_observer import (
    bayes_log_posterior_odds,
    binary_cross_entropy_from_logits,
)
from src.tasks.evidence_prior import EvidencePriorConfig, TrialBatch, generate_trials

OOD_OBS_STDS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5)
OOD_DELAY_STEPS: tuple[int, ...] = (5, 10, 20, 35, 50)
EXTREME_PRIOR_LEVELS: tuple[float, ...] = (0.05, 0.5, 0.95)
CONFLICT_PRIORS: tuple[float, ...] = (0.2, 0.8)
CONFLICT_COHERENCES: tuple[float, ...] = (0.25, 0.45, 0.75)


@dataclass(frozen=True)
class OODCondition:
    """One deterministic OOD test condition paired with its exact Bayes reference."""

    ood_type: str
    condition_name: str
    param_value: float
    batch: TrialBatch
    eval_task_config: EvidencePriorConfig
    bayes_task_config: EvidencePriorConfig
    bayes_acc: float
    bayes_bce_bits: float
    bayes_probs: np.ndarray
    bayes_prior_slope: float


def generate_conflict_trials(
    n_trials: int,
    rng: np.random.Generator,
    prior_levels: tuple[float, ...] = CONFLICT_PRIORS,
    coherence_levels: tuple[float, ...] = CONFLICT_COHERENCES,
    obs_std: float = 1.0,
) -> TrialBatch:
    """Generate trials where true target strictly opposes the cued prior belief."""
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}.")

    base_cfg = EvidencePriorConfig(obs_std=obs_std)
    p_pool = np.asarray(prior_levels, dtype=np.float64)
    c_pool = np.asarray(coherence_levels, dtype=np.float64)

    priors_f64 = p_pool[rng.integers(0, len(p_pool), size=n_trials)]
    coherences_f64 = c_pool[rng.integers(0, len(c_pool), size=n_trials)]
    # Target strictly opposes the prior: p > 0.5 -> target=0; p < 0.5 -> target=1.
    targets_f64 = (priors_f64 < 0.5).astype(np.float64)

    means = np.where(targets_f64 == 1.0, coherences_f64, -coherences_f64)
    evidence_streams = rng.normal(
        loc=means[:, None],
        scale=obs_std,
        size=(n_trials, base_cfg.evidence_steps),
    ).astype(np.float32)

    priors = priors_f64.astype(np.float32)
    coherences = coherences_f64.astype(np.float32)
    targets = targets_f64.astype(np.float32)

    inputs = np.zeros((n_trials, base_cfg.total_steps, base_cfg.n_inputs), dtype=np.float32)
    inputs[:, base_cfg.prior_cue_slice, 2] = priors[:, None]
    inputs[:, base_cfg.prior_cue_slice, 3] = (np.float32(1.0) - priors)[:, None]
    inputs[:, base_cfg.evidence_slice, 0] = np.maximum(np.float32(0.0), evidence_streams)
    inputs[:, base_cfg.evidence_slice, 1] = np.maximum(np.float32(0.0), -evidence_streams)

    return TrialBatch(
        inputs=inputs,
        targets=targets,
        coherences=coherences,
        priors=priors,
        evidence_streams=evidence_streams,
    )


def _prior_reliance_slope(probs: np.ndarray, batch: TrialBatch) -> float:
    """P(Right | p=0.8, c=0) - P(Right | p=0.2, c=0) (nan if absent)."""
    c0 = np.isclose(batch.coherences, 0.0, atol=1e-6)
    hi = c0 & np.isclose(batch.priors, 0.8, atol=1e-6)
    lo = c0 & np.isclose(batch.priors, 0.2, atol=1e-6)
    if not np.any(hi) or not np.any(lo):
        return float("nan")
    return float(np.mean(probs[hi]) - np.mean(probs[lo]))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def _make_condition(
    ood_type: str,
    condition_name: str,
    param_value: float,
    batch: TrialBatch,
    eval_cfg: EvidencePriorConfig,
    bayes_cfg: EvidencePriorConfig,
) -> OODCondition:
    log_odds = bayes_log_posterior_odds(batch.evidence_streams, batch.priors, bayes_cfg)
    probs = expit(log_odds)
    acc = float(np.mean((probs >= 0.5).astype(np.float64) == batch.targets.astype(np.float64)))
    _, bce_bits = binary_cross_entropy_from_logits(batch.targets, log_odds)
    slope = _prior_reliance_slope(probs, batch)
    return OODCondition(
        ood_type=ood_type,
        condition_name=condition_name,
        param_value=float(param_value),
        batch=batch,
        eval_task_config=eval_cfg,
        bayes_task_config=bayes_cfg,
        bayes_acc=acc,
        bayes_bce_bits=bce_bits,
        bayes_probs=probs,
        bayes_prior_slope=slope,
    )


def build_ood_suite(
    n_trials: int = 4096,
    base_seed: int = 300_000,
) -> list[OODCondition]:
    """Construct all deterministic OOD-1, OOD-2, and OOD-3 test conditions."""
    conditions: list[OODCondition] = []

    # OOD-1: Unseen sensory noise sweep.
    for idx, obs_std in enumerate(OOD_OBS_STDS):
        cfg = EvidencePriorConfig(obs_std=obs_std)
        batch = generate_trials(cfg, n_trials, np.random.default_rng(base_seed + 100 + idx))
        conditions.append(
            _make_condition(
                ood_type="ood1_noise",
                condition_name=f"obs_std={obs_std:.1f}",
                param_value=obs_std,
                batch=batch,
                eval_cfg=cfg,
                bayes_cfg=cfg,
            )
        )

    # OOD-2: Extended working-memory delay sweep.
    for idx, delay_steps in enumerate(OOD_DELAY_STEPS):
        cfg = EvidencePriorConfig(delay_steps=delay_steps)
        batch = generate_trials(cfg, n_trials, np.random.default_rng(base_seed + 200 + idx))
        conditions.append(
            _make_condition(
                ood_type="ood2_delay",
                condition_name=f"delay={delay_steps}",
                param_value=float(delay_steps),
                batch=batch,
                eval_cfg=cfg,
                bayes_cfg=cfg,
            )
        )

    # OOD-3: In-Dist anchor, Prior-Evidence Conflict, and Extreme unseen priors.
    in_dist_cfg = EvidencePriorConfig()
    in_dist_batch = generate_trials(in_dist_cfg, n_trials, np.random.default_rng(base_seed + 300))
    conditions.append(
        _make_condition(
            ood_type="ood3_shift",
            condition_name="in_dist",
            param_value=0.0,
            batch=in_dist_batch,
            eval_cfg=in_dist_cfg,
            bayes_cfg=in_dist_cfg,
        )
    )

    conflict_batch = generate_conflict_trials(
        n_trials,
        np.random.default_rng(base_seed + 301),
    )
    # Exact Bayes uses the standard generative prior/coherence belief model (no oracle leak).
    conditions.append(
        _make_condition(
            ood_type="ood3_shift",
            condition_name="conflict",
            param_value=1.0,
            batch=conflict_batch,
            eval_cfg=in_dist_cfg,
            bayes_cfg=in_dist_cfg,
        )
    )

    extreme_cfg = EvidencePriorConfig(prior_levels=EXTREME_PRIOR_LEVELS)
    extreme_batch = generate_trials(extreme_cfg, n_trials, np.random.default_rng(base_seed + 302))
    conditions.append(
        _make_condition(
            ood_type="ood3_shift",
            condition_name="extreme_prior",
            param_value=2.0,
            batch=extreme_batch,
            eval_cfg=extreme_cfg,
            bayes_cfg=extreme_cfg,
        )
    )

    return conditions


def evaluate_model_on_ood_suite(
    model: ConstrainedLeakyRNN,
    variant: str,
    seed: int,
    conditions: list[OODCondition],
    noise_std: float = 0.0,
) -> list[dict[str, Any]]:
    """Evaluate one frozen checkpoint across all OOD conditions."""
    rows: list[dict[str, Any]] = []
    for cond in conditions:
        rates, probs, logits_np = collect_trajectories(
            model,
            cond.batch,
            task_config=cond.eval_task_config,
            noise_std=noise_std,
            return_logits=True,
        )
        _, bce_bits = binary_cross_entropy_from_logits(cond.batch.targets, logits_np)
        acc = float(
            np.mean((probs >= 0.5).astype(np.float64) == cond.batch.targets.astype(np.float64))
        )
        gap_bits = float(bce_bits - cond.bayes_bce_bits)
        slope = _prior_reliance_slope(probs, cond.batch)

        delay_slice = cond.eval_task_config.delay_slice
        delay_start = delay_slice.start
        delay_end = delay_slice.stop - 1
        mean_start = rates[:, delay_start, :].mean(axis=0)
        mean_end = rates[:, delay_end, :].mean(axis=0)
        delay_drift_cos = _cosine_similarity(mean_start, mean_end)

        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "ood_type": cond.ood_type,
                "condition_name": cond.condition_name,
                "param_value": cond.param_value,
                "test_acc": acc,
                "test_bce_bits": float(bce_bits),
                "bayes_acc": cond.bayes_acc,
                "bayes_bce_bits": cond.bayes_bce_bits,
                "gap_bits": gap_bits,
                "prior_reliance_slope": slope,
                "bayes_prior_slope": cond.bayes_prior_slope,
                "delay_drift_cos": delay_drift_cos,
            }
        )
    return rows
