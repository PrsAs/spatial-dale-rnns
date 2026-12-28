"""Deterministic training and evaluation utilities for `ConstrainedLeakyRNN`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from src.models.constrained_rnn import ConstrainedLeakyRNN
from src.tasks.bayes_observer import (
    binary_cross_entropy_from_logits,
    compute_psychometric_curves,
)
from src.tasks.evidence_prior import EvidencePriorConfig, TrialBatch, generate_trials

_LN2 = float(np.log(2.0))


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters for Milestone 1 single-run and benchmark sweeps."""

    steps: int = 800
    batch_size: int = 128
    lr: float = 3e-3
    grad_clip: float = 1.0
    eval_interval: int = 50
    n_eval_trials: int = 4096
    use_cosine_lr: bool = True
    lr_min_ratio: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.lr_min_ratio <= 1.0):
            raise ValueError(f"lr_min_ratio must lie in [0, 1], got {self.lr_min_ratio}.")


@dataclass
class TrainHistory:
    """Recorded optimization and validation trajectories."""

    steps: list[int] = field(default_factory=list)
    train_bce_bits: list[float] = field(default_factory=list)
    train_total_loss: list[float] = field(default_factory=list)
    train_structural_loss: list[float] = field(default_factory=list)
    val_steps: list[int] = field(default_factory=list)
    val_bce_bits: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


def evaluate_model(
    model: ConstrainedLeakyRNN,
    batch: TrialBatch,
    task_config: EvidencePriorConfig,
    noise_std: float = 0.0,
    sparsity_threshold: float = 1e-3,
) -> dict[str, Any]:
    """Evaluate a trained model on a held-out `TrialBatch`.

    Trial-level probability and BCE are computed from each trial's mean logit over
    the readout window (t = 25..29), matching the single scalar posterior output of
    the Bayesian ideal observer. Step-wise BCE averaged over t = 25..29 is also returned.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            inputs_t = torch.from_numpy(batch.inputs)
            targets_t = torch.from_numpy(batch.targets)
            logits, _ = model(inputs_t, noise_std=noise_std)
            readout_logits = logits[:, task_config.readout_slice]  # (B, R)
            mean_logits = readout_logits.mean(dim=1)  # (B,)

            targets_expanded = targets_t[:, None].expand_as(readout_logits)
            step_bce_nats = float(
                F.binary_cross_entropy_with_logits(readout_logits, targets_expanded).item()
            )
            mean_logits_np = mean_logits.cpu().numpy().astype(np.float64)
    finally:
        if was_training:
            model.train()

    bce_nats, bce_bits = binary_cross_entropy_from_logits(batch.targets, mean_logits_np)
    probs = expit(mean_logits_np)
    preds = (probs >= 0.5).astype(np.float64)
    accuracy = float(np.mean(preds == batch.targets.astype(np.float64)))
    psychometric = compute_psychometric_curves(batch.signed_coherences, batch.priors, probs)

    return {
        "accuracy": accuracy,
        "bce_nats": bce_nats,
        "bce_bits": bce_bits,
        "step_bce_bits": step_bce_nats / _LN2,
        "probs": probs,
        "logits": mean_logits_np,
        "psychometric": psychometric,
        "weight_sparsity": model.weight_sparsity(threshold=sparsity_threshold),
        "mean_weighted_distance_norm": model.mean_weighted_distance(normalized=True),
        "mean_weighted_distance_raw": model.mean_weighted_distance(normalized=False),
        "max_dale_violation": model.max_dale_violation(),
        "spectral_radius": model.spectral_radius(),
    }


def train_model(
    model: ConstrainedLeakyRNN,
    task_config: EvidencePriorConfig,
    train_config: TrainConfig,
    val_batch: TrialBatch | None = None,
) -> TrainHistory:
    """Train `model` with online freshly generated batches and hard constraint projection."""
    torch.set_num_threads(1)
    torch.manual_seed(train_config.seed)
    rng = np.random.default_rng(train_config.seed)

    if val_batch is None:
        val_rng = np.random.default_rng(train_config.seed + 10_000)
        val_batch = generate_trials(task_config, train_config.n_eval_trials, val_rng)

    optimizer = torch.optim.Adam(model.parameters(), lr=train_config.lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, train_config.steps),
            eta_min=train_config.lr * train_config.lr_min_ratio,
        )
        if train_config.use_cosine_lr
        else None
    )
    history = TrainHistory()
    readout_slice = task_config.readout_slice

    model.train()
    for step in range(1, train_config.steps + 1):
        batch = generate_trials(task_config, train_config.batch_size, rng)
        inputs_t = torch.from_numpy(batch.inputs)
        targets_t = torch.from_numpy(batch.targets)

        optimizer.zero_grad(set_to_none=True)
        logits, rates = model(inputs_t)
        readout_logits = logits[:, readout_slice]
        targets_expanded = targets_t[:, None].expand_as(readout_logits)

        task_loss = F.binary_cross_entropy_with_logits(readout_logits, targets_expanded)
        struct_loss = model.structural_loss()
        rate_penalty = model.rate_loss(rates)
        total_loss = task_loss + struct_loss + rate_penalty

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_config.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        model.project_constraints()

        history.steps.append(step)
        history.train_bce_bits.append(float(task_loss.item()) / _LN2)
        history.train_total_loss.append(float(total_loss.item()))
        history.train_structural_loss.append(float(struct_loss.item()))

        if step == 1 or step % train_config.eval_interval == 0 or step == train_config.steps:
            val_metrics = evaluate_model(model, val_batch, task_config, noise_std=0.0)
            history.val_steps.append(step)
            history.val_bce_bits.append(float(val_metrics["bce_bits"]))
            history.val_acc.append(float(val_metrics["accuracy"]))

    return history
