"""2AFC noisy evidence-integration task with shifting cued prior beliefs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EvidencePriorConfig:
    """Configuration for the cued-prior 2AFC evidence-integration task.

    Trial timeline (default T = 30 steps):
      - t = 0..4   (5 steps): Prior cue window (u2 = p_prior, u3 = 1 - p_prior).
      - t = 5..19  (15 steps): Noisy evidence window (u0 = max(0, s_t), u1 = max(0, -s_t)).
      - t = 20..24 (5 steps): Memory delay window (all inputs zero).
      - t = 25..29 (5 steps): Decision / readout window (all inputs zero).
    """

    prior_cue_steps: int = 5
    evidence_steps: int = 15
    delay_steps: int = 5
    readout_steps: int = 5
    coherence_levels: tuple[float, ...] = (0.0, 0.10, 0.25, 0.45, 0.75)
    prior_levels: tuple[float, ...] = (0.2, 0.5, 0.8)
    obs_std: float = 1.0

    def __post_init__(self) -> None:
        for name in ("prior_cue_steps", "evidence_steps", "delay_steps", "readout_steps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        if self.obs_std <= 0.0:
            raise ValueError(f"obs_std must be positive, got {self.obs_std}.")
        if not self.coherence_levels:
            raise ValueError("coherence_levels must be non-empty.")
        if any(c < 0.0 for c in self.coherence_levels):
            raise ValueError(f"coherence_levels must be non-negative, got {self.coherence_levels}.")
        if not self.prior_levels:
            raise ValueError("prior_levels must be non-empty.")
        if any(not (0.0 < p < 1.0) for p in self.prior_levels):
            raise ValueError(f"prior_levels must lie strictly in (0, 1), got {self.prior_levels}.")

    @property
    def n_inputs(self) -> int:
        return 4

    @property
    def total_steps(self) -> int:
        return self.prior_cue_steps + self.evidence_steps + self.delay_steps + self.readout_steps

    @property
    def prior_cue_slice(self) -> slice:
        return slice(0, self.prior_cue_steps)

    @property
    def evidence_slice(self) -> slice:
        start = self.prior_cue_steps
        return slice(start, start + self.evidence_steps)

    @property
    def delay_slice(self) -> slice:
        start = self.prior_cue_steps + self.evidence_steps
        return slice(start, start + self.delay_steps)

    @property
    def readout_slice(self) -> slice:
        start = self.prior_cue_steps + self.evidence_steps + self.delay_steps
        return slice(start, start + self.readout_steps)


@dataclass(frozen=True)
class TrialBatch:
    """Vectorized batch of 2AFC evidence-integration trials with prior cues.

    Attributes:
        inputs: Array of shape (B, T, 4), float32.
            Channels: [Right evidence, Left evidence, Prior Right, Prior Left].
        targets: Binary targets in {0.0, 1.0}, shape (B,), float32.
        coherences: Unsigned coherence magnitude c >= 0, shape (B,), float32.
        priors: Cued prior probability P(target = 1), shape (B,), float32.
        evidence_streams: Raw signed sensory evidence s_t, shape (B, M), float32.
    """

    inputs: np.ndarray
    targets: np.ndarray
    coherences: np.ndarray
    priors: np.ndarray
    evidence_streams: np.ndarray

    @property
    def batch_size(self) -> int:
        return int(self.targets.shape[0])

    @property
    def signed_coherences(self) -> np.ndarray:
        """Signed coherence (+c for target=1, -c for target=0, 0.0 when c=0)."""
        signed = np.where(self.targets == 1.0, self.coherences, -self.coherences)
        return np.where(signed == 0.0, np.float32(0.0), signed).astype(np.float32, copy=False)


def generate_trials(
    config: EvidencePriorConfig,
    n_trials: int,
    rng: np.random.Generator,
) -> TrialBatch:
    """Generate a vectorized batch of trials from `config` using explicit `rng`.

    Evidence is cast to float32 before splitting into non-negative opponent channels
    so that `u0 - u1 == s_t` holds bit-for-bit identically during the evidence window.
    """
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}.")

    prior_pool = np.asarray(config.prior_levels, dtype=np.float64)
    coh_pool = np.asarray(config.coherence_levels, dtype=np.float64)

    prior_idx = rng.integers(0, len(prior_pool), size=n_trials)
    coh_idx = rng.integers(0, len(coh_pool), size=n_trials)

    priors_f64 = prior_pool[prior_idx]
    coherences_f64 = coh_pool[coh_idx]
    targets_f64 = (rng.random(n_trials) < priors_f64).astype(np.float64)

    means = np.where(targets_f64 == 1.0, coherences_f64, -coherences_f64)
    evidence_f64 = rng.normal(
        loc=means[:, None],
        scale=config.obs_std,
        size=(n_trials, config.evidence_steps),
    )

    # Cast before opponent encoding so u0 - u1 == evidence_streams identically.
    priors = priors_f64.astype(np.float32)
    coherences = coherences_f64.astype(np.float32)
    targets = targets_f64.astype(np.float32)
    evidence_streams = evidence_f64.astype(np.float32)

    inputs = np.zeros((n_trials, config.total_steps, config.n_inputs), dtype=np.float32)

    # Prior cue window: u2 = p_prior, u3 = 1 - p_prior; evidence channels stay 0.
    prior_left = (np.float32(1.0) - priors)
    inputs[:, config.prior_cue_slice, 2] = priors[:, None]
    inputs[:, config.prior_cue_slice, 3] = prior_left[:, None]

    # Evidence window: lossless opponent encoding; prior channels stay 0.
    inputs[:, config.evidence_slice, 0] = np.maximum(np.float32(0.0), evidence_streams)
    inputs[:, config.evidence_slice, 1] = np.maximum(np.float32(0.0), -evidence_streams)

    # Delay and readout windows remain identically 0.0 across all channels.
    return TrialBatch(
        inputs=inputs,
        targets=targets,
        coherences=coherences,
        priors=priors,
        evidence_streams=evidence_streams,
    )
