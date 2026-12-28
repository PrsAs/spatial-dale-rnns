"""Task definitions and exact Bayesian ideal observer."""

from src.tasks.bayes_observer import (
    bayes_log_posterior_odds,
    bayes_posterior_right,
    binary_cross_entropy,
    compute_psychometric_curves,
    evaluate_bayes_observer,
)
from src.tasks.evidence_prior import (
    EvidencePriorConfig,
    TrialBatch,
    generate_trials,
)

__all__ = [
    "EvidencePriorConfig",
    "TrialBatch",
    "generate_trials",
    "bayes_log_posterior_odds",
    "bayes_posterior_right",
    "binary_cross_entropy",
    "compute_psychometric_curves",
    "evaluate_bayes_observer",
]
