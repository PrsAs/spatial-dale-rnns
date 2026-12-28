"""Spatial lattice geometry, constrained RNN architectures, and training."""

from src.models.constrained_rnn import (
    MODEL_VARIANTS,
    ConstrainedLeakyRNN,
    ModelVariant,
    RNNConfig,
    load_checkpoint,
    save_checkpoint,
)
from src.models.spatial_grid import SpatialGrid3D
from src.models.trainer import (
    TrainConfig,
    TrainHistory,
    evaluate_model,
    train_model,
)

__all__ = [
    "MODEL_VARIANTS",
    "ModelVariant",
    "SpatialGrid3D",
    "RNNConfig",
    "ConstrainedLeakyRNN",
    "save_checkpoint",
    "load_checkpoint",
    "TrainConfig",
    "TrainHistory",
    "train_model",
    "evaluate_model",
]
