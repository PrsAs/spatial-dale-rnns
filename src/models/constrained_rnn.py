"""Constrained continuous-time leaky ReLU RNN supporting 5 structural variants."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.spatial_grid import SpatialGrid3D

ModelVariant = Literal["dense", "l1", "dale", "se", "se_dale"]
MODEL_VARIANTS: tuple[ModelVariant, ...] = ("dense", "l1", "dale", "se", "se_dale")


@dataclass(frozen=True)
class RNNConfig:
    """Configuration for `ConstrainedLeakyRNN`."""

    variant: ModelVariant = "dense"
    input_size: int = 4
    output_size: int = 1
    grid_shape: tuple[int, int, int] = (5, 4, 4)
    inhibitory_fraction: float = 0.20
    alpha: float = 0.2
    train_noise_std: float = 0.05
    eval_noise_std: float = 0.0
    lambda_reg: float = 0.0
    rate_reg: float = 1e-4
    init_gain: float = 0.8
    target_spectral_radius: float = 0.9
    max_dale_init_spectral_radius: float = 1.05
    seed: int = 42

    def __post_init__(self) -> None:
        if self.variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {self.variant!r}; expected one of {MODEL_VARIANTS}.")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must lie in (0, 1], got {self.alpha}.")
        if self.train_noise_std < 0.0 or self.eval_noise_std < 0.0:
            raise ValueError("Noise stds must be non-negative.")
        if self.lambda_reg < 0.0 or self.rate_reg < 0.0:
            raise ValueError("Regularization coefficients must be non-negative.")

    @property
    def uses_dale(self) -> bool:
        return self.variant in ("dale", "se_dale")

    @property
    def uses_spatial_penalty(self) -> bool:
        return self.variant in ("se", "se_dale")

    @property
    def uses_l1_penalty(self) -> bool:
        return self.variant == "l1"


class ConstrainedLeakyRNN(nn.Module):
    """Continuous-time leaky ReLU RNN with optional Dale's law and 3D wiring penalty.

    Dynamics:
        x_t = (1 - alpha) * x_{t-1} + alpha * (r_{t-1} @ W_rec.T + u_t @ W_in.T + b_rec + noise_t)
        r_t = relu(x_t)
        logits_t = r_t @ W_out.T + b_out
    """

    def __init__(self, config: RNNConfig) -> None:
        super().__init__()
        self.config = config
        self.grid = SpatialGrid3D(
            shape=config.grid_shape,
            inhibitory_fraction=config.inhibitory_fraction,
        )
        self.n_neurons = self.grid.n_neurons

        # Register geometry and constraint masks as non-trainable buffers.
        self.register_buffer(
            "distance_matrix",
            torch.from_numpy(self.grid.distance_matrix.astype(np.float32)),
        )
        self.register_buffer(
            "distance_matrix_norm",
            torch.from_numpy(self.grid.distance_matrix_norm.astype(np.float32)),
        )
        self.register_buffer(
            "dale_sign_mask",
            torch.from_numpy(self.grid.dale_sign_mask.astype(np.float32)),
        )
        self.register_buffer(
            "no_self_mask",
            torch.from_numpy(self.grid.no_self_mask.astype(np.float32)),
        )
        self.register_buffer(
            "offdiag_mask",
            torch.from_numpy(self.grid.offdiag_mask.copy()),
        )
        self.register_buffer(
            "is_inhibitory",
            torch.from_numpy(self.grid.is_inhibitory.copy()),
        )

        # Trainable parameters.
        self.W_rec_raw = nn.Parameter(torch.empty(self.n_neurons, self.n_neurons))
        self.W_in = nn.Parameter(torch.empty(self.n_neurons, config.input_size))
        self.b_rec = nn.Parameter(torch.zeros(self.n_neurons))
        self.W_out = nn.Parameter(torch.empty(config.output_size, self.n_neurons))
        self.b_out = nn.Parameter(torch.zeros(config.output_size))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(self.config.seed)
        n = self.n_neurons

        with torch.no_grad():
            if self.config.uses_dale:
                # E/I-balanced positive magnitude init: inhibitory columns scaled by N_E / N_I.
                base_scale = self.config.init_gain / float(np.sqrt(n))
                raw = torch.abs(torch.randn((n, n), generator=gen)) * base_scale
                if self.grid.n_inhibitory > 0:
                    ei_ratio = float(self.grid.n_excitatory) / float(self.grid.n_inhibitory)
                    raw[:, self.is_inhibitory] *= ei_ratio
                raw.mul_(self.no_self_mask)
                self.W_rec_raw.copy_(raw)

                rho = self.spectral_radius()
                if rho > self.config.max_dale_init_spectral_radius:
                    scale = self.config.target_spectral_radius / rho
                    self.W_rec_raw.mul_(scale)
            else:
                raw = torch.randn((n, n), generator=gen) / float(np.sqrt(n))
                raw.mul_(self.no_self_mask)
                self.W_rec_raw.copy_(raw)

                rho = self.spectral_radius()
                if rho > 0.0:
                    self.W_rec_raw.mul_(self.config.target_spectral_radius / rho)

            in_scale = 1.0 / float(np.sqrt(self.config.input_size))
            out_scale = 1.0 / float(np.sqrt(n))
            self.W_in.copy_(torch.randn((n, self.config.input_size), generator=gen) * in_scale)
            self.b_rec.zero_()
            self.W_out.copy_(torch.randn((self.config.output_size, n), generator=gen) * out_scale)
            self.b_out.zero_()

        self.project_constraints()

    def effective_W_rec(self) -> torch.Tensor:
        """Return constrained effective recurrent weight matrix W_rec of shape (N, N)."""
        if self.config.uses_dale:
            return self.W_rec_raw * self.dale_sign_mask * self.no_self_mask
        return self.W_rec_raw * self.no_self_mask

    @torch.no_grad()
    def project_constraints(self) -> None:
        """Project raw recurrent weights onto exact feasible set after each optimizer step."""
        if self.config.uses_dale:
            self.W_rec_raw.clamp_(min=0.0)
        self.W_rec_raw.mul_(self.no_self_mask)

    def forward(
        self,
        inputs: torch.Tensor,
        noise_std: float | None = None,
        generator: torch.Generator | None = None,
        return_preacts: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run leaky ReLU RNN across a batch of sequences of shape (B, T, input_size)."""
        if inputs.ndim != 3 or inputs.shape[2] != self.config.input_size:
            raise ValueError(
                f"Expected inputs of shape (B, T, {self.config.input_size}), got {tuple(inputs.shape)}."
            )

        batch_size, seq_len, _ = inputs.shape
        device = inputs.device
        dtype = inputs.dtype

        if noise_std is None:
            active_noise_std = (
                self.config.train_noise_std if self.training else self.config.eval_noise_std
            )
        else:
            active_noise_std = float(noise_std)

        w_rec = self.effective_W_rec()
        alpha = self.config.alpha
        one_minus_alpha = 1.0 - alpha

        input_drive = F.linear(inputs, self.W_in, self.b_rec)  # (B, T, N)
        if active_noise_std > 0.0:
            if generator is not None:
                noise = torch.randn(
                    (batch_size, seq_len, self.n_neurons),
                    generator=generator,
                    device=device,
                    dtype=dtype,
                )
            else:
                noise = torch.randn(
                    (batch_size, seq_len, self.n_neurons),
                    device=device,
                    dtype=dtype,
                )
            input_drive = input_drive + active_noise_std * noise

        x = torch.zeros((batch_size, self.n_neurons), device=device, dtype=dtype)
        r = torch.zeros((batch_size, self.n_neurons), device=device, dtype=dtype)

        rates_list: list[torch.Tensor] = []
        preacts_list: list[torch.Tensor] = []
        for t in range(seq_len):
            x = one_minus_alpha * x + alpha * (F.linear(r, w_rec) + input_drive[:, t, :])
            r = F.relu(x)
            rates_list.append(r)
            if return_preacts:
                preacts_list.append(x)

        rates = torch.stack(rates_list, dim=1)  # (B, T, N)
        logits = F.linear(rates, self.W_out, self.b_out)  # (B, T, output_size)
        if self.config.output_size == 1:
            logits = logits.squeeze(-1)  # (B, T)

        if return_preacts:
            preacts = torch.stack(preacts_list, dim=1)
            return logits, rates, preacts
        return logits, rates

    def structural_loss(self) -> torch.Tensor:
        """Compute structural sparsity / 3D spatial wiring penalty on off-diagonal weights."""
        w_eff = self.effective_W_rec()
        if self.config.lambda_reg == 0.0 or not (
            self.config.uses_l1_penalty or self.config.uses_spatial_penalty
        ):
            return w_eff.new_zeros(())

        abs_w_off = torch.abs(w_eff[self.offdiag_mask])
        if self.config.uses_l1_penalty:
            return self.config.lambda_reg * torch.mean(abs_w_off)

        dist_off = self.distance_matrix_norm[self.offdiag_mask]
        return self.config.lambda_reg * torch.mean(abs_w_off * dist_off)

    def rate_loss(self, rates: torch.Tensor) -> torch.Tensor:
        """Compute firing-rate L2 regularization penalty."""
        if self.config.rate_reg == 0.0:
            return rates.new_zeros(())
        return self.config.rate_reg * torch.mean(rates.pow(2))

    @torch.no_grad()
    def spectral_radius(self) -> float:
        """Return spectral radius max_i |lambda_i(W_rec)|."""
        w_np = self.effective_W_rec().detach().cpu().numpy().astype(np.float64)
        eigvals = np.linalg.eigvals(w_np)
        return float(np.max(np.abs(eigvals)))

    @torch.no_grad()
    def max_dale_violation(self) -> float:
        """Return maximum magnitude violation of Dale's law across W_rec columns."""
        w_np = self.effective_W_rec().detach().cpu().numpy().astype(np.float64)
        exc_viol = (
            float(np.max(np.maximum(0.0, -w_np[:, self.grid.excitatory_indices])))
            if self.grid.n_excitatory > 0
            else 0.0
        )
        inh_viol = (
            float(np.max(np.maximum(0.0, w_np[:, self.grid.inhibitory_indices])))
            if self.grid.n_inhibitory > 0
            else 0.0
        )
        return float(max(exc_viol, inh_viol) + 0.0)

    @torch.no_grad()
    def weight_sparsity(self, threshold: float = 1e-3) -> float:
        """Return fraction of off-diagonal recurrent weights with |W| < threshold."""
        w_np = self.effective_W_rec().detach().cpu().numpy()
        abs_off = np.abs(w_np[self.grid.offdiag_mask])
        return float(np.mean(abs_off < threshold))

    @torch.no_grad()
    def mean_weighted_distance(self, normalized: bool = True) -> float:
        """Return |W|-weighted mean off-diagonal Euclidean connection distance."""
        w_np = self.effective_W_rec().detach().cpu().numpy()
        return self.grid.weighted_mean_distance(w_np, normalized=normalized)


def save_checkpoint(
    path: str | Path,
    model: ConstrainedLeakyRNN,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save model weights, exact `RNNConfig` (for `SpatialGrid3D` reconstruction), and metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "rnn_config": asdict(model.config),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra_meta": dict(extra_meta) if extra_meta is not None else {},
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[ConstrainedLeakyRNN, dict[str, Any]]:
    """Reconstruct `ConstrainedLeakyRNN` (including `SpatialGrid3D`) and metadata from disk."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg_dict = dict(payload["rnn_config"])
    cfg_dict["grid_shape"] = tuple(int(d) for d in cfg_dict["grid_shape"])
    config = RNNConfig(**cfg_dict)

    model = ConstrainedLeakyRNN(config)
    model.load_state_dict(payload["state_dict"])
    model.to(map_location)
    model.project_constraints()
    model.eval()
    extra_meta = dict(payload.get("extra_meta", {}))
    return model, extra_meta
