"""3D spatial lattice geometry and evenly stratified E/I cell-type masks."""

from __future__ import annotations

import numpy as np


def _select_stratified_inhibitory_indices(
    coords: np.ndarray,
    distance_matrix: np.ndarray,
    distance_matrix_norm: np.ndarray,
    offdiag_mask: np.ndarray,
    n_inhibitory: int,
    balance_weight: float = 10.0,
) -> np.ndarray:
    """Deterministically select spatially interspersed, distance-balanced inhibitory indices.

    Uses farthest-point sampling (max-min Euclidean distance) combined with a balance
    penalty that keeps the inhibitory subpopulation's mean outgoing distance matched
    to the lattice average (1.0 normalized). Without this balance term, pure FPS
    concentrates inhibitory neurons on outer box corners/faces, artificially inflating
    initial E/I-balanced wiring length.
    """
    n_neurons = coords.shape[0]
    if n_inhibitory == 0:
        return np.empty(0, dtype=np.int64)
    if not (0 < n_inhibitory < n_neurons):
        raise ValueError(
            f"n_inhibitory must lie in [0, {n_neurons - 1}], got {n_inhibitory}."
        )

    node_mean_dist = np.array(
        [
            float(np.mean(distance_matrix_norm[:, j][offdiag_mask[:, j]]))
            for j in range(n_neurons)
        ],
        dtype=np.float64,
    )

    first_idx = int(np.argmin(np.abs(node_mean_dist - 1.0)))
    selected: list[int] = [first_idx]
    is_selected = np.zeros(n_neurons, dtype=bool)
    is_selected[first_idx] = True

    min_dists = distance_matrix[:, first_idx].copy()
    selected_dist_sum = float(node_mean_dist[first_idx])

    for _ in range(1, n_inhibitory):
        new_mean = (selected_dist_sum + node_mean_dist) / float(len(selected) + 1)
        scores = min_dists - balance_weight * np.abs(new_mean - 1.0)
        scores = np.where(is_selected, -np.inf, scores)
        chosen = int(np.argmax(scores))

        selected.append(chosen)
        is_selected[chosen] = True
        selected_dist_sum += float(node_mean_dist[chosen])
        min_dists = np.minimum(min_dists, distance_matrix[:, chosen])

    return np.sort(np.asarray(selected, dtype=np.int64))


class SpatialGrid3D:
    """3D integer lattice embedding for spatially constrained Dale RNNs.

    Convention for recurrent weight matrices W of shape (N, N):
      `r_t = r_{t-1} @ W.T`, so column `j` holds all outgoing synapses from
      presynaptic neuron `j`. Accordingly, `dale_sign_mask` has shape (N, N)
      with +1.0 across excitatory columns and -1.0 across inhibitory columns.
    """

    def __init__(
        self,
        shape: tuple[int, int, int] = (5, 4, 4),
        inhibitory_fraction: float = 0.20,
    ) -> None:
        if len(shape) != 3 or any(dim <= 0 for dim in shape):
            raise ValueError(f"shape must be a 3-tuple of positive ints, got {shape}.")
        if not (0.0 <= inhibitory_fraction < 1.0):
            raise ValueError(
                f"inhibitory_fraction must lie in [0, 1), got {inhibitory_fraction}."
            )

        self.shape = tuple(int(d) for d in shape)
        self.inhibitory_fraction = float(inhibitory_fraction)
        self.n_neurons = int(np.prod(self.shape))
        if self.n_neurons < 2:
            raise ValueError(f"Grid must contain at least 2 neurons, got {self.n_neurons}.")

        self.n_inhibitory = int(round(self.n_neurons * self.inhibitory_fraction))
        self.n_excitatory = self.n_neurons - self.n_inhibitory

        # Integer 3D coordinates (x, y, z) of shape (N, 3).
        grid_coords = np.indices(self.shape, dtype=np.float64)
        self.coords: np.ndarray = grid_coords.reshape(3, -1).T.copy()

        # Exact pairwise Euclidean distances (symmetric, zero diagonal).
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        self.distance_matrix: np.ndarray = dist

        self.offdiag_mask: np.ndarray = ~np.eye(self.n_neurons, dtype=bool)
        self.mean_offdiag_distance: float = float(np.mean(self.distance_matrix[self.offdiag_mask]))
        self.distance_matrix_norm: np.ndarray = self.distance_matrix / self.mean_offdiag_distance

        # Deterministically stratified, distance-balanced inhibitory and excitatory indices.
        self.inhibitory_indices: np.ndarray = _select_stratified_inhibitory_indices(
            self.coords,
            self.distance_matrix,
            self.distance_matrix_norm,
            self.offdiag_mask,
            self.n_inhibitory,
        )
        self.is_inhibitory: np.ndarray = np.zeros(self.n_neurons, dtype=bool)
        self.is_inhibitory[self.inhibitory_indices] = True
        self.excitatory_indices: np.ndarray = np.flatnonzero(~self.is_inhibitory).astype(np.int64)

        # Sign vector (+1 E, -1 I) and column-broadcast (N, N) Dale sign mask.
        self.ei_signs: np.ndarray = np.where(self.is_inhibitory, -1.0, 1.0).astype(np.float32)
        self.dale_sign_mask: np.ndarray = np.broadcast_to(
            self.ei_signs[None, :],
            (self.n_neurons, self.n_neurons),
        ).copy()
        self.no_self_mask: np.ndarray = (
            1.0 - np.eye(self.n_neurons, dtype=np.float32)
        )

    def weighted_mean_distance(
        self,
        weights: np.ndarray,
        normalized: bool = True,
    ) -> float:
        """Compute |W|-weighted mean off-diagonal Euclidean connection distance."""
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.n_neurons, self.n_neurons):
            raise ValueError(
                f"Expected weight matrix of shape ({self.n_neurons}, {self.n_neurons}), "
                f"got {w.shape}."
            )
        abs_w = np.abs(w[self.offdiag_mask])
        total = float(np.sum(abs_w))
        if total == 0.0:
            return 0.0
        dist_mat = self.distance_matrix_norm if normalized else self.distance_matrix
        return float(np.sum(abs_w * dist_mat[self.offdiag_mask]) / total)
