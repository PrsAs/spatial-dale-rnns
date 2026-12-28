"""Deterministic NumPy/SciPy graph topology and 3D spatial wiring metrics."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import spearmanr

GraphMode = Literal["pruned", "top_k"]


def extract_weight_graph(
    w_rec: np.ndarray,
    mode: GraphMode = "pruned",
    prune_thresh: float = 1e-3,
    top_k_density: float = 0.15,
) -> dict[str, np.ndarray]:
    """Extract directed weighted, undirected symmetric weighted, and binary graphs.

    Convention: `w_rec` has shape (N, N) with `r_next = r @ w_rec.T`, so column `j`
    is the presynaptic source and row `i` is the postsynaptic target.
    """
    w = np.asarray(w_rec, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f"Expected square 2D weight matrix, got shape {w.shape}.")
    n = w.shape[0]
    mag = np.abs(w).copy()
    np.fill_diagonal(mag, 0.0)

    if mode == "pruned":
        if prune_thresh < 0.0:
            raise ValueError(f"prune_thresh must be non-negative, got {prune_thresh}.")
        a_dir = np.where(mag >= prune_thresh, mag, 0.0)
    elif mode == "top_k":
        if not (0.0 < top_k_density <= 1.0):
            raise ValueError(f"top_k_density must lie in (0, 1], got {top_k_density}.")
        off_rows, off_cols = np.where(~np.eye(n, dtype=bool))
        off_vals = mag[off_rows, off_cols]
        k = max(1, int(round(top_k_density * len(off_vals))))
        # Stable descending sort; retain only strictly positive entries.
        order = np.argsort(-off_vals, kind="mergesort")[:k]
        a_dir = np.zeros((n, n), dtype=np.float64)
        for idx in order:
            val = off_vals[idx]
            if val > 0.0:
                a_dir[off_rows[idx], off_cols[idx]] = val
    else:
        raise ValueError(f"Unknown graph extraction mode {mode!r}; expected 'pruned' or 'top_k'.")

    a_sym = 0.5 * (a_dir + a_dir.T)
    np.fill_diagonal(a_sym, 0.0)
    b = (a_sym > 0.0).astype(np.float64)
    np.fill_diagonal(b, 0.0)
    return {"A_dir": a_dir, "A_sym": a_sym, "B": b}


def effective_sparsity(w_rec: np.ndarray, thresh: float = 1e-3) -> float:
    """Fraction of off-diagonal entries with |W_ij| < thresh."""
    w = np.asarray(w_rec, dtype=np.float64)
    n = w.shape[0]
    offdiag = ~np.eye(n, dtype=bool)
    return float(np.mean(np.abs(w[offdiag]) < thresh))


def _masked_weighted_distance(
    abs_w: np.ndarray,
    d_norm: np.ndarray,
    mask: np.ndarray,
) -> float:
    weights = abs_w[mask]
    total = float(np.sum(weights))
    if total == 0.0:
        return 0.0
    return float(np.sum(weights * d_norm[mask]) / total)


def weighted_mean_distance(w_rec: np.ndarray, d_norm: np.ndarray) -> float:
    """Compute overall |W|-weighted mean off-diagonal Euclidean connection distance."""
    w = np.asarray(w_rec, dtype=np.float64)
    d = np.asarray(d_norm, dtype=np.float64)
    if w.shape != d.shape or w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f"Shape mismatch: w_rec={w.shape}, d_norm={d.shape}.")
    offdiag = ~np.eye(w.shape[0], dtype=bool)
    return _masked_weighted_distance(np.abs(w), d, offdiag)


def ei_weighted_distances(
    w_rec: np.ndarray,
    d_norm: np.ndarray,
    is_inhibitory: np.ndarray,
) -> dict[str, float]:
    """Decompose |W|-weighted mean distance by Dale sub-block.

    Uses `r_next = r @ W_rec.T`: column `j` is presynaptic source and row `i` is
    postsynaptic target, so `I -> E` selects `w_rec[exc_rows, inh_cols]`.
    """
    w = np.asarray(w_rec, dtype=np.float64)
    d = np.asarray(d_norm, dtype=np.float64)
    inh = np.asarray(is_inhibitory, dtype=bool)
    exc = ~inh
    n = w.shape[0]
    if w.shape != (n, n) or d.shape != (n, n) or inh.shape != (n,):
        raise ValueError(f"Incompatible shapes: w={w.shape}, d={d.shape}, is_inhibitory={inh.shape}.")

    abs_w = np.abs(w)
    offdiag = ~np.eye(n, dtype=bool)
    mask_ee = exc[:, None] & exc[None, :] & offdiag
    mask_ei = inh[:, None] & exc[None, :] & offdiag  # E -> I (target I, source E)
    mask_ie = exc[:, None] & inh[None, :] & offdiag  # I -> E (target E, source I)
    mask_ii = inh[:, None] & inh[None, :] & offdiag

    return {
        "w_dist_all": _masked_weighted_distance(abs_w, d, offdiag),
        "w_dist_EE": _masked_weighted_distance(abs_w, d, mask_ee),
        "w_dist_EI": _masked_weighted_distance(abs_w, d, mask_ei),
        "w_dist_IE": _masked_weighted_distance(abs_w, d, mask_ie),
        "w_dist_II": _masked_weighted_distance(abs_w, d, mask_ii),
    }


def distance_decay_profile(
    w_rec: np.ndarray,
    d_raw: np.ndarray,
    n_bins: int = 7,
    prune_thresh: float = 1e-3,
) -> dict[str, Any]:
    """Compute distance-binned mean |W|, connection probability, and Spearman rho."""
    w = np.asarray(w_rec, dtype=np.float64)
    d = np.asarray(d_raw, dtype=np.float64)
    n = w.shape[0]
    offdiag = ~np.eye(n, dtype=bool)

    d_off = d[offdiag]
    abs_w_off = np.abs(w[offdiag])

    edges = np.linspace(float(d_off.min()), float(d_off.max()), n_bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    bin_mean_dist = np.full(n_bins, np.nan, dtype=np.float64)
    mean_abs_w = np.full(n_bins, np.nan, dtype=np.float64)
    sem_abs_w = np.full(n_bins, np.nan, dtype=np.float64)
    conn_prob = np.full(n_bins, np.nan, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (d_off >= lo) & (d_off < hi)
        else:
            mask = (d_off >= lo) & (d_off <= hi)
        cnt = int(np.sum(mask))
        counts[b] = cnt
        if cnt == 0:
            continue
        vals = abs_w_off[mask]
        bin_mean_dist[b] = float(np.mean(d_off[mask]))
        mean_abs_w[b] = float(np.mean(vals))
        sem_abs_w[b] = float(np.std(vals, ddof=1) / np.sqrt(cnt)) if cnt > 1 else 0.0
        conn_prob[b] = float(np.mean(vals >= prune_thresh))

    if np.std(abs_w_off) == 0.0 or np.std(d_off) == 0.0:
        rho, pval = 0.0, 1.0
    else:
        res = spearmanr(d_off, abs_w_off)
        rho = float(res.statistic)
        pval = float(res.pvalue)

    return {
        "bin_edges": edges,
        "bin_centers": bin_centers,
        "bin_mean_dist": bin_mean_dist,
        "mean_abs_weight": mean_abs_w,
        "sem_abs_weight": sem_abs_w,
        "conn_prob": conn_prob,
        "counts": counts,
        "spearman_rho": rho,
        "spearman_pvalue": pval,
    }


def maslov_sneppen_rewire(
    b_undir: np.ndarray,
    rng: np.random.Generator,
    n_swaps_factor: int = 10,
) -> np.ndarray:
    """Generate a degree-preserving undirected binary null graph via edge swaps.

    For dense graphs (density > 0.5), rewires the complement graph (non-edges) and
    complements back: mathematically identical degree preservation with high swap
    acceptance rate instead of stalling on near-complete graphs.
    """
    b = (np.asarray(b_undir, dtype=np.float64) > 0.0).copy()
    if b.ndim != 2 or b.shape[0] != b.shape[1]:
        raise ValueError(f"Expected square binary adjacency, got {b.shape}.")
    np.fill_diagonal(b, False)
    if not np.array_equal(b, b.T):
        raise ValueError("b_undir must be symmetric.")

    n = b.shape[0]
    max_undir_edges = n * (n - 1) // 2
    n_edges = int(np.sum(np.triu(b, k=1)))
    if n_edges < 2 or max_undir_edges - n_edges < 2:
        return b.astype(np.float64)

    use_complement = n_edges > (max_undir_edges // 2)
    if use_complement:
        b = ~b
        np.fill_diagonal(b, False)

    u_arr, v_arr = np.where(np.triu(b, k=1))
    m = len(u_arr)
    if m < 2:
        if use_complement:
            b = ~b
            np.fill_diagonal(b, False)
        return b.astype(np.float64)

    edges = np.column_stack([u_arr, v_arr]).astype(np.int64)
    target_swaps = n_swaps_factor * m
    max_attempts = 10 * target_swaps
    swaps_done = 0

    for _ in range(max_attempts):
        if swaps_done >= target_swaps:
            break
        e1 = int(rng.integers(0, m))
        e2 = int(rng.integers(0, m))
        if e1 == e2:
            continue

        a, b_node = int(edges[e1, 0]), int(edges[e1, 1])
        c, d = int(edges[e2, 0]), int(edges[e2, 1])
        if a == c or a == d or b_node == c or b_node == d:
            continue

        if rng.random() < 0.5:
            na1, nb1, na2, nb2 = a, d, c, b_node
        else:
            na1, nb1, na2, nb2 = a, c, b_node, d

        if b[na1, nb1] or b[na2, nb2]:
            continue

        b[a, b_node] = b[b_node, a] = False
        b[c, d] = b[d, c] = False
        b[na1, nb1] = b[nb1, na1] = True
        b[na2, nb2] = b[nb2, na2] = True

        edges[e1, 0], edges[e1, 1] = (na1, nb1) if na1 < nb1 else (nb1, na1)
        edges[e2, 0], edges[e2, 1] = (na2, nb2) if na2 < nb2 else (nb2, na2)
        swaps_done += 1

    if use_complement:
        b = ~b
        np.fill_diagonal(b, False)
    return b.astype(np.float64)


def binary_clustering(b_undir: np.ndarray) -> float:
    """Mean local binary clustering coefficient across all nodes."""
    a = (np.asarray(b_undir, dtype=np.float64) > 0.0).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    deg = a.sum(axis=1)
    denom = deg * (deg - 1.0)
    two_tri = np.sum((a @ a) * a, axis=1)
    cc = np.where(denom > 0.0, two_tri / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(cc))


def weighted_clustering_onnela(a_sym: np.ndarray) -> float:
    """Mean local weighted clustering coefficient (Onnela et al., 2005)."""
    w = np.maximum(np.asarray(a_sym, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(w, 0.0)
    w_max = float(np.max(w))
    if w_max == 0.0:
        return 0.0
    w_cbrt = np.cbrt(w / w_max)
    deg = (w > 0.0).astype(np.float64).sum(axis=1)
    denom = deg * (deg - 1.0)
    num = np.sum((w_cbrt @ w_cbrt) * w_cbrt, axis=1)
    cc = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(cc))


def characteristic_path_length(b_undir: np.ndarray) -> tuple[float, float]:
    """Compute mean shortest path length over the LCC and the LCC node fraction."""
    a = (np.asarray(b_undir, dtype=np.float64) > 0.0).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    n = a.shape[0]
    if n < 2:
        return 0.0, 0.0

    graph = csr_matrix(a)
    n_comp, comp_labels = connected_components(graph, directed=False)
    comp_sizes = np.bincount(comp_labels, minlength=n_comp)
    lcc_id = int(np.argmax(comp_sizes))
    lcc_nodes = np.flatnonzero(comp_labels == lcc_id)
    lcc_size = len(lcc_nodes)
    lcc_frac = float(lcc_size) / float(n)
    if lcc_size < 2:
        return 0.0, lcc_frac

    sub = graph[lcc_nodes, :][:, lcc_nodes]
    dists = shortest_path(sub, directed=False, unweighted=True)
    offdiag = ~np.eye(lcc_size, dtype=bool)
    finite_vals = dists[offdiag]
    if not np.all(np.isfinite(finite_vals)):
        finite_vals = finite_vals[np.isfinite(finite_vals)]
    if len(finite_vals) == 0:
        return 0.0, lcc_frac
    return float(np.mean(finite_vals)), lcc_frac


def small_worldness(
    b_undir: np.ndarray,
    rng: np.random.Generator,
    n_nulls: int = 20,
    n_swaps_factor: int = 10,
) -> dict[str, float]:
    """Compute small-worldness sigma = (C / C_rand) / (L / L_rand) vs. rewired nulls."""
    b = (np.asarray(b_undir, dtype=np.float64) > 0.0).astype(np.float64)
    np.fill_diagonal(b, 0.0)

    c_obs = binary_clustering(b)
    l_obs, lcc_frac = characteristic_path_length(b)

    if l_obs <= 0.0 or lcc_frac < 0.1 or n_nulls <= 0:
        return {
            "C": c_obs,
            "L": l_obs,
            "lcc_fraction": lcc_frac,
            "C_rand": float("nan"),
            "L_rand": float("nan"),
            "C_ratio": float("nan"),
            "L_ratio": float("nan"),
            "sigma": float("nan"),
        }

    c_nulls: list[float] = []
    l_nulls: list[float] = []
    for _ in range(n_nulls):
        b_null = maslov_sneppen_rewire(b, rng, n_swaps_factor=n_swaps_factor)
        c_nulls.append(binary_clustering(b_null))
        l_n, _ = characteristic_path_length(b_null)
        if l_n > 0.0:
            l_nulls.append(l_n)

    c_rand = float(np.mean(c_nulls)) if c_nulls else float("nan")
    l_rand = float(np.mean(l_nulls)) if l_nulls else float("nan")

    c_ratio = c_obs / c_rand if (np.isfinite(c_rand) and c_rand > 0.0) else float("nan")
    l_ratio = l_obs / l_rand if (np.isfinite(l_rand) and l_rand > 0.0) else float("nan")
    sigma = (
        c_ratio / l_ratio
        if (np.isfinite(c_ratio) and np.isfinite(l_ratio) and l_ratio > 0.0)
        else float("nan")
    )

    return {
        "C": c_obs,
        "L": l_obs,
        "lcc_fraction": lcc_frac,
        "C_rand": c_rand,
        "L_rand": l_rand,
        "C_ratio": float(c_ratio),
        "L_ratio": float(l_ratio),
        "sigma": float(sigma),
    }


def _compute_modularity(a: np.ndarray, labels: np.ndarray, two_m: float) -> float:
    if two_m <= 0.0:
        return 0.0
    k = a.sum(axis=1)
    q_sum = 0.0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        in_w = float(np.sum(a[np.ix_(idx, idx)]))
        tot_k = float(np.sum(k[idx]))
        q_sum += in_w - (tot_k * tot_k) / two_m
    return float(q_sum / two_m)


def _louvain_single_pass(
    a_orig: np.ndarray,
    rng: np.random.Generator,
    max_phase1_iters: int = 50,
) -> tuple[float, np.ndarray]:
    n_orig = a_orig.shape[0]
    two_m = float(np.sum(a_orig))
    if two_m <= 0.0:
        return 0.0, np.arange(n_orig, dtype=np.int64)

    a = a_orig.copy()
    node_to_orig_comm = np.arange(n_orig, dtype=np.int64)

    while True:
        n = a.shape[0]
        if n <= 1:
            break

        k = a.sum(axis=1)
        comm = np.arange(n, dtype=np.int64)
        sum_tot = k.copy()

        # Precompute neighbor indices excluding self-loops for fast local moves.
        neighbors = [
            np.flatnonzero(np.where(np.arange(n) != i, a[i], 0.0) > 0.0)
            for i in range(n)
        ]

        improved_global = False
        for _ in range(max_phase1_iters):
            moved = False
            order = rng.permutation(n)
            for i in order:
                nbrs = neighbors[i]
                if len(nbrs) == 0:
                    continue

                c_old = int(comm[i])
                ki = float(k[i])
                sum_tot[c_old] -= ki

                # Accumulate edge weight from node i to neighboring communities (vectorized).
                nbr_comms = comm[nbrs]
                w_to_comm = np.bincount(nbr_comms, weights=a[i, nbrs], minlength=n)
                active_comms = np.unique(nbr_comms)
                stay_gain = float(w_to_comm[c_old]) - ki * float(sum_tot[c_old]) / two_m
                cand_gains = w_to_comm[active_comms] - ki * sum_tot[active_comms] / two_m
                best_pos = int(np.argmax(cand_gains))
                if float(cand_gains[best_pos]) > stay_gain + 1e-12:
                    best_comm = int(active_comms[best_pos])
                else:
                    best_comm = c_old

                comm[i] = best_comm
                sum_tot[best_comm] += ki
                if best_comm != c_old:
                    moved = True
                    improved_global = True

            if not moved:
                break

        if not improved_global:
            break

        # Relabel communities contiguously and aggregate graph (preserving self-loops).
        unique_comms, inv = np.unique(comm, return_inverse=True)
        n_new = len(unique_comms)
        if n_new == n:
            break

        node_to_orig_comm = inv[node_to_orig_comm]
        a_new = np.zeros((n_new, n_new), dtype=np.float64)
        for c_i in range(n_new):
            idx_i = np.flatnonzero(inv == c_i)
            block_rows = a[idx_i, :]
            for c_j in range(c_i, n_new):
                idx_j = np.flatnonzero(inv == c_j)
                w_sum = float(np.sum(block_rows[:, idx_j]))
                a_new[c_i, c_j] = w_sum
                a_new[c_j, c_i] = w_sum
        a = a_new

    _, final_labels = np.unique(node_to_orig_comm, return_inverse=True)
    q_exact = _compute_modularity(a_orig, final_labels, two_m)
    return q_exact, final_labels.astype(np.int64)


def louvain_modularity(
    a_sym: np.ndarray,
    rng: np.random.Generator,
    n_restarts: int = 10,
) -> tuple[float, np.ndarray]:
    """Maximize Newman-Girvan weighted modularity via pure-NumPy greedy Louvain."""
    a = np.maximum(np.asarray(a_sym, dtype=np.float64), 0.0).copy()
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected square symmetric adjacency, got {a.shape}.")
    a = 0.5 * (a + a.T)
    np.fill_diagonal(a, 0.0)

    best_q = -np.inf
    best_labels = np.arange(a.shape[0], dtype=np.int64)
    for _ in range(max(1, n_restarts)):
        q, labels = _louvain_single_pass(a, rng)
        if q > best_q:
            best_q = q
            best_labels = labels
    return float(best_q), best_labels


def module_spatial_compactness(labels: np.ndarray, d_raw: np.ndarray) -> float:
    """Ratio of mean intra-module to inter-module 3D Euclidean distance (<1 = localized)."""
    lbl = np.asarray(labels, dtype=np.int64)
    d = np.asarray(d_raw, dtype=np.float64)
    n = lbl.shape[0]
    if d.shape != (n, n):
        raise ValueError(f"Shape mismatch: labels={lbl.shape}, d_raw={d.shape}.")
    offdiag = ~np.eye(n, dtype=bool)
    same_mask = (lbl[:, None] == lbl[None, :]) & offdiag
    diff_mask = (lbl[:, None] != lbl[None, :]) & offdiag
    if not np.any(same_mask) or not np.any(diff_mask):
        return float("nan")
    mean_diff = float(np.mean(d[diff_mask]))
    if mean_diff == 0.0:
        return float("nan")
    return float(np.mean(d[same_mask]) / mean_diff)


def strength_gini(a_sym: np.ndarray) -> float:
    """Gini coefficient of undirected weighted node strengths (0 = uniform, 1 = extreme hub)."""
    a = np.maximum(np.asarray(a_sym, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(a, 0.0)
    s = np.sort(a.sum(axis=1))
    total = float(np.sum(s))
    n = len(s)
    if n == 0 or total == 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * s)) / (n * total) - (n + 1.0) / n)


def degree_max_to_mean(b_undir: np.ndarray) -> float:
    """Ratio of maximum to mean binary node degree."""
    b = (np.asarray(b_undir, dtype=np.float64) > 0.0).astype(np.float64)
    np.fill_diagonal(b, 0.0)
    deg = b.sum(axis=1)
    mean_deg = float(np.mean(deg))
    if mean_deg == 0.0:
        return 0.0
    return float(np.max(deg) / mean_deg)
