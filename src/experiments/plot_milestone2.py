"""Standalone Milestone 2 figure generator (reads strictly from cached results/data/)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

VARIANTS: tuple[str, ...] = ("dense", "l1", "dale", "se", "se_dale")

DISPLAY_NAMES: dict[str, str] = {
    "dense": "DenseRNN",
    "l1": "L1RNN",
    "dale": "DaleRNN",
    "se": "seRNN",
    "se_dale": "seDaleRNN",
}

MODEL_COLORS: dict[str, str] = {
    "dense": "#1F77B4",
    "l1": "#E69F00",
    "dale": "#009E73",
    "se": "#7B3294",
    "se_dale": "#C51B7D",
}

MODEL_MARKERS: dict[str, str] = {
    "dense": "o",
    "l1": "^",
    "dale": "D",
    "se": "v",
    "se_dale": "s",
}

# Colorblind-friendly distinct module hues with strong contrast on white.
COMM_PALETTE: tuple[str, ...] = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#B8860B",
    "#3B8EC2", "#6A3D9A", "#B15928", "#4D4D4D", "#1B7837",
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, sem


def plot_wiring_pareto_sweep(
    sweep_csv: Path,
    ensemble_csv: Path | None,
    output_path: Path,
) -> None:
    """Create 1x2 wiring-strength Pareto sweep figure."""
    _configure_style()
    sweep_rows = _read_csv(sweep_csv)
    canonical_pts: dict[str, tuple[float, float, float]] = {}
    if ensemble_csv is not None and ensemble_csv.exists():
        ens_rows = _read_csv(ensemble_csv)
        for v in ("l1", "se", "se_dale"):
            sub = [r for r in ens_rows if r["variant"] == v]
            if sub:
                sp_m, _ = _mean_sem([100.0 * float(r["sparsity"]) for r in sub])
                gap_m, _ = _mean_sem([float(r["gap_bits"]) for r in sub])
                wd_m, _ = _mean_sem([float(r["w_dist_norm"]) for r in sub])
                canonical_pts[v] = (sp_m, gap_m, wd_m)

    fig, (ax_gap, ax_dist) = plt.subplots(
        1,
        2,
        figsize=(12.0, 4.7),
        gridspec_kw={"wspace": 0.27},
    )

    for v in ("l1", "se", "se_dale"):
        sub = sorted(
            [r for r in sweep_rows if r["variant"] == v],
            key=lambda r: float(r["lambda_reg"]),
        )
        sp = np.array([100.0 * float(r["sparsity"]) for r in sub])
        gap = np.array([float(r["gap_bits"]) for r in sub])
        wd = np.array([float(r["w_dist_norm"]) for r in sub])
        lams = [float(r["lambda_reg"]) for r in sub]

        ax_gap.plot(
            sp,
            gap,
            marker=MODEL_MARKERS[v],
            color=MODEL_COLORS[v],
            linewidth=2.0,
            markersize=6.2,
            label=DISPLAY_NAMES[v],
            zorder=3,
        )
        ax_dist.plot(
            sp,
            wd,
            marker=MODEL_MARKERS[v],
            color=MODEL_COLORS[v],
            linewidth=2.0,
            markersize=6.2,
            label=DISPLAY_NAMES[v],
            zorder=3,
        )

        # Annotate endpoint lambdas with bespoke non-overlapping offsets.
        label_offsets = {
            ("l1", 0): (-6, 8),
            ("l1", len(lams) - 1): (0, 8),
            ("se", 0): (-4, -13),
            ("se", len(lams) - 1): (-16, 10),
            ("se_dale", 0): (8, 8),
            ("se_dale", len(lams) - 1): (0, -13),
        }
        for i in (0, len(lams) - 1):
            ax_gap.annotate(
                f"λ={lams[i]:g}",
                (sp[i], gap[i]),
                textcoords="offset points",
                xytext=label_offsets[(v, i)],
                ha="center",
                fontsize=7.3,
                color=MODEL_COLORS[v],
            )

        if v in canonical_pts:
            csp, cgap, cwd = canonical_pts[v]
            ax_gap.scatter(
                [csp],
                [cgap],
                s=190,
                facecolors="none",
                edgecolors=MODEL_COLORS[v],
                linewidths=2.2,
                zorder=5,
            )
            ax_dist.scatter(
                [csp],
                [cwd],
                s=190,
                facecolors="none",
                edgecolors=MODEL_COLORS[v],
                linewidths=2.2,
                zorder=5,
            )

    # Dense and Dale anchors at lambda = 0.
    for v in ("dense", "dale"):
        sub = [r for r in sweep_rows if r["variant"] == v]
        if sub:
            r = sub[0]
            sp0 = 100.0 * float(r["sparsity"])
            gap0 = float(r["gap_bits"])
            wd0 = float(r["w_dist_norm"])
            ax_gap.scatter(
                [sp0],
                [gap0],
                marker=MODEL_MARKERS[v],
                s=68,
                color=MODEL_COLORS[v],
                edgecolors="black",
                linewidths=0.6,
                label=f"{DISPLAY_NAMES[v]} (λ=0)",
                zorder=4,
            )
            ax_dist.scatter(
                [sp0],
                [wd0],
                marker=MODEL_MARKERS[v],
                s=68,
                color=MODEL_COLORS[v],
                edgecolors="black",
                linewidths=0.6,
                label=f"{DISPLAY_NAMES[v]} (λ=0)",
                zorder=4,
            )

    ax_gap.axhline(0.020, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
    ax_gap.text(
        99.0,
        0.0205,
        "0.020 bits budget",
        fontsize=8.0,
        color="#555555",
        ha="right",
        va="bottom",
    )
    ax_gap.set_xlabel("Weight Sparsity (% |W| < 1e-3)")
    ax_gap.set_ylabel("Gap to Bayes Floor (bits/trial)")
    ax_gap.set_title("A. Sparsity–Performance Pareto Trade-off")
    ax_gap.grid(color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_gap.set_xlim(-3, 102)
    y_max = max(float(r["gap_bits"]) for r in sweep_rows)
    ax_gap.set_ylim(-0.0025, max(0.025, y_max * 1.15))

    ax_dist.axhline(1.0, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
    ax_dist.text(
        99.0,
        0.994,
        "Random lattice (1.0)",
        fontsize=8.0,
        color="#555555",
        ha="right",
        va="top",
    )
    ax_dist.set_xlabel("Weight Sparsity (% |W| < 1e-3)")
    ax_dist.set_ylabel("Normalized Mean Weighted Distance")
    ax_dist.set_title("B. Wiring Cost Reduction vs. Sparsity")
    ax_dist.grid(color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_dist.set_xlim(-3, 102)

    handles, labels = ax_dist.get_legend_handles_labels()
    if canonical_pts:
        handles.append(
            Line2D(
                [0], [0], marker="o", ls="None", ms=10.5,
                mfc="none", mec="#333333", mew=2.0,
                label="Canonical 5-seed mean",
            )
        )
        labels.append("Canonical 5-seed mean")
    ax_dist.legend(handles=handles, labels=labels, loc="lower left", fontsize=8.2)
    ax_gap.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Milestone 2 Wiring-Strength Pareto Sweep (seed=42, λ ∈ {0.1, 0.3, 0.7, 1.5, 3.0, 6.0})",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _draw_projected_wiring_map(
    ax: plt.Axes,
    coords: np.ndarray,
    is_inh: np.ndarray,
    w_rec: np.ndarray,
    labels: np.ndarray,
    title: str,
    edge_density: float = 0.10,
) -> None:
    """Draw 2D x-y projection of the 5x4x4 lattice with top strongest edges."""
    n = coords.shape[0]
    # Small deterministic jitter by z-layer so all 4 neurons per (x, y) column are visible!
    z = coords[:, 2]
    z_jitter = (z - 1.5) * 0.125
    px = coords[:, 0] + z_jitter
    py = coords[:, 1] + (z - 1.5) * 0.095

    mag = np.abs(w_rec).copy()
    np.fill_diagonal(mag, 0.0)
    a_sym = 0.5 * (mag + mag.T)
    iu, iv = np.triu_indices(n, k=1)
    edge_w = a_sym[iu, iv]
    k = max(1, int(round(edge_density * len(edge_w))))
    top_idx = np.argsort(-edge_w, kind="mergesort")[:k]

    segments = []
    colors = []
    widths = []
    w_pos = edge_w[top_idx]
    w_max = float(np.max(w_pos)) if len(w_pos) > 0 and np.max(w_pos) > 0 else 1.0
    for idx in top_idx:
        if edge_w[idx] <= 0.0:
            continue
        i, j = int(iu[idx]), int(iv[idx])
        segments.append([(px[i], py[i]), (px[j], py[j])])
        norm_w = float(edge_w[idx] / w_max)
        same_comm = labels[i] == labels[j]
        if same_comm:
            base = COMM_PALETTE[int(labels[i]) % len(COMM_PALETTE)]
            colors.append(matplotlib.colors.to_rgba(base, alpha=0.12 + 0.38 * norm_w))
        else:
            colors.append((0.45, 0.45, 0.45, 0.06 + 0.16 * norm_w))
        widths.append(0.35 + 1.55 * norm_w)

    lc = LineCollection(segments, colors=colors, linewidths=widths, zorder=1)
    ax.add_collection(lc)

    # Nodes colored by Louvain community; E = circles, I = triangles.
    node_colors = [COMM_PALETTE[int(c) % len(COMM_PALETTE)] for c in labels]
    exc_idx = np.flatnonzero(~is_inh)
    inh_idx = np.flatnonzero(is_inh)
    ax.scatter(
        px[exc_idx],
        py[exc_idx],
        c=[node_colors[i] for i in exc_idx],
        s=30,
        marker="o",
        edgecolors="white",
        linewidths=0.45,
        zorder=3,
    )
    ax.scatter(
        px[inh_idx],
        py[inh_idx],
        c=[node_colors[i] for i in inh_idx],
        s=44,
        marker="^",
        edgecolors="black",
        linewidths=0.65,
        zorder=4,
    )

    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("x (z-layers slightly offset)", fontsize=8.8)
    ax.set_ylabel("y", fontsize=8.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=5)
    ax.grid(color="#F2F2F2", linewidth=0.7, zorder=0)


def plot_brainlike_topology(
    ensemble_csv: Path,
    decay_csv: Path,
    seed0_npz: Path,
    output_path: Path,
) -> None:
    """Create 2x2 hero topology figure across the 5-seed canonical ensemble."""
    _configure_style()
    ens_rows = _read_csv(ensemble_csv)
    decay_rows = _read_csv(decay_csv)
    s0 = np.load(seed0_npz)

    fig = plt.figure(figsize=(13.6, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25)

    # ---- Panel A: Distance-Dependent Connectivity Decay + E->E vs I->E inset ----
    ax_dec = fig.add_subplot(gs[0, 0])
    for v in VARIANTS:
        sub_v = [r for r in decay_rows if r["variant"] == v]
        bins = sorted({int(r["bin_idx"]) for r in sub_v})
        xs, ys, es = [], [], []
        for b in bins:
            sb = [r for r in sub_v if int(r["bin_idx"]) == b]
            d_m, _ = _mean_sem([float(r["bin_mean_dist"]) for r in sb])
            w_m, w_se = _mean_sem([float(r["mean_abs_weight"]) for r in sb])
            if np.isfinite(d_m) and np.isfinite(w_m):
                xs.append(d_m)
                ys.append(w_m)
                es.append(w_se)
        xs_a, ys_a, es_a = np.array(xs), np.array(ys), np.array(es)
        ax_dec.plot(
            xs_a,
            ys_a,
            marker=MODEL_MARKERS[v],
            color=MODEL_COLORS[v],
            linewidth=2.0,
            markersize=5.2,
            label=DISPLAY_NAMES[v],
        )
        ax_dec.fill_between(
            xs_a,
            np.maximum(1e-5, ys_a - es_a),
            ys_a + es_a,
            color=MODEL_COLORS[v],
            alpha=0.18,
            linewidth=0,
        )

    ax_dec.set_yscale("log")
    ax_dec.set_ylim(5.5e-4, 0.34)
    ax_dec.set_xlabel("3D Euclidean Distance")
    ax_dec.set_ylabel("Mean |W_ij| (log scale, mean ± SEM)")
    ax_dec.set_title("A. Distance-Dependent Connectivity Decay")
    ax_dec.grid(color="#EFEFEF", linewidth=0.8, which="major")
    ax_dec.legend(loc="upper center", fontsize=7.8, ncol=3, columnspacing=1.0, handletextpad=0.5)

    # Clean inset in open lower-left pocket: E->E vs E->I vs I->E vs I->I in seDaleRNN.
    sd_rows = [r for r in ens_rows if r["variant"] == "se_dale"]
    ax_in = ax_dec.inset_axes([0.11, 0.095, 0.39, 0.27])
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.96)
    block_keys = ("w_dist_EE", "w_dist_EI", "w_dist_IE", "w_dist_II")
    block_labels = ("E→E", "E→I", "I→E", "I→I")
    block_means = [_mean_sem([float(r[k]) for r in sd_rows])[0] for k in block_keys]
    block_sems = [_mean_sem([float(r[k]) for r in sd_rows])[1] for k in block_keys]
    block_colors = ("#3B7DD8", "#6BAED6", "#D6495B", "#A50F15")
    bx = np.arange(4)
    ax_in.bar(bx, block_means, yerr=block_sems, color=block_colors, width=0.68, capsize=2.2, edgecolor="white")
    ax_in.axhline(1.0, color="#666666", ls="--", lw=0.9)
    ax_in.set_xticks(bx)
    ax_in.set_xticklabels(block_labels, fontsize=7.4)
    ax_in.tick_params(axis="y", labelsize=7.2)
    ax_in.set_yticks([0.0, 0.5, 1.0])
    ax_in.set_ylim(0.0, max(1.18, max(block_means) * 1.18))
    ax_in.set_title("seDaleRNN Sub-block wD", fontsize=7.8, fontweight="bold", pad=3)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    # ---- Panel B: Small-Worldness (sigma) vs Modularity (Q) at top-15% density ----
    ax_sw = fig.add_subplot(gs[0, 1])
    for v in VARIANTS:
        sub = [r for r in ens_rows if r["variant"] == v]
        qs = [float(r["Q_topk"]) for r in sub]
        sigs = [float(r["sigma_topk"]) for r in sub]
        q_m, q_se = _mean_sem(qs)
        s_m, s_se = _mean_sem(sigs)

        ax_sw.scatter(
            qs,
            sigs,
            color=MODEL_COLORS[v],
            marker=MODEL_MARKERS[v],
            s=30,
            alpha=0.35,
            edgecolors="none",
            zorder=2,
        )
        ax_sw.errorbar(
            [q_m],
            [s_m],
            xerr=[q_se],
            yerr=[s_se],
            fmt=MODEL_MARKERS[v],
            color=MODEL_COLORS[v],
            markersize=9.0,
            markeredgecolor="black",
            markeredgewidth=0.7,
            elinewidth=1.8,
            capsize=3.0,
            label=DISPLAY_NAMES[v],
            zorder=4,
        )

    ax_sw.axhline(1.0, color="#444444", linestyle="--", linewidth=1.2, zorder=1)
    ax_sw.text(
        0.99,
        1.003,
        "Random null (σ = 1.0)",
        transform=ax_sw.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#444444",
    )
    ax_sw.set_xlabel("Weighted Modularity Q (top-15% density)")
    ax_sw.set_ylabel("Small-Worldness σ (vs. rewired null)")
    ax_sw.set_title("B. Small-Worldness vs. Modularity (Density-Matched)")
    ax_sw.grid(color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_sw.legend(loc="upper left", fontsize=8.3)

    # ---- Panel C: Spatial Compactness & Strength Gini (Hubness) ----
    gs_c = gs[1, 0].subgridspec(1, 2, wspace=0.34)
    ax_comp = fig.add_subplot(gs_c[0, 0])
    ax_gini = fig.add_subplot(gs_c[0, 1])
    x_pos = np.arange(len(VARIANTS))
    short_names = ["Dense", "L1", "Dale", "se", "seDale"]
    rng_j = np.random.default_rng(123)

    for i, v in enumerate(VARIANTS):
        sub = [r for r in ens_rows if r["variant"] == v]
        comp_vals = [float(r["compactness_topk"]) for r in sub]
        gini_vals = [float(r["gini_topk"]) for r in sub]
        cm, cse = _mean_sem(comp_vals)
        gm, gse = _mean_sem(gini_vals)
        jitter = rng_j.uniform(-0.16, 0.16, size=len(sub))

        ax_comp.bar(i, cm, width=0.66, color=MODEL_COLORS[v], alpha=0.78, edgecolor="white", zorder=2)
        ax_comp.errorbar(i, cm, yerr=cse, color="#222222", lw=1.4, capsize=2.8, zorder=4)
        ax_comp.scatter(i + jitter, comp_vals, s=22, color=MODEL_COLORS[v], edgecolors="black", linewidths=0.45, alpha=0.9, zorder=5)

        ax_gini.bar(i, gm, width=0.66, color=MODEL_COLORS[v], alpha=0.78, edgecolor="white", zorder=2)
        ax_gini.errorbar(i, gm, yerr=gse, color="#222222", lw=1.4, capsize=2.8, zorder=4)
        ax_gini.scatter(i + jitter, gini_vals, s=22, color=MODEL_COLORS[v], edgecolors="black", linewidths=0.45, alpha=0.9, zorder=5)

    ax_comp.axhline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
    ax_comp.set_xticks(x_pos)
    ax_comp.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.8)
    ax_comp.set_ylabel("Intra / Inter-Module Distance")
    ax_comp.set_title("C1. Spatial Compactness", fontsize=10.2, fontweight="bold")
    ax_comp.set_ylim(0.0, 1.18)
    ax_comp.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)

    ax_gini.set_xticks(x_pos)
    ax_gini.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.8)
    ax_gini.set_ylabel("Strength Gini Coefficient")
    ax_gini.set_title("C2. Hubness (Top-15%)", fontsize=10.2, fontweight="bold")
    ax_gini.set_ylim(0.0, max(0.55, max(float(r["gini_topk"]) for r in ens_rows) * 1.25))
    ax_gini.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)

    # ---- Panel D: Side-by-Side 2D Projected Wiring Maps (L1RNN vs seDaleRNN, seed 0) ----
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.16)
    ax_m1 = fig.add_subplot(gs_d[0, 0])
    ax_m2 = fig.add_subplot(gs_d[0, 1])

    coords = s0["coords"]
    is_inh = s0["is_inhibitory"].astype(bool)
    _draw_projected_wiring_map(
        ax_m1,
        coords,
        is_inh,
        s0["l1_W_rec"],
        s0["l1_labels_topk"],
        f"D1. L1RNN (seed 0)\nQ={float(s0['l1_Q_topk']):.2f}, wD={float(s0['l1_w_dist_norm']):.2f}",
        edge_density=0.10,
    )
    _draw_projected_wiring_map(
        ax_m2,
        coords,
        is_inh,
        s0["se_dale_W_rec"],
        s0["se_dale_labels_topk"],
        f"D2. seDaleRNN (seed 0)\nQ={float(s0['se_dale_Q_topk']):.2f}, wD={float(s0['se_dale_w_dist_norm']):.2f}",
        edge_density=0.10,
    )
    ax_m2.set_ylabel("")
    ax_m2.tick_params(axis="y", labelleft=False)
    # Minimal cell-type legend cleanly below Panel D x-axis labels.
    cell_handles = [
        Line2D([0], [0], marker="o", ls="None", ms=6.0, mfc="#888888", mec="white", label="Excitatory (E)"),
        Line2D([0], [0], marker="^", ls="None", ms=6.4, mfc="#888888", mec="black", mew=0.6, label="Inhibitory (I)"),
    ]
    ax_m2.legend(handles=cell_handles, loc="upper center", bbox_to_anchor=(-0.08, -0.26), ncol=2, fontsize=8.2)

    fig.suptitle(
        "Milestone 2 Brain-Like Graph Topology Across 5-Seed Canonical Ensemble (top-15% density matched)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Milestone 2 publication figures from cached data.")
    parser.add_argument("--sweep-csv", type=Path, default=Path("results/data/m2_lambda_sweep.csv"))
    parser.add_argument("--ensemble-csv", type=Path, default=Path("results/data/m2_ensemble_topology.csv"))
    parser.add_argument("--decay-csv", type=Path, default=Path("results/data/m2_distance_decay.csv"))
    parser.add_argument("--seed0-npz", type=Path, default=Path("results/data/m2_seed0_wiring.npz"))
    parser.add_argument("--out-pareto", type=Path, default=Path("results/figures/m2_wiring_pareto_sweep.png"))
    parser.add_argument("--out-topology", type=Path, default=Path("results/figures/m2_brainlike_topology.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_wiring_pareto_sweep(args.sweep_csv, args.ensemble_csv, args.out_pareto)
    print(f"Saved {args.out_pareto}")
    plot_brainlike_topology(args.ensemble_csv, args.decay_csv, args.seed0_npz, args.out_topology)
    print(f"Saved {args.out_topology}")


if __name__ == "__main__":
    main()
