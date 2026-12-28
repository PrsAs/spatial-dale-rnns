"""Standalone Milestone 5 figure generator (PyTorch-free; reads cached results/data/)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

VARIANTS: tuple[str, ...] = ("dense", "l1", "dale", "se", "se_dale")

DISPLAY_NAMES: dict[str, str] = {
    "dense": "DenseRNN",
    "l1": "L1RNN",
    "dale": "DaleRNN",
    "se": "seRNN",
    "se_dale": "seDaleRNN",
}

SHORT_NAMES: tuple[str, ...] = ("Dense", "L1", "Dale", "se", "seDale")

MODEL_COLORS: dict[str, str] = {
    "dense": "#1F77B4",
    "l1": "#E69F00",
    "dale": "#009E73",
    "se": "#7B3294",
    "se_dale": "#C51B7D",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.7,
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


def _arch_mean_matrix(mat: np.ndarray, variants: list[str]) -> np.ndarray:
    v_len = len(VARIANTS)
    out = np.zeros((v_len, v_len), dtype=np.float64)
    va = np.asarray(variants)
    for i, vi in enumerate(VARIANTS):
        idx_i = np.flatnonzero(va == vi)
        for j, vj in enumerate(VARIANTS):
            idx_j = np.flatnonzero(va == vj)
            block = mat[np.ix_(idx_i, idx_j)]
            if i == j and len(idx_i) > 1:
                out[i, j] = float(np.mean(block[~np.eye(len(idx_i), dtype=bool)]))
            else:
                out[i, j] = float(np.mean(block))
    return out


def _sep_ratio(mat: np.ndarray, variants: list[str]) -> float:
    m = len(variants)
    iu, iv = np.triu_indices(m, k=1)
    same = np.array([variants[i] == variants[j] for i, j in zip(iu, iv)], dtype=bool)
    vals = mat[iu, iv]
    mw = float(np.mean(vals[same]))
    mb = float(np.mean(vals[~same]))
    return mb / mw if mw > 1e-12 else float("nan")


def _draw_heatmap(
    ax: plt.Axes,
    mat5: np.ndarray,
    cmap_name: str,
    title: str,
    cbar_label: str,
    fmt: str = ".3f",
) -> None:
    cmap = plt.get_cmap(cmap_name)
    vmin = float(np.min(mat5))
    vmax = float(np.max(mat5))
    if vmax <= vmin:
        vmax = vmin + 1e-3
    im = ax.imshow(mat5, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    mid = 0.5 * (vmin + vmax)
    for i in range(mat5.shape[0]):
        for j in range(mat5.shape[1]):
            val = mat5[i, j]
            txt_color = "white" if val > mid + 0.1 * (vmax - vmin) else "#111111"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=txt_color)

    ax.set_xticks(range(len(SHORT_NAMES)))
    ax.set_yticks(range(len(SHORT_NAMES)))
    ax.set_xticklabels(SHORT_NAMES, rotation=20, ha="right", fontsize=8.9)
    ax.set_yticklabels(SHORT_NAMES, fontsize=8.9)
    ax.set_title(title, pad=8)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for sp in ax.spines.values():
        sp.set_color("#CCCCCC")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)


def plot_cka_vs_dsa(
    sim_npz: Path,
    dmd_csv: Path,
    curve_csv: Path,
    output_path: Path,
) -> None:
    """Create 2x2 publication-grade CKA vs. DSA & running Bayes alignment figure."""
    _configure_style()
    sim = np.load(sim_npz)
    dmd_rows = _read_csv(dmd_csv)
    curve_rows = _read_csv(curve_csv)

    variants = [str(v) for v in sim["variants"]]
    diss_cka = 1.0 - sim["cka_delay20"].astype(np.float64)
    dsa = sim["dsa_delay20"].astype(np.float64)

    cka_5 = _arch_mean_matrix(diss_cka, variants)
    dsa_5 = _arch_mean_matrix(dsa, variants)
    ratio_cka = _sep_ratio(diss_cka, variants)
    ratio_dsa = _sep_ratio(dsa, variants)

    fig = plt.figure(figsize=(13.8, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.29)

    # ---- Panel A: 5x5 Static Dissimilarity (1 - Linear CKA) ----
    ax_cka = fig.add_subplot(gs[0, 0])
    _draw_heatmap(
        ax_cka, cka_5, "Blues",
        "A. Static Dissimilarity (1 − Linear CKA)",
        "1 − CKA (t = 20..39)",
        fmt=".3f",
    )

    # ---- Panel B: 5x5 Dynamical Dissimilarity (DSA Procrustes) ----
    ax_dsa = fig.add_subplot(gs[0, 1])
    _draw_heatmap(
        ax_dsa, dsa_5, "Purples",
        "B. Dynamical Dissimilarity (DSA Procrustes)",
        "d_DSA (O(10), t = 20..39)",
        fmt=".3f",
    )

    # ---- Panel C: 300-pair scatter (1 - CKA vs DSA) ----
    ax_sc = fig.add_subplot(gs[1, 0])
    iu, iv = np.triu_indices(len(variants), k=1)
    x_all = diss_cka[iu, iv]
    y_all = dsa[iu, iv]
    rho, pval = spearmanr(x_all, y_all)

    cat_within = np.array([variants[i] == variants[j] for i, j in zip(iu, iv)], dtype=bool)
    cat_dense = (~cat_within) & np.array(
        [(variants[i] == "dense") or (variants[j] == "dense") for i, j in zip(iu, iv)],
        dtype=bool,
    )
    cat_const = (~cat_within) & (~cat_dense)

    ax_sc.scatter(
        x_all[cat_const], y_all[cat_const],
        s=26, color="#7B3294", alpha=0.58, edgecolors="white", linewidths=0.3,
        label="Between constrained", zorder=3,
    )
    ax_sc.scatter(
        x_all[cat_dense], y_all[cat_dense],
        s=28, color="#1F77B4", alpha=0.68, marker="^", edgecolors="white", linewidths=0.3,
        label="Dense vs. constrained", zorder=4,
    )
    ax_sc.scatter(
        x_all[cat_within], y_all[cat_within],
        s=34, color="#E69F00", alpha=0.92, marker="o", edgecolors="#222222", linewidths=0.45,
        label="Within-architecture", zorder=5,
    )

    badge = (
        f"Spearman ρ = {rho:+.2f} (p = {pval:.1e})\n"
        f"Between/Within:\n"
        f"  1−CKA: {ratio_cka:.2f}×  |  DSA: {ratio_dsa:.2f}×"
    )
    ax_sc.text(
        0.97, 0.05, badge,
        transform=ax_sc.transAxes,
        ha="right", va="bottom", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.95),
    )
    ax_sc.set_xlabel("Static Dissimilarity (1 − Linear CKA)")
    ax_sc.set_ylabel("Dynamical Dissimilarity (d_DSA)")
    ax_sc.set_title("C. Static vs. Dynamical Divergence (300 Pairs)")
    ax_sc.grid(color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_sc.legend(loc="upper left", fontsize=8.0)

    # ---- Panel D: Running Exact Bayes Log-Odds Decoding R^2(t) + |lam1| Inset ----
    ax_b = fig.add_subplot(gs[1, 1])

    # Shaded task phase bands.
    phase_bands = [
        (0, 4.5, "#E8F1F8", "Cue"),
        (4.5, 19.5, "#F6F6F6", "Evidence"),
        (19.5, 24.5, "#FFF4E5", "Delay"),
        (24.5, 29.0, "#EDF7ED", "Read"),
    ]
    for x0, x1, col, lbl in phase_bands:
        ax_b.axvspan(x0, x1, color=col, alpha=0.9, zorder=0)
        ax_b.text(
            0.5 * (x0 + x1), 0.985, lbl,
            transform=ax_b.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.6, color="#555555", fontweight="bold",
        )

    ts = sorted({int(r["t"]) for r in curve_rows})
    for v in VARIANTS:
        ms, ses = [], []
        for t in ts:
            vals = [float(r["r2"]) for r in curve_rows if r["variant"] == v and int(r["t"]) == t]
            arr = np.asarray(vals, dtype=np.float64)
            ms.append(float(np.mean(arr)))
            ses.append(float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0)
        ma, sea = np.array(ms), np.array(ses)
        ax_b.plot(ts, ma, color=MODEL_COLORS[v], lw=1.9, label=DISPLAY_NAMES[v], zorder=3)
        ax_b.fill_between(ts, ma - sea, ma + sea, color=MODEL_COLORS[v], alpha=0.14, lw=0, zorder=2)

    ax_b.set_xlim(0, max(ts))
    ax_b.set_ylim(0.905, 1.009)
    ax_b.set_yticks([0.91, 0.93, 0.95, 0.97, 0.99, 1.00])
    ax_b.set_xlabel("Trial Timestep t")
    ax_b.set_ylabel("Held-Out Ridge R²(t) to Exact Bayes L_t")
    ax_b.set_title("D. Running Bayes Alignment & Integrator Stability")
    ax_b.grid(axis="y", color="#EAEAEA", linewidth=0.7, zorder=1)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.01, 0.05), fontsize=7.5, ncol=2, columnspacing=0.9)

    # Compact inset positioned cleanly in white space below the 0.974 curves and above x-ticks.
    ax_in = ax_b.inset_axes([0.49, 0.16, 0.47, 0.36])
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.95)
    bx = np.arange(len(VARIANTS))
    rng_j = np.random.default_rng(19)
    for i, v in enumerate(VARIANTS):
        vals = [float(r["lam1_mag"]) for r in dmd_rows if r["variant"] == v]
        arr = np.asarray(vals, dtype=np.float64)
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        ax_in.bar(i, m, width=0.64, color=MODEL_COLORS[v], alpha=0.80, edgecolor="white", zorder=2)
        ax_in.errorbar(i, m, yerr=se, color="#222222", lw=1.0, capsize=2.0, zorder=4)
        ax_in.scatter(
            i + rng_j.uniform(-0.14, 0.14, size=len(arr)), arr,
            s=11, color=MODEL_COLORS[v], edgecolors="black", linewidths=0.35, zorder=5,
        )
    ax_in.axhline(1.0, color="#111111", ls="--", lw=1.0, zorder=3)
    all_l1 = [float(r["lam1_mag"]) for r in dmd_rows]
    ax_in.set_ylim(min(0.95, min(all_l1) - 0.015), max(1.03, max(all_l1) + 0.015))
    ax_in.set_xticks(bx)
    ax_in.set_xticklabels(SHORT_NAMES, rotation=20, ha="right", fontsize=7.0)
    ax_in.tick_params(axis="y", labelsize=7.0)
    ax_in.set_title("Autonomous DMD |λ₁| (ideal = 1.0)", fontsize=7.4, fontweight="bold", pad=2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    fig.suptitle(
        "Milestone 5 Static (Linear CKA) vs. Dynamical (DSA) Similarity & Bayes Alignment (25 Checkpoints)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Milestone 5 CKA vs DSA figure from cached data.")
    parser.add_argument("--sim-npz", type=Path, default=Path("results/data/m5_similarity_matrices.npz"))
    parser.add_argument("--dmd-csv", type=Path, default=Path("results/data/m5_dmd_summary.csv"))
    parser.add_argument("--curve-csv", type=Path, default=Path("results/data/m5_bayes_decoding_curve.csv"))
    parser.add_argument("--output-fig", type=Path, default=Path("results/figures/m5_cka_vs_dsa.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_cka_vs_dsa(args.sim_npz, args.dmd_csv, args.curve_csv, args.output_fig)
    print(f"Saved {args.output_fig}")


if __name__ == "__main__":
    main()
