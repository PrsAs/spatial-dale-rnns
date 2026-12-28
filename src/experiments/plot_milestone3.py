"""Standalone Milestone 3 figure generator (PyTorch-free; reads cached results/data/)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.6,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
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


def _draw_spatial_tuning_map(
    ax: plt.Axes,
    coords: np.ndarray,
    is_inh: np.ndarray,
    values: np.ndarray,
    active_mask: np.ndarray,
    vmax: float,
    title: str,
    show_ylabel: bool = True,
) -> matplotlib.cm.ScalarMappable:
    z = coords[:, 2]
    px = coords[:, 0] + (z - 1.5) * 0.14
    py = coords[:, 1] + (z - 1.5) * 0.11

    cmap = plt.get_cmap("RdBu_r")
    norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)

    act = active_mask.astype(bool)
    inact = ~act
    exc = ~is_inh
    inh = is_inh

    # Faint hollow outlines for silent/pruned neurons.
    if np.any(inact & exc):
        ax.scatter(
            px[inact & exc], py[inact & exc],
            s=36, marker="o", facecolors="none", edgecolors="#BBBBBB", linewidths=0.8, alpha=0.55, zorder=2,
        )
    if np.any(inact & inh):
        ax.scatter(
            px[inact & inh], py[inact & inh],
            s=48, marker="^", facecolors="none", edgecolors="#999999", linewidths=0.8, alpha=0.55, zorder=2,
        )

    # Active neurons colored by signed selectivity.
    if np.any(act & exc):
        ax.scatter(
            px[act & exc], py[act & exc],
            c=values[act & exc], cmap=cmap, norm=norm,
            s=46, marker="o", edgecolors="#333333", linewidths=0.45, zorder=3,
        )
    if np.any(act & inh):
        ax.scatter(
            px[act & inh], py[act & inh],
            c=values[act & inh], cmap=cmap, norm=norm,
            s=62, marker="^", edgecolors="black", linewidths=0.85, zorder=4,
        )

    ax.set_xlim(-0.58, 4.58)
    ax.set_ylim(-0.58, 3.58)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("x (z-layers offset)", fontsize=8.8)
    if show_ylabel:
        ax.set_ylabel("y", fontsize=8.8)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=5)
    ax.grid(color="#F1F1F1", linewidth=0.7, zorder=0)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)


def plot_functional_topography(
    topo_csv: Path,
    decay_csv: Path,
    seed0_npz: Path,
    output_path: Path,
) -> None:
    """Create 2x2 publication-grade functional topography figure."""
    _configure_style()
    topo_rows = _read_csv(topo_csv)
    decay_rows = _read_csv(decay_csv)
    s0 = np.load(seed0_npz)

    fig = plt.figure(figsize=(14.0, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26)

    # ---- Panel A: Functional Correlation Decay ----
    ax_dec = fig.add_subplot(gs[0, 0])
    for v in VARIANTS:
        sub_v = [r for r in decay_rows if r["variant"] == v]
        bins = sorted({int(r["bin_idx"]) for r in sub_v})
        xs, ys, es = [], [], []
        for b in bins:
            sb = [r for r in sub_v if int(r["bin_idx"]) == b]
            dm, _ = _mean_sem([float(r["bin_mean_dist"]) for r in sb])
            cm, cse = _mean_sem([float(r["mean_abs_corr"]) for r in sb])
            if np.isfinite(dm) and np.isfinite(cm):
                xs.append(dm)
                ys.append(cm)
                es.append(cse)
        xa, ya, ea = np.array(xs), np.array(ys), np.array(es)
        ax_dec.plot(
            xa, ya,
            marker=MODEL_MARKERS[v],
            color=MODEL_COLORS[v],
            linewidth=2.0,
            markersize=5.2,
            label=DISPLAY_NAMES[v],
        )
        ax_dec.fill_between(xa, ya - ea, ya + ea, color=MODEL_COLORS[v], alpha=0.17, lw=0)

    ax_dec.set_xlabel("3D Euclidean Distance")
    ax_dec.set_ylabel("Mean |corr(r_i, r_j)| (mean ± SEM)")
    ax_dec.set_title("A. Functional Correlation vs. 3D Distance")
    ax_dec.grid(color="#EFEFEF", linewidth=0.8)
    ax_dec.legend(loc="best", fontsize=8.1, ncol=2)

    # ---- Panel B: Moran's I Permutation z-scores ----
    ax_mor = fig.add_subplot(gs[0, 1])
    metrics = [
        ("moran_z_prior", "Prior\n(delay)"),
        ("moran_z_evid", "Evidence\n(late)"),
        ("moran_z_choice", "Choice\n(readout)"),
    ]
    x_base = np.arange(len(metrics))
    width = 0.155
    rng_j = np.random.default_rng(31)

    for vi, v in enumerate(VARIANTS):
        sub = [r for r in topo_rows if r["variant"] == v]
        offset = (vi - 2.0) * width
        for mi, (col, _) in enumerate(metrics):
            vals = [float(r[col]) for r in sub]
            m, se = _mean_sem(vals)
            xpos = x_base[mi] + offset
            ax_mor.bar(
                xpos, m, width=width * 0.9,
                color=MODEL_COLORS[v], alpha=0.82, edgecolor="white",
                label=DISPLAY_NAMES[v] if mi == 0 else None,
                zorder=2,
            )
            ax_mor.errorbar(xpos, m, yerr=se, color="#222222", lw=1.2, capsize=2.0, zorder=4)
            jitter = rng_j.uniform(-width * 0.2, width * 0.2, size=len(vals))
            ax_mor.scatter(
                xpos + jitter, vals, s=14, color=MODEL_COLORS[v],
                edgecolors="black", linewidths=0.35, alpha=0.85, zorder=5,
            )

    ax_mor.axhline(0.0, color="#888888", lw=0.9, zorder=1)
    ax_mor.axhline(1.96, color="#333333", ls="--", lw=1.2, zorder=1)
    ax_mor.text(
        len(metrics) - 0.52, 2.08, "z = 1.96 (p < 0.05)",
        ha="right", va="bottom", fontsize=7.8, color="#333333",
    )
    ax_mor.set_xticks(x_base)
    ax_mor.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.2)
    ax_mor.set_ylabel("Moran's I Permutation z-score")
    ax_mor.set_title("B. 3D Functional Clustering (Moran's I)")
    ax_mor.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_mor.legend(loc="upper left", fontsize=7.9, ncol=3, columnspacing=0.9)

    # ---- Panel C: Split into C1 (Participation Ratio) & C2 (E vs I Tuning in Dale/seDale) ----
    gs_c = gs[1, 0].subgridspec(1, 2, wspace=0.34, width_ratios=[1.12, 1.0])
    ax_pr = fig.add_subplot(gs_c[0, 0])
    ax_ei = fig.add_subplot(gs_c[0, 1])

    phase_cols = [
        ("pr_prior_cue", "Cue"),
        ("pr_evidence", "Evid"),
        ("pr_delay", "Delay"),
        ("pr_readout", "Read"),
    ]
    px_arr = np.arange(len(phase_cols))
    for v in VARIANTS:
        sub = [r for r in topo_rows if r["variant"] == v]
        ms = [_mean_sem([float(r[c]) for r in sub])[0] for c, _ in phase_cols]
        ses = [_mean_sem([float(r[c]) for r in sub])[1] for c, _ in phase_cols]
        ax_pr.errorbar(
            px_arr, ms, yerr=ses,
            marker=MODEL_MARKERS[v], color=MODEL_COLORS[v],
            lw=1.9, ms=5.0, capsize=2.2, label=DISPLAY_NAMES[v],
        )
    ax_pr.set_xticks(px_arr)
    ax_pr.set_xticklabels([lbl for _, lbl in phase_cols], fontsize=8.8)
    ax_pr.set_ylabel("Participation Ratio (PR)")
    ax_pr.set_title("C1. Dimensionality Across Phases", fontsize=10.0, fontweight="bold")
    ax_pr.grid(axis="y", color="#EFEFEF", linewidth=0.8)
    ax_pr.legend(loc="best", fontsize=7.4)

    # C2: E vs I mean |beta_evid| and |beta_choice| in DaleRNN and seDaleRNN.
    groups = [
        ("dale", "Dale\nEvid", "abs_beta_evid"),
        ("dale", "Dale\nChoice", "abs_beta_choice"),
        ("se_dale", "seDale\nEvid", "abs_beta_evid"),
        ("se_dale", "seDale\nChoice", "abs_beta_choice"),
    ]
    gx = np.arange(len(groups))
    bw = 0.34
    for gi, (v, _, prefix) in enumerate(groups):
        sub = [r for r in topo_rows if r["variant"] == v]
        ev_e = [float(r[f"{prefix}_E"]) for r in sub]
        ev_i = [float(r[f"{prefix}_I"]) for r in sub]
        me, see = _mean_sem(ev_e)
        mi, sei = _mean_sem(ev_i)

        ax_ei.bar(
            gi - bw / 2, me, width=bw * 0.92, color="#3B7DD8", alpha=0.88,
            edgecolor="white", label="Excitatory (E)" if gi == 0 else None, zorder=2,
        )
        ax_ei.errorbar(gi - bw / 2, me, yerr=see, color="#222222", lw=1.1, capsize=2.0, zorder=4)
        ax_ei.scatter(
            np.full(len(ev_e), gi - bw / 2) + rng_j.uniform(-0.07, 0.07, len(ev_e)),
            ev_e, s=13, color="#2166AC", edgecolors="black", linewidths=0.35, zorder=5,
        )

        ax_ei.bar(
            gi + bw / 2, mi, width=bw * 0.92, color="#D6495B", alpha=0.88,
            edgecolor="white", label="Inhibitory (I)" if gi == 0 else None, zorder=2,
        )
        ax_ei.errorbar(gi + bw / 2, mi, yerr=sei, color="#222222", lw=1.1, capsize=2.0, zorder=4)
        ax_ei.scatter(
            np.full(len(ev_i), gi + bw / 2) + rng_j.uniform(-0.07, 0.07, len(ev_i)),
            ev_i, s=13, color="#B2182B", edgecolors="black", linewidths=0.35, zorder=5,
        )

    ax_ei.set_xticks(gx)
    ax_ei.set_xticklabels([g[1] for g in groups], fontsize=8.0)
    ax_ei.set_ylabel("Mean |Standardized β|")
    ax_ei.set_title("C2. E vs. I Tuning Strength", fontsize=10.0, fontweight="bold")
    ax_ei.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_ei.legend(loc="upper left", fontsize=7.6)

    # ---- Panel D: Side-by-side 2D projected signed choice selectivity (L1 vs seDale, seed 0) ----
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.14)
    ax_m1 = fig.add_subplot(gs_d[0, 0])
    ax_m2 = fig.add_subplot(gs_d[0, 1])

    coords = s0["coords"]
    is_inh = s0["is_inhibitory"].astype(bool)
    l1_ch = s0["l1_beta_choice"]
    sd_ch = s0["se_dale_beta_choice"]
    vmax = float(max(np.max(np.abs(l1_ch)), np.max(np.abs(sd_ch)), 0.1))

    sm = _draw_spatial_tuning_map(
        ax_m1, coords, is_inh, l1_ch, s0["l1_active_mask"], vmax,
        f"D1. L1RNN Choice β (seed 0)\nMoran z = {float(s0['l1_moran_z_choice']):+.2f}",
        show_ylabel=True,
    )
    _draw_spatial_tuning_map(
        ax_m2, coords, is_inh, sd_ch, s0["se_dale_active_mask"], vmax,
        f"D2. seDaleRNN Choice β (seed 0)\nMoran z = {float(s0['se_dale_moran_z_choice']):+.2f}",
        show_ylabel=False,
    )

    cbar_ax = fig.add_axes([0.575, 0.068, 0.28, 0.018])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Signed Readout Choice Selectivity (β_choice)", fontsize=8.4)
    cbar.ax.tick_params(labelsize=7.8)

    cell_handles = [
        Line2D([0], [0], marker="o", ls="None", ms=5.8, mfc="#888888", mec="#333333", label="E"),
        Line2D([0], [0], marker="^", ls="None", ms=6.2, mfc="#888888", mec="black", label="I"),
        Line2D([0], [0], marker="o", ls="None", ms=5.5, mfc="none", mec="#AAAAAA", label="Silent"),
    ]
    ax_m2.legend(handles=cell_handles, loc="upper center", bbox_to_anchor=(-0.08, -0.22), ncol=3, fontsize=7.8)

    fig.suptitle(
        "Milestone 3 Functional Topography, Dimensionality & E/I Specialization (5-Seed Ensemble)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


def plot_ood_uncertainty(
    ood_csv: Path,
    output_path: Path,
) -> None:
    """Create 1x3 zero-shot OOD uncertainty generalization figure."""
    _configure_style()
    rows = _read_csv(ood_csv)

    fig, (ax_n, ax_d, ax_s) = plt.subplots(
        1,
        3,
        figsize=(14.4, 4.7),
        gridspec_kw={"wspace": 0.27, "width_ratios": [1.0, 1.0, 1.18]},
    )

    # ---- Panel A: Unseen Sensory Noise ----
    noise_vals = sorted({float(r["param_value"]) for r in rows if r["ood_type"] == "ood1_noise"})
    for v in VARIANTS:
        ms, ses = [], []
        for s_val in noise_vals:
            sub = [
                float(r["gap_bits"])
                for r in rows
                if r["variant"] == v and r["ood_type"] == "ood1_noise" and float(r["param_value"]) == s_val
            ]
            m, se = _mean_sem(sub)
            ms.append(m)
            ses.append(se)
        ma, sea = np.array(ms), np.array(ses)
        ax_n.plot(
            noise_vals, ma,
            marker=MODEL_MARKERS[v], color=MODEL_COLORS[v],
            lw=2.0, ms=5.8, label=DISPLAY_NAMES[v],
        )
        ax_n.fill_between(noise_vals, ma - sea, ma + sea, color=MODEL_COLORS[v], alpha=0.16, lw=0)

    ax_n.axvline(1.0, color="#444444", ls="--", lw=1.2, zorder=1)
    ax_n.axhline(0.0, color="#AAAAAA", ls=":", lw=1.0, zorder=1)
    ax_n.text(1.03, 0.54, "In-dist\n(σ=1.0)", transform=ax_n.get_xaxis_transform(), fontsize=7.8, color="#444444", va="center")
    ax_n.set_xticks(noise_vals)
    ax_n.set_xlabel("Sensory Noise Std (obs_std)")
    ax_n.set_ylabel("Gap to Exact Bayes Floor (bits/trial)")
    ax_n.set_title("A. Unseen Sensory Noise")
    ax_n.grid(color="#EFEFEF", linewidth=0.8)
    ax_n.legend(loc="upper left", fontsize=7.9)

    # ---- Panel B: Extended Working-Memory Delay ----
    delay_vals = sorted({float(r["param_value"]) for r in rows if r["ood_type"] == "ood2_delay"})
    for v in VARIANTS:
        ms, ses = [], []
        for d_val in delay_vals:
            sub = [
                float(r["gap_bits"])
                for r in rows
                if r["variant"] == v and r["ood_type"] == "ood2_delay" and float(r["param_value"]) == d_val
            ]
            m, se = _mean_sem(sub)
            ms.append(m)
            ses.append(se)
        ma, sea = np.array(ms), np.array(ses)
        ax_d.plot(
            delay_vals, ma,
            marker=MODEL_MARKERS[v], color=MODEL_COLORS[v],
            lw=2.0, ms=5.8, label=DISPLAY_NAMES[v],
        )
        ax_d.fill_between(delay_vals, ma - sea, ma + sea, color=MODEL_COLORS[v], alpha=0.16, lw=0)

    ax_d.axvline(5.0, color="#444444", ls="--", lw=1.2, zorder=1)
    ax_d.axhline(0.0, color="#AAAAAA", ls=":", lw=1.0, zorder=1)
    ax_d.text(6.2, 0.96, "In-dist\n(5 steps)", transform=ax_d.get_xaxis_transform(), fontsize=7.8, color="#444444", va="top")
    ax_d.set_xticks(delay_vals)
    ax_d.set_xticklabels([f"{int(d)}" for d in delay_vals])
    ax_d.set_xlabel("Delay Duration (steps)")
    ax_d.set_ylabel("Gap to Exact Bayes Floor (bits/trial)")
    ax_d.set_title("B. Extended Working-Memory Delay")
    ax_d.grid(color="#EFEFEF", linewidth=0.8)

    # ---- Panel C: In-Dist vs Conflict vs Extreme Prior ----
    regimes = [
        ("in_dist", "In-Dist"),
        ("conflict", "Prior–Evid\nConflict"),
        ("extreme_prior", "Extreme Prior\n(0.05 / 0.95)"),
    ]
    rx = np.arange(len(regimes))
    width = 0.155
    rng_j = np.random.default_rng(77)

    for vi, v in enumerate(VARIANTS):
        offset = (vi - 2.0) * width
        for ri, (cname, _) in enumerate(regimes):
            vals = [
                float(r["gap_bits"])
                for r in rows
                if r["variant"] == v and r["ood_type"] == "ood3_shift" and r["condition_name"] == cname
            ]
            m, se = _mean_sem(vals)
            xpos = rx[ri] + offset
            ax_s.bar(
                xpos, m, width=width * 0.9,
                color=MODEL_COLORS[v], alpha=0.82, edgecolor="white",
                label=DISPLAY_NAMES[v] if ri == 0 else None,
                zorder=2,
            )
            ax_s.errorbar(xpos, m, yerr=se, color="#222222", lw=1.1, capsize=2.0, zorder=4)
            jitter = rng_j.uniform(-width * 0.2, width * 0.2, size=len(vals))
            ax_s.scatter(
                xpos + jitter, vals, s=13, color=MODEL_COLORS[v],
                edgecolors="black", linewidths=0.35, alpha=0.85, zorder=5,
            )

    ax_s.axhline(0.0, color="#888888", lw=0.9, zorder=1)
    ax_s.set_xticks(rx)
    ax_s.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.9)
    ax_s.set_ylabel("Gap to Exact Bayes Floor (bits/trial)")
    ax_s.set_title("C. Conflict & Extreme Prior Shifts")
    ax_s.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_s.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Milestone 3 Zero-Shot Out-of-Distribution Uncertainty Generalization (Frozen 25-Model Ensemble)",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Milestone 3 figures from cached CSV/NPZ artifacts.")
    parser.add_argument("--topo-csv", type=Path, default=Path("results/data/m3_functional_topography.csv"))
    parser.add_argument("--decay-csv", type=Path, default=Path("results/data/m3_func_corr_decay.csv"))
    parser.add_argument("--ood-csv", type=Path, default=Path("results/data/m3_ood_generalization.csv"))
    parser.add_argument("--seed0-npz", type=Path, default=Path("results/data/m3_seed0_3d_maps.npz"))
    parser.add_argument("--out-topo", type=Path, default=Path("results/figures/m3_functional_topography.png"))
    parser.add_argument("--out-ood", type=Path, default=Path("results/figures/m3_ood_uncertainty.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_functional_topography(args.topo_csv, args.decay_csv, args.seed0_npz, args.out_topo)
    print(f"Saved {args.out_topo}")
    plot_ood_uncertainty(args.ood_csv, args.out_ood)
    print(f"Saved {args.out_ood}")


if __name__ == "__main__":
    main()
