"""Standalone Milestone 4 figure generator (PyTorch-free; reads cached results/data/m4_*.csv)."""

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

SHORT_NAMES: tuple[str, ...] = ("Dense", "L1", "Dale", "se", "seDale")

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
            "font.size": 9.5,
            "axes.titlesize": 10.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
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


def plot_noise_and_hub_vulnerability(
    noise_csv: Path,
    hub_csv: Path,
    ei_csv: Path,
    output_path: Path,
) -> None:
    """Create 1x3 noise robustness, hub vs random attack, and E/I silencing figure."""
    _configure_style()
    noise_rows = _read_csv(noise_csv)
    hub_rows = _read_csv(hub_csv)
    ei_rows = _read_csv(ei_csv)

    fig = plt.figure(figsize=(15.4, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.05], wspace=0.28)

    # ---- Panel A: Internal Recurrent Noise Robustness ----
    ax_n = fig.add_subplot(gs[0, 0])
    sigmas = sorted({float(r["noise_std"]) for r in noise_rows})
    for v in VARIANTS:
        ms, ses = [], []
        for s_val in sigmas:
            vals = [
                float(r["gap_to_bayes_bits"])
                for r in noise_rows
                if r["variant"] == v and abs(float(r["noise_std"]) - s_val) < 1e-9
            ]
            m, se = _mean_sem(vals)
            ms.append(m)
            ses.append(se)
        ma, sea = np.array(ms), np.array(ses)
        ax_n.plot(
            sigmas, ma,
            marker=MODEL_MARKERS[v], color=MODEL_COLORS[v],
            lw=2.0, ms=5.4, label=DISPLAY_NAMES[v],
        )
        ax_n.fill_between(sigmas, ma - sea, ma + sea, color=MODEL_COLORS[v], alpha=0.16, lw=0)

    ax_n.axvline(0.05, color="#444444", ls="--", lw=1.1, zorder=1)
    ax_n.text(0.08, 0.44, "σ_train\n= 0.05", transform=ax_n.get_xaxis_transform(), fontsize=7.6, color="#444444", va="center")
    ax_n.set_xlabel("Internal Recurrent Noise Std (σ_rec)")
    ax_n.set_ylabel("Gap to Exact Bayes Floor (bits/trial)")
    ax_n.set_title("A. Internal Noise Robustness")
    ax_n.grid(color="#EFEFEF", linewidth=0.8)
    ax_n.legend(loc="upper left", bbox_to_anchor=(0.14, 0.99), fontsize=7.8)

    # ---- Panel B: Random Ablation vs. Targeted Hub Attacks ----
    ax_h = fig.add_subplot(gs[0, 1])
    fracs = sorted({float(r["lesion_frac"]) for r in hub_rows})
    pcts = [100.0 * f for f in fracs]
    for v in VARIANTS:
        for ltype, ls, alpha in (("hub", "-", 0.95), ("random", "--", 0.72)):
            ms, ses = [], []
            for f_val in fracs:
                vals = [
                    float(r["delta_bce_bits"])
                    for r in hub_rows
                    if r["variant"] == v
                    and r["lesion_type"] == ltype
                    and abs(float(r["lesion_frac"]) - f_val) < 1e-9
                ]
                m, se = _mean_sem(vals)
                ms.append(m)
                ses.append(se)
            ma, sea = np.array(ms), np.array(ses)
            ax_h.plot(
                pcts, ma,
                color=MODEL_COLORS[v],
                linestyle=ls,
                marker=MODEL_MARKERS[v] if ltype == "hub" else None,
                markersize=5.0,
                linewidth=1.9 if ltype == "hub" else 1.5,
                alpha=alpha,
            )
            if ltype == "hub":
                ax_h.fill_between(pcts, ma - sea, ma + sea, color=MODEL_COLORS[v], alpha=0.11, lw=0)

    style_handles = [
        Line2D([0], [0], color="#333333", lw=2.0, ls="-", label="Hub attack (top strength)"),
        Line2D([0], [0], color="#333333", lw=1.6, ls="--", label="Random ablation"),
    ]
    ax_h.legend(handles=style_handles, loc="upper right", fontsize=7.8)
    ax_h.set_yscale("symlog", linthresh=0.5, linscale=1.15)
    ax_h.set_ylim(-0.02, 160.0)
    ax_h.set_yticks([0.0, 0.2, 0.4, 1.0, 5.0, 20.0, 80.0])
    ax_h.set_yticklabels(["0", "0.2", "0.4", "1", "5", "20", "80"])
    ax_h.set_xlabel("Ablated Neurons (%)")
    ax_h.set_ylabel("ΔBCE vs. Intact Model (bits, symlog)")
    ax_h.set_title("B. Hub Attack vs. Random Ablation")
    ax_h.set_xticks([0, 10, 20, 30, 40, 50])
    ax_h.grid(color="#EFEFEF", linewidth=0.8, which="major")

    # ---- Panel C: Stacked E/I Silencing (top: ΔBCE, bottom: Mean Firing Rate) ----
    gs_ei = gs[0, 2].subgridspec(2, 1, hspace=0.18)
    ax_cb = fig.add_subplot(gs_ei[0, 0])
    ax_cr = fig.add_subplot(gs_ei[1, 0], sharex=ax_cb)

    ks = sorted({int(r["k"]) for r in ei_rows})
    # Focus Panel C on Dale/seDale vs. Dense/se controls for maximum clarity.
    ei_variants = ("dense", "se", "dale", "se_dale")
    max_rate_seen = 0.0
    min_rate_pos = np.inf
    for v in ei_variants:
        for ctype, ls in (("inhibitory", "-"), ("excitatory", "--")):
            b_ms, b_ses, r_ms, r_ses = [], [], [], []
            for k_val in ks:
                sub = [
                    r for r in ei_rows
                    if r["variant"] == v and r["cell_type"] == ctype and int(r["k"]) == k_val
                ]
                bm, bse = _mean_sem([float(r["delta_bce_bits"]) for r in sub])
                rm, rse = _mean_sem([float(r["mean_rate"]) for r in sub])
                b_ms.append(bm)
                b_ses.append(bse)
                r_ms.append(rm)
                r_ses.append(rse)
                if np.isfinite(rm):
                    max_rate_seen = max(max_rate_seen, rm)
                    if rm > 0:
                        min_rate_pos = min(min_rate_pos, rm)

            ax_cb.plot(
                ks, b_ms, color=MODEL_COLORS[v], ls=ls,
                marker=MODEL_MARKERS[v] if ctype == "inhibitory" else None,
                ms=4.5, lw=1.8 if ctype == "inhibitory" else 1.4,
            )
            ax_cr.plot(
                ks, r_ms, color=MODEL_COLORS[v], ls=ls,
                marker=MODEL_MARKERS[v] if ctype == "inhibitory" else None,
                ms=4.5, lw=1.8 if ctype == "inhibitory" else 1.4,
            )

    # Use log scale for mean firing rate automatically if runaway excitation spans >= 8x.
    if np.isfinite(min_rate_pos) and min_rate_pos > 0 and (max_rate_seen / min_rate_pos) >= 8.0:
        ax_cr.set_yscale("log")
        ax_cr.set_ylabel("Mean Rate (log)")
    else:
        ax_cr.set_ylabel("Mean Rate")

    ax_cb.set_yscale("symlog", linthresh=0.5, linscale=1.15)
    ax_cb.set_ylim(-0.02, 130.0)
    ax_cb.set_yticks([0.0, 0.2, 0.5, 2.0, 10.0, 80.0])
    ax_cb.set_yticklabels(["0", "0.2", "0.5", "2", "10", "80"])
    ax_cb.set_ylabel("ΔBCE (symlog)")
    ax_cb.set_title("C. Selective I vs. E Silencing")
    ax_cb.tick_params(axis="x", labelbottom=False)
    ax_cb.grid(color="#EFEFEF", linewidth=0.8)
    ax_cr.set_xticks(ks)
    ax_cr.set_xlabel("Silenced Neurons k (out of 16 I or 64 E)")
    ax_cr.grid(color="#EFEFEF", linewidth=0.8, which="major")

    ei_handles = [
        Line2D([0], [0], color="#333333", lw=1.9, ls="-", label="I-silencing"),
        Line2D([0], [0], color="#333333", lw=1.5, ls="--", label="E-silencing"),
    ]
    ax_cr.legend(handles=ei_handles, loc="upper left", fontsize=7.5)

    fig.suptitle(
        "Milestone 4 Internal Noise Robustness, Hub Fragility & E/I Collapse (5-Seed Ensemble)",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_focal_stroke_lesions(
    stroke_csv: Path,
    output_path: Path,
) -> None:
    """Create 1x3 3D focal stroke vs. random scatter lesion figure."""
    _configure_style()
    rows = _read_csv(stroke_csv)
    seeds = sorted({int(r["seed"]) for r in rows})
    ks = sorted({int(r["k"]) for r in rows})
    k_mid = 16 if 16 in ks else ks[len(ks) // 2]

    fig = plt.figure(figsize=(15.4, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.25], wspace=0.28)

    # ---- Panel A: Mean ΔBCE across Lesion Size k = 8, 16, 24 ----
    ax_sz = fig.add_subplot(gs[0, 0])
    for v in VARIANTS:
        for ltype, ls in (("focal", "-"), ("scattered", "--")):
            ms, ses = [], []
            for k_val in ks:
                per_seed = []
                for s in seeds:
                    sub = [
                        float(r["delta_bce_bits"])
                        for r in rows
                        if r["variant"] == v and int(r["seed"]) == s and int(r["k"]) == k_val and r["lesion_type"] == ltype
                    ]
                    if sub:
                        per_seed.append(float(np.mean(sub)))
                m, se = _mean_sem(per_seed)
                ms.append(m)
                ses.append(se)
            ax_sz.plot(
                ks, ms,
                color=MODEL_COLORS[v], ls=ls,
                marker=MODEL_MARKERS[v] if ltype == "focal" else None,
                ms=5.4, lw=2.0 if ltype == "focal" else 1.5,
                alpha=0.95 if ltype == "focal" else 0.72,
                label=DISPLAY_NAMES[v] if ltype == "focal" else None,
            )
            if ltype == "focal":
                ma, sea = np.array(ms), np.array(ses)
                ax_sz.fill_between(ks, ma - sea, ma + sea, color=MODEL_COLORS[v], alpha=0.12, lw=0)

    ax_sz.set_xticks(ks)
    ax_sz.set_xlabel("Lesion Size k (neurons)")
    ax_sz.set_ylabel("Mean ΔBCE vs. Intact (bits/trial)")
    ax_sz.set_title("A. Focal Stroke vs. Scattered Damage")
    ax_sz.grid(color="#EFEFEF", linewidth=0.8)
    leg1 = ax_sz.legend(loc="upper left", fontsize=7.6, title="Architecture", title_fontsize=7.8)
    ax_sz.add_artist(leg1)
    ls_handles = [
        Line2D([0], [0], color="#333333", lw=1.9, ls="-", label="Focal sphere"),
        Line2D([0], [0], color="#333333", lw=1.5, ls="--", label="Random scatter"),
    ]
    ax_sz.legend(handles=ls_handles, loc="lower right", fontsize=7.5)

    # ---- Panel B: Lesion-Location Heterogeneity Std(ΔBCE) at k = 16 ----
    ax_het = fig.add_subplot(gs[0, 1])
    x = np.arange(len(VARIANTS))
    bw = 0.35
    rng_j = np.random.default_rng(41)

    for vi, v in enumerate(VARIANTS):
        for li, (ltype, alpha, hatch) in enumerate((("focal", 0.90, ""), ("scattered", 0.42, "//"))):
            stds = []
            for s in seeds:
                sub = [
                    float(r["delta_bce_bits"])
                    for r in rows
                    if r["variant"] == v and int(r["seed"]) == s and int(r["k"]) == k_mid and r["lesion_type"] == ltype
                ]
                if len(sub) > 1:
                    stds.append(float(np.std(sub, ddof=1)))
            m, se = _mean_sem(stds)
            xpos = x[vi] + (li - 0.5) * bw
            ax_het.bar(
                xpos, m, width=bw * 0.92,
                color=MODEL_COLORS[v], alpha=alpha,
                edgecolor="white" if ltype == "focal" else MODEL_COLORS[v],
                hatch=hatch, linewidth=0.7, zorder=2,
            )
            ax_het.errorbar(xpos, m, yerr=se, color="#222222", lw=1.2, capsize=2.2, zorder=4)
            jitter = rng_j.uniform(-0.07, 0.07, size=len(stds))
            ax_het.scatter(
                xpos + jitter, stds, s=14, color=MODEL_COLORS[v],
                edgecolors="black", linewidths=0.35, alpha=0.9, zorder=5,
            )

    het_handles = [
        matplotlib.patches.Patch(facecolor="#777777", alpha=0.9, edgecolor="white", label="Focal 3D stroke"),
        matplotlib.patches.Patch(facecolor="#777777", alpha=0.4, edgecolor="#555555", hatch="//", label="Random scatter"),
    ]
    ax_het.legend(handles=het_handles, loc="upper left", fontsize=7.6)
    ax_het.set_xticks(x)
    ax_het.set_xticklabels(SHORT_NAMES, rotation=16, ha="right", fontsize=8.8)
    ax_het.set_ylabel("Std(ΔBCE) Across 20 Locations (bits)")
    ax_het.set_title(f"B. Location Heterogeneity (k = {k_mid})")
    ax_het.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)

    # ---- Panel C: Split into C1 (Hemispatial Bias |b|) & C2 (Prior-Evidence Dissociation) ----
    gs_c = gs[0, 2].subgridspec(1, 2, wspace=0.48)
    ax_bi = fig.add_subplot(gs_c[0, 0])
    ax_di = fig.add_subplot(gs_c[0, 1])

    for vi, v in enumerate(VARIANTS):
        for li, (ltype, alpha, hatch) in enumerate((("focal", 0.90, ""), ("scattered", 0.42, "//"))):
            bi_vals, di_vals = [], []
            for s in seeds:
                sub = [
                    r for r in rows
                    if r["variant"] == v and int(r["seed"]) == s and int(r["k"]) == k_mid and r["lesion_type"] == ltype
                ]
                if sub:
                    bm = float(np.nanmean([float(r["abs_bias"]) for r in sub]))
                    dm = float(np.nanmean([float(r["dissociation_index"]) for r in sub]))
                    bi_vals.append(bm)
                    di_vals.append(dm)
            xpos = x[vi] + (li - 0.5) * bw

            bm_all, bse_all = _mean_sem(bi_vals)
            ax_bi.bar(
                xpos, bm_all, width=bw * 0.92,
                color=MODEL_COLORS[v], alpha=alpha,
                edgecolor="white" if ltype == "focal" else MODEL_COLORS[v],
                hatch=hatch, linewidth=0.7, zorder=2,
            )
            ax_bi.errorbar(xpos, bm_all, yerr=bse_all, color="#222222", lw=1.1, capsize=2.0, zorder=4)

            dm_all, dse_all = _mean_sem(di_vals)
            ax_di.bar(
                xpos, dm_all, width=bw * 0.92,
                color=MODEL_COLORS[v], alpha=alpha,
                edgecolor="white" if ltype == "focal" else MODEL_COLORS[v],
                hatch=hatch, linewidth=0.7, zorder=2,
            )
            ax_di.errorbar(xpos, dm_all, yerr=dse_all, color="#222222", lw=1.1, capsize=2.0, zorder=4)

    ax_bi.set_xticks(x)
    ax_bi.set_xticklabels(SHORT_NAMES, rotation=24, ha="right", fontsize=8.3)
    ax_bi.set_ylabel("Mean |b_bias| (logits)")
    ax_bi.set_title(f"C1. Choice Bias (k={k_mid})", fontsize=9.8, fontweight="bold")
    ax_bi.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)

    ax_di.set_xticks(x)
    ax_di.set_xticklabels(SHORT_NAMES, rotation=24, ha="right", fontsize=8.3)
    ax_di.set_ylabel("Mean |Δw_P − Δw_E|")
    ax_di.set_title(f"C2. Dissociation (k={k_mid})", fontsize=9.8, fontweight="bold")
    ax_di.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)

    fig.suptitle(
        "Milestone 4 3D Focal Stroke Sphere Lesions vs. Matched Random Scatter (5-Seed Ensemble)",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Milestone 4 figures from cached CSVs.")
    parser.add_argument("--noise-csv", type=Path, default=Path("results/data/m4_noise_robustness.csv"))
    parser.add_argument("--hub-csv", type=Path, default=Path("results/data/m4_hub_vs_random_lesions.csv"))
    parser.add_argument("--ei-csv", type=Path, default=Path("results/data/m4_ei_lesions.csv"))
    parser.add_argument("--stroke-csv", type=Path, default=Path("results/data/m4_focal_stroke.csv"))
    parser.add_argument("--out-noise", type=Path, default=Path("results/figures/m4_noise_and_hub_vulnerability.png"))
    parser.add_argument("--out-stroke", type=Path, default=Path("results/figures/m4_focal_stroke_lesions.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_noise_and_hub_vulnerability(args.noise_csv, args.hub_csv, args.ei_csv, args.out_noise)
    print(f"Saved {args.out_noise}")
    plot_focal_stroke_lesions(args.stroke_csv, args.out_stroke)
    print(f"Saved {args.out_stroke}")


if __name__ == "__main__":
    main()
