"""Milestone 1 smoke benchmark: 5 RNN variants vs. exact Bayesian ideal observer."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from src.models import (
    MODEL_VARIANTS,
    ConstrainedLeakyRNN,
    ModelVariant,
    RNNConfig,
    TrainConfig,
    evaluate_model,
    train_model,
)
from src.tasks import (
    EvidencePriorConfig,
    evaluate_bayes_observer,
    generate_trials,
)

DISPLAY_NAMES: dict[ModelVariant, str] = {
    "dense": "DenseRNN",
    "l1": "L1RNN",
    "dale": "DaleRNN",
    "se": "seRNN",
    "se_dale": "seDaleRNN",
}

MODEL_COLORS: dict[ModelVariant, str] = {
    "dense": "#1F77B4",
    "l1": "#E69F00",
    "dale": "#009E73",
    "se": "#7B3294",
    "se_dale": "#C51B7D",
}

PRIOR_COLORS: dict[float, str] = {
    0.2: "#2166AC",
    0.5: "#4D4D4D",
    0.8: "#B2182B",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_milestone1_figure(
    bayes_test: dict[str, object],
    bayes_val: dict[str, object],
    model_results: dict[ModelVariant, dict[str, object]],
    output_path: Path,
) -> None:
    """Create publication-grade 2-panel Milestone 1 sanity-check figure."""
    _configure_style()
    fig, (ax_psy, ax_loss) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.9),
        gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.28},
    )

    # ---- Panel A: Psychometric Curves ----
    bayes_curves = bayes_test["psychometric"]
    dense_curves = model_results["dense"]["test"]["psychometric"]
    sedale_curves = model_results["se_dale"]["test"]["psychometric"]

    for prior_level in (0.2, 0.5, 0.8):
        color = PRIOR_COLORS[prior_level]
        bc = bayes_curves[prior_level]
        dc = dense_curves[prior_level]
        sc = sedale_curves[prior_level]

        ax_psy.plot(
            bc["signed_coherences"],
            bc["mean_prob"],
            linestyle="--",
            linewidth=2.0,
            color=color,
            alpha=0.95,
            zorder=2,
        )
        # Small horizontal offset prevents overlapping markers from hiding each other.
        ax_psy.errorbar(
            dc["signed_coherences"] - 0.016,
            dc["mean_prob"],
            yerr=dc["sem_prob"],
            fmt="o",
            markersize=5.8,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            elinewidth=0.9,
            capsize=0,
            zorder=3,
        )
        ax_psy.errorbar(
            sc["signed_coherences"] + 0.016,
            sc["mean_prob"],
            yerr=sc["sem_prob"],
            fmt="s",
            markersize=5.2,
            color=color,
            markeredgecolor="black",
            markeredgewidth=0.55,
            elinewidth=0.9,
            capsize=0,
            zorder=4,
        )

    ax_psy.axhline(0.5, color="#CCCCCC", linestyle=":", linewidth=1.0, zorder=1)
    ax_psy.axvline(0.0, color="#CCCCCC", linestyle=":", linewidth=1.0, zorder=1)
    ax_psy.set_xlim(-0.84, 0.84)
    ax_psy.set_ylim(-0.03, 1.03)
    ax_psy.set_xticks([-0.75, -0.45, -0.25, -0.10, 0.0, 0.10, 0.25, 0.45, 0.75])
    ax_psy.set_xticklabels(["-.75", "-.45", "-.25", "-.10", "0", ".10", ".25", ".45", ".75"])
    ax_psy.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_psy.set_xlabel("Signed Evidence Coherence (+ Right / − Left)")
    ax_psy.set_ylabel("P(Choose Right)")
    ax_psy.set_title("A. Psychometric Curves Across Prior Beliefs")
    ax_psy.grid(axis="y", color="#EFEFEF", linewidth=0.8, zorder=0)

    prior_handles = [
        Line2D([0], [0], color=PRIOR_COLORS[p], lw=2.2, label=f"p_prior = {p:.1f}")
        for p in (0.2, 0.5, 0.8)
    ]
    observer_handles = [
        Line2D([0], [0], color="#333333", lw=2.0, ls="--", label="Exact Bayes"),
        Line2D(
            [0],
            [0],
            color="#333333",
            marker="o",
            ls="None",
            ms=6.0,
            mec="white",
            mew=0.6,
            label="DenseRNN",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            marker="s",
            ls="None",
            ms=5.3,
            mec="black",
            mew=0.55,
            label="seDaleRNN",
        ),
    ]
    leg_prior = ax_psy.legend(
        handles=prior_handles,
        title="Cued Prior",
        title_fontsize=9,
        fontsize=8.6,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
    )
    ax_psy.add_artist(leg_prior)
    ax_psy.legend(
        handles=observer_handles,
        title="Observer",
        title_fontsize=9,
        fontsize=8.6,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
    )

    # ---- Panel B: Held-Out Loss Curves vs. Bayes Floor ----
    bayes_bits = float(bayes_val["bce_bits"])
    max_step = 1
    for variant in MODEL_VARIANTS:
        hist = model_results[variant]["history"]
        max_step = max(max_step, max(hist.val_steps))
        ax_loss.plot(
            hist.val_steps,
            hist.val_bce_bits,
            label=DISPLAY_NAMES[variant],
            color=MODEL_COLORS[variant],
            linewidth=2.0,
            alpha=0.92,
            zorder=3,
        )

    ax_loss.axhline(
        bayes_bits,
        color="#111111",
        linestyle="--",
        linewidth=1.8,
        label=f"Bayes Floor ({bayes_bits:.3f} bits)",
        zorder=2,
    )
    ax_loss.set_xlim(0, max_step)
    ax_loss.set_ylim(max(0.0, bayes_bits - 0.08), 1.06)
    ax_loss.set_xlabel("Training Step")
    ax_loss.set_ylabel("Held-Out Binary Cross-Entropy (bits/trial)")
    ax_loss.set_title("B. Learning Curves vs. Bayes-Optimal Floor")
    ax_loss.grid(color="#EFEFEF", linewidth=0.8, zorder=0)
    ax_loss.legend(loc="upper right", fontsize=8.8)

    fig.suptitle(
        "Milestone 1 Sanity Check: 2AFC Evidence Integration with Cued Prior Memory (seed=42)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def print_summary_table(
    bayes_test: dict[str, object],
    model_results: dict[ModelVariant, dict[str, object]],
) -> None:
    """Print aligned console comparison table across Bayes observer and all 5 RNNs."""
    bayes_bits = float(bayes_test["bce_bits"])
    bayes_acc = float(bayes_test["accuracy"])

    header = (
        f"{'Model':<14} {'Test Acc':>9} {'BCE (bits)':>11} {'Gap (bits)':>11} "
        f"{'Sparsity %':>11} {'W-Dist (n)':>11} {'W-Dist (r)':>11} "
        f"{'Dale Viol':>10} {'Spec Rad':>9} {'Time(s)':>8}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    print(
        f"{'Bayes Optimal':<14} {bayes_acc:>9.4f} {bayes_bits:>11.4f} {0.0:>11.4f} "
        f"{'—':>11} {'—':>11} {'—':>11} {'—':>10} {'—':>9} {'—':>8}"
    )
    for variant in MODEL_VARIANTS:
        ev = model_results[variant]["test"]
        dt = float(model_results[variant]["elapsed_s"])
        gap = float(ev["bce_bits"]) - bayes_bits
        print(
            f"{DISPLAY_NAMES[variant]:<14} "
            f"{ev['accuracy']:>9.4f} "
            f"{ev['bce_bits']:>11.4f} "
            f"{gap:>11.4f} "
            f"{100.0 * ev['weight_sparsity']:>10.1f}% "
            f"{ev['mean_weighted_distance_norm']:>11.3f} "
            f"{ev['mean_weighted_distance_raw']:>11.3f} "
            f"{ev['max_dale_violation']:>10.2e} "
            f"{ev['spectral_radius']:>9.3f} "
            f"{dt:>8.1f}"
        )
    print(sep + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 1 benchmark for spatial-dale-rnns.")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lambda-reg", type=float, default=1e-1)
    parser.add_argument("--rate-reg", type=float, default=1e-4)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--n-eval-trials", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-fig",
        type=Path,
        default=Path("results/figures/m1_psychometric_sanity.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)

    task_cfg = EvidencePriorConfig()
    train_cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_interval=args.eval_interval,
        n_eval_trials=args.n_eval_trials,
        seed=args.seed,
    )

    val_rng = np.random.default_rng(args.seed + 10_000)
    val_batch = generate_trials(task_cfg, 4096, val_rng)
    bayes_val = evaluate_bayes_observer(val_batch, task_cfg)

    test_rng = np.random.default_rng(args.seed + 100_000)
    test_batch = generate_trials(task_cfg, args.n_eval_trials, test_rng)
    bayes_test = evaluate_bayes_observer(test_batch, task_cfg)

    model_results: dict[ModelVariant, dict[str, object]] = {}
    t_total_start = time.perf_counter()
    for variant in MODEL_VARIANTS:
        lam = args.lambda_reg if variant in ("l1", "se", "se_dale") else 0.0
        rnn_cfg = RNNConfig(
            variant=variant,
            lambda_reg=lam,
            rate_reg=args.rate_reg,
            seed=args.seed,
        )
        model = ConstrainedLeakyRNN(rnn_cfg)
        t0 = time.perf_counter()
        history = train_model(model, task_cfg, train_cfg, val_batch=val_batch)
        elapsed_s = time.perf_counter() - t0
        test_metrics = evaluate_model(model, test_batch, task_cfg, noise_std=0.0)
        model_results[variant] = {
            "history": history,
            "test": test_metrics,
            "elapsed_s": elapsed_s,
        }
        print(
            f"[{DISPLAY_NAMES[variant]:<9}] finished in {elapsed_s:5.1f}s | "
            f"acc={test_metrics['accuracy']:.4f} | "
            f"bce={test_metrics['bce_bits']:.4f} bits | "
            f"gap={test_metrics['bce_bits'] - bayes_test['bce_bits']:+.4f} bits | "
            f"sp={100.0 * test_metrics['weight_sparsity']:.1f}% | "
            f"wD={test_metrics['mean_weighted_distance_norm']:.3f}"
        )

    total_time = time.perf_counter() - t_total_start
    print_summary_table(bayes_test, model_results)
    plot_milestone1_figure(bayes_test, bayes_val, model_results, args.output_fig)
    print(f"Saved figure to: {args.output_fig}")
    print(f"Total benchmark runtime: {total_time:.1f}s")


if __name__ == "__main__":
    main()
