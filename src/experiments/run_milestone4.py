"""Milestone 4 runner: internal noise, hub/random attacks, E/I silencing, and 3D focal strokes."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.analysis.perturbations import (
    run_ei_lesion_experiment,
    run_focal_stroke_experiment,
    run_hub_vs_random_experiment,
    run_noise_robustness_experiment,
)
from src.models import MODEL_VARIANTS, ModelVariant, load_checkpoint
from src.tasks import EvidencePriorConfig, evaluate_bayes_observer, generate_trials

CANONICAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

DISPLAY_NAMES: dict[ModelVariant, str] = {
    "dense": "DenseRNN",
    "l1": "L1RNN",
    "dale": "DaleRNN",
    "se": "seRNN",
    "se_dale": "seDaleRNN",
}

MODELS_DIR = Path("results/models")
DATA_DIR = Path("results/data")
NOISE_CSV = DATA_DIR / "m4_noise_robustness.csv"
HUB_CSV = DATA_DIR / "m4_hub_vs_random_lesions.csv"
EI_CSV = DATA_DIR / "m4_ei_lesions.csv"
STROKE_CSV = DATA_DIR / "m4_focal_stroke.csv"

NOISE_FIELDS = [
    "variant", "seed", "noise_std", "test_acc", "test_bce_bits", "bayes_bce_bits",
    "gap_to_bayes_bits", "mean_rate", "max_rate", "delay_noise_std",
    "b_bias", "w_prior", "w_evid", "psy_r2",
]
HUB_FIELDS = [
    "variant", "seed", "lesion_type", "lesion_frac", "k", "n_masks",
    "test_acc", "test_bce_bits", "delta_bce_bits", "mean_rate", "max_rate",
    "abs_bias", "w_prior", "w_evid",
]
EI_FIELDS = [
    "variant", "seed", "cell_type", "k", "n_masks",
    "test_acc", "test_bce_bits", "delta_bce_bits", "mean_rate", "max_rate",
]
STROKE_FIELDS = [
    "variant", "seed", "k", "lesion_type", "mask_id", "epicenter_idx",
    "test_acc", "test_bce_bits", "delta_bce_bits", "abs_bias",
    "rel_w_prior", "rel_w_evid", "dissociation_index", "mean_rate",
]


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _ms(vals: list[float], fmt: str = "6.3f") -> str:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return "      nan"
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return f"{mean:{fmt}}±{sem:.3f}" if fmt != "6.2f" else f"{mean:{fmt}}±{sem:.2f}"


def _print_summaries(
    noise_rows: list[dict[str, Any]],
    hub_rows: list[dict[str, Any]],
    ei_rows: list[dict[str, Any]],
    stroke_rows: list[dict[str, Any]],
) -> None:
    print("\n[4A] Internal Recurrent Noise Robustness — Gap to Bayes (bits, mean ± SEM):")
    h1 = f"{'Model':<11} {'s=0.05':>13} {'s=0.30':>13} {'s=0.80':>13} {'delRMS(0.80)':>13}"
    sep1 = "-" * len(h1)
    print(sep1)
    print(h1)
    print(sep1)
    for v in MODEL_VARIANTS:
        g05 = [r["gap_to_bayes_bits"] for r in noise_rows if r["variant"] == v and abs(r["noise_std"] - 0.05) < 1e-9]
        g30 = [r["gap_to_bayes_bits"] for r in noise_rows if r["variant"] == v and abs(r["noise_std"] - 0.30) < 1e-9]
        g80 = [r["gap_to_bayes_bits"] for r in noise_rows if r["variant"] == v and abs(r["noise_std"] - 0.80) < 1e-9]
        rms = [r["delay_noise_std"] for r in noise_rows if r["variant"] == v and abs(r["noise_std"] - 0.80) < 1e-9]
        print(f"{DISPLAY_NAMES[v]:<11} {_ms(g05):>13} {_ms(g30):>13} {_ms(g80):>13} {_ms(rms):>13}")
    print(sep1)

    print("\n[4B-1] Hub Attack vs. Random Ablation — ΔBCE (bits, mean ± SEM):")
    h2 = f"{'Model':<11} {'Rand20%':>13} {'Hub20%':>13} {'Ratio20':>9} {'Rand30%':>13} {'Hub30%':>13} {'Ratio30':>9}"
    sep2 = "-" * len(h2)
    print(sep2)
    print(h2)
    print(sep2)
    for v in MODEL_VARIANTS:
        r20 = [r["delta_bce_bits"] for r in hub_rows if r["variant"] == v and r["lesion_type"] == "random" and abs(r["lesion_frac"] - 0.20) < 1e-9]
        hb20 = [r["delta_bce_bits"] for r in hub_rows if r["variant"] == v and r["lesion_type"] == "hub" and abs(r["lesion_frac"] - 0.20) < 1e-9]
        r30 = [r["delta_bce_bits"] for r in hub_rows if r["variant"] == v and r["lesion_type"] == "random" and abs(r["lesion_frac"] - 0.30) < 1e-9]
        hb30 = [r["delta_bce_bits"] for r in hub_rows if r["variant"] == v and r["lesion_type"] == "hub" and abs(r["lesion_frac"] - 0.30) < 1e-9]
        rat20 = float(np.mean(hb20) / np.mean(r20)) if np.mean(r20) > 1e-9 else float("nan")
        rat30 = float(np.mean(hb30) / np.mean(r30)) if np.mean(r30) > 1e-9 else float("nan")
        print(f"{DISPLAY_NAMES[v]:<11} {_ms(r20):>13} {_ms(hb20):>13} {rat20:8.2f}x {_ms(r30):>13} {_ms(hb30):>13} {rat30:8.2f}x")
    print(sep2)

    print("\n[4B-2] Selective I vs. E Silencing (k = 8, 16; mean ± SEM):")
    h3 = f"{'Model':<11} {'I(8) ΔBCE':>13} {'I(8) Rate':>13} {'E(8) ΔBCE':>13} {'I(16) ΔBCE':>13} {'I(16) Rate':>13} {'E(16) ΔBCE':>13}"
    sep3 = "-" * len(h3)
    print(sep3)
    print(h3)
    print(sep3)
    for v in MODEL_VARIANTS:
        i8b = [r["delta_bce_bits"] for r in ei_rows if r["variant"] == v and r["cell_type"] == "inhibitory" and r["k"] == 8]
        i8r = [r["mean_rate"] for r in ei_rows if r["variant"] == v and r["cell_type"] == "inhibitory" and r["k"] == 8]
        e8b = [r["delta_bce_bits"] for r in ei_rows if r["variant"] == v and r["cell_type"] == "excitatory" and r["k"] == 8]
        i16b = [r["delta_bce_bits"] for r in ei_rows if r["variant"] == v and r["cell_type"] == "inhibitory" and r["k"] == 16]
        i16r = [r["mean_rate"] for r in ei_rows if r["variant"] == v and r["cell_type"] == "inhibitory" and r["k"] == 16]
        e16b = [r["delta_bce_bits"] for r in ei_rows if r["variant"] == v and r["cell_type"] == "excitatory" and r["k"] == 16]
        print(
            f"{DISPLAY_NAMES[v]:<11} {_ms(i8b):>13} {_ms(i8r, '6.2f'):>13} {_ms(e8b):>13} "
            f"{_ms(i16b):>13} {_ms(i16r, '6.2f'):>13} {_ms(e16b):>13}"
        )
    print(sep3)

    print("\n[4C] 3D Focal Stroke vs. Scattered Damage (k = 16, 20 locations/seed; mean ± SEM across 5 seeds):")
    h4 = f"{'Model':<11} {'Foc ΔBCE':>13} {'Scat ΔBCE':>13} {'Foc Std':>13} {'Scat Std':>13} {'Foc |Bias|':>13} {'Foc Dissoc':>13}"
    sep4 = "-" * len(h4)
    print(sep4)
    print(h4)
    print(sep4)
    for v in MODEL_VARIANTS:
        foc_m, scat_m, foc_s, scat_s, foc_bi, foc_di = [], [], [], [], [], []
        for s in CANONICAL_SEEDS:
            fs = [r for r in stroke_rows if r["variant"] == v and r["seed"] == s and r["k"] == 16 and r["lesion_type"] == "focal"]
            ss = [r for r in stroke_rows if r["variant"] == v and r["seed"] == s and r["k"] == 16 and r["lesion_type"] == "scattered"]
            foc_m.append(float(np.mean([r["delta_bce_bits"] for r in fs])))
            scat_m.append(float(np.mean([r["delta_bce_bits"] for r in ss])))
            foc_s.append(float(np.std([r["delta_bce_bits"] for r in fs], ddof=1)))
            scat_s.append(float(np.std([r["delta_bce_bits"] for r in ss], ddof=1)))
            foc_bi.append(float(np.nanmean([r["abs_bias"] for r in fs])))
            foc_di.append(float(np.nanmean([r["dissociation_index"] for r in fs])))
        print(
            f"{DISPLAY_NAMES[v]:<11} {_ms(foc_m):>13} {_ms(scat_m):>13} "
            f"{_ms(foc_s):>13} {_ms(scat_s):>13} {_ms(foc_bi):>13} {_ms(foc_di):>13}"
        )
    print(sep4 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 4 perturbation and lesion suite.")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--n-trials-noise", type=int, default=2048)
    parser.add_argument("--n-trials-lesion", type=int, default=1024)
    parser.add_argument("--n-random-masks", type=int, default=10)
    parser.add_argument("--n-ei-masks", type=int, default=5)
    parser.add_argument("--n-stroke-centers", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=400_042)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    task_cfg = EvidencePriorConfig()
    noise_batch = generate_trials(task_cfg, args.n_trials_noise, np.random.default_rng(args.eval_seed))
    lesion_batch = generate_trials(task_cfg, args.n_trials_lesion, np.random.default_rng(args.eval_seed + 1))
    bayes_noise = evaluate_bayes_observer(noise_batch, task_cfg)
    bayes_noise_bits = float(bayes_noise["bce_bits"])

    noise_rows: list[dict[str, Any]] = []
    hub_rows: list[dict[str, Any]] = []
    ei_rows: list[dict[str, Any]] = []
    stroke_rows: list[dict[str, Any]] = []

    for variant in MODEL_VARIANTS:
        for seed in CANONICAL_SEEDS:
            ckpt_path = args.models_dir / f"m2_{variant}_seed{seed}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing canonical checkpoint: {ckpt_path}")

            t0 = time.perf_counter()
            model, _ = load_checkpoint(ckpt_path)

            nr = run_noise_robustness_experiment(
                model, variant, seed, noise_batch, task_cfg, bayes_noise_bits
            )
            hr = run_hub_vs_random_experiment(
                model, variant, seed, lesion_batch, task_cfg, n_random_masks=args.n_random_masks
            )
            er = run_ei_lesion_experiment(
                model, variant, seed, lesion_batch, task_cfg, n_masks=args.n_ei_masks
            )
            sr = run_focal_stroke_experiment(
                model, variant, seed, lesion_batch, task_cfg, n_centers=args.n_stroke_centers
            )

            noise_rows.extend(nr)
            hub_rows.extend(hr)
            ei_rows.extend(er)
            stroke_rows.extend(sr)

            dt = time.perf_counter() - t0
            g80 = next(r["gap_to_bayes_bits"] for r in nr if abs(r["noise_std"] - 0.80) < 1e-9)
            hub20 = next(r["delta_bce_bits"] for r in hr if r["lesion_type"] == "hub" and abs(r["lesion_frac"] - 0.20) < 1e-9)
            i16_r = next(r["mean_rate"] for r in er if r["cell_type"] == "inhibitory" and r["k"] == 16)
            foc16 = [r["delta_bce_bits"] for r in sr if r["k"] == 16 and r["lesion_type"] == "focal"]
            print(
                f"[{DISPLAY_NAMES[variant]:<9} seed={seed}] {dt:4.1f}s | "
                f"n0.8={g80:+.3f}b | hub20={hub20:+.3f}b | "
                f"I16_rate={i16_r:6.2f} | foc16={np.mean(foc16):+.3f}±{np.std(foc16, ddof=1):.3f}"
            )

    _write_csv(NOISE_CSV, noise_rows, NOISE_FIELDS)
    _write_csv(HUB_CSV, hub_rows, HUB_FIELDS)
    _write_csv(EI_CSV, ei_rows, EI_FIELDS)
    _write_csv(STROKE_CSV, stroke_rows, STROKE_FIELDS)

    _print_summaries(noise_rows, hub_rows, ei_rows, stroke_rows)
    print(f"Saved: {NOISE_CSV}, {HUB_CSV}, {EI_CSV}, {STROKE_CSV}")
    print(f"Total Milestone 4 runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
