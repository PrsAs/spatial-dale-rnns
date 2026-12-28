"""Milestone 5 runner: Linear CKA vs. Hankel-DMD DSA & running Bayes log-odds alignment."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from src.analysis.functional import collect_trajectories
from src.analysis.similarity import (
    architecture_mean_matrix,
    bayes_linear_decoding_r2,
    dsa_procrustes_distance_matrix,
    eigenvalue_spectrum_distance_matrix,
    fit_autonomous_dmd,
    linear_cka,
    normalize_dsa_matrix,
    running_bayes_log_odds,
    within_between_separability,
)
from src.models import MODEL_VARIANTS, ModelVariant, load_checkpoint
from src.tasks import EvidencePriorConfig, generate_trials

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
SIM_NPZ = DATA_DIR / "m5_similarity_matrices.npz"
DMD_CSV = DATA_DIR / "m5_dmd_summary.csv"
BAYES_CURVE_CSV = DATA_DIR / "m5_bayes_decoding_curve.csv"
M3_OOD_CSV = DATA_DIR / "m3_ood_generalization.csv"

DMD_FIELDS = [
    "variant", "seed", "r2_dmd", "explained_var", "lam1_mag", "lam2_mag",
    "max_unstable_excess", "dev_from_unit_lam1",
    "bayes_r2_cue", "bayes_r2_evid", "bayes_r2_delay", "bayes_r2_readout",
]
BAYES_CURVE_FIELDS = ["variant", "seed", "t", "r2"]


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _pairwise_cka(mats: list[np.ndarray]) -> np.ndarray:
    m = len(mats)
    out = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            val = linear_cka(mats[i], mats[j])
            out[i, j] = out[j, i] = val
    return out


def _print_matrix(title: str, mat: np.ndarray) -> None:
    print(f"\n{title}:")
    header = f"{'':<11}" + "".join(f"{DISPLAY_NAMES[v]:>11}" for v in MODEL_VARIANTS)
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for i, vi in enumerate(MODEL_VARIANTS):
        row_str = f"{DISPLAY_NAMES[vi]:<11}" + "".join(f"{mat[i, j]:>11.3f}" for j in range(len(MODEL_VARIANTS)))
        print(row_str)
    print("-" * len(header))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 5 CKA vs DSA & Bayes alignment.")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--n-pcs", type=int, default=5)
    parser.add_argument("--n-delays", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--n-restarts", type=int, default=6)
    parser.add_argument("--n-steps", type=int, default=250)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=500_042)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Standard T=30 batch for CKA (evidence/delay) and running Bayes log-odds decoding.
    cfg_std = EvidencePriorConfig(delay_steps=5)
    batch_std = generate_trials(cfg_std, args.n_trials, np.random.default_rng(args.seed))
    true_log_odds = running_bayes_log_odds(batch_std, cfg_std)

    # Extended T=45 batch (20 strictly input-free delay steps t=20..39) for autonomous DMD/DSA + matched CKA.
    cfg_ext = EvidencePriorConfig(delay_steps=20)
    batch_ext = generate_trials(cfg_ext, args.n_trials, np.random.default_rng(args.seed + 1))

    model_names: list[str] = []
    variants: list[str] = []
    seeds: list[int] = []
    evid_mats: list[np.ndarray] = []
    delay5_mats: list[np.ndarray] = []
    delay20_mats: list[np.ndarray] = []
    dmd_ops: list[np.ndarray] = []
    dmd_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for variant in MODEL_VARIANTS:
        for seed in CANONICAL_SEEDS:
            ckpt_path = args.models_dir / f"m2_{variant}_seed{seed}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing canonical checkpoint: {ckpt_path}")
            model, _ = load_checkpoint(ckpt_path)

            rates_std, _ = collect_trajectories(model, batch_std, task_config=cfg_std, noise_std=0.0)
            rates_ext, _ = collect_trajectories(model, batch_ext, task_config=cfg_ext, noise_std=0.0)

            ev_r = rates_std[:, cfg_std.evidence_slice, :].reshape(-1, model.n_neurons)
            del5_r = rates_std[:, cfg_std.delay_slice, :].reshape(-1, model.n_neurons)
            del20_seq = rates_ext[:, cfg_ext.delay_slice, :]  # (B, 20, N)
            del20_r = del20_seq.reshape(-1, model.n_neurons)

            dmd = fit_autonomous_dmd(
                del20_seq, n_pcs=args.n_pcs, n_delays=args.n_delays, ridge=args.ridge
            )
            r2_curve = bayes_linear_decoding_r2(
                rates_std, true_log_odds, alpha=1.0, seed=args.seed + 100
            )

            r2_cue = float(np.mean(r2_curve[cfg_std.prior_cue_slice]))
            r2_evid = float(np.mean(r2_curve[cfg_std.evidence_slice]))
            r2_delay = float(np.mean(r2_curve[cfg_std.delay_slice]))
            r2_read = float(np.mean(r2_curve[cfg_std.readout_slice]))

            model_names.append(f"{variant}_seed{seed}")
            variants.append(variant)
            seeds.append(seed)
            evid_mats.append(ev_r)
            delay5_mats.append(del5_r)
            delay20_mats.append(del20_r)
            dmd_ops.append(dmd["A"])

            dmd_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "r2_dmd": dmd["r2_dmd"],
                    "explained_var": dmd["explained_var"],
                    "lam1_mag": dmd["lam1_mag"],
                    "lam2_mag": dmd["lam2_mag"],
                    "max_unstable_excess": dmd["max_unstable_excess"],
                    "dev_from_unit_lam1": abs(dmd["lam1_mag"] - 1.0),
                    "bayes_r2_cue": r2_cue,
                    "bayes_r2_evid": r2_evid,
                    "bayes_r2_delay": r2_delay,
                    "bayes_r2_readout": r2_read,
                }
            )
            for t_idx in range(cfg_std.total_steps):
                curve_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "t": t_idx,
                        "r2": float(r2_curve[t_idx]),
                    }
                )
            print(
                f"[{DISPLAY_NAMES[variant]:<9} seed={seed}] "
                f"DMD R2={dmd['r2_dmd']:.4f} | |lam1|={dmd['lam1_mag']:.4f} | "
                f"Bayes R2(ev/del/rd)={r2_evid:.3f}/{r2_delay:.3f}/{r2_read:.3f}"
            )

    print("\nComputing 25x25 Linear CKA and batched O(d) DSA Procrustes distance matrices...")
    cka_evid = _pairwise_cka(evid_mats)
    cka_delay = _pairwise_cka(delay5_mats)
    cka_delay20 = _pairwise_cka(delay20_mats)

    ops_arr = np.stack(dmd_ops, axis=0)
    dsa_delay20 = dsa_procrustes_distance_matrix(
        ops_arr, n_restarts=args.n_restarts, n_steps=args.n_steps, lr=args.lr, seed=args.seed
    )
    dsa_norm_delay20 = normalize_dsa_matrix(dsa_delay20, ops_arr)
    spec_dist_delay20 = eigenvalue_spectrum_distance_matrix(ops_arr)

    np.savez_compressed(
        SIM_NPZ,
        model_names=np.asarray(model_names),
        variants=np.asarray(variants),
        seeds=np.asarray(seeds, dtype=np.int64),
        cka_evid=cka_evid,
        cka_delay=cka_delay,
        cka_delay20=cka_delay20,
        dsa_delay20=dsa_delay20,
        dsa_norm_delay20=dsa_norm_delay20,
        spec_dist_delay20=spec_dist_delay20,
        dmd_operators=ops_arr,
    )
    _write_csv(DMD_CSV, dmd_rows, DMD_FIELDS)
    _write_csv(BAYES_CURVE_CSV, curve_rows, BAYES_CURVE_FIELDS)

    # ---- Summary Tables & Statistics ----
    diss_cka = 1.0 - cka_delay20
    cka_5x5 = architecture_mean_matrix(diss_cka, variants, MODEL_VARIANTS, exclude_diag_within=True)
    dsa_5x5 = architecture_mean_matrix(dsa_delay20, variants, MODEL_VARIANTS, exclude_diag_within=True)
    _print_matrix("5x5 Mean Static Dissimilarity (1 - Linear CKA, t=20..39)", cka_5x5)
    _print_matrix("5x5 Mean Dynamical Dissimilarity (DSA Procrustes, t=20..39)", dsa_5x5)

    sep_cka = within_between_separability(diss_cka, variants)
    sep_dsa = within_between_separability(dsa_delay20, variants)
    sep_spec = within_between_separability(spec_dist_delay20, variants)

    iu, iv = np.triu_indices(len(model_names), k=1)
    rho_cd, p_cd = spearmanr(diss_cka[iu, iv], dsa_delay20[iu, iv])
    rho_ds, p_ds = spearmanr(dsa_delay20[iu, iv], spec_dist_delay20[iu, iv])
    print("\nWithin- vs. Between-Architecture Separability (t=20..39):")
    print(f"  1 - CKA  : within={sep_cka['mean_within']:.4f}, between={sep_cka['mean_between']:.4f}, ratio={sep_cka['separability_ratio']:.2f}x, silhouette={sep_cka['silhouette']:+.3f}")
    print(f"  DSA      : within={sep_dsa['mean_within']:.4f}, between={sep_dsa['mean_between']:.4f}, ratio={sep_dsa['separability_ratio']:.2f}x, silhouette={sep_dsa['silhouette']:+.3f}")
    print(f"  SpecDist : within={sep_spec['mean_within']:.4f}, between={sep_spec['mean_between']:.4f}, ratio={sep_spec['separability_ratio']:.2f}x, silhouette={sep_spec['silhouette']:+.3f}")
    print(f"  Spearman(1 - CKA, DSA)     = {rho_cd:+.3f} (p={p_cd:.2e})")
    print(f"  Spearman(DSA, SpecDist)    = {rho_ds:+.3f} (p={p_ds:.2e})")

    # Correlate |lam1_mag - 1.0| against Milestone 3 delay=50 OOD gap.
    if M3_OOD_CSV.exists():
        d50_map: dict[tuple[str, int], float] = {}
        with M3_OOD_CSV.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["ood_type"] == "ood2_delay" and r["condition_name"] == "delay=50":
                    d50_map[(r["variant"], int(r["seed"]))] = float(r["gap_bits"])
        devs = [r["dev_from_unit_lam1"] for r in dmd_rows]
        gaps = [d50_map[(r["variant"], int(r["seed"]))] for r in dmd_rows]
        rho_d50, p_d50 = spearmanr(devs, gaps)
        print(f"  Spearman(|lam1 - 1|, delay=50 gap) across 25 models = {rho_d50:+.3f} (p={p_d50:.2e})")

    print("\nRunning Bayes Log-Odds Decoding R^2 & Autonomous DMD (mean ± SEM):")
    h = f"{'Model':<11} {'|lam1|':>12} {'DMD R2':>12} {'ExpVar':>11} {'R2_Cue':>12} {'R2_Evid':>12} {'R2_Delay':>12} {'R2_Read':>12}"
    print("-" * len(h))
    print(h)
    print("-" * len(h))
    for v in MODEL_VARIANTS:
        sub = [r for r in dmd_rows if r["variant"] == v]
        def _ms(k: str) -> str:
            a = np.array([r[k] for r in sub], dtype=np.float64)
            return f"{a.mean():6.3f}±{a.std(ddof=1)/np.sqrt(len(a)):.3f}"
        print(
            f"{DISPLAY_NAMES[v]:<11} {_ms('lam1_mag'):>12} {_ms('r2_dmd'):>12} "
            f"{100*np.mean([r['explained_var'] for r in sub]):10.1f}% "
            f"{_ms('bayes_r2_cue'):>12} {_ms('bayes_r2_evid'):>12} "
            f"{_ms('bayes_r2_delay'):>12} {_ms('bayes_r2_readout'):>12}"
        )
    print("-" * len(h))
    print(f"\nSaved: {SIM_NPZ}, {DMD_CSV}, {BAYES_CURVE_CSV}")
    print(f"Total Milestone 5 runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
