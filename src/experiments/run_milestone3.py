"""Milestone 3 runner: functional topography, E/I tuning, and zero-shot OOD on 25 checkpoints."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.analysis.functional import (
    collect_trajectories,
    compute_neuron_selectivity,
    functional_distance_decay,
    morans_i,
    phase_participation_ratios,
)
from src.analysis.ood import (
    build_ood_suite,
    evaluate_model_on_ood_suite,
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
TOPO_CSV = DATA_DIR / "m3_functional_topography.csv"
CORR_DECAY_CSV = DATA_DIR / "m3_func_corr_decay.csv"
OOD_CSV = DATA_DIR / "m3_ood_generalization.csv"
SEED0_MAPS_NPZ = DATA_DIR / "m3_seed0_3d_maps.npz"

TOPO_FIELDS = [
    "variant", "seed", "active_fraction", "active_fraction_E", "active_fraction_I",
    "msi_delay", "mixed_frac_delay", "msi_late_ev", "mixed_frac_late_ev",
    "abs_beta_prior_E", "abs_beta_prior_I",
    "abs_beta_evid_E", "abs_beta_evid_I",
    "abs_beta_choice_E", "abs_beta_choice_I",
    "mean_rate_all", "mean_rate_E", "mean_rate_I",
    "moran_I_prior", "moran_z_prior", "moran_p_prior",
    "moran_I_evid", "moran_z_evid", "moran_p_evid",
    "moran_I_choice", "moran_z_choice", "moran_p_choice",
    "moran_I_abs_choice", "moran_z_abs_choice", "moran_p_abs_choice",
    "func_rho_abs", "func_p_abs", "func_rho_signed", "func_p_signed", "n_active_corr",
    "pr_prior_cue", "pr_evidence", "pr_delay", "pr_readout",
]

CORR_DECAY_FIELDS = [
    "variant", "seed", "bin_idx", "bin_center", "bin_mean_dist",
    "mean_abs_corr", "sem_abs_corr", "mean_corr", "sem_corr", "counts",
]

OOD_FIELDS = [
    "variant", "seed", "ood_type", "condition_name", "param_value",
    "test_acc", "test_bce_bits", "bayes_acc", "bayes_bce_bits", "gap_bits",
    "prior_reliance_slope", "bayes_prior_slope", "delay_drift_cos",
]


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _ms(vals: list[float]) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return "     nan"
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return f"{mean:6.3f}±{sem:.3f}"


def _print_functional_summary(rows: list[dict[str, Any]]) -> None:
    print("\nFunctional Topography & Dimensionality (mean ± SEM across 5 seeds):")
    h1 = (
        f"{'Model':<11} {'Active%':>9} {'MSI_del':>12} {'Mix%_del':>11} "
        f"{'rho|c|,D':>13} {'z_Prior':>13} {'z_Evid':>13} {'z_Choice':>13} {'z_|Ch|':>13} "
        f"{'PR_del':>11} {'PR_rd':>11}"
    )
    sep = "-" * len(h1)
    print(sep)
    print(h1)
    print(sep)
    for v in MODEL_VARIANTS:
        sub = [r for r in rows if r["variant"] == v]
        act_m = 100.0 * np.mean([r["active_fraction"] for r in sub])
        mix_m = 100.0 * np.mean([r["mixed_frac_delay"] for r in sub])
        mix_se = 100.0 * np.std([r["mixed_frac_delay"] for r in sub], ddof=1) / np.sqrt(len(sub))
        print(
            f"{DISPLAY_NAMES[v]:<11} {act_m:8.1f}% "
            f"{_ms([r['msi_delay'] for r in sub]):>12} "
            f"{mix_m:5.1f}±{mix_se:.1f}% "
            f"{_ms([r['func_rho_abs'] for r in sub]):>13} "
            f"{_ms([r['moran_z_prior'] for r in sub]):>13} "
            f"{_ms([r['moran_z_evid'] for r in sub]):>13} "
            f"{_ms([r['moran_z_choice'] for r in sub]):>13} "
            f"{_ms([r['moran_z_abs_choice'] for r in sub]):>13} "
            f"{_ms([r['pr_delay'] for r in sub]):>11} "
            f"{_ms([r['pr_readout'] for r in sub]):>11}"
        )
    print(sep)

    print("\nE vs. I Subpopulation Tuning (mean ± SEM across 5 seeds):")
    h2 = (
        f"{'Model':<11} {'|bP|_E':>12} {'|bP|_I':>12} {'|bE|_E':>12} {'|bE|_I':>12} "
        f"{'|bC|_E':>12} {'|bC|_I':>12} {'Rate_E':>12} {'Rate_I':>12}"
    )
    sep2 = "-" * len(h2)
    print(sep2)
    print(h2)
    print(sep2)
    for v in MODEL_VARIANTS:
        sub = [r for r in rows if r["variant"] == v]
        print(
            f"{DISPLAY_NAMES[v]:<11} "
            f"{_ms([r['abs_beta_prior_E'] for r in sub]):>12} "
            f"{_ms([r['abs_beta_prior_I'] for r in sub]):>12} "
            f"{_ms([r['abs_beta_evid_E'] for r in sub]):>12} "
            f"{_ms([r['abs_beta_evid_I'] for r in sub]):>12} "
            f"{_ms([r['abs_beta_choice_E'] for r in sub]):>12} "
            f"{_ms([r['abs_beta_choice_I'] for r in sub]):>12} "
            f"{_ms([r['mean_rate_E'] for r in sub]):>12} "
            f"{_ms([r['mean_rate_I'] for r in sub]):>12}"
        )
    print(sep2)


def _print_ood_summary(rows: list[dict[str, Any]]) -> None:
    print("\nOOD Generalization — Gap to Exact Bayes (bits/trial, mean ± SEM across 5 seeds):")
    key_conds = [
        ("ood1_noise", "obs_std=0.5", "s=0.5"),
        ("ood1_noise", "obs_std=1.0", "s=1.0"),
        ("ood1_noise", "obs_std=2.5", "s=2.5"),
        ("ood2_delay", "delay=20", "del=20"),
        ("ood2_delay", "delay=50", "del=50"),
        ("ood3_shift", "conflict", "conflict"),
        ("ood3_shift", "extreme_prior", "p=.05/.95"),
    ]
    h = f"{'Model':<11} " + " ".join(f"{lbl:>13}" for _, _, lbl in key_conds) + f" {'Slp(s=2.5)':>13} {'Cos(d=50)':>13}"
    sep = "-" * len(h)
    print(sep)
    print(h)
    print(sep)
    for v in MODEL_VARIANTS:
        parts = [f"{DISPLAY_NAMES[v]:<11}"]
        for otype, cname, _ in key_conds:
            sub = [r["gap_bits"] for r in rows if r["variant"] == v and r["ood_type"] == otype and r["condition_name"] == cname]
            parts.append(f"{_ms(sub):>13}")
        slp = [r["prior_reliance_slope"] for r in rows if r["variant"] == v and r["condition_name"] == "obs_std=2.5"]
        cos = [r["delay_drift_cos"] for r in rows if r["variant"] == v and r["condition_name"] == "delay=50"]
        parts.append(f"{_ms(slp):>13}")
        parts.append(f"{_ms(cos):>13}")
        print(" ".join(parts))
    print(sep + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 3 functional topography & OOD evaluation.")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--n-trials", type=int, default=4096)
    parser.add_argument("--sigma-s", type=float, default=1.5)
    parser.add_argument("--n-perms", type=int, default=500)
    parser.add_argument("--n-bins", type=int, default=7)
    parser.add_argument("--func-seed", type=int, default=200_042)
    parser.add_argument("--ood-seed", type=int, default=300_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    task_cfg = EvidencePriorConfig()
    func_batch = generate_trials(task_cfg, args.n_trials, np.random.default_rng(args.func_seed))
    ood_conditions = build_ood_suite(n_trials=args.n_trials, base_seed=args.ood_seed)

    topo_rows: list[dict[str, Any]] = []
    decay_rows: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []
    seed0_payload: dict[str, Any] = {}

    # Add explicit Bayes anchor rows to OOD CSV.
    for cond in ood_conditions:
        ood_rows.append(
            {
                "variant": "bayes",
                "seed": -1,
                "ood_type": cond.ood_type,
                "condition_name": cond.condition_name,
                "param_value": cond.param_value,
                "test_acc": cond.bayes_acc,
                "test_bce_bits": cond.bayes_bce_bits,
                "bayes_acc": cond.bayes_acc,
                "bayes_bce_bits": cond.bayes_bce_bits,
                "gap_bits": 0.0,
                "prior_reliance_slope": cond.bayes_prior_slope,
                "bayes_prior_slope": cond.bayes_prior_slope,
                "delay_drift_cos": 1.0,
            }
        )

    for v_idx, variant in enumerate(MODEL_VARIANTS):
        for seed in CANONICAL_SEEDS:
            ckpt_path = args.models_dir / f"m2_{variant}_seed{seed}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing canonical checkpoint: {ckpt_path}")

            t0 = time.perf_counter()
            model, _ = load_checkpoint(ckpt_path)
            d_raw = model.grid.distance_matrix
            is_inh = model.grid.is_inhibitory

            # ---- Part A: Functional topography ----
            rates, probs = collect_trajectories(
                model, func_batch, task_config=task_cfg, noise_std=0.0
            )
            sel = compute_neuron_selectivity(
                rates, func_batch, probs, task_cfg, is_inh
            )
            perm_rng = np.random.default_rng(900_000 + v_idx * 100 + seed)
            m_prior = morans_i(
                sel["beta_prior_delay"], d_raw, sigma_s=args.sigma_s, n_perms=args.n_perms, rng=perm_rng
            )
            m_evid = morans_i(
                sel["beta_evid_late"], d_raw, sigma_s=args.sigma_s, n_perms=args.n_perms, rng=perm_rng
            )
            m_choice = morans_i(
                sel["beta_choice_readout"], d_raw, sigma_s=args.sigma_s, n_perms=args.n_perms, rng=perm_rng
            )
            m_abs_ch = morans_i(
                sel["abs_beta_choice_readout"], d_raw, sigma_s=args.sigma_s, n_perms=args.n_perms, rng=perm_rng
            )

            f_decay = functional_distance_decay(
                rates, d_raw, task_config=task_cfg, n_bins=args.n_bins
            )
            prs = phase_participation_ratios(rates, task_cfg)

            topo_row: dict[str, Any] = {
                "variant": variant,
                "seed": seed,
                "active_fraction": sel["active_fraction"],
                "active_fraction_E": sel["active_fraction_E"],
                "active_fraction_I": sel["active_fraction_I"],
                "msi_delay": sel["msi_delay"],
                "mixed_frac_delay": sel["mixed_frac_delay"],
                "msi_late_ev": sel["msi_late_ev"],
                "mixed_frac_late_ev": sel["mixed_frac_late_ev"],
                "abs_beta_prior_E": sel["abs_beta_prior_E"],
                "abs_beta_prior_I": sel["abs_beta_prior_I"],
                "abs_beta_evid_E": sel["abs_beta_evid_E"],
                "abs_beta_evid_I": sel["abs_beta_evid_I"],
                "abs_beta_choice_E": sel["abs_beta_choice_E"],
                "abs_beta_choice_I": sel["abs_beta_choice_I"],
                "mean_rate_all": sel["mean_rate_all"],
                "mean_rate_E": sel["mean_rate_E"],
                "mean_rate_I": sel["mean_rate_I"],
                "moran_I_prior": m_prior["I"],
                "moran_z_prior": m_prior["z_score"],
                "moran_p_prior": m_prior["p_value"],
                "moran_I_evid": m_evid["I"],
                "moran_z_evid": m_evid["z_score"],
                "moran_p_evid": m_evid["p_value"],
                "moran_I_choice": m_choice["I"],
                "moran_z_choice": m_choice["z_score"],
                "moran_p_choice": m_choice["p_value"],
                "moran_I_abs_choice": m_abs_ch["I"],
                "moran_z_abs_choice": m_abs_ch["z_score"],
                "moran_p_abs_choice": m_abs_ch["p_value"],
                "func_rho_abs": f_decay["spearman_rho_abs"],
                "func_p_abs": f_decay["spearman_p_abs"],
                "func_rho_signed": f_decay["spearman_rho_signed"],
                "func_p_signed": f_decay["spearman_p_signed"],
                "n_active_corr": f_decay["n_active"],
                **prs,
            }
            topo_rows.append(topo_row)

            for b in range(args.n_bins):
                decay_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "bin_idx": b,
                        "bin_center": float(f_decay["bin_centers"][b]),
                        "bin_mean_dist": float(f_decay["bin_mean_dist"][b]),
                        "mean_abs_corr": float(f_decay["mean_abs_corr"][b]),
                        "sem_abs_corr": float(f_decay["sem_abs_corr"][b]),
                        "mean_corr": float(f_decay["mean_corr"][b]),
                        "sem_corr": float(f_decay["sem_corr"][b]),
                        "counts": int(f_decay["counts"][b]),
                    }
                )

            if seed == 0:
                if "coords" not in seed0_payload:
                    seed0_payload["coords"] = model.grid.coords.astype(np.float64)
                    seed0_payload["is_inhibitory"] = is_inh.copy()
                seed0_payload[f"{variant}_beta_prior"] = sel["beta_prior_delay"]
                seed0_payload[f"{variant}_beta_evid"] = sel["beta_evid_late"]
                seed0_payload[f"{variant}_beta_choice"] = sel["beta_choice_readout"]
                seed0_payload[f"{variant}_active_mask"] = sel["active_mask"]
                seed0_payload[f"{variant}_moran_z_prior"] = np.float64(m_prior["z_score"])
                seed0_payload[f"{variant}_moran_z_evid"] = np.float64(m_evid["z_score"])
                seed0_payload[f"{variant}_moran_z_choice"] = np.float64(m_choice["z_score"])

            # ---- Part B: Zero-shot OOD uncertainty ----
            model_ood_rows = evaluate_model_on_ood_suite(
                model, variant, seed, ood_conditions, noise_std=0.0
            )
            ood_rows.extend(model_ood_rows)

            dt = time.perf_counter() - t0
            c_gap = next(r["gap_bits"] for r in model_ood_rows if r["condition_name"] == "conflict")
            d50_gap = next(r["gap_bits"] for r in model_ood_rows if r["condition_name"] == "delay=50")
            print(
                f"[{DISPLAY_NAMES[variant]:<9} seed={seed}] {dt:4.1f}s | "
                f"act={100*sel['active_fraction']:4.1f}% | "
                f"zC={m_choice['z_score']:+5.2f} | zE={m_evid['z_score']:+5.2f} | "
                f"rho|c|={f_decay['spearman_rho_abs']:+.3f} | "
                f"d50={d50_gap:+.4f}b | conf={c_gap:+.4f}b"
            )

    _write_csv(TOPO_CSV, topo_rows, TOPO_FIELDS)
    _write_csv(CORR_DECAY_CSV, decay_rows, CORR_DECAY_FIELDS)
    _write_csv(OOD_CSV, ood_rows, OOD_FIELDS)
    np.savez_compressed(SEED0_MAPS_NPZ, **seed0_payload)

    _print_functional_summary(topo_rows)
    _print_ood_summary(ood_rows)
    print(f"Saved: {TOPO_CSV}, {CORR_DECAY_CSV}, {OOD_CSV}, {SEED0_MAPS_NPZ}")
    print(f"Total Milestone 3 runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
