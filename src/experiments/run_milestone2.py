"""Milestone 2 runner: wiring-strength Pareto sweep, 5-seed ensemble, and topology audit."""

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.analysis.topology import (
    degree_max_to_mean,
    distance_decay_profile,
    effective_sparsity,
    ei_weighted_distances,
    extract_weight_graph,
    louvain_modularity,
    module_spatial_compactness,
    small_worldness,
    strength_gini,
    weighted_clustering_onnela,
)
from src.models import (
    MODEL_VARIANTS,
    ConstrainedLeakyRNN,
    ModelVariant,
    RNNConfig,
    TrainConfig,
    evaluate_model,
    save_checkpoint,
    train_model,
)
from src.tasks import (
    EvidencePriorConfig,
    evaluate_bayes_observer,
    generate_trials,
)

SWEEP_LAMBDAS: tuple[float, ...] = (0.1, 0.3, 0.7, 1.5, 3.0, 6.0)
CANONICAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

DISPLAY_NAMES: dict[ModelVariant, str] = {
    "dense": "DenseRNN",
    "l1": "L1RNN",
    "dale": "DaleRNN",
    "se": "seRNN",
    "se_dale": "seDaleRNN",
}

DATA_DIR = Path("results/data")
MODELS_DIR = Path("results/models")
SWEEP_CSV = DATA_DIR / "m2_lambda_sweep.csv"
ENSEMBLE_CSV = DATA_DIR / "m2_ensemble_topology.csv"
DECAY_CSV = DATA_DIR / "m2_distance_decay.csv"
SEED0_NPZ = DATA_DIR / "m2_seed0_wiring.npz"


def _compute_full_topology_record(
    w_rec: np.ndarray,
    grid: Any,
    rng_seed: int,
    prune_thresh: float = 1e-3,
    top_k_density: float = 0.15,
    n_nulls: int = 20,
    n_restarts: int = 10,
    n_bins: int = 7,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Compute spatial, distance-decay, and pruned + top-k topology metrics."""
    rng = np.random.default_rng(rng_seed)
    d_raw = grid.distance_matrix
    d_norm = grid.distance_matrix_norm

    ei_dist = ei_weighted_distances(w_rec, d_norm, grid.is_inhibitory)
    w_dist_raw = float(grid.weighted_mean_distance(w_rec, normalized=False))
    decay = distance_decay_profile(w_rec, d_raw, n_bins=n_bins, prune_thresh=prune_thresh)

    record: dict[str, Any] = {
        "sparsity": effective_sparsity(w_rec, thresh=prune_thresh),
        "w_dist_norm": ei_dist["w_dist_all"],
        "w_dist_raw": w_dist_raw,
        "w_dist_EE": ei_dist["w_dist_EE"],
        "w_dist_EI": ei_dist["w_dist_EI"],
        "w_dist_IE": ei_dist["w_dist_IE"],
        "w_dist_II": ei_dist["w_dist_II"],
        "spearman_rho": decay["spearman_rho"],
        "spearman_pvalue": decay["spearman_pvalue"],
    }

    labels_by_mode: dict[str, np.ndarray] = {}
    for suffix, mode in (("pruned", "pruned"), ("topk", "top_k")):
        graph = extract_weight_graph(
            w_rec,
            mode=mode,
            prune_thresh=prune_thresh,
            top_k_density=top_k_density,
        )
        a_sym, b = graph["A_sym"], graph["B"]
        sw = small_worldness(b, rng, n_nulls=n_nulls)
        q_val, labels = louvain_modularity(a_sym, rng, n_restarts=n_restarts)
        compact = module_spatial_compactness(labels, d_raw)
        c_w = weighted_clustering_onnela(a_sym)
        gini = strength_gini(a_sym)
        deg_ratio = degree_max_to_mean(b)

        record.update(
            {
                f"Q_{suffix}": q_val,
                f"C_{suffix}": sw["C"],
                f"L_{suffix}": sw["L"],
                f"lcc_{suffix}": sw["lcc_fraction"],
                f"C_rand_{suffix}": sw["C_rand"],
                f"L_rand_{suffix}": sw["L_rand"],
                f"C_ratio_{suffix}": sw["C_ratio"],
                f"L_ratio_{suffix}": sw["L_ratio"],
                f"sigma_{suffix}": sw["sigma"],
                f"C_weighted_{suffix}": c_w,
                f"compactness_{suffix}": compact,
                f"n_comms_{suffix}": int(len(np.unique(labels))),
                f"gini_{suffix}": gini,
                f"deg_max_mean_{suffix}": deg_ratio,
            }
        )
        labels_by_mode[suffix] = labels

    return record, decay, labels_by_mode


def _train_and_analyze_one(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level worker function (pickle-safe for multiprocessing on Windows)."""
    torch.set_num_threads(1)

    variant: ModelVariant = job["variant"]
    lambda_reg: float = float(job["lambda_reg"])
    seed: int = int(job["seed"])
    steps: int = int(job["steps"])
    batch_size: int = int(job["batch_size"])
    lr: float = float(job["lr"])
    lr_min_ratio: float = float(job["lr_min_ratio"])
    use_cosine_lr: bool = bool(job["use_cosine_lr"])
    rate_reg: float = float(job["rate_reg"])
    n_eval_trials: int = int(job["n_eval_trials"])
    test_seed: int = int(job["test_seed"])
    top_k_density: float = float(job["top_k_density"])
    prune_thresh: float = float(job["prune_thresh"])
    n_nulls: int = int(job["n_nulls"])
    n_restarts: int = int(job["n_restarts"])
    ckpt_path_str: str | None = job["ckpt_path"]

    task_cfg = EvidencePriorConfig()
    test_batch = generate_trials(task_cfg, n_eval_trials, np.random.default_rng(test_seed))
    bayes_test = evaluate_bayes_observer(test_batch, task_cfg)
    bayes_bits = float(bayes_test["bce_bits"])

    rnn_cfg = RNNConfig(
        variant=variant,
        lambda_reg=lambda_reg,
        rate_reg=rate_reg,
        seed=seed,
    )
    train_cfg = TrainConfig(
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        eval_interval=max(100, steps // 3),
        n_eval_trials=2048,
        use_cosine_lr=use_cosine_lr,
        lr_min_ratio=lr_min_ratio,
        seed=seed,
    )

    model = ConstrainedLeakyRNN(rnn_cfg)
    t0 = time.perf_counter()
    train_model(model, task_cfg, train_cfg)
    elapsed_s = time.perf_counter() - t0

    ev = evaluate_model(model, test_batch, task_cfg, noise_std=0.0, sparsity_threshold=prune_thresh)
    gap_bits = float(ev["bce_bits"]) - bayes_bits

    w_rec = model.effective_W_rec().detach().cpu().numpy().astype(np.float64)
    topo_seed = 700_000 + MODEL_VARIANTS.index(variant) * 1000 + seed * 17 + int(round(lambda_reg * 100))
    topo_rec, decay, labels_by_mode = _compute_full_topology_record(
        w_rec,
        model.grid,
        rng_seed=topo_seed,
        prune_thresh=prune_thresh,
        top_k_density=top_k_density,
        n_nulls=n_nulls,
        n_restarts=n_restarts,
    )

    row: dict[str, Any] = {
        "variant": variant,
        "lambda_reg": lambda_reg,
        "seed": seed,
        "test_acc": float(ev["accuracy"]),
        "test_bce_bits": float(ev["bce_bits"]),
        "bayes_bce_bits": bayes_bits,
        "gap_bits": gap_bits,
        "max_dale_violation": float(ev["max_dale_violation"]),
        "spectral_radius": float(ev["spectral_radius"]),
        "elapsed_s": elapsed_s,
    }
    row.update(topo_rec)

    if ckpt_path_str is not None:
        save_checkpoint(
            ckpt_path_str,
            model,
            extra_meta={
                "variant": variant,
                "seed": seed,
                "lambda_reg": lambda_reg,
                "steps": steps,
                "batch_size": batch_size,
                "lr": lr,
                "lr_min_ratio": lr_min_ratio,
                "use_cosine_lr": use_cosine_lr,
                "test_seed": test_seed,
                "test_acc": float(ev["accuracy"]),
                "test_bce_bits": float(ev["bce_bits"]),
                "bayes_bce_bits": bayes_bits,
                "gap_bits": gap_bits,
                "sparsity": float(topo_rec["sparsity"]),
                "w_dist_norm": float(topo_rec["w_dist_norm"]),
            },
        )

    decay_rows: list[dict[str, Any]] = []
    for b in range(len(decay["bin_centers"])):
        decay_rows.append(
            {
                "variant": variant,
                "seed": seed,
                "bin_idx": b,
                "bin_center": float(decay["bin_centers"][b]),
                "bin_mean_dist": float(decay["bin_mean_dist"][b]),
                "mean_abs_weight": float(decay["mean_abs_weight"][b]),
                "sem_abs_weight": float(decay["sem_abs_weight"][b]),
                "conn_prob": float(decay["conn_prob"][b]),
                "counts": int(decay["counts"][b]),
            }
        )

    extra_seed0: dict[str, Any] | None = None
    if seed == 0 and ckpt_path_str is not None:
        extra_seed0 = {
            "coords": model.grid.coords.astype(np.float64),
            "is_inhibitory": model.grid.is_inhibitory.copy(),
            "distance_matrix_raw": model.grid.distance_matrix.astype(np.float64),
            "W_rec": w_rec,
            "labels_topk": labels_by_mode["topk"],
            "labels_pruned": labels_by_mode["pruned"],
            "Q_topk": float(topo_rec["Q_topk"]),
            "Q_pruned": float(topo_rec["Q_pruned"]),
            "sparsity": float(topo_rec["sparsity"]),
            "w_dist_norm": float(topo_rec["w_dist_norm"]),
        }

    return {"row": row, "decay_rows": decay_rows, "seed0": extra_seed0}


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _run_jobs(jobs: list[dict[str, Any]], max_workers: int, label: str) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if max_workers <= 1 or len(jobs) == 1:
        for idx, job in enumerate(jobs, start=1):
            res = _train_and_analyze_one(job)
            r = res["row"]
            print(
                f"[{label} {idx:2d}/{len(jobs)}] {DISPLAY_NAMES[r['variant']]:<9} "
                f"lam={r['lambda_reg']:<5g} seed={r['seed']} | "
                f"gap={r['gap_bits']:+.4f}b | sp={100*r['sparsity']:5.1f}% | "
                f"wD={r['w_dist_norm']:.3f} | Q15={r['Q_topk']:.3f} | "
                f"sig15={r['sigma_topk']:.2f} | {r['elapsed_s']:.1f}s"
            )
            results.append(res)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            future_map = {pool.submit(_train_and_analyze_one, job): job for job in jobs}
            for idx, fut in enumerate(as_completed(future_map), start=1):
                res = fut.result()
                r = res["row"]
                print(
                    f"[{label} {idx:2d}/{len(jobs)}] {DISPLAY_NAMES[r['variant']]:<9} "
                    f"lam={r['lambda_reg']:<5g} seed={r['seed']} | "
                    f"gap={r['gap_bits']:+.4f}b | sp={100*r['sparsity']:5.1f}% | "
                    f"wD={r['w_dist_norm']:.3f} | Q15={r['Q_topk']:.3f} | "
                    f"sig15={r['sigma_topk']:.2f} | {r['elapsed_s']:.1f}s"
                )
                results.append(res)
    print(f"[{label}] completed {len(jobs)} runs in {time.perf_counter() - t0:.1f}s")
    return results


def _select_canonical_lambdas(sweep_rows: list[dict[str, Any]]) -> dict[ModelVariant, float]:
    """Select sparsity-matched canonical lambdas from sweep results."""

    def _pick_spatial(variant: ModelVariant) -> tuple[float, float]:
        cand = [r for r in sweep_rows if r["variant"] == variant]
        feasible = [r for r in cand if float(r["gap_bits"]) <= 0.020]
        if not feasible:
            feasible = sorted(cand, key=lambda r: float(r["gap_bits"]))[:2]
        sweet = [r for r in feasible if 0.65 <= float(r["sparsity"]) <= 0.85]
        pool = sweet if sweet else feasible
        # Prefer strongest wiring reduction (lowest w_dist_norm) within sweet spot.
        best = min(pool, key=lambda r: (float(r["w_dist_norm"]), -float(r["sparsity"])))
        return float(best["lambda_reg"]), float(best["sparsity"])

    lam_se, sp_se = _pick_spatial("se")
    lam_sedale, sp_sedale = _pick_spatial("se_dale")
    target_sp = 0.5 * (sp_se + sp_sedale)

    l1_rows = sorted(
        [r for r in sweep_rows if r["variant"] == "l1"],
        key=lambda r: float(r["sparsity"]),
    )
    # Log-linearly interpolate lambda_l1 toward target_sp when bracketed.
    lam_l1 = float(min(l1_rows, key=lambda r: abs(float(r["sparsity"]) - target_sp))["lambda_reg"])
    for r_lo, r_hi in zip(l1_rows[:-1], l1_rows[1:]):
        s_lo, s_hi = float(r_lo["sparsity"]), float(r_hi["sparsity"])
        if s_lo <= target_sp <= s_hi and s_hi > s_lo:
            frac = (target_sp - s_lo) / (s_hi - s_lo)
            log_lo = np.log(float(r_lo["lambda_reg"]))
            log_hi = np.log(float(r_hi["lambda_reg"]))
            lam_l1 = float(np.round(np.exp(log_lo + frac * (log_hi - log_lo)), 3))
            break

    return {
        "dense": 0.0,
        "l1": lam_l1,
        "dale": 0.0,
        "se": lam_se,
        "se_dale": lam_sedale,
    }


def _print_ensemble_summary(rows: list[dict[str, Any]], lambdas: dict[ModelVariant, float]) -> None:
    def _ms(vals: list[float]) -> str:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return "     nan"
        mean = float(np.mean(arr))
        sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return f"{mean:6.3f}±{sem:.3f}"

    def _ms_pct(vals: list[float]) -> str:
        arr = 100.0 * np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return f"{mean:5.1f}±{sem:.1f}%"

    print("\nCanonical 5-seed ensemble (mean ± SEM across seeds 0..4):")
    header = (
        f"{'Model':<11} {'lam':>5} {'Gap(bits)':>13} {'Sparsity':>11} "
        f"{'wD_all':>12} {'wD_EE':>12} {'wD_IE':>12} "
        f"{'sig(15%)':>12} {'Q(15%)':>12} {'Q(prun)':>12} {'Compact':>12} {'Gini15':>12}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for variant in MODEL_VARIANTS:
        sub = [r for r in rows if r["variant"] == variant]
        print(
            f"{DISPLAY_NAMES[variant]:<11} {lambdas[variant]:>5.3g} "
            f"{_ms([r['gap_bits'] for r in sub]):>13} "
            f"{_ms_pct([r['sparsity'] for r in sub]):>11} "
            f"{_ms([r['w_dist_norm'] for r in sub]):>12} "
            f"{_ms([r['w_dist_EE'] for r in sub]):>12} "
            f"{_ms([r['w_dist_IE'] for r in sub]):>12} "
            f"{_ms([r['sigma_topk'] for r in sub]):>12} "
            f"{_ms([r['Q_topk'] for r in sub]):>12} "
            f"{_ms([r['Q_pruned'] for r in sub]):>12} "
            f"{_ms([r['compactness_topk'] for r in sub]):>12} "
            f"{_ms([r['gini_topk'] for r in sub]):>12}"
        )
    print(sep + "\n")


SWEEP_FIELDS = [
    "variant", "lambda_reg", "seed", "test_acc", "test_bce_bits", "bayes_bce_bits",
    "gap_bits", "sparsity", "w_dist_norm", "w_dist_raw",
    "w_dist_EE", "w_dist_EI", "w_dist_IE", "w_dist_II",
    "spearman_rho", "Q_pruned", "Q_topk", "sigma_pruned", "sigma_topk",
    "lcc_pruned", "lcc_topk", "compactness_pruned", "compactness_topk",
    "gini_pruned", "gini_topk", "deg_max_mean_topk",
    "max_dale_violation", "spectral_radius", "elapsed_s",
]

ENSEMBLE_FIELDS = [
    "variant", "seed", "lambda_reg", "test_acc", "test_bce_bits", "bayes_bce_bits",
    "gap_bits", "sparsity", "max_dale_violation", "spectral_radius", "elapsed_s",
    "w_dist_norm", "w_dist_raw", "w_dist_EE", "w_dist_EI", "w_dist_IE", "w_dist_II",
    "spearman_rho", "spearman_pvalue",
    "Q_pruned", "C_pruned", "L_pruned", "lcc_pruned", "C_rand_pruned", "L_rand_pruned",
    "C_ratio_pruned", "L_ratio_pruned", "sigma_pruned", "C_weighted_pruned",
    "compactness_pruned", "n_comms_pruned", "gini_pruned", "deg_max_mean_pruned",
    "Q_topk", "C_topk", "L_topk", "lcc_topk", "C_rand_topk", "L_rand_topk",
    "C_ratio_topk", "L_ratio_topk", "sigma_topk", "C_weighted_topk",
    "compactness_topk", "n_comms_topk", "gini_topk", "deg_max_mean_topk",
]

DECAY_FIELDS = [
    "variant", "seed", "bin_idx", "bin_center", "bin_mean_dist",
    "mean_abs_weight", "sem_abs_weight", "conn_prob", "counts",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 2 sweep and 5-seed topology audit.")
    parser.add_argument("--stage", choices=("sweep", "ensemble", "all"), default="all")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--lr-min-ratio", type=float, default=0.05)
    parser.add_argument("--rate-reg", type=float, default=1e-4)
    parser.add_argument("--n-eval-trials", type=int, default=8192)
    parser.add_argument("--test-seed", type=int, default=100_042)
    parser.add_argument("--prune-thresh", type=float, default=1e-3)
    parser.add_argument("--top-k-density", type=float, default=0.15)
    parser.add_argument("--n-nulls", type=int, default=20)
    parser.add_argument("--n-restarts", type=int, default=10)
    parser.add_argument("--lambda-l1", type=float, default=None)
    parser.add_argument("--lambda-se", type=float, default=None)
    parser.add_argument("--lambda-se-dale", type=float, default=None)
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 1) // 2)))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    common = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_min_ratio": args.lr_min_ratio,
        "use_cosine_lr": True,
        "rate_reg": args.rate_reg,
        "n_eval_trials": args.n_eval_trials,
        "test_seed": args.test_seed,
        "prune_thresh": args.prune_thresh,
        "top_k_density": args.top_k_density,
        "n_nulls": args.n_nulls,
        "n_restarts": args.n_restarts,
    }

    sweep_rows: list[dict[str, Any]] = []
    if args.stage in ("sweep", "all"):
        sweep_jobs: list[dict[str, Any]] = [
            {**common, "variant": "dense", "lambda_reg": 0.0, "seed": 42, "ckpt_path": None},
            {**common, "variant": "dale", "lambda_reg": 0.0, "seed": 42, "ckpt_path": None},
        ]
        for variant in ("l1", "se", "se_dale"):
            for lam in SWEEP_LAMBDAS:
                sweep_jobs.append(
                    {**common, "variant": variant, "lambda_reg": lam, "seed": 42, "ckpt_path": None}
                )
        sweep_results = _run_jobs(sweep_jobs, max_workers=args.workers, label="SWEEP")
        variant_order = {v: i for i, v in enumerate(MODEL_VARIANTS)}
        sweep_rows = sorted(
            [res["row"] for res in sweep_results],
            key=lambda r: (variant_order[r["variant"]], float(r["lambda_reg"])),
        )
        _write_csv(SWEEP_CSV, sweep_rows, SWEEP_FIELDS)
        print(f"Saved sweep results to {SWEEP_CSV}")
    elif SWEEP_CSV.exists():
        sweep_rows = _read_csv(SWEEP_CSV)

    if args.stage in ("ensemble", "all"):
        if (
            args.lambda_l1 is not None
            and args.lambda_se is not None
            and args.lambda_se_dale is not None
        ):
            lambdas: dict[ModelVariant, float] = {
                "dense": 0.0,
                "l1": float(args.lambda_l1),
                "dale": 0.0,
                "se": float(args.lambda_se),
                "se_dale": float(args.lambda_se_dale),
            }
            print(f"Using explicit canonical lambdas: {lambdas}")
        else:
            if not sweep_rows:
                raise RuntimeError(
                    "Need Stage 1 sweep CSV or explicit --lambda-l1/--lambda-se/--lambda-se-dale."
                )
            lambdas = _select_canonical_lambdas(sweep_rows)
            print(f"Auto-selected canonical lambdas from sweep: {lambdas}")

        ensemble_jobs: list[dict[str, Any]] = []
        for variant in MODEL_VARIANTS:
            for seed in CANONICAL_SEEDS:
                ckpt_path = MODELS_DIR / f"m2_{variant}_seed{seed}.pt"
                ensemble_jobs.append(
                    {
                        **common,
                        "variant": variant,
                        "lambda_reg": lambdas[variant],
                        "seed": seed,
                        "ckpt_path": str(ckpt_path),
                    }
                )

        ens_results = _run_jobs(ensemble_jobs, max_workers=args.workers, label="ENSEMBLE")
        variant_order = {v: i for i, v in enumerate(MODEL_VARIANTS)}
        ens_rows = sorted(
            [res["row"] for res in ens_results],
            key=lambda r: (variant_order[r["variant"]], int(r["seed"])),
        )
        decay_rows: list[dict[str, Any]] = []
        for res in ens_results:
            decay_rows.extend(res["decay_rows"])
        decay_rows.sort(key=lambda r: (variant_order[r["variant"]], int(r["seed"]), int(r["bin_idx"])))

        _write_csv(ENSEMBLE_CSV, ens_rows, ENSEMBLE_FIELDS)
        _write_csv(DECAY_CSV, decay_rows, DECAY_FIELDS)
        print(f"Saved ensemble topology to {ENSEMBLE_CSV}")
        print(f"Saved distance decay profiles to {DECAY_CSV}")

        # Save seed=0 wiring bundle for PyTorch-free figure generation.
        seed0_payload: dict[str, Any] = {}
        for res in ens_results:
            s0 = res["seed0"]
            if s0 is None:
                continue
            v = res["row"]["variant"]
            if "coords" not in seed0_payload:
                seed0_payload["coords"] = s0["coords"]
                seed0_payload["is_inhibitory"] = s0["is_inhibitory"]
                seed0_payload["distance_matrix_raw"] = s0["distance_matrix_raw"]
            seed0_payload[f"{v}_W_rec"] = s0["W_rec"]
            seed0_payload[f"{v}_labels_topk"] = s0["labels_topk"]
            seed0_payload[f"{v}_labels_pruned"] = s0["labels_pruned"]
            seed0_payload[f"{v}_Q_topk"] = np.float64(s0["Q_topk"])
            seed0_payload[f"{v}_Q_pruned"] = np.float64(s0["Q_pruned"])
            seed0_payload[f"{v}_sparsity"] = np.float64(s0["sparsity"])
            seed0_payload[f"{v}_w_dist_norm"] = np.float64(s0["w_dist_norm"])
            seed0_payload[f"{v}_lambda_reg"] = np.float64(lambdas[v])
        np.savez_compressed(SEED0_NPZ, **seed0_payload)
        print(f"Saved seed=0 wiring snapshot to {SEED0_NPZ}")

        _print_ensemble_summary(ens_rows, lambdas)


if __name__ == "__main__":
    main()
