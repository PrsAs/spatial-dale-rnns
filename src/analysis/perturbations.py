"""Non-mutating noise, hub/random ablation, E/I silencing, and 3D focal stroke lesion suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from src.models.constrained_rnn import ConstrainedLeakyRNN
from src.tasks.bayes_observer import binary_cross_entropy_from_logits
from src.tasks.evidence_prior import EvidencePriorConfig, TrialBatch

NOISE_STDS: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50, 0.80, 1.20)
LESION_FRACS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
EI_LESION_KS: tuple[int, ...] = (0, 4, 8, 12, 16)
STROKE_KS: tuple[int, ...] = (8, 16, 24)


def run_perturbed_forward(
    model: ConstrainedLeakyRNN,
    inputs: np.ndarray | torch.Tensor,
    silenced_mask: np.ndarray | torch.Tensor | None = None,
    noise_std: float = 0.0,
    rng_seed: int = 0,
    readout_slice: slice = slice(-5, None),
    delay_slice: slice = slice(20, 25),
    return_delay_rates: bool = False,
) -> dict[str, Any]:
    """Run exact leaky ReLU RNN dynamics with optional silencing and deterministic noise.

    Never mutates `model` weights. Clamps `r_t[:, silenced_mask] = 0.0` at every step `t`
    so silenced neurons contribute zero signal to both subsequent recurrent updates and
    the linear readout.
    """
    if isinstance(inputs, np.ndarray):
        inputs_t = torch.from_numpy(inputs.astype(np.float32, copy=False))
    else:
        inputs_t = inputs

    batch_size, seq_len, _ = inputs_t.shape
    device = inputs_t.device
    dtype = inputs_t.dtype

    keep_mask: torch.Tensor | None = None
    if silenced_mask is not None:
        if isinstance(silenced_mask, np.ndarray):
            mask_t = torch.from_numpy(silenced_mask.astype(bool, copy=False)).to(device=device)
        else:
            mask_t = silenced_mask.to(device=device, dtype=torch.bool)
        if mask_t.shape != (model.n_neurons,):
            raise ValueError(
                f"Expected silenced_mask of shape ({model.n_neurons},), got {tuple(mask_t.shape)}."
            )
        keep_mask = (~mask_t).to(dtype=dtype).unsqueeze(0)  # (1, N)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            w_rec = model.effective_W_rec()
            alpha = model.config.alpha
            one_minus_alpha = 1.0 - alpha

            input_drive = F.linear(inputs_t, model.W_in, model.b_rec)
            if noise_std > 0.0:
                gen = torch.Generator(device="cpu").manual_seed(int(rng_seed))
                noise = torch.randn(
                    (batch_size, seq_len, model.n_neurons),
                    generator=gen,
                    dtype=dtype,
                ).to(device=device)
                input_drive = input_drive + float(noise_std) * noise

            x = torch.zeros((batch_size, model.n_neurons), device=device, dtype=dtype)
            r = torch.zeros((batch_size, model.n_neurons), device=device, dtype=dtype)

            rates_list: list[torch.Tensor] = []
            for t in range(seq_len):
                x = one_minus_alpha * x + alpha * (F.linear(r, w_rec) + input_drive[:, t, :])
                r = F.relu(x)
                if keep_mask is not None:
                    r = r * keep_mask
                rates_list.append(r)

            rates = torch.stack(rates_list, dim=1)  # (B, T, N)
            logits_seq = F.linear(rates, model.W_out, model.b_out)
            if model.config.output_size == 1:
                logits_seq = logits_seq.squeeze(-1)
            mean_logits = logits_seq[:, readout_slice].mean(dim=1)

            mean_logits_np = mean_logits.cpu().numpy().astype(np.float64)
            mean_rate = float(rates.mean().item())
            max_rate = float(rates.max().item())
            delay_rates_np = (
                rates[:, delay_slice, :].cpu().numpy().astype(np.float32)
                if return_delay_rates
                else None
            )
    finally:
        if was_training:
            model.train()

    out: dict[str, Any] = {
        "logits": mean_logits_np,
        "probs": expit(mean_logits_np),
        "mean_rate": mean_rate,
        "max_rate": max_rate,
    }
    if return_delay_rates:
        out["delay_rates"] = delay_rates_np
    return out


def fit_psychometric_weights(
    priors: np.ndarray,
    evidence_streams: np.ndarray,
    logits: np.ndarray,
) -> dict[str, float]:
    """Fit OLS: readout_logit ≈ b_bias + w_prior * log_odds(prior) + w_evid * sum(evidence)."""
    p = np.clip(np.asarray(priors, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    log_prior_odds = np.log(p / (1.0 - p))
    total_ev = np.sum(np.asarray(evidence_streams, dtype=np.float64), axis=1)
    y = np.asarray(logits, dtype=np.float64)

    if not np.all(np.isfinite(y)):
        return {
            "b_bias": float("nan"),
            "w_prior": float("nan"),
            "w_evid": float("nan"),
            "r2": float("nan"),
        }

    x = np.column_stack([np.ones(len(y), dtype=np.float64), log_prior_odds, total_ev])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    y_c = y - float(np.mean(y))
    ss_tot = float(np.sum(y_c * y_c))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else (1.0 if ss_res <= 1e-12 else 0.0)

    return {
        "b_bias": float(coef[0]),
        "w_prior": float(coef[1]),
        "w_evid": float(coef[2]),
        "r2": float(r2),
    }


def _eval_logits_metrics(
    batch: TrialBatch,
    logits: np.ndarray,
) -> tuple[float, float]:
    probs = expit(logits)
    acc = float(np.mean((probs >= 0.5).astype(np.float64) == batch.targets.astype(np.float64)))
    _, bce_bits = binary_cross_entropy_from_logits(batch.targets, logits)
    return acc, float(bce_bits)


def rank_nodes_by_strength(w_rec: np.ndarray) -> np.ndarray:
    """Return node indices sorted descending by undirected weighted strength on |W_rec|."""
    mag = np.abs(np.asarray(w_rec, dtype=np.float64)).copy()
    np.fill_diagonal(mag, 0.0)
    a_sym = 0.5 * (mag + mag.T)
    strength = a_sym.sum(axis=1)
    return np.argsort(-strength, kind="mergesort").astype(np.int64)


def select_focal_epicenters(
    distance_matrix: np.ndarray,
    n_centers: int = 20,
) -> np.ndarray:
    """Deterministically select `n_centers` evenly spaced 3D epicenters via FPS."""
    d = np.asarray(distance_matrix, dtype=np.float64)
    n = d.shape[0]
    if not (1 <= n_centers <= n):
        raise ValueError(f"n_centers must lie in [1, {n}], got {n_centers}.")

    # Start near the interior centroid for symmetric volume coverage.
    mean_d = np.array([float(np.mean(d[i, np.arange(n) != i])) for i in range(n)])
    first = int(np.argmin(mean_d))
    selected = [first]
    is_sel = np.zeros(n, dtype=bool)
    is_sel[first] = True
    min_dists = d[:, first].copy()

    for _ in range(1, n_centers):
        cand = np.where(is_sel, -1.0, min_dists)
        nxt = int(np.argmax(cand))
        selected.append(nxt)
        is_sel[nxt] = True
        min_dists = np.minimum(min_dists, d[:, nxt])

    return np.asarray(selected, dtype=np.int64)


def select_focal_sphere_indices(
    distance_matrix: np.ndarray,
    epicenter: int,
    k: int,
) -> np.ndarray:
    """Return exact `k` nearest neurons to `epicenter` in Euclidean distance."""
    d_row = np.asarray(distance_matrix[epicenter], dtype=np.float64)
    n = len(d_row)
    if not (0 <= k <= n):
        raise ValueError(f"k must lie in [0, {n}], got {k}.")
    if k == 0:
        return np.empty(0, dtype=np.int64)
    # Mergesort preserves ascending index tie-breaking; epicenter (dist=0) comes first.
    order = np.argsort(d_row, kind="mergesort")[:k]
    return order.astype(np.int64)


def _indices_to_mask(indices: np.ndarray, n_neurons: int) -> np.ndarray:
    mask = np.zeros(n_neurons, dtype=bool)
    if len(indices) > 0:
        mask[indices] = True
    return mask


def run_noise_robustness_experiment(
    model: ConstrainedLeakyRNN,
    variant: str,
    seed: int,
    batch: TrialBatch,
    task_config: EvidencePriorConfig,
    bayes_bce_bits: float,
    noise_stds: tuple[float, ...] = NOISE_STDS,
    base_rng_seed: int = 400_000,
) -> list[dict[str, Any]]:
    """Experiment 4A: sweep internal recurrent noise with paired RNG seeds."""
    rows: list[dict[str, Any]] = []
    baseline_delay: np.ndarray | None = None

    for idx, sigma in enumerate(noise_stds):
        res = run_perturbed_forward(
            model,
            batch.inputs,
            silenced_mask=None,
            noise_std=sigma,
            rng_seed=base_rng_seed + idx,
            readout_slice=task_config.readout_slice,
            delay_slice=task_config.delay_slice,
            return_delay_rates=True,
        )
        delay_rates = res["delay_rates"]
        if sigma == 0.0 or baseline_delay is None:
            baseline_delay = delay_rates
            delay_noise_std = 0.0
        else:
            diff = delay_rates.astype(np.float64) - baseline_delay.astype(np.float64)
            delay_noise_std = float(np.sqrt(np.mean(diff * diff)))

        acc, bce_bits = _eval_logits_metrics(batch, res["logits"])
        psy = fit_psychometric_weights(batch.priors, batch.evidence_streams, res["logits"])
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "noise_std": float(sigma),
                "test_acc": acc,
                "test_bce_bits": bce_bits,
                "bayes_bce_bits": float(bayes_bce_bits),
                "gap_to_bayes_bits": float(bce_bits - bayes_bce_bits),
                "mean_rate": float(res["mean_rate"]),
                "max_rate": float(res["max_rate"]),
                "delay_noise_std": delay_noise_std,
                "b_bias": psy["b_bias"],
                "w_prior": psy["w_prior"],
                "w_evid": psy["w_evid"],
                "psy_r2": psy["r2"],
            }
        )
    return rows


def run_hub_vs_random_experiment(
    model: ConstrainedLeakyRNN,
    variant: str,
    seed: int,
    batch: TrialBatch,
    task_config: EvidencePriorConfig,
    lesion_fracs: tuple[float, ...] = LESION_FRACS,
    n_random_masks: int = 10,
    mask_seed: int = 500_000,
) -> list[dict[str, Any]]:
    """Experiment 4B-1: targeted top-strength hub attacks vs. random neuron ablation."""
    n = model.n_neurons
    w_rec = model.effective_W_rec().detach().cpu().numpy().astype(np.float64)
    hub_order = rank_nodes_by_strength(w_rec)

    intact = run_perturbed_forward(
        model,
        batch.inputs,
        silenced_mask=None,
        noise_std=0.0,
        readout_slice=task_config.readout_slice,
        delay_slice=task_config.delay_slice,
    )
    intact_acc, intact_bce = _eval_logits_metrics(batch, intact["logits"])
    intact_psy = fit_psychometric_weights(batch.priors, batch.evidence_streams, intact["logits"])

    rows: list[dict[str, Any]] = []
    for f_idx, frac in enumerate(lesion_fracs):
        k = int(round(frac * n))
        if k == 0:
            for ltype in ("random", "hub"):
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "lesion_type": ltype,
                        "lesion_frac": float(frac),
                        "k": 0,
                        "n_masks": 1,
                        "test_acc": intact_acc,
                        "test_bce_bits": intact_bce,
                        "delta_bce_bits": 0.0,
                        "mean_rate": float(intact["mean_rate"]),
                        "max_rate": float(intact["max_rate"]),
                        "abs_bias": abs(intact_psy["b_bias"]),
                        "w_prior": intact_psy["w_prior"],
                        "w_evid": intact_psy["w_evid"],
                    }
                )
            continue

        # Hub attack (single deterministic mask).
        hub_mask = _indices_to_mask(hub_order[:k], n)
        hub_res = run_perturbed_forward(
            model,
            batch.inputs,
            silenced_mask=hub_mask,
            noise_std=0.0,
            readout_slice=task_config.readout_slice,
            delay_slice=task_config.delay_slice,
        )
        hub_acc, hub_bce = _eval_logits_metrics(batch, hub_res["logits"])
        hub_psy = fit_psychometric_weights(batch.priors, batch.evidence_streams, hub_res["logits"])
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "lesion_type": "hub",
                "lesion_frac": float(frac),
                "k": k,
                "n_masks": 1,
                "test_acc": hub_acc,
                "test_bce_bits": hub_bce,
                "delta_bce_bits": float(hub_bce - intact_bce),
                "mean_rate": float(hub_res["mean_rate"]),
                "max_rate": float(hub_res["max_rate"]),
                "abs_bias": abs(hub_psy["b_bias"]),
                "w_prior": hub_psy["w_prior"],
                "w_evid": hub_psy["w_evid"],
            }
        )

        # Random ablation (paired across architectures via mask_seed + f_idx).
        rng = np.random.default_rng(mask_seed + f_idx)
        r_accs, r_bces, r_rates, r_maxs, r_bias, r_wp, r_we = [], [], [], [], [], [], []
        for _ in range(n_random_masks):
            idx = rng.choice(n, size=k, replace=False)
            res = run_perturbed_forward(
                model,
                batch.inputs,
                silenced_mask=_indices_to_mask(idx, n),
                noise_std=0.0,
                readout_slice=task_config.readout_slice,
                delay_slice=task_config.delay_slice,
            )
            acc, bce = _eval_logits_metrics(batch, res["logits"])
            psy = fit_psychometric_weights(batch.priors, batch.evidence_streams, res["logits"])
            r_accs.append(acc)
            r_bces.append(bce)
            r_rates.append(float(res["mean_rate"]))
            r_maxs.append(float(res["max_rate"]))
            r_bias.append(abs(psy["b_bias"]))
            r_wp.append(psy["w_prior"])
            r_we.append(psy["w_evid"])

        mean_bce = float(np.mean(r_bces))
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "lesion_type": "random",
                "lesion_frac": float(frac),
                "k": k,
                "n_masks": n_random_masks,
                "test_acc": float(np.mean(r_accs)),
                "test_bce_bits": mean_bce,
                "delta_bce_bits": float(mean_bce - intact_bce),
                "mean_rate": float(np.mean(r_rates)),
                "max_rate": float(np.mean(r_maxs)),
                "abs_bias": float(np.nanmean(r_bias)),
                "w_prior": float(np.nanmean(r_wp)),
                "w_evid": float(np.nanmean(r_we)),
            }
        )
    return rows


def run_ei_lesion_experiment(
    model: ConstrainedLeakyRNN,
    variant: str,
    seed: int,
    batch: TrialBatch,
    task_config: EvidencePriorConfig,
    ks: tuple[int, ...] = EI_LESION_KS,
    n_masks: int = 5,
    mask_seed: int = 600_000,
) -> list[dict[str, Any]]:
    """Experiment 4B-2: selective inhibitory vs. excitatory silencing (E/I collapse)."""
    n = model.n_neurons
    inh_pool = model.grid.inhibitory_indices
    exc_pool = model.grid.excitatory_indices

    intact = run_perturbed_forward(
        model,
        batch.inputs,
        silenced_mask=None,
        noise_std=0.0,
        readout_slice=task_config.readout_slice,
        delay_slice=task_config.delay_slice,
    )
    intact_acc, intact_bce = _eval_logits_metrics(batch, intact["logits"])

    rows: list[dict[str, Any]] = []
    for k_idx, k in enumerate(ks):
        for cell_type, pool in (("inhibitory", inh_pool), ("excitatory", exc_pool)):
            if k == 0:
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "cell_type": cell_type,
                        "k": 0,
                        "n_masks": 1,
                        "test_acc": intact_acc,
                        "test_bce_bits": intact_bce,
                        "delta_bce_bits": 0.0,
                        "mean_rate": float(intact["mean_rate"]),
                        "max_rate": float(intact["max_rate"]),
                    }
                )
                continue

            if k == len(pool):
                masks = [_indices_to_mask(pool, n)]
            else:
                rng = np.random.default_rng(
                    mask_seed + k_idx * 10 + (0 if cell_type == "inhibitory" else 1)
                )
                masks = [
                    _indices_to_mask(rng.choice(pool, size=k, replace=False), n)
                    for _ in range(n_masks)
                ]

            accs, bces, rates, maxs = [], [], [], []
            for m in masks:
                res = run_perturbed_forward(
                    model,
                    batch.inputs,
                    silenced_mask=m,
                    noise_std=0.0,
                    readout_slice=task_config.readout_slice,
                    delay_slice=task_config.delay_slice,
                )
                acc, bce = _eval_logits_metrics(batch, res["logits"])
                accs.append(acc)
                bces.append(bce)
                rates.append(float(res["mean_rate"]))
                maxs.append(float(res["max_rate"]))

            mean_bce = float(np.mean(bces))
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "cell_type": cell_type,
                    "k": int(k),
                    "n_masks": len(masks),
                    "test_acc": float(np.mean(accs)),
                    "test_bce_bits": mean_bce,
                    "delta_bce_bits": float(mean_bce - intact_bce),
                    "mean_rate": float(np.mean(rates)),
                    "max_rate": float(np.mean(maxs)),
                }
            )
    return rows


def run_focal_stroke_experiment(
    model: ConstrainedLeakyRNN,
    variant: str,
    seed: int,
    batch: TrialBatch,
    task_config: EvidencePriorConfig,
    ks: tuple[int, ...] = STROKE_KS,
    n_centers: int = 20,
    mask_seed: int = 700_000,
) -> list[dict[str, Any]]:
    """Experiment 4C: 20 focal 3D sphere lesions vs. 20 matched random scatter masks."""
    n = model.n_neurons
    d_raw = model.grid.distance_matrix
    epicenters = select_focal_epicenters(d_raw, n_centers=n_centers)

    intact = run_perturbed_forward(
        model,
        batch.inputs,
        silenced_mask=None,
        noise_std=0.0,
        readout_slice=task_config.readout_slice,
        delay_slice=task_config.delay_slice,
    )
    _, intact_bce = _eval_logits_metrics(batch, intact["logits"])
    intact_psy = fit_psychometric_weights(batch.priors, batch.evidence_streams, intact["logits"])
    wp0 = intact_psy["w_prior"]
    we0 = intact_psy["w_evid"]

    rows: list[dict[str, Any]] = []
    for k_idx, k in enumerate(ks):
        rng = np.random.default_rng(mask_seed + k_idx)
        for m_id in range(n_centers):
            ep = int(epicenters[m_id])
            focal_idx = select_focal_sphere_indices(d_raw, ep, k)
            scat_idx = rng.choice(n, size=k, replace=False)

            for ltype, idx_arr, ep_val in (
                ("focal", focal_idx, ep),
                ("scattered", scat_idx, -1),
            ):
                res = run_perturbed_forward(
                    model,
                    batch.inputs,
                    silenced_mask=_indices_to_mask(idx_arr, n),
                    noise_std=0.0,
                    readout_slice=task_config.readout_slice,
                    delay_slice=task_config.delay_slice,
                )
                acc, bce = _eval_logits_metrics(batch, res["logits"])
                psy = fit_psychometric_weights(batch.priors, batch.evidence_streams, res["logits"])
                rel_wp = psy["w_prior"] / wp0 if (np.isfinite(wp0) and abs(wp0) > 1e-9) else float("nan")
                rel_we = psy["w_evid"] / we0 if (np.isfinite(we0) and abs(we0) > 1e-9) else float("nan")
                dissoc = (
                    abs(rel_wp - rel_we)
                    if (np.isfinite(rel_wp) and np.isfinite(rel_we))
                    else float("nan")
                )
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "k": int(k),
                        "lesion_type": ltype,
                        "mask_id": int(m_id),
                        "epicenter_idx": int(ep_val),
                        "test_acc": acc,
                        "test_bce_bits": bce,
                        "delta_bce_bits": float(bce - intact_bce),
                        "abs_bias": abs(psy["b_bias"]) if np.isfinite(psy["b_bias"]) else float("nan"),
                        "rel_w_prior": float(rel_wp),
                        "rel_w_evid": float(rel_we),
                        "dissociation_index": float(dissoc),
                        "mean_rate": float(res["mean_rate"]),
                    }
                )
    return rows
