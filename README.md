# `spatial-dale-rnns`

How do **3D spatial wiring costs** (`seRNN`, Achterberg et al. 2023) and **Dale's law (80% excitatory / 20% inhibitory)** jointly shape recurrent neural networks solving a **2AFC noisy evidence-integration task with shifting cued prior beliefs**? This repository benchmarks 5 matched architectures against an **exact analytical Bayesian Ideal Observer** across task optimality, graph topology, 3D functional topography, zero-shot OOD uncertainty, perturbation/lesion robustness, and representational vs. dynamical similarity.

---

## 5-Architecture Factorial Design

All networks are continuous-time leaky ReLU RNNs (`N = 80` neurons on a `5 × 4 × 4` 3D lattice, `α = 0.2`, zero self-connections, trained 600 steps with cosine LR `4e-3 → 2e-4`, `seed ∈ {0, 1, 2, 3, 4}` → **25 canonical checkpoints**).

| Model | 3D Wiring Penalty (`D_norm`) | Dale's Law (64 E / 16 I) | Canonical `λ` | Role |
| :--- | :---: | :---: | ---: | :--- |
| **`DenseRNN`** | None | No | `0.0` | Unconstrained capacity baseline |
| **`L1RNN`** | Uniform `L1` | No | `2.6` | Sparsity-matched non-spatial control |
| **`DaleRNN`** | None | Yes | `0.0` | Pure E/I sign constraint control |
| **`seRNN`** | `|W| · D_norm` | No | `3.0` | Pure 3D spatial wiring control |
| **`seDaleRNN`** | `|W| · D_norm` | Yes | `1.5` | Full biological-constraint model |

---

## Headline Quantitative Findings (`mean ± SEM`, 5 Seeds)

| Model | Gap to Bayes (bits) | Sparsity | `wD_all` (`E→E` / `I→E`) | `Q` (15%) | `σ` (15%) | OOD `delay=50` (bits) | `I(16)` Rate (`ΔBCE`) | `Hub20%` Fragility | DMD `\|λ₁\|` | Bayes `R²` (Delay) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DenseRNN`** | `0.002±0.000` | `0.8±0.0%` | `1.003` (`1.005` / `1.000`) | `0.162±0.001` | `1.006±0.008` | `0.738±0.270` | `0.09` (`0.162`) | `1.16×` | `0.994±0.002` | `0.988±0.001` |
| **`L1RNN`** | `0.003±0.000` | `80.3±0.8%` | `1.008` (`1.010` / `0.998`) | `0.156±0.004` | `1.028±0.004` | `0.127±0.074` | `0.11` (`0.171`) | `2.33×` | `0.996±0.006` | `0.981±0.001` |
| **`DaleRNN`** | `0.002±0.000` | `11.2±1.4%` | `1.004` (`1.000` / `1.002`) | `0.147±0.006` | `0.987±0.009` | `0.175±0.091` | **`25.40`** (**`77.80`**) | **`407.49×`** | `0.985±0.007` | `0.987±0.002` |
| **`seRNN`** | `0.003±0.000` | `80.6±0.9%` | `0.855` (`0.857` / `0.839`) | `0.171±0.004` | `1.047±0.008` | `0.093±0.056` | `0.11` (`0.175`) | `2.28×` | `0.996±0.007` | `0.981±0.001` |
| **`seDaleRNN`** | `0.003±0.000` | `74.9±2.0%` | `0.896` (**`0.861` / `0.913`**) | **`0.208±0.011`** | **`1.058±0.020`** | `0.107±0.040` | **`0.55`** (**`1.87`**) | **`1.94×`** | `0.988±0.004` | `0.980±0.001` |

*Key cross-model statistics:*
- **46× seizure containment & 42× loss-explosion reduction:** Adding 3D wiring to Dale's law (`seDaleRNN` vs. `DaleRNN`) drops inhibitory-knockout firing rate from `25.40` to `0.55` and `ΔBCE` from `+77.80` to `+1.87` bits.
- **Static CKA vs. Dynamical DSA dissociation:** Across the 300 unique model pairs on identical autonomous delay trajectories (`t = 20..39`), `Spearman(1 − CKA, DSA) = +0.216` (`p = 1.67e-04`), while `DSA` tracks the exact Hungarian eigenvalue spectrum distance (`Spearman = +0.594`, `p = 5.73e-30`) and lifts silhouette separability from `-0.110` (`1 − CKA`) to `+0.024` (`DSA`).
- **Mechanism of delay retention:** Deviation of autonomous Hankel-DMD leading eigenvalue `|λ₁ − 1.0|` significantly predicts zero-shot 50-step memory collapse across all 25 models (`Spearman = +0.609`, `p = 1.23e-03`).

---

## Visual Abstract

### 1. Brain-Like Graph Topology & Local E→E / Broad I→E Synergy
![Brain-like graph topology across 5-seed ensemble](results/figures/m2_brainlike_topology.png)
3D wiring and Dale's law synergistically raise modularity (`Q = 0.208`, **+33%** over sparsity-matched `L1RNN`) and small-worldness (`σ = 1.058`). Unlike `seRNN`, `seDaleRNN` spontaneously develops shorter `E→E` (`0.861`) than `I→E` (`0.913`) projections.

### 2. Zero-Shot Out-of-Distribution Uncertainty & 10× Delay Stability
![Zero-shot OOD uncertainty generalization](results/figures/m3_ood_uncertainty.png)
Extending the silent delay window from 5 to 50 steps collapses `DenseRNN` to `+0.738 bits` (`Cos = 0.793`), whereas sparse/wired networks maintain compact low-dimensional attractors (`PR_delay`: `1.33` vs. `1.62`; `seDaleRNN` `+0.107 bits`, `Cos = 0.928`).

### 3. Internal Noise Redundancy, Hub Fragility & In-Silico Seizure Containment
![Internal noise robustness, hub fragility, and E/I collapse](results/figures/m4_noise_and_hub_vulnerability.png)
In `DaleRNN`, the top 20% strength hubs are the 16 inhibitory interneurons; silencing them unleashes catastrophic runaway excitation (`mean_rate = 25.40`, `ΔBCE = +77.80 bits`, `407×` random ablation). 3D spatial wiring (`seDaleRNN`) physically quarantines excitation (`mean_rate = 0.55`, `Hub20%` fragility `1.94×`).

### 4. Static Linear CKA vs. Dynamical DSA & Normative Bayes Alignment
![Linear CKA vs. DSA and running Bayes log-odds alignment](results/figures/m5_cka_vs_dsa.png)
All 5 architectures converge to nearly identical static representations (`1 − CKA ∈ [0.02, 0.07]`) linearly encoding exact running Bayesian log-posterior-odds (`R² = 0.974–1.000`), while orthogonal-Procrustes `DSA` over `O(10)` exposes stronger dynamical divergence linked to autonomous attractor stability (`|λ₁|`).

**Companion diagnostic figures:**
- Milestone 1 psychometric & learning sanity check: [m1_psychometric_sanity.png](results/figures/m1_psychometric_sanity.png)
- Milestone 2 wiring-strength Pareto sweep: [m2_wiring_pareto_sweep.png](results/figures/m2_wiring_pareto_sweep.png)
- Milestone 3 3D functional topography & E/I tuning: [m3_functional_topography.png](results/figures/m3_functional_topography.png)
- Milestone 4 3D focal stroke vs. random scatter: [m4_focal_stroke_lesions.png](results/figures/m4_focal_stroke_lesions.png)

---

## Methodological Rigor & Honest Boundary Conditions

- **Distance-balanced E/I lattice:** Pure farthest-point sampling concentrates inhibitory neurons on outer box corners (`mean_d_I = 1.044` vs. `mean_d_E = 0.989`), inflating baseline E/I wiring distance. `_select_stratified_inhibitory_indices` uses distance-balanced FPS (`mean_d_I = 1.001` vs. `mean_d_E = 1.000`), eliminating that geometric confound.
- **Exact Bayes floor & lossless opponent encoding:** Sensory evidence `s_t` is cast to `float32` before non-negative opponent splitting (`u0 − u1 == s_t` identically) and benchmarked against the exact analytical `logsumexp` marginal posterior.
- **Sub-threshold 3D functional clustering (honest negative/partial result):** Without spatially anchored input/output faces on the compact `5 × 4 × 4` lattice, mean Moran's `I` z-scores stay below `1.96` across seeds (only `seDaleRNN` turns directionally positive on `Prior +0.54`, `Choice +0.31`, and `|Choice| +0.92`, with seed 4 reaching `z = +2.89`, `p < 0.01`).
- **Focal vs. scattered lesions:** `seDaleRNN` produces the largest location heterogeneity (`Focal Std = 0.114`) and hemispatial choice bias (`|Bias| = 0.578`), while mean focal damage stays slightly below matched random scatter (`0.210` vs. `0.220` at `k = 16`) because a local sphere spares distant compensatory units.
- **Intercept-corrected Hankel DMD:** Separate centering of `X_t` and `X_{t+1}` removes spurious constant-shift `|λ| = 1.0` modes in delay embeddings while preserving genuine trial-varying line-attractor eigenvalues.
- **Decoupled PyTorch-free visualization:** Every `plot_milestone{2,3,4,5}.py` reads strictly from cached `results/data/` artifacts and is subprocess-verified never to import `torch`.

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/PrsAs/spatial-dale-rnns.git
cd spatial-dale-rnns
pip install -e .
pytest -v  # 27 unit tests covering Milestones 1–5
```

Reproduce each stage from scratch (uses `torch.set_num_threads(1)` and explicit deterministic seeds throughout):

```bash
# Milestone 1: single-seed sanity benchmark vs. exact Bayes observer
python -m src.experiments.run_milestone1

# Milestone 2: Pareto lambda sweep + 25 canonical checkpoints + graph topology
python -m src.experiments.run_milestone2 --stage sweep --workers 3
python -m src.experiments.run_milestone2 --stage ensemble --lambda-l1 2.6 --lambda-se 3.0 --lambda-se-dale 1.5 --workers 3
python -m src.experiments.plot_milestone2

# Milestones 3–5 (reuse the 25 frozen checkpoints under results/models/)
python -m src.experiments.run_milestone3 && python -m src.experiments.plot_milestone3
python -m src.experiments.run_milestone4 && python -m src.experiments.plot_milestone4
python -m src.experiments.run_milestone5 && python -m src.experiments.plot_milestone5
```

### Repository Map

```text
src/
  tasks/        # evidence_prior.py, bayes_observer.py
  models/       # spatial_grid.py, constrained_rnn.py, trainer.py
  analysis/     # topology.py, functional.py, ood.py, perturbations.py, similarity.py
  experiments/  # run_milestone{1..5}.py, plot_milestone{2..5}.py
tests/          # test_milestone{1..5}.py (27 tests)
results/
  data/         # Cached CSV/NPZ metrics for all milestones
  figures/      # 8 publication-grade figures
  models/       # 25 canonical .pt checkpoints (gitignored)
```

---

## References

- Achterberg, J., Akarca, D., Strouse, D. J., Duncan, J., & Astle, D. E. (2023). Spatially embedded recurrent neural networks reveal widespread links between structural and functional neuroscience findings. *Nature Machine Intelligence*, 5, 1369–1381.
- Song, H. F., Yang, G. R., & Wang, X.-J. (2016). Training excitatory-inhibitory recurrent neural networks for cognitive tasks: A simple and flexible framework. *PLoS Computational Biology*, 12(2), e1004792.
- Wang, X.-J. (2002). Probabilistic decision making by slow reverberation in cortical circuits. *Neuron*, 36(5), 955–968.
- Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of neural network representations revisited. *ICML*.
- Ostrow, M., Eisen, A., Kozachkov, L., & Fiete, I. (2023). Beyond geometry: Comparing the temporal structure of computation in neural circuits with dynamical similarity analysis. *NeurIPS*.

## License

Released under the [MIT License](LICENSE).
