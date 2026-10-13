# Norm-matched control

A control that tests whether the **R2 collapse (.491 → .004)** in Table 8 of the paper is due to
*subspace geometry* or simply to *unadjusted scale*. This is an experiment we added beyond the paper.

## Motivation

The paper reports that replacing the SVD orthogonal frame with a dense Gaussian collapses accuracy
to .004, and uses this as evidence that *"the subspace geometry is load-bearing"*. However, the two
conditions **do not control ‖ΔW‖.** Measured at |v|=1:

| | mean ‖ΔW‖_F |
|---|---:|
| Orthogonal frame (U S Vᵀ, rank 2) | **5.10** |
| dense Gaussian (M P) | **72,790** |

The difference is **about 14,000 times**. R2 may therefore apply a "14,000 times larger
perturbation" rather than a "different geometry". This confound must be removed for the paper's
claim to hold.

## Three modes

Only the `v → ΔW` map changes; the search protocol (N random v, σ grid, top-K majority vote) is the
same as in the main method.

| Mode | ΔW | What it controls |
|---|---|---|
| `none` | α = 1, dense Gaussian as is | Reproduces the original R2 (baseline) |
| `global` | One global scalar α matches only the **mean** ‖ΔW‖ | Global magnitude. Per-layer magnitude dependence remains |
| `per_module` | Matches ‖ΔW_m‖ of each module to the orthogonal frame value | Also removes magnitude dependence |

## Results (probe, preliminary)

⚠️ **N=20 · train 50 · test 150 · single seed.** Not the main run; for checking direction only.

base train = .600 / base test = .420

| Mode | α | δ(0) | best train | best ensemble |
|---|---:|---:|---:|---:|
| `none` | 1.0 | **0.000** | **0.020** | **0.000** |
| `global` | 7.0e-5 | 0.400 | 0.660 | 0.427 |
| `per_module` | ~1.4e-3 | 0.400 | 0.660 | 0.460 |

Mean train accuracy by σ:

| σ | none | global | per_module |
|---:|---:|---:|---:|
| 0.01 | 0.000 | 0.590 | 0.625 |
| 0.05 | 0.005 | **0.635** | 0.575 |
| 0.1 | 0.005 | 0.600 | 0.615 |
| 0.5 | 0.000 | 0.335 | 0.095 |
| 1.0 | 0.000 | 0.160 | 0.000 |

## Interpretation

1. **The collapse is a scale artifact.** Multiplying by **a single** global scalar recovers δ(0)
   from 0.000 to 0.400 and best train from 0.020 to 0.660 (above base 0.600).
   The paper's argument that *"subspace geometry is essential"* does not survive this control.

2. **Removing magnitude dependence adds almost nothing.** `global` and `per_module` are identical
   in δ(0) and best train (0.400 / 0.660). Only the ensemble differs (.427 vs .460), which is
   within noise at N=20.

3. **The width of the σ window does differ.** The normalized dense Gaussian also breaks down at
   σ ≥ 0.5 (per_module reaches 0.000 at σ=1.0), while the subspace orthogonal frame remains usable
   up to σ=1.0.
   The weaker claim that can be kept is roughly *"the orthogonal frame widens the usable σ window"*,
   not *"it does not work unless orthogonal"*. **This comparison is not confirmed by the main run.**

## Reproduction

```bash
docker exec -e HF_HOME=/workspace/.hf_cache -e VLLM_SWAP_SPACE_GB=0 -e PYTHONPATH=/workspace \
  subspace bash -lc 'cd /workspace && python3 ablation/norm_matched_control/run_norm_matched.py \
    --mode per_module --train_samples 200 --population_size 1000 \
    --num_engines 2 --gpu_memory 0.40 --seed 42 \
    --output_dir results/ablation/norm_matched_control/per_module_seed42'
```

Raw output: `results/ablation/norm_matched_control/_probe_{none,global,per_module}/` (gitignored; the `_` prefix marks auxiliary outputs).

## Status

**Main run completed** (N=1000, train 200, test 1319, 3 seeds, K=40).

| Arm | Definition | Acc (3 seeds) |
|---|---|---|
| none | R2 reproduction (no normalization) | .002 (collapse reproduced, seed42) |
| global | v·(M@P)·α (global scalar) | .4872 ± .0050 |
| per_module | per-module α | .4880 ± .0076 |
| m_only | α·v·M (P removed, `--map_type m`) | .4880 ± .0036 |

All are tied with the orthogonal frame (.4905 ± .0046). Once the magnitude is matched, performance
is the same without SVD (new Table 8).

Additional analysis (no GPU): comparing σ-wise collapse curves from the saved all_scores shows that
direction independence holds within a suitable σ window. At extreme σ (0.5+), even with per-module
norms matched, orthogonal reaches .003 vs random .150, so **SVD directions are more destructive at
the same magnitude** (because they are the top-r high-gain directions). The claim that reachable
performance is tied still holds.

## Implementation notes

`src/` is not modified; it is extended only through inheritance
(`nm_engine.NMWorker` ← `NormMatchedWorkerExtension` + `src.vllm_worker_extn.TinyLoRAWorkerExtension`).
This follows the same pattern as `ablation/zeroth_order_baselines/mezo_worker_extn.py`.
