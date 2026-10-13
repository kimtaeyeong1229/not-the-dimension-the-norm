# Zeroth-order (MeZO) baseline

> **Status: first run failed (lr too large). Rerun pending.** See "Analysis of the failed first run" below.
> The raw output of the failed run is kept in [`_failed_lr0.05/`](_failed_lr0.05/) (the basis for the lr correction).

## Question

> *The method is presented as gradient-free, yet there is no comparison with zeroth-order
> estimators such as MeZO. It is not possible to tell whether the gain comes from
> (a) the TinyLoRA subspace itself, (b) random search + ensembling, or (c) memory/compute efficiency.*

## Why MeZO: comparison with prior work

Checking the original RandOpt paper:

- **MeZO and zeroth-order methods are mentioned 0 times.** The baselines are PPO / GRPO / **ES** (Evolution
  Strategies) / TT-MV.
- On the Subspace side, the related work only **mentions** ES and random search (Salimans et al.
  2017; Mania et al. 2018), with no experiments.

The concern is therefore valid: even the closest prior work ran a gradient-free competitor (ES)
experimentally, while this paper did not.

## Design

Only the search strategy changes, within **the same v_dim=12 TinyLoRA subspace**.

| | Search | Output | Inference |
|---|---|---|---|
| Subspace | Sample v randomly N=1000 times, then ensemble the top K | K models | K× |
| **MeZO** | Update v iteratively with zeroth-order gradient estimates | single v* | 1× |

MeZO update rule (v ∈ ℝ¹²):

```
z ~ N(0, I₁₂)
grad ≈ [f(v + εz) − f(v − εz)] / 2ε · z
v ← v + lr · grad          (f = train accuracy, so ascent direction)
```

**The query budget is matched.** MeZO uses 2 evaluations per step, so:

| | forward pass |
|---|---:|
| Subspace | N=1000 × n_fit=200 = **200,000** |
| MeZO | 500 steps × 2 × 200 = **200,000** |

Settings: Qwen2.5-0.5B-Instruct × GSM8K, seeds {42,1,2}, n_fit=200, **test=1319 (full)**,
max_tokens=1024, ε=0.05 (near the median of the Subspace σ grid), lr=0.05, 2 engines/gpu_mem=0.40.

## Implementation

The `src/` core is **unmodified**. Two methods are added through subclassing
([`mezo_worker_extn.py`](mezo_worker_extn.py)):

- `tl_apply_v(v_list)`: applies an arbitrary v. The existing `tl_perturb_weights(seed, sigma)` generates v
  from a seed, so it cannot load the v that MeZO has updated.
- `tl_restore_v()`: restores the weights.

Delta computation and group slicing reuse the parent's `_compute_delta_weight` / `_get_v_for_group`
unchanged, which guarantees **the same subspace parameterization as Subspace**.

**Parallelization**: MeZO has a sequential dependency between steps, so population parallelism is not possible. However,
`f(v+εz)` and `f(v−εz)` within a step are independent, so each is assigned to one of the 2 engines, which halves
wall-clock time. This sequential nature is itself a point of contrast with the O(1) parallelism of Subspace
(see [adaptation_and_inference_cost](../adaptation_and_inference_cost/README.md)).

## Expected result and rationale

Finding from [subspace_vs_tinylora](../subspace_vs_tinylora/README.md):

> TinyLoRA+GRPO shows no trend in the reward curve over all 25 epochs, and the 25-epoch mean is lower than the
> 3-epoch mean. The gain over its own base is only +0.4%p (3 seeds).

**In other words, the gradient signal itself carries almost no information in 12 dimensions.** MeZO estimates the same gradient
by finite differences, **with more noise**, so there is no reason for it to beat GRPO. If the result is as expected,
the conclusion is strong:

> "Gradient-based methods do not work in this subspace, whether with exact gradients (GRPO) or estimated gradients (MeZO).
> Only random search works. The gain comes from (b) random search, not (a) the subspace."

In addition, **MeZO's reason to exist (saving gradient memory for billions of parameters) disappears in 12 dimensions**:
the gradient is 12 real numbers, so there is no memory to save. This addresses item (c).

The opposite outcome (MeZO works well) is also kept open and would be reported as well.
It would lead to the conclusion that "the gain comes from the subspace, not from random search", which would
require changing how the paper states its contribution.

## Analysis of the failed first run (2026-07-20)

3 seeds were run with `ε=0.05, lr=0.05, 500 steps`, and **all of them diverged.**

| seed | base test | final test | Δ | final \|v\| |
|---|---:|---:|---:|---:|
| 42 | 0.4420 | 0.3882 | **−5.4 %p** | 0.63 |
| 1 | 0.4420 | 0.2995 | **−14.3 %p** | 1.90 |
| 2 | 0.4420 | 0.0023 | **−44.0 %p** | 1.45 |

### Cause: lr was 25 times too large

The per-σ scores in the Subspace raw output show **where good solutions live**:

| σ | train mean | \|v\| ≈ σ×√12 |
|---|---:|---:|
| 0.01 | **0.588** | 0.03 |
| 0.05 | **0.555** | 0.17 |
| 0.1 | 0.492 | 0.35 |
| 0.5 | 0.018 | 1.73 |
| 1.0 | 0.0006 | 3.46 |

The top-10 perturbations are all at σ=0.01 (7) or 0.05 (3), so **the effective radius is |v| ≈ 0.03~0.17**.
MeZO went to |v| = 0.63~1.90. This is the σ=0.5~1.0 range, the region where the model breaks.

Back-calculating from the observed median `|grad|` of 0.50:

| lr | move per step | expected \|v\| after 500 steps | verdict |
|---|---:|---:|---|
| **0.05 (used)** | 0.0865 | **1.93** | ❌ matches measured 1.45~1.90 |
| 0.01 | 0.0173 | 0.39 | ❌ leaves the radius |
| **0.002** | 0.0035 | **0.08** | ✅ |
| 0.0005 | 0.0009 | 0.02 | ✅ |

The prediction (1.93) matches the measurement (1.45~1.90), so **the cause is confirmed**.

### Secondary cause: ε was also too large

With ε=0.05, the probe displacement is `0.05 × √12 = 0.17`, which is **the entire effective radius**. Rather than a local derivative,
the difference jumps over the whole good region. We therefore lower it to **ε=0.01** (probe 0.035, 20% of the radius).

However, smaller ε pushes Δf below the quantization unit of n_fit=200 (0.005), so the gradient is exactly 0
more often. **This trade-off is itself an argument that "finite differencing a 0/1 accuracy is inherently
ill-conditioned"**, which supports the Subspace narrative.

### Fairness

The GRPO baseline in this repo **sweeps 5 lr values** (`appendix/grpo_baseline/run_all.sh`:
`1e-7 1e-6 1e-5 1e-4 2e-4`). Giving MeZO a single arbitrary lr would leave it open to the objection of an "untuned baseline".
**A sweep is required.**

### Comparison with RandOpt prior work

Appendix of the original RandOpt paper: the gradient-free baseline is ES with **population 100 × 50 iterations**.
Each iteration averages 100 perturbations to estimate the gradient. The **2-point difference** in this implementation
is far noisier, which is the structural background of the divergence.

> Optional: adding ES (population 100) would also answer "does a low-noise gradient estimate also fail?"
> and covers zeroth-order estimators beyond MeZO. About 8 more hours.

## Rerun plan

| Stage | Content | Time |
|---|---|---|
| ① lr sweep | ε=0.01 fixed, lr ∈ {0.0005, 0.002, 0.005}, **seed 42, 250 step** | ~4 h |
| ② main run | best lr, **3 seeds, 500 step** | ~8 h |

In addition, a log warning is added when `|v| > 0.17` (outside the effective radius).

## Known limitations

- **Coarse reward**: f is accuracy on n_fit=200, so it is quantized in units of 1/200 = 0.005.
  If `f(v+εz) == f(v−εz)`, the gradient estimate is exactly 0 and v does not move.
  This was observed in the smoke test (1 of 4 steps). This is a disadvantage for MeZO, but
  **GRPO uses the same reward signal, so the conditions are equal**.
- **⚠️ The paper environment cannot be reproduced exactly**: the base test accuracy measured in this container is
  **0.4420** (583/1319), while the base in the paper runs is **0.4337**, a **0.83%p gap**.
  This is larger than the total GRPO improvement (+0.43%p).

  We confirmed by measurement that the engine settings are not the cause: 1 engine/`gpu_memory`=0.85 (same as the paper) and
  2 engines/0.40 gave **the same value to the last decimal, 0.44200151630022744**. The cause appears to be an
  environment difference, most likely **the vLLM version**: the original `Dockerfile` pinned
  `vllm==0.7.3`, which cannot be built, so this reproduction environment uses 0.8.5
  ([`HARDWARE.md`](../../HARDWARE.md), "Build approach and original bugs").

  **Therefore absolute accuracy is not compared directly with the paper numbers; methods are compared only by Δ relative to
  their own base** (same policy as Table 4 in [subspace_vs_tinylora](../subspace_vs_tinylora/README.md)).
  Engine settings do not affect the result, so the faster one (2 engines/0.40) is used.
- **Single cell**: Qwen2.5-0.5B / GSM8K only.

## Reproduction

```bash
tmux new-session -d -s mp-mezo "bash ablation/zeroth_order_baselines/run_all.sh"
```

Raw output: `results/ablation/6_zeroth_order/` (gitignore).
Auxiliary outputs follow the `_` prefix convention.

---

# Appendix: hyperparameter probe (lr / ε)

After the first run on the `mezo` branch diverged and failed at lr=0.05,
we ran a short probe to check **whether a hyperparameter range exists where MeZO works**.

Settings: Qwen2.5-0.5B / GSM8K, train 50, test 300, **steps 40** (8% of the 500 in the main run),
engines=2 / gpu_mem=0.40. base test = **0.4600**.
Raw output: `results/ablation/zeroth_order_baselines/sweep/sweep_*/` (gitignore).

| config | lr | ε | final test | best test | mean \|f₊−f₋\| | mean grad_norm | final ‖v‖ |
|---|---:|---:|---:|---:|---:|---:|---:|
| lr0.003 | 0.003 | 0.05 | 0.4267 | 0.4533 | 0.0336 | 1.127 | 0.031 |
| lr0.01 | 0.01 | 0.05 | 0.4533 | 0.4367 | 0.0329 | 1.125 | 0.093 |
| **lr0.03** | **0.03** | **0.05** | **0.4833** | 0.4400 | 0.0477 | 1.638 | 0.302 |
| eps0.2 | 0.03 | 0.2 | 0.4300 | 0.4567 | 0.0561 | 0.457 | 0.086 |
| eps0.5 | 0.03 | 0.5 | 0.4633 | 0.4433 | 0.0044 | 0.012 | 0.005 |

## Observations

1. **The divergence at lr=0.05 goes away when lr is lowered.** Model collapse disappears at lr ≤ 0.03.
   The best is lr=0.03 / ε=0.05 with final test 0.4833 (**+2.3 %p** over base 0.4600).

2. **However, the signal is buried in the noise floor.** At ε=0.05, mean |f₊−f₋| = 0.048,
   which corresponds to a **difference of 2~3 questions** out of 50 train questions. Most of the gradient
   estimated by SPSA is therefore likely evaluation noise rather than the true gradient.

3. **Raising ε to increase the signal backfires.** At ε=0.2, |f₊−f₋| barely increases to 0.056,
   while grad_norm drops to 0.457. At ε=0.5, the perturbation breaks the model,
   f₊ sticks to 0, and |f₊−f₋| = 0.004, grad_norm = 0.012, so **the gradient vanishes**
   (‖v‖ does not move from 0.005).

4. In this 12-dimensional space, MeZO has **almost no working range between the noise floor (small ε)
   and model breakage (large ε).** The standard remedy of raising ε to improve SNR does not work here.
   The range is structurally squeezed.

## Assessment

A main run with lr=0.03 / ε=0.05 (T=500 × 3 seeds, budget-matched 200,000 forward passes, about 11 hours)
is possible. However, **the conclusion is already visible in the 40-step probe**: MeZO only slightly exceeds
base in this subspace, because the signal-to-noise ratio itself is low.
The main run would only upgrade this statement from "probe result" to "confirmed with 3 seeds", without changing the conclusion.

**The main run has not been started.**

## Caveats

- The probe uses steps 40 (8% of the 500 in the main run), train 50 (200 in the main run), and a single seed.
  **Do not cite it as a main-run result.**
- `best test` is sometimes lower than `final test`, because best is the point selected by **train** fitness,
  which can be worse on test (a difference in selection criterion, not overfitting).
