# Subspace vs TinyLoRA: Direct Comparison

Analyzed: 2026-07-20 ·
Related: [cost measurement](../adaptation_and_inference_cost/README.md)

> **Completed without rerunning on GPU.** The raw outputs of the paper runs already store K=1 accuracy
> (`src/run_vllm.py:576` builds the ensemble K list as `[1] + [N*r ...]`, so every
> standard run computes K=1). 179 entries (36 cells × 5 configs) were re-aggregated.

## Question

> *"TinyLoRA is already cheap for both training and inference. Subspace has to ensemble
> several models at test time, so it **does not seem worth it.**"*

Table 4 of the paper reports only the K=100 value (.491) and **does not report K=1**, so it cannot answer this question.
K=1 has the same inference cost as TinyLoRA (1×), so this value is the core of the question.

## Summary

**The concern is largely valid.** Subspace generally needs the ensemble.

| Metric | Value |
|---|---|
| Cells where K=1 is **below** base | **13 / 36** |
| Median of K=1 − base | **+1.0 %p** |
| Median ensemble gain (best-K − K=1) | **+5.0 %p** |
| Cells where K=1 is already best | 6 / 36 |

**A single perturbation (K=1) is worse than doing nothing (base) in 13 of 36 cells.**
The median gain over base is only +1.0%p. The **ensemble is the core of the method, not an add-on**,
and the performance of Subspace comes almost entirely from the ensemble.

The honest position is therefore not *"it works without the ensemble"* but
**"the ensemble is the method, and its cost (K× inference) and gain (median +5.0%p) are as follows."**
The exact cost numbers are in the [cost measurement](../adaptation_and_inference_cost/README.md)
(K=10 means 10× inference, 13.05 s → 130.5 s for 500 test questions).

## The Ensemble Gain Varies Widely Across Tasks

| Task group | Ensemble gain | Interpretation |
|---|---|---|
| **Countdown** | +5.3 to **+44.0 %p** | K=1 is close to useless (0.007 to 0.267). The ensemble is **required** |
| **math500 / olympiadbench** | +5.3 to +24.0 %p | Large |
| **gsm8k** | +3.7 to +8.4 %p | Moderate |
| **mbpp** (code) | +1.3 to +7.6 %p | Small |
| **rocstories / uspto50k** (classification-like) | **+0.0 to +2.4 %p** | K=1 is often best |

The wider and more exploratory the answer space, the more the ensemble pays off. In classification-like
tasks with a narrow answer space, majority voting has little to add. **Whether K>1 is needed depends on the task**,
and this is the most accurate answer to the question.

Full 36-cell table: [`k1_vs_ensemble.md`](k1_vs_ensemble.md)

## GRPO in Table 4 Did Not "Fail" but Barely Trained

The raw GRPO outputs were checked in `~/grpo/` (`scaleup_G8_kl0.001_25ep_seed{42,1,2}`, which matches the
paper's Table 17 setting: 25 epochs, G=8, kl 0.001, lr 2e-4).

> **Correction**: an earlier version of this document said "GRPO (.433) equals base (0.4337), so GRPO gave
> no improvement." **This was wrong.** GRPO was evaluated with HF/fp32, while Subspace and FW were
> evaluated with vLLM/bf16, so **the base itself differs** (0.4215 vs 0.4337). The impression came from
> comparing numbers from different environments.

### Improvement of Each Method over Its Own Base

| Method | Eval environment | base | Result | Δ |
|---|---|---:|---:|---:|
| GRPO 25ep, seed 42 (**paper Table 4**) | HF/fp32 | 0.4215 | **0.4329** | **+1.14 %p** |
| GRPO 25ep, 3-seed mean | HF/fp32 | 0.4215 | 0.4258 ± 0.0065 | +0.43 %p |
| GRPO 3ep, 3-seed mean | HF/fp32 | 0.4215 | 0.4273 ± 0.0018 | +0.58 %p |
| Subspace tiny K=1 | vLLM/bf16 | 0.4337 | 0.4670 | **+3.3 %p** |
| Subspace tiny K=100 | vLLM/bf16 | 0.4337 | 0.4905 | **+5.7 %p** |

**The conclusion does not change; it becomes cleaner.** Relative to its own base, GRPO gains
+0.4 to 1.1%p, while Subspace gains +3.3%p even at K=1. The paper's claim ("in very low-dimensional subspaces,
random search beats gradient methods") holds.

### Evidence That Training Stalled

The **reward curve is flat** over 25 epochs:

| seed | reward, first 3 epochs | reward, last 3 epochs | final acc |
|---|---|---|---:|
| 42 | 0.355, 0.339, 0.343 | 0.349, 0.332, 0.351 | 0.4329 |
| 1 | 0.340, 0.346, 0.331 | 0.347, 0.339, 0.349 | 0.4246 |
| 2 | 0.346, 0.347, 0.328 | 0.351, 0.341, 0.362 | 0.4200 |

There is no trend. Moreover, **25 epochs (0.4258) has a lower mean than 3 epochs (0.4273)**, so 8× more
training did not help. This indicates that the gradient signal barely works in a 12-dimensional space,
which is concrete support for the paper's argument.

### Two Issues with Table 4

1. **Only the best seed is reported.** The paper's .433 is seed 42, the highest of 3 seeds.
   The 3-seed mean is 0.4258, 0.7%p below seed 42, and **seed 2 is below base** (−0.15%p).
   This is exactly the single-seed, no-variance issue.
2. **Numbers from different evaluation environments sit side by side.** The base gap between GRPO (HF/fp32) and
   Subspace (vLLM/bf16) is 1.2%p, which is **larger than GRPO's entire improvement (+1.1%p).** When absolute accuracy
   is compared directly, the environment difference swamps the result.

**Recommendation**: present Table 4 as **each method's Δ over its own base** instead of absolute accuracy,
and report GRPO as a 3-seed mean±std. This resolves both issues at once and the claim stays the same.
The raw data already exist, so **no extra runs are needed.**

## Remaining Gap

The question has two parts, and only one is answered.

| Question | Status |
|---|---|
| ① "Isn't the K>1 ensemble a loss?" | **Answered**: 36-cell K=1/best-K comparison. Task-dependent, with cost and gain given as numbers |
| ② "No comprehensive experiment showing Subspace is on par with TinyLoRA" | **Still open**: TinyLoRA (GRPO) exists for **only one cell, 0.5B/GSM8K** |

Filling ② requires running GRPO on other cells, which takes tens of hours per cell
(about 28 hours for 0.5B/GSM8K at 25 epochs, estimated from the [cost measurement](../adaptation_and_inference_cost/README.md)).
Before that, **fixing how the existing cell is reported** (Δ over its own base + 3-seed mean±std)
is an improvement at zero cost.

## Reproduction

```bash
python3 ablation/subspace_vs_tinylora/analyze_k1.py \
  --results_root /home/user/tinylora_with_neuralThicket/results \
  --out ablation/subspace_vs_tinylora/k1_vs_ensemble.md
```

The raw output directory is accessed **read-only** (not copied into this repo, 8.1GB).
The raw GRPO outputs are in `~/grpo/tinylora_with_neuralThicket/results/grpo_baseline/`.

## Conventions (Same as the Cost Measurement)

- All numbers are from the paper runs (N=1000, seed 42, 5 configs). **Single seed**, so there is no variance,
  and the single-seed caveat applies to this analysis as well.
- The core `src/` is unmodified.
