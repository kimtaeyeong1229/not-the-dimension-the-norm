# Measured efficiency cost

Measured: 2026-07-19 · Branch: `exp2-cost`

## Summary

1. **A search dimension 7.6 orders of magnitude smaller does not reduce adaptation cost.** Subspace 11.61 s/step,
   Full-Weight RandOpt 11.35 s/step: a 2.2% difference, within the across-seed standard deviation (±0.56).
   Step cost is dominated by N×n_fit forward passes, which are the same regardless of the subspace
   the perturbations are drawn from.
2. **SVD initialization is negligible.** 5.03 ± 0.03 s (96 layers, once) = **0.043%** of the N=1000 search
   time.
3. **Ensemble inference is a real cost.** It increases linearly with K, and again there is no difference
   between methods (Subspace 13.05 s/model, FW 13.24 s/model). With K=10, inference becomes 10 times as expensive.
4. **Adaptation is 3.8~11.5 times slower than gradient training (TinyLoRA+GRPO).** Subspace N=1000 takes
   11,610 s, while GRPO takes 1,010 s (1 epoch, measured) / 3,031 s (converted to the paper's 3 epochs).
   In exchange, peak memory is 37% lower (3.63 vs 5.77 GiB) and there is no sequential dependency (O(1) vs O(T)).

The efficiency claim for Subspace should therefore be rescoped to **search-space reduction, not wall-clock savings**.
On a single GPU it is **slower** than gradient training. The real advantages are
memory and O(1) parallelism (which turns into a wall-clock advantage only with enough parallel resources),
and the price is K-times inference.

## Measurement environment

| | |
|---|---|
| Hardware | RTX 4070 Ti SUPER 16GB × 1, Ryzen 5 7500F, RAM 31GiB ([`HARDWARE.md`](../../HARDWARE.md), "Machine B") |
| Container | `vllm/vllm-openai:v0.8.5` base, torch 2.6.0+cu124, vllm 0.8.5 |
| Cell | Qwen2.5-0.5B-Instruct × GSM8K, **seeds {42, 1, 2}** (same as the paper's ablation protocol) |
| Settings | n_fit=200, test=500, max_tokens=1024, num_engines=2, gpu_memory=0.40 |
| σ grid | TL `0.01,0.05,0.1,0.5,1.0` / FW `0.001,0.002,0.005`, **same as the `run_vllm.py` defaults** |
| Measured population | 50 (total search time is linearly extrapolated to N=1000; see "Linear extrapolation check") |

All numbers are 3-seed mean ± std. The instrumentation code **does not modify** the `src/run_vllm.py` core;
it imports and reuses `run_sampling`/`run_ensemble` (`bench_cost.py`).

## Table 2: adaptation and inference cost

| | Subspace (TL-RandOpt) | Full-Weight RandOpt | TinyLoRA + GRPO |
|---|---:|---:|---:|
| Search dimension | **12** | 494,032,768 | 12 (gradient training) |
| Dimension ratio (vs FW) | **2.4×10⁻⁸** (1/4.1×10⁷) | 1 | - |
| One-time init (SVD) | 5.03 ± 0.03 s | - | - |
| Perturbation apply | 28.4 ± 1.6 ms | 13.4 ± 0.4 ms | - |
| Wall-clock per step | 11.61 ± 0.56 s | 11.35 ± 0.04 s | - |
| Sequential depth | **O(1)** | **O(1)** | O(T) |
| Total adaptation cost (N=1000) | 3.23 ± 0.16 h | 3.15 ± 0.01 h | 1010.5 ± 1.1 s |
| peak GPU mem | 3.63 ± 0.00 GiB | 3.23 ± 0.36 GiB | **5.77 ± 0.00 GiB** |
| Inference (K=1) | 13.05 ± 0.05 s | 13.24 ± 0.32 s | **1× (reference)** |
| Inference (K=5) | 65.2 s | 66.2 s | - |
| Inference (K=10) | 130.5 s | 132.4 s | - |

- Search dimension: FW-RandOpt perturbs all of `named_parameters()`, so this is the total parameter count.
  Subspace compresses 96 target matrices (357,826,560 parameters in total) into **v_dim=12**.
  The ratio is 3.0×10⁷ (7.5 orders of magnitude) on the same weights and 4.1×10⁷ (7.6 orders of magnitude) on all weights.
- Inference: time per model on 500 test questions. K-times is linear (measured sec_per_model × K).
- GRPO: based on 200 samples × 1 epoch × group_size=4 = 800 generated sequences. Eval is not a cost item,
  so it is excluded (`--skip_base_eval --skip_final_eval`).

## Cost breakdown by stage (Subspace, converted to N=1000)

| Stage | Time | Share |
|---|---:|---:|
| Engine startup | 16.4 s | 0.14% |
| TinyLoRA init (incl. SVD) | 10.7 s | 0.09% |
| ├ SVD only (96 layers) | 5.03 s | 0.043% |
| Perturbation apply × 1000 | 28.4 s | 0.24% |
| **Search (N×n_fit = 200,000 forward passes)** | **3.23 h** | **99.5%** |
| Ensemble inference (K=10, test 500) | 130.5 s | (separate) |

**99.5% of the cost is forward passes.** Initialization and perturbation together are under 0.5%, so
any savings from reducing the search dimension are confined to this 0.5%. This is the structural reason
dimension reduction does not translate into wall-clock savings.

Paradoxically, **perturbation apply is 2.1 times more expensive for Subspace than for FW** (28.4 vs 13.4 ms),
because the low-rank delta has to be reconstructed from the low-dimensional vector. Its absolute size, however, is
0.24% of a step, so it does not matter.

## Answers by question

**Wall-clock and compute** (*N=1000 requires 1000×200 forward passes, but there is no wall-clock/compute
analysis.*)

→ **3.23 ± 0.16 h** (1 RTX 4070 Ti SUPER, 2 engines in parallel). And
**this cost is independent of the search dimension** (statistically the same as FW 3.15 h). The paper should not present
dimension reduction as cost reduction.

**SVD cost** (*Is the SVD computation expensive?*)

→ No. **5.03 s, once**, 0.043% of search time. 52 ms on average over 96 layers.

**Cost relative to TinyLoRA** (*What is the adaptation/inference cost compared to TinyLoRA? Is a K>1
ensemble really needed?*)

→ **For adaptation wall-clock, Subspace is clearly at a disadvantage.** On a single GPU:

| | Adaptation wall-clock | peak GPU mem | Sequential dependency |
|---|---:|---:|---|
| Subspace (N=1000) | **11,610 s** | 3.63 GiB | none (O(1)) |
| TinyLoRA+GRPO (1 epoch, measured) | 1,010 s (**11.5 times faster**) | 5.77 GiB | O(T) |
| TinyLoRA+GRPO (3 epochs, converted to paper setting) | 3,031 s (**3.8 times faster**) | 5.77 GiB | O(T) |

So the premise that *"TinyLoRA is already cheap in both training and inference"* **holds as far as
adaptation speed is concerned.** What Subspace gains in exchange is two things:

- **37% less memory** (3.63 vs 5.77 GiB), because it does not hold optimizer state or activations.
- **No sequential dependency.** GRPO's 1,010 s is T updates stacked serially, so adding GPUs does not
  reduce it. Subspace's 11,610 s consists of N=1000 fully independent evaluations, so it divides in proportion to
  parallel resources. **This advantage is realized only with enough parallel resources**
  (the same caveat as in the RandOpt paper). The break-even point is **about 3.8 GPUs** against GRPO 3 epochs
  and **about 11.5** against 1 epoch, and Subspace wins beyond that. This is arithmetic assuming linear
  scaling and was not measured.

**Inference**: K>1 is needed, and the cost is **linear in K**. With K=10, 500 test questions take 130.5 s,
10 times a single model (13.05 s). GRPO is a single model, so 1×. This is a cost Subspace clearly **pays**
relative to GRPO.

In summary, on a single GPU Subspace is **3.8~11.5 times slower in adaptation and K times more expensive in inference**
than GRPO, while using 37% less memory and being parallelizable. Whether this is worth it must be answered by the accuracy
gain, which is the job of the direct Subspace vs TinyLoRA comparison (`ablation/subspace_vs_tinylora`). This
item only fixes the denominator (cost) of that judgment.

**Variance** (*Single run, no variance estimate.*)

→ Every cell of this table is a **3-seed mean ± std**.

## Linear extrapolation check

To check whether linear extrapolation from the measured population (50) to N=1000 is valid, we compared against
pop=8 measurements (raw data: `results/ablation/2_cost/_fw_pop8/`).

| FW-RandOpt | s/step | N=1000 extrapolation |
|---|---:|---:|
| pop=8 | 10.28 ± 0.39 | 2.86 h |
| pop=50 | 11.35 ± 0.04 | 3.15 h |
| **Deviation** | **+10.5%** | +10.2% |

**Measuring at small N underestimates step cost by about 10%.** With fewer seeds, KV
cache reuse and batching efficiency appear to work in its favor. Linear extrapolation is sufficient for
order-of-magnitude comparison but is **optimistic**, so the N=1000 values in this table should be read as lower bounds.
The across-seed standard deviation at pop=50 is 1/10 of that at pop=8 (±0.04 vs ±0.39), which also
indicates that small-N measurements are unstable.

## Reporting practice

We followed the compute reporting approach of the original RandOpt paper:

1. **Control for equal training FLOPs** (§5.1: *"all run with equal training flops"*):
   this table controls for the same N, the same n_fit, and the same max_tokens.
2. **Separate sequential depth as its own axis** (§1: *"trains in O(1) time compared to O(T) for
   the baselines that require T sequential update steps"*): we state explicitly that the wall-clock advantage depends on the caveat
   *"provided it is run on a large enough cluster of parallel compute"*.
3. **State the K-times inference cost in the main text** (§1: *"inference-time cost is K times higher due
   to ensembling"*). RandOpt separately presents distillation as a mitigation (§7, about 2% of training cost).
   The same mitigation could be considered for Subspace.

## Limitations and follow-up checks

**(1) Accuracy is not compared in this experiment.** This item is for cost only. However, the signal below was
observed as a by-product of the cost measurement, and **is recorded as something that needs separate verification**:

| K (N=50) | Subspace | FW-RandOpt |
|---|---:|---:|
| 1 | 0.467 | 0.415 |
| 5 | 0.488 | 0.502 |
| 10 | 0.498 | **0.539** |

The ensemble gain is +3.1%p for Subspace but **+12.4%p** for FW, so the order reverses as K grows.
One interpretation is that the low-dimensional subspace limits solution diversity and caps the ensemble gain,
which connects to the Spectral Discordance argument (§2.2) of the RandOpt paper.

**However, these numbers cannot be used to refute the paper's claims.** The σ grid is the same as the paper, but
**N and the selection ratio K/N are outside the paper's protocol**:

| | Paper (`run_vllm.py` defaults) | This measurement |
|---|---|---|
| N | 1000 | 50 |
| K specification | ratios `0.01,0.02,0.05,0.1` | absolute values `1,5,10` |
| K/N | 1% ~ 10% | 2% ~ **20%** |

As RandOpt paper Fig 7 shows with *"optimal selection ratio decreases with increasing population
size"*, N and K/N must be interpreted together, and N=50 with K/N=20% is outside the region the paper measured.
Verification would require re-measuring with N=200 or more and the paper's ratio (K/N=5%)
(estimated about 4 hours).

**(2) Single cell, single machine.** Qwen2.5-0.5B / GSM8K / 1 RTX 4070 Ti SUPER. As model size
grows, forward pass cost becomes even more dominant, so the conclusion (dimension reduction ≠ cost reduction) should become
stronger, but this was not measured.

**(3) GRPO was measured for 1 epoch.** The paper setting (3 epochs) is a linear extrapolation, and eval is excluded.

## Reproduction

```bash
# Tune engine parallelism (once per machine)
tmux new-session -d -s mp-tune "bash ablation/adaptation_and_inference_cost/tune_engines.sh"

# Main measurement (TL×3 + FW×3 + GRPO×3 + aggregation)
tmux new-session -d -s mp-exp2 "bash ablation/adaptation_and_inference_cost/run_all.sh"

# FW symmetric re-measurement (pop=50, K=1,5,10)
tmux new-session -d -s mp-fw50 "bash ablation/adaptation_and_inference_cost/rerun_fw_pop50.sh"
```

Raw output is in `results/ablation/2_cost/` (gitignore, not pushed).
The auto-generated aggregate table is `results/ablation/adaptation_and_inference_cost/cost_table.md`.

> **Aggregation note**: **directories with an underscore (`_`) prefix** under `results/ablation/2_cost/` are
> **automatically excluded from aggregation** (`_tune`, `_selftest`, `_preflight`, `_fw_pop8`).
> Auxiliary outputs must use the `_` prefix. In the first aggregation, the toy run in `_preflight`
> (pop=4) was mixed into the mean, and the TL step was under-reported as 8.94 s (±4.64) instead of 11.61 s.
