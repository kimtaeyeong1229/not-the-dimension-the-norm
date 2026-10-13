# E1: Selection-free ensemble vs. fitness selection

Run date: 2026-07-20 to 21 · machine A (RTX 3090) · runner: [`run_selection_free.py`](run_selection_free.py)

## Question

99.5% of the subspace adaptation cost is candidate scoring (N=1000 × n_fit=200 forward passes).
What does that scoring buy? PR-selectivity 0.997 (direction is irrelevant) and the negative
correlation with δ(0) (−0.303) suggested that it buys nothing. We test this directly: **with zero
scoring** and only σ fixed, does a majority vote over K fully random seeds match top-K selection?

## Design

- Cell: Qwen2.5-0.5B-Instruct × GSM8K, full test set (1319), seeds {42, 1, 2}
- Selection arm: `results/ablation/train_split_sensitivity/n200_seed{s}` (N=1000 mixed-σ pool, scored on 200 train examples, top-K)
- Selection-free arm: **100 fresh random seeds** at each σ ∈ {0.01, 0.05, 0.1} (zero scoring,
  0 bits of train split information), majority vote with K ∈ {1,10,40,50,100}
- Both arms use the same frozen (U,S,V,P) (tiny config, same init seed) and the same environment (base .4443 confirmed to match)
- Pre-registered criterion: the hypothesis holds if the best selection-free σ is within ±1.5%p of selection, and is rejected if it trails by 3%p or more

## Results: the hypothesis holds, and the ranking reverses

Best ensemble (K chosen per seed):

| Method | Scoring fwd | s42 | s1 | s2 | mean ± std | vs. base |
|---|---:|---:|---:|---:|---:|---:|
| Base | — | .4443 | .4443 | .4443 | .4443 | — |
| Selection (N=1000 → top-K) | 200,000 | .4882 | .4958 | .4875 | .4905 ± .0045 | +4.6%p |
| Selection-free σ=0.01 | **0** | .4776 | .4738 | .4792 | .4769 ± .0028 | +3.3%p |
| **Selection-free σ=0.05** | **0** | .5421 | .5474 | .5390 | **.5428 ± .0042** | **+9.9%p** |
| Selection-free σ=0.1 | **0** | .5413 | .5368 | .5390 | .5390 ± .0023 | +9.5%p |

**Selection-free σ=0.05 outperforms the selection pipeline by +5.2%p on all three seeds.**
Full per-K numbers are in `results/ablation/selection_free/seed{42,1,2}/results.json` (gitignored).

## Interpretation

1. **Scoring was harmful, not merely useless.** Fitness picks the candidates with the highest
   individual scores, and the highest individual scores come from σ=0.01 (near copies of base).
   Models near base are highly correlated with each other, so the vote gains no new information.
   The individually worse models at σ=0.05 to 0.1 win by a much larger margin in the vote thanks
   to their diversity.

2. **The individual and ensemble curves move in opposite directions in σ** (seed 42):

   | σ | K=1 (individual) | K=50 (vote) |
   |---:|---:|---:|
   | 0.01 | .437 | .475 |
   | 0.05 | .447 | .542 |
   | 0.1 | .368 | .541 |

   Scoring optimizes the first curve (individual) and picks σ=0.01. The right answer is σ=0.05 to 0.1
   on the second curve. **The optimal radius for individuals differs from the optimal radius for the
   ensemble**, and this is the mechanical cause of the harm.

3. **Extreme case**: for seed 2 / σ=0.1, the first random model has K=1 = **0.0015** (effectively
   destroyed), yet the K=100 vote reaches .5390 (base +9.5%p). Individual quality does not predict
   voting performance. This is a causal demonstration of the 43-cell phenomenon where δ(0)≈0 yet
   full-weight parity holds.

4. **The σ window is wide.** 0.05 and 0.1 are roughly tied on all three seeds (.5428 vs .5390).
   σ calibration does not require sensitive tuning.

5. Consistency with earlier results: the negative correlation between δ(0) and performance
   (−0.303, 175 points), PR-selectivity 0.997, the "δ(0) .216→.518 yet ensemble flat" result in
   Table 9, and the independence from n_fit ([`../train_split_sensitivity/`](../train_split_sensitivity/))
   are all explained by this result.

## Limitations / remaining checks

- **Single cell** (0.5B/GSM8K). Selection may still help on Countdown (the task with the largest
  ensemble gain); a head-to-head of both arms in the same environment is needed.
- **No output-space control**: if majority voting over K=50 temperature samples from the base
  model (self-consistency) gives the same gain, the "weight-space" framing breaks down.
- **Full-weight selection-free not run**: it is not yet separated whether the finding is specific
  to the subspace or general to RandOpt.
- σ* selection protocol: this experiment reports all three σ values. A σ selection rule for
  deployment (for example an analytic ρ_F rule) needs separate validation.

## Reproduction

```bash
tmux new-session -d -s mp-e1 "bash logs/run_e1.sh"   # seeds 42,1,2 sequentially, ~8h
```
