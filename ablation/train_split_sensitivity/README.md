# Train split size sensitivity (n_fit sweep)

Measures whether 200 fitness examples are enough and how sensitive the results
are to the size of the train split.

- Cell: Qwen2.5-0.5B-Instruct × GSM8K, `tiny` config (v_dim=12)
- n_fit ∈ {25, 50, 100, 200, 500} × seeds {42, 1, 2} = **15 runs, all completed**
- population 1000, default σ grid, test = full GSM8K, 1319 problems
- Environment: machine A (RTX 3090), engines=2 / gpu_mem=0.40, `VLLM_SWAP_SPACE_GB=0`
- Runner: [`run_exp1_trainsplit.sh`](run_exp1_trainsplit.sh)
- Raw output: `results/ablation/train_split_sensitivity/n{n}_seed{seed}/` (gitignored)

## Results

base test accuracy = **0.4443** (same for all runs).

| n_fit | seed | δ(0) | K=1 | best K | best acc |
|---:|---:|---:|---:|---:|---:|
| 25 | 1 | 0.4090 | 0.4556 | 100 | 0.5049 |
| 25 | 2 | 0.3870 | 0.4337 | 100 | 0.4973 |
| 25 | 42 | 0.4800 | 0.4450 | 100 | 0.4943 |
| 50 | 1 | 0.0850 | 0.4549 | 40 | **0.5087** |
| 50 | 2 | 0.1070 | 0.4397 | 50 | 0.4943 |
| 50 | 42 | 0.1100 | 0.4450 | 40 | 0.4905 |
| 100 | 1 | 0.3020 | 0.4071 | 40 | 0.5049 |
| 100 | 2 | 0.2710 | 0.4511 | 100 | 0.4936 |
| 100 | 42 | 0.3040 | 0.4481 | 100 | 0.4951 |
| 200 | 1 | 0.1740 | 0.4428 | 50 | 0.4958 |
| 200 | 2 | 0.1630 | 0.4397 | 100 | 0.4875 |
| 200 | 42 | 0.1810 | 0.4450 | 100 | 0.4882 |
| 500 | 1 | 0.1310 | 0.4602 | 50 | 0.5072 |
| 500 | 2 | 0.1490 | 0.4549 | 10 | 0.4996 |
| 500 | 42 | 0.1710 | 0.4564 | 40 | 0.4951 |

Aggregated by n_fit (mean ± std, 3 seeds):

| n_fit | δ(0) | best ensemble acc | Δ vs. base |
|---:|---:|---:|---:|
| 25 | .425 ± .048 | .4988 ± .0055 | +5.5 %p |
| 50 | .101 ± .013 | .4978 ± .0096 | +5.4 %p |
| 100 | .292 ± .018 | .4979 ± .0060 | +5.4 %p |
| 200 | .173 ± .009 | .4905 ± .0045 | +4.6 %p |
| 500 | .150 ± .020 | .5006 ± .0062 | +5.6 %p |

## Conclusions

1. **Final performance is essentially independent of n_fit.** From 25 to 500, every
   best ensemble falls within .4875 to .5087, and the differences between n_fit values
   (.4905 to .5006) are **no larger than the seed-to-seed differences within the same
   n_fit (up to .0182).**
   The value of **200 used in the paper is not tuned, and results hold even with 20 times
   fewer examples (25).** In short, 200 is not required.

2. **δ(0) varies widely with n_fit (.085 to .480, 5.6 times) but is unrelated to final
   performance.** n=50 has the lowest δ(0) (.101), yet its best acc (.4978) is among the
   highest.
   δ(0) only reflects **how hard fitness estimation is** (smaller splits make it easier to
   exceed base); it is not a performance measure of the method. The framing in paper §3
   that uses δ(0) as a key metric should be revisited.

3. **K=1 stays close to base almost always** (.407 to .460, base .4443), and all of the
   gain comes from the ensemble (best K is 10 to 100, Δ +4.6 to +5.6 %p).
   This agrees with the K=1 analysis (median +1.0 %p) in
   [`../subspace_vs_tinylora/README.md`](../subspace_vs_tinylora/README.md).

## Limitations

- Single cell (0.5B / GSM8K). This is the same cell as all controlled ablations in the
  paper, but generalization to other models and tasks is untested.
- **Sensitivity to subset composition (which 200 examples) is not measured.** `load_data`
  takes the first N examples, so the seed only affects perturbation sampling and the split
  composition is fixed. A `--train_subset_seed` option is not implemented, so only size
  sensitivity is answered and composition sensitivity remains open.
- base .4443 differs from the values reported in the paper (.4337 / .4420). Because of
  environment differences, these numbers are **not directly comparable** to the paper and
  should be read only as Δ relative to their own base.
