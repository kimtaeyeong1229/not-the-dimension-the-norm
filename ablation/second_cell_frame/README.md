# Frame control on a second cell

Repeats the scale-matched frame control (paper Table 4) on a second cell,
Qwen2.5-0.5B-Instruct / MATH-500, to check whether the tie between the SVD frame
and random frames holds beyond the control cell (Qwen2.5-0.5B-Instruct / GSM8K).
Added after submission, during the AAAI-27 author response.

## Arms

| Arm | Runner | Frame |
|---|---|---|
| `svd_tiny` | `src/run_vllm.py --tl_configs tiny` | SVD frame (paper default) |
| `r2_per_module` | `ablation/norm_matched_control/run_norm_matched.py --mode per_module` | Random M P lift, per-module scale alpha |
| `r3_m_global` | `ablation/norm_matched_control/run_norm_matched.py --mode global --map_type m` | Random M lift, one global alpha (Table 4 R3) |

Shared settings: N = 1,000, 200 training questions, 300 test questions, K in {1, 10, 40, 50, 100}, seeds 42, 1, 2.

## Results

Test accuracy at K = 40, mean and standard deviation over three seeds:

| Arm | Accuracy |
|---|---|
| SVD frame | .373 +/- .009 |
| R2 (per-module alpha) | .349 +/- .019 |
| R3 (global alpha) | .366 +/- .012 |

Paired difference to the SVD frame on the same 600 test responses (seeds 1 and 2),
95% bootstrap CI and exact McNemar p:

| K | R2 - SVD (pts) | p | R3 - SVD (pts) | p |
|---|---|---|---|---|
| 1 | +1.3 [-2.0, +4.7] | .50 | -0.2 [-3.5, +3.2] | 1.00 |
| 10 | -1.0 [-3.7, +1.7] | .55 | -1.3 [-4.0, +1.3] | .40 |
| 40 | -1.5 [-3.8, +0.8] | .25 | -1.5 [-3.7, +0.8] | .24 |
| 50 | -2.3 [-4.8, +0.0] | .08 | -2.7 [-5.0, -0.5] | .03 |
| 100 | -1.7 [-4.0, +0.7] | .20 | -2.8 [-5.0, -0.8] | .01 |

Random frames stay within 1 to 3 points of the SVD frame. The difference is not
significant at K = 40, and R3 trails by about 3 points at K >= 50 (uncorrected p <= .03).

## Reproduce

From the repository root, with the `subspace` Docker image:

```bash
bash ablation/second_cell_frame/run_seed.sh 42
bash ablation/second_cell_frame/run_seed.sh 1
bash ablation/second_cell_frame/run_seed.sh 2
docker run --rm -v $PWD:/workspace -w /workspace subspace \
  python3 ablation/second_cell_frame/paired.py results/ablation/second_cell_frame results/ablation/second_cell_frame/paired_results.json
```

Outputs are in `results/ablation/second_cell_frame/seed<seed>/<arm>/`, logs in `logs/`.
The seed-42 R2 and R3 runs predate response saving, so the paired test uses seeds 1 and 2.
