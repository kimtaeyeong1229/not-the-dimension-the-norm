# Frame collapse curves

Draws the per-frame collapse figure of the subspace section (mean candidate train score at each sigma on the
control cell, Qwen2.5-0.5B-Instruct / GSM8K, mean over seeds 42, 1, 2).

- SVD (ref.): `results/ablation/train_split_sensitivity/n200_seed*/` (tiny frame, 200 training questions)
- R2 (global alpha), R2 (per-module alpha), R3 (M-only, global alpha):
  `results/ablation/norm_matched_control/full_{global,per_module,m_only}_seed*/`

Values are rounded to three decimals as reported in the text.

```bash
python3 -I analysis/frame_collapse/make_figure.py . <out_dir>
```
