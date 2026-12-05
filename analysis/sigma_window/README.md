# Sigma window statistics

Computes, from the main-grid logs of the tiny frame, the quantities reported in the norm section:

- fixed-sigma regret: drop in the best candidate's train score when sigma is fixed at 0.05 instead of the
  best in-window sigma (0.01, 0.05, 0.1) of each cell, as a per-cell grid and its quantiles
- sigma*: geometric mean over models of the median sigma among each cell's top-K candidates
- the share of each sigma among the top-K candidates

Mistral-7B-Instruct-v0.1 / MBPP logged only its ensembles, so 48 cells enter.

```bash
python3 -I analysis/sigma_window/sigma_window.py . 50
```
