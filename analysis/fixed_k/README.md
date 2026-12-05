# Fixed-K re-aggregation

The paper reports each arm at its best ensemble size K. This script re-reads the
per-K test accuracies already logged in `results/main/*/results.json` (no new runs)
and recomputes the tiny minus full-weight gap over the 49 cells at fixed K rules.

```bash
python3 -I analysis/fixed_k/fixed_k.py . > analysis/fixed_k/fixed_k.txt
```

| K rule | Mean gap (pts) | 95% CI |
|---|---|---|
| K = 1 (top candidate only) | -1.38 | [-3.09, +0.34] |
| K = 4% of N (40 or 200) | -1.33 | [-2.59, -0.07] |
| K = 5% of N (50 or 250) | -1.48 | [-2.80, -0.17] |
| K = 10% of N (100 or 500) | -1.47 | [-2.86, -0.08] |
| Best K per arm (paper) | -1.79 | [-2.67, -0.91] |

Selecting K on the test set does not create the parity, since every fixed K gives a
gap equal to or smaller than best K. Full output, including the 35 non-saturated cells
and the ultra-tiny vs. large comparison, is in `fixed_k.txt`.

## Paper tables and figures at fixed K

`make_tables.py` prints the LaTeX rows of the per-model gap table, the full grid, and the
per-K grid, and `make_figures.py` draws the GSM8K scale figure and the parity scatter,
all at K = 50 (pass `best` or another K to compare).

```bash
python3 -I analysis/fixed_k/make_tables.py . 50
python3 -I analysis/fixed_k/make_tables.py . 50 perk
python3 -I analysis/fixed_k/make_figures.py . <output_dir> 50
```
