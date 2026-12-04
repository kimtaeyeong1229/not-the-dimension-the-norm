<div align="center">

# Not the Dimension, the Norm

### What Matters in Gradient-Free Weight Perturbation of Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2608.01624-b31b1b.svg)](https://arxiv.org/abs/2608.01624)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f4e79.svg)](https://aaai.org/conference/aaai/aaai-27/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)

</div>

<p align="center">
  <img src="assets/overview.png" alt="Full-weight search, the subspace testbed, and the ablation results" width="95%">
</p>

Gradient-free adaptation samples random weight perturbations of a frozen language model,
scores each candidate on a small labeled set, and majority-votes the best ones.
We ask which property of a perturbation makes this work, by changing one factor at a time
inside a fixed pipeline: the search dimension, the subspace that carries the perturbation, and its norm.

- **Dimension.** Perturbing a frozen frame of 12 to 16 scalars stays 1.8 points behind
  full-weight search on average over 49 model-benchmark cells.
- **Subspace.** A random frame with chance-level Grassmann overlap with the SVD frame
  performs the same once a single scale factor is matched.
- **Norm.** The perturbation norm is the one factor with a failure mode. Its usable range
  closes within a factor of five across seven models and is flat inside.

This repository contains the code, every result file, and the prepared data behind the paper.

## Repository layout

```
.
├── src/                  Core engine
│   ├── tinylora.py, randopt_tinylora.py     Low-dimensional parameterization and random search
│   ├── run_vllm.py, run_experiment.py       Search and ensemble loop (CLI)
│   ├── vllm_engine.py, vllm_worker_extn.py  vLLM integration (in-place perturbation)
│   ├── baselines.py                         Full-weight random-search baseline
│   └── evaluation.py, analysis.py           Scoring and per-step analysis
├── data_handlers/        Prompt and reward functions per benchmark
│                         (gsm8k, math500, olympiadbench, countdown, mbpp, rocstories, uspto50k)
├── utils/                Shared helpers (reward scoring, seeds, vLLM worker base)
├── scripts/              Data preparation and batch launchers
├── ablation/             One folder per intervention or ablation
│   ├── norm_matched_control/                Scale-matched random frames (the norm claim)
│   ├── second_cell_frame/                   The same control on a second cell
│   ├── importance-of-tinylora/              SVD prior x vP mixing factorial
│   ├── optimal_parameterization_of_tinylora/  (U, V) x S x P content swaps
│   ├── optimal_parameterization_of_lora_xs/   LoRA-XS parameterization sweep
│   ├── selective_perturbation/              Layer group x module type locality
│   ├── hyperparameter-sweep/                sigma, N, K, rank, and train-set size
│   ├── adaptation_and_inference_cost/       Measured cost breakdown
│   ├── zeroth_order_baselines/              MeZO
│   ├── grpo_baseline/, grpo_optparam/       Compute-matched GRPO baselines
│   ├── selection_free/, output_space_baseline/  Selection and aggregation studies
│   ├── train_split_sensitivity/             Fitness-set size
│   ├── subspace_vs_tinylora/                Frame comparison
│   └── sae-lens-validation/                 SAE check of specialist clusters
├── analysis/             Post-hoc analyses
│   ├── geometry/                            Grassmann overlap between frames
│   ├── update_norms/                        Actual ||dW|| per frame and setting
│   └── fixed_k/                             Fixed-K re-aggregation of the main grid
├── results/              Raw outputs of every run (results.json, logs, responses)
├── results_per_cell/     Per-cell summaries of the main grid
└── data/                 Prepared benchmark splits
```

Response files larger than 100 MB are stored as `.json.gz`. Run `gunzip` before reading them directly.

## Installation

**Docker (recommended).** The image pins PyTorch 2.6.0, vLLM 0.7.3, Ray 2.54.1, and Transformers 4.48.3 on CUDA 12.2.

```bash
bash run_container.sh build   # build the image
bash run_container.sh up      # start the container with the repository mounted at /workspace
bash run_container.sh shell   # open a shell inside it
```

**pip.** Python 3.10 or newer with a CUDA build of PyTorch.

```bash
pip install -r requirements.txt
python scripts/prepare_all_data.py
```

Hardware notes and measured throughput settings are in [`HARDWARE.md`](HARDWARE.md).

## Quick start

One adaptation run on GSM8K with the default low-dimensional frame:

```bash
python src/run_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
  --population_size 1000 --train_samples 200 --num_engines 2
```

The scale-matched random-frame control behind the norm claim:

```bash
python ablation/norm_matched_control/run_norm_matched.py \
  --mode global --seed 42 --population_size 1000 --train_samples 200 \
  --num_engines 2 --output_dir results/nm/global_seed42
```

Ablation folders with a README describe the intervention and the command that reproduces it.

## Citation

```bibtex
@inproceedings{kim2027notthedimension,
  title     = {Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models},
  author    = {Kim, Taeyeong and Kim, Ahhyun and Kim, TaeHyeon and Lee, Unggi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

[MIT](LICENSE)
