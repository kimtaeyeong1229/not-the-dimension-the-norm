# Not the Dimension, the Norm

<p align="center">
  <img src="assets/overview.png" alt="Full-weight search, the subspace testbed, and the ablation results" width="100%">
</p>

**Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models**

Taeyeong Kim, Ahhyun Kim, TaeHyeon Kim, Unggi Lee

AAAI 2027 &nbsp;|&nbsp; [Paper](https://arxiv.org/pdf/2608.01624)

Gradient-free adaptation samples random weight perturbations, scores each candidate on a small labeled set, and majority-votes the best ones.
We vary the search dimension, the subspace, and the perturbation norm one at a time and find that only the norm decides whether the search works.


## Requirements

### Option 1: pip
```bash
pip install -r requirements.txt
python scripts/prepare_all_data.py
```

### Option 2: Docker

| Step | Command |
|------|---------|
| **Build** | `bash run_container.sh build` |
| **Run** | `bash run_container.sh up` (mounts this repository at `/workspace`) |
| **Shell** | `bash run_container.sh shell` |


## Run

### Subspace and full-weight random search
```bash
python src/run_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
  --tl_configs tiny --population_size 1000 --train_samples 200 --compare_fw
```

| Mode | Command |
|------|---------|
| **One model, all capacities** | `bash scripts/run_single.sh <model>` |
| **All benchmarks** | `bash scripts/run_all_benchmarks.sh` |
| **All models** | `bash scripts/run_all_models.sh` |

### Ablations
Each study lives in its own folder under [`ablation/`](ablation). The scale-matched random-frame control behind the norm claim:
```bash
python ablation/norm_matched_control/run_norm_matched.py \
  --mode global --seed 42 --population_size 1000 --train_samples 200 \
  --output_dir results/nm/global_seed42
```

### Results
Raw outputs of every run are in [`results/`](results), and per-cell summaries of the main grid are in [`results_per_cell/`](results_per_cell).


## Having questions?
Open an issue @ [github.com/kimtaeyeong1229/not-the-dimension-the-norm/issues](https://github.com/kimtaeyeong1229/not-the-dimension-the-norm/issues/new).


## Citation
```bib
@misc{kim2026notthedimension,
      title={Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models},
      author={Taeyeong Kim and Ahhyun Kim and TaeHyeon Kim and Unggi Lee},
      year={2026},
      eprint={2608.01624},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.01624},
}
```
