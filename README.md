# Not the Dimension, the Norm

Code and full experiment record for
**Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models**
(AAAI 2027, [arXiv:2608.01624](https://arxiv.org/abs/2608.01624)).

This repository is an open research record. Besides the code it contains every
result file (`results/`), the prepared data (`data/`), and the working documents
written along the way (`materials/`, `archive/`, mostly in Korean). Per-cell
summaries of the main grid are in `results_per_cell/`. Response JSON files larger
than 100 MB are stored as `.json.gz`.

We take a frozen base LLM and adapt it without gradients: sample a population of
random weight perturbations confined to a tiny subspace, score each candidate on
a small held-out batch, and majority-vote the top-K at test time. Such subspace
random search matches full-weight random search across a large model-benchmark
grid, which raises the question this repository investigates: **what actually
makes it work?**

The study is organized as an elimination. It is not the search dimension
(perturbing a dozen scalars matches perturbing hundreds of millions), and it is
not a special subspace (replacing the SVD frame with a random matrix, or
dropping the projection entirely, leaves accuracy unchanged once the
perturbation scale is matched). What remains is the **perturbation norm** and
**majority-vote aggregation**. The subspace's only real job is to rescale each
layer's perturbation automatically, and that job can be replaced by a single
scalar.

The repository holds the framework used as a testbed plus every intervention and
ablation behind these claims.

---

## Repository layout

```
.
├── src/                  Core engine
│   ├── tinylora.py, randopt_tinylora.py   Low-dim parameterization + random search
│   ├── run_vllm.py, run_experiment.py     Search / ensemble loop (CLI)
│   ├── vllm_engine.py, vllm_worker_extn.py  vLLM integration (in-place perturb)
│   ├── baselines.py                       Full-weight random-search baseline
│   └── evaluation.py, analysis.py         Scoring and per-step analysis
│
├── data_handlers/        Per-benchmark prompt + reward functions
│   └── {gsm8k, math500, olympiadbench, countdown, mbpp, rocstories, uspto50k}.py
│
├── utils/                Shared helpers (reward scoring, seeds, vLLM worker base)
├── scripts/              Data prep + batch launch shells
│
├── ablation/             All interventions and ablations, one folder per study
│   ├── norm_matched_control/              Scale-matched random frames (the norm claim)
│   ├── importance-of-tinylora/            SVD-prior × vP-mixing factorial
│   ├── optimal_parameterization_of_tinylora/  (U,V) × Σ × P content-swap factorial
│   ├── optimal_parameterization_of_lora_xs/   LoRA-XS parameterization sweep
│   ├── selective_perturbation/            Layer-group × module-type locality
│   ├── hyperparameter-sweep/              σ / N / K / rank / train-set-size sweep
│   ├── adaptation_and_inference_cost/     Measured cost anatomy
│   ├── zeroth_order_baselines/            MeZO
│   ├── grpo_baseline/, grpo_optparam/     Compute-matched GRPO baselines
│   ├── selection_free/, output_space_baseline/  Selection / aggregation studies
│   ├── train_split_sensitivity/           Fitness-set size sensitivity
│   ├── subspace_vs_tinylora/              Frame comparison
│   └── second_cell_frame/                 Frame control on a second cell (added after submission)
│
├── analysis/             Post-hoc analyses
│   ├── geometry/                          Grassmann overlap between frames
│   ├── update_norms/                      Actual ||dW|| per frame and setting (added after submission)
│   └── fixed_k/                           Fixed-K re-aggregation of the main grid (added after submission)
│
├── results/              Raw outputs of every run (results.json, logs, responses)
├── results_per_cell/     Per-cell summaries of the main grid
├── data/                 Prepared benchmark splits
├── materials/, archive/  Working documents, drafts, and figure sources
├── Dockerfile
├── requirements.txt
└── LICENSE
```

---

## Installation

### Option A — Docker (recommended)

```bash
bash run_container.sh build     # build the image
bash run_container.sh up        # create + run the container (bind-mounts the repo at /workspace)
bash run_container.sh shell     # attach a shell
```

The Dockerfile pins PyTorch 2.6.0, vLLM 0.7.3, Ray 2.54.1, and
Transformers 4.48.3 against CUDA 12.2.

### Option B — pip

Python >= 3.10 with a CUDA-capable PyTorch install, then:

```bash
pip install -r requirements.txt
python scripts/prepare_all_data.py
```

---

## Quick start

Run one adaptation on GSM8K with the default low-dimensional frame:

```bash
python src/run_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
  --population_size 1000 --train_samples 200 --num_engines 2
```

Each ablation folder has its own runner and a `README.md` describing the
intervention and how to reproduce it. For example, the scale-matched random
frame control (the core of the norm claim):

```bash
python ablation/norm_matched_control/run_norm_matched.py \
  --mode global --seed 42 --population_size 1000 --train_samples 200 \
  --num_engines 2 --output_dir results/nm/global_seed42
```

---

## License

See `LICENSE`.
