# Experiment Hardware and Environment

Recorded: 2026-07-17

> This document covers **two machines**.
> - **Machine A (RTX 3090 24GB)**: the main text below.
> - **Machine B (RTX 4070 Ti SUPER 16GB)**: the "Machine B" section at the end.
>
> The best engine settings were measured again on each machine. All numbers in the main text are for Machine A.

## Host Hardware

| Item | Spec |
|---|---|
| CPU | AMD Ryzen 5 5600X 6-Core (6C/12T) |
| RAM | 15 GiB |
| GPU | NVIDIA GeForce RTX 3090 (24 GiB VRAM) × 1 |
| GPU driver | 595.71.05 |

## Host Software

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.4 LTS |
| Kernel | 7.0.0-28-generic |
| Docker | 29.6.2 (default runtime: runc) |
| NVIDIA Container Toolkit | 1.19.1 (supports `--gpus all`) |

## Container (Docker)

The image is built from the `Dockerfile` at the repo root (tag `subspace`). Image size is about 27GB.

- **Base: `vllm/vllm-openai:v0.8.5`** (the official vLLM image, which provides consistent CUDA + PyTorch + vLLM + Ray)
- torch 2.6.0+cu124, vllm 0.8.5, ray 2.43.0, numpy 2.2.5, transformers 4.51.3 (all provided by the base image)
- Only extra app deps are installed: datasets 4.8.4, accelerate 1.13.0, scipy 1.17.1,
  scikit-learn 1.8.0, matplotlib 3.9.2, tqdm, pandas
- Python 3.12, `PYTHONPATH=/workspace`, `VLLM_USE_V1=0`

> ### Build Approach and Fixes to the Original
>
> The original `Dockerfile`/`requirements.txt` from the submission did not build. Cause:
> the code depends on `worker_extension_cls` (vLLM **0.8.3+**), but the pin was `vllm==0.7.3`,
> and installing torch/vllm/ray/numpy directly on a raw CUDA image caused a chain of
> version conflicts.
>
> Fix: use the **official vLLM image (`vllm/vllm-openai:v0.8.5`) as the base** instead of a raw
> CUDA image, which gives consistent torch/vllm/ray/numpy versions (no reinstall). `requirements.txt`
> now lists only the app deps that the base image lacks.
>
> In addition, the code assumes the V0 engine structure (`self.model_runner.model`), so V0 is forced
> with `VLLM_USE_V1=0`. To avoid a vLLM 0.8.5 bug in `find_unimplemented_methods`
> (`UnboundLocalError` on public non-callable attributes), `TARGET_MODULES` in
> `src/vllm_worker_extn.py` was renamed to `_TARGET_MODULES`
> (the same pattern already used in the optparam extension).

### Build and Run

Use the helper script `run_container.sh`:

```bash
bash run_container.sh build   # build the image
bash run_container.sh up      # create/start the container (kept running)
bash run_container.sh shell   # attach to the running container
```

Or directly:

```bash
docker build -t subspace .

docker run -dit \
  --name subspace \
  --gpus all \
  --ipc=host \
  --net=host \
  -v "$(pwd)":/workspace \
  subspace /bin/bash

docker exec -it subspace /bin/bash
```

- No `--rm` (the container is kept)
- `-dit` : detached + interactive + tty
- `--ipc=host`, `--net=host`
- `--gpus all` : exposes one RTX 3090
- `-v $(pwd):/workspace` : mounts the repo root at `/workspace` in the container

### Checks Inside the Container

- `nvidia-smi` : NVIDIA GeForce RTX 3090, 24576 MiB, driver 595.71.05
- torch 2.6.0+cu124, `torch.cuda.is_available()=True`, device=RTX 3090
- vllm 0.8.5, ray 2.43.0, numpy 2.2.5, transformers 4.51.3
- `worker_extension_cls` is supported, `/workspace` mount works

## Smoke Test

First prepare the GSM8K data (gsm8k only):

```bash
docker exec -e HF_HOME=/workspace/.hf_cache subspace bash -lc \
  "cd /workspace && python3 -c \"import sys; sys.path.insert(0,'/workspace/scripts'); \
   from prepare_all_data import prepare_gsm8k; prepare_gsm8k()\""
```

Qwen2.5-0.5B / GSM8K smoke test (small parameters):

```bash
docker exec -e HF_HOME=/workspace/.hf_cache subspace bash -lc "cd /workspace && python3 src/run_vllm.py \
  --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
  --train_samples 8 --test_samples 8 --tl_configs tiny \
  --population_size 8 --tl_sigma_values '0.1,0.5' --top_k_ratios '0.25' \
  --num_engines 1 --gpu_memory 0.85 --max_tokens 256 --seed 42 \
  --output_dir results/smoke"
```

Result (2026-07-17): the full pipeline (engine, TinyLoRA injection, sampling, ensemble,
checkpoint, output schema) works. base test=0.25/train=0.50, v_dim=12,
δ(0)=0.125, ensemble K=1/2=0.25. (With 8 samples, the numbers only confirm that it runs.)

- The model/HF cache is kept on the mount via `HF_HOME=/workspace/.hf_cache` (avoids re-downloading).
- `VLLM_USE_V1=0` is set in the image ENV, so it does not need to be passed.

## Engine Parallelism Tuning (Qwen2.5-0.5B / GSM8K)

Throughput benchmark (pop=24, train=200, max_tok=256, `VLLM_SWAP_SPACE_GB=0`):

| num_engines | gpu_memory | rate(pert/s) | vs N=1 | GPU mem |
|---|---|---|---|---|
| 1 | 0.85 | 0.212 | 1.00× | 20.9GB |
| **2** | **0.40** | **0.305** | **1.44×** | ~12GB |
| 3 | 0.29 | 0.301 | 1.42× | 10.6GB |
| ≥4 | n/a | failed | n/a | n/a |

- **Best = `--num_engines 2 --gpu_memory 0.40`** (+ `VLLM_SWAP_SPACE_GB=0`).
  Throughput saturates at N=2 (0.5B decoding uses up the 3090 bandwidth with 2 engines). N=3 is equal and less stable,
  and N≥4 fails with a KV cache race during simultaneous init ("No available memory for cache blocks").
- **Host RAM (15GiB) is the real bottleneck for multiple engines**: each vLLM engine reserves 4GiB of CPU swap_space by default,
  so 2 engines cause host OOM. This is avoided with `VLLM_SWAP_SPACE_GB=0` (our workload has enough GPU KV,
  so CPU swap is not needed). An env control was added to `src/vllm_engine.py` (the default keeps the vLLM default).
- Note: most ablations used **N=1/g=0.85**, and 4 engines were used only on **H100 80GB + `num_gpu_blocks_override=80000`**.

Recommended run (multiple engines):

```bash
docker exec -e HF_HOME=/workspace/.hf_cache -e VLLM_SWAP_SPACE_GB=0 subspace \
  bash -lc "cd /workspace && python3 src/run_vllm.py <flags> --num_engines 2 --gpu_memory 0.40"
```

## Resource Notes

- With a single GPU (24 GiB), large models (7 to 8B) need `--num_engines 1`,
  and `--gpu_memory` / `--max_model_len` adjusted if needed.
- Large sweeps such as full multi-seed reruns are limited by these resources.

---

# Machine B (RTX 4070 Ti SUPER 16GB)

Recorded: 2026-07-18

## Host Hardware

| Item | Spec | vs Machine A |
|---|---|---|
| CPU | AMD Ryzen 5 7500F 6-Core (6C/12T) | Same class (5600X → 7500F) |
| RAM | 31 GiB | **2×** (15 GiB) |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER (16376 MiB) × 1 | **VRAM reduced from 24GB to 16GB** |
| GPU driver | 590.48.01 | 595.71.05 |

## Host Software

| Item | Version |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| Kernel | 6.8.0-124-generic |
| Docker | 29.2.1 |

The container/image is **the same** as on Machine A (`vllm/vllm-openai:v0.8.5` base, tag `subspace`).
Checks inside the container: torch 2.6.0+cu124, vllm 0.8.5, `torch.cuda.is_available()=True`.
The mount is also the same: `/home/user/workspace/Subspace` → `/workspace` (rw).

## Engine Parallelism Retuning (Measured on Machine B)

Measured with **the same protocol** as Machine A (pop=24, train=200, max_tokens=256,
`VLLM_SWAP_SPACE_GB=0`, `--skip_ensemble`). Runner: `ablation/adaptation_and_inference_cost/tune_engines.sh`.
Raw output: `logs/exp2_tune.log`, `results/reviewexp/2_cost/_tune/`.

| num_engines | gpu_memory | steps/s | vs N=1 | peak GPU (nvidia-smi) | Result |
|---|---|---|---|---|---|
| 1 | 0.85 | 0.213 | 1.00× | 14.1 GB | ok |
| **2** | **0.40** | **0.313** | **1.47×** | **8.6 GB** | **best** |
| 2 | 0.45 | 0.311 | 1.46× | 9.3 GB | ok (tie) |
| 3 | 0.29 | n/a | n/a | n/a | failed |
| 4 | 0.22 | n/a | n/a | n/a | failed |

- **Best = `--num_engines 2 --gpu_memory 0.40`**, which happens to match Machine A.
- The cause of failure at N≥3 **differs** from Machine A: on Machine A the bottleneck was host RAM (15GiB),
  while Machine B has ample RAM (31GiB) but **16GB of VRAM is itself too small**. At N=3 (g=0.29),
  each engine gets 4.5GB, but model 0.93GB + non-torch 2.67GB + activation 1.44GB already exceeds that,
  so the KV cache share becomes negative and it fails with `No available memory for the cache blocks`.
- `VLLM_SWAP_SPACE_GB=0` is not required on Machine B given its spare RAM, but it is kept
  to match the conditions on Machine A.
- Throughput itself is almost the same as Machine A (0.305 pert/s). VRAM is smaller, but the memory
  bandwidth and compute of the 4070 Ti SUPER are close to the 3090, so there is no difference for the 0.5B decode workload.

### Additional Measurements (Qwen2.5-0.5B-Instruct, tiny TL config)

These numbers are re-measured with 3 seeds in the main experiment.

| Item | Value |
|---|---|
| Total parameters | 494,032,768 |
| Target module parameters | 357,826,560 (96 matrices) |
| Search dimension v_dim | **12** |
| Dimension reduction ratio | about 3×10⁷ (7 orders of magnitude) |
| One-time SVD initialization | 5.0 s (96 layers, 52 ms per layer on average) |
| Engine startup | about 16 s |
