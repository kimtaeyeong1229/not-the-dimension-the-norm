#!/usr/bin/env bash
# Train-split sensitivity: full sweep
#   Qwen2.5-0.5B-Instruct × GSM8K, seeds {42,1,2} × train_samples {25,50,100,200,500}
#   population=1000, sigma={0.01,0.05,0.1,0.5,1.0}, K={1,10,40,50,100}, test=all 1319
#
# Run in tmux on the host (independent of the session):
#   tmux new-session -d -s mp-exp1 "bash ablation/train_split_sensitivity/run_exp1_trainsplit.sh"
#
# On rerun after interruption, checkpointed/completed steps are skipped and the sweep resumes.
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="${CONTAINER:-subspace}"
LOG="${REPO_DIR}/logs/exp1_sweep.log"
mkdir -p "${REPO_DIR}/logs"

# Adjust to your machine (defaults tuned for RTX 3090 24GB + 15GiB RAM)
NUM_ENGINES="${NUM_ENGINES:-2}"
GPU_MEMORY="${GPU_MEMORY:-0.40}"
SEEDS="${SEEDS:-42 1 2}"
SIZES="${SIZES:-25 50 100 200 500}"

echo "=== SWEEP START $(date '+%F %T') (engines=${NUM_ENGINES} gpu_mem=${GPU_MEMORY}) ===" >> "$LOG"

docker exec \
  -e HF_HOME=/workspace/.hf_cache \
  -e VLLM_SWAP_SPACE_GB=0 \
  -e VLLM_USE_V1=0 \
  -e VLLM_NO_USAGE_STATS=1 \
  "$CONTAINER" bash -lc "
cd /workspace
mkdir -p results/ablation/1_trainsplit
for seed in ${SEEDS}; do
  for n in ${SIZES}; do
    OUT=results/ablation/train_split_sensitivity/n\${n}_seed\${seed}
    echo \"=================== RUN n_fit=\${n} seed=\${seed} -> \${OUT} ===================\"
    python3 src/run_vllm.py \
      --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
      --tl_configs tiny --rank 2 \
      --population_size 1000 \
      --tl_sigma_values '0.01,0.05,0.1,0.5,1.0' \
      --top_k_ratios '0.01,0.04,0.05,0.1' \
      --train_samples \${n} --seed \${seed} \
      --num_engines ${NUM_ENGINES} --gpu_memory ${GPU_MEMORY} \
      --output_dir \${OUT} 2>&1 | grep -viE 'Processed prompts|it/s\]|Adding requests|Automatically detected'
    echo \"=================== DONE n_fit=\${n} seed=\${seed} ===================\"
  done
done
echo '########## ALL RUNS DONE ##########'
" >> "$LOG" 2>&1

echo "=== SWEEP END $(date '+%F %T') ===" >> "$LOG"
