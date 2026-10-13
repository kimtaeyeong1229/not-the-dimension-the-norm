#!/usr/bin/env bash
# Re-tune engine parallelism (num_engines x gpu_memory): search for the per-machine optimum.
#
# Measured with the **same protocol** as the tuning on the earlier machine (RTX 3090 24GB) for comparability:
#   population=24, train_samples=200, max_tokens=256, VLLM_SWAP_SPACE_GB=0
# The metric is sampling throughput (pert/s). The ensemble is skipped (--skip_ensemble).
#
# Run from a host tmux session:
#   tmux new-session -d -s mp-tune "bash ablation/adaptation_and_inference_cost/tune_engines.sh"
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER="${CONTAINER:-subspace}"
LOG="${REPO_DIR}/logs/exp2_tune.log"
mkdir -p "${REPO_DIR}/logs"

# List of "engines:gpu_memory". Candidates for 16GB-class GPUs.
CONFIGS="${CONFIGS:-1:0.85 2:0.40 2:0.45 3:0.29 4:0.22}"

echo "=== TUNE START $(date '+%F %T') ===" >> "$LOG"

for cfg in ${CONFIGS}; do
  N="${cfg%%:*}"
  G="${cfg##*:}"
  OUT="results/ablation/2_cost/_tune/n${N}_g${G}"
  echo "=================== TUNE engines=${N} gpu_mem=${G} ===================" >> "$LOG"
  docker exec \
    -e HF_HOME=/workspace/.hf_cache \
    -e VLLM_SWAP_SPACE_GB=0 \
    -e VLLM_USE_V1=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    "$CONTAINER" bash -lc "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_cost.py \
  --method tl --train_samples 200 --population_size 24 \
  --max_tokens 256 --skip_ensemble \
  --num_engines ${N} --gpu_memory ${G} \
  --output_dir ${OUT}
" >> "$LOG" 2>&1
  echo "=================== DONE engines=${N} gpu_mem=${G} (exit=$?) ===================" >> "$LOG"
done

echo "=== TUNE END $(date '+%F %T') ===" >> "$LOG"
