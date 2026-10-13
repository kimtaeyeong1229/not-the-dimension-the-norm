#!/usr/bin/env bash
# MeZO (zeroth-order) in TinyLoRA subspace — seeds {42,1,2}
#
# Match the query budget to Subspace:
#   Subspace : N=1000 perturbation x n_fit=200  = 200,000 forward pass
#   MeZO       : 500 steps x 2 eval x n_fit=200   = 200,000 forward pass
#
# MeZO steps depend on each other sequentially, so the population cannot be parallelized as in Subspace.
# Within a step, f(v+eps z) and f(v-eps z) are independent, so they run on 2 engines.
#
# Run from a host tmux session:
#   tmux new-session -d -s mp-mezo "bash ablation/zeroth_order_baselines/run_all.sh"
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER="${CONTAINER:-subspace}"
LOG="${REPO_DIR}/logs/exp6_mezo.log"
mkdir -p "${REPO_DIR}/logs"

# Engine settings were measured to have no effect on results: base test accuracy with
# 1 engine/0.85 and 2 engines/0.40 was identical to the last digit (0.44200151630022744).
# (The 0.83%p gap from the base 0.4337 of the original paper run comes from environment
#  differences such as the vLLM version: the original pinned vllm 0.7.3, this container uses 0.8.5. See README "Limitations".)
# So the faster setting is used (2 engines, f(v+eps z)/f(v-eps z) in parallel within a step).
NUM_ENGINES="${NUM_ENGINES:-2}"
GPU_MEMORY="${GPU_MEMORY:-0.40}"
SEEDS="${SEEDS:-42 1 2}"

TRAIN_SAMPLES="${TRAIN_SAMPLES:-200}"
# The original Subspace run (results/Qwen2.5-0.5B-Instruct_gsm8k/args.json) used test_samples=None,
# i.e. the full GSM8K test set (1319 items). It must match for a direct accuracy comparison.
TEST_SAMPLES="${TEST_SAMPLES:-}"
STEPS="${STEPS:-500}"
EPSILON="${EPSILON:-0.05}"
LR="${LR:-0.05}"
EVAL_EVERY="${EVAL_EVERY:-50}"

BASE=results/ablation/6_zeroth_order

# If TEST_SAMPLES is empty, the argument is not passed at all (= None = full 1319 items).
TEST_ARG=""
if [ -n "${TEST_SAMPLES}" ]; then
  TEST_ARG="--test_samples ${TEST_SAMPLES}"
fi

echo "=== MEZO START $(date '+%F %T') (steps=${STEPS} eps=${EPSILON} lr=${LR}) ===" >> "$LOG"

for seed in ${SEEDS}; do
  echo "=================== MeZO seed=${seed} | $(date '+%F %T') ===================" >> "$LOG"
  docker exec \
    -e HF_HOME=/workspace/.hf_cache \
    -e VLLM_SWAP_SPACE_GB=0 \
    -e VLLM_USE_V1=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    "$CONTAINER" bash -lc "
cd /workspace && python3 ablation/zeroth_order_baselines/run_mezo.py \
  --seed ${seed} \
  --train_samples ${TRAIN_SAMPLES} ${TEST_ARG} \
  --steps ${STEPS} --epsilon ${EPSILON} --lr ${LR} \
  --eval_every ${EVAL_EVERY} \
  --num_engines ${NUM_ENGINES} --gpu_memory ${GPU_MEMORY} \
  --output_dir ${BASE}/mezo_seed${seed}
" >> "$LOG" 2>&1
  echo "=================== DONE: MeZO seed=${seed} (exit=$?) ===================" >> "$LOG"
done

echo "=== MEZO END $(date '+%F %T') ===" >> "$LOG"
