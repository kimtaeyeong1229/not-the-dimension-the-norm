#!/usr/bin/env bash
# Efficiency cost measurement
#   Fixed cell: Qwen2.5-0.5B-Instruct × GSM8K, seeds {42,1,2}
#   Three methods compared: Subspace(TL-RandOpt) / Full-Weight RandOpt / TinyLoRA+GRPO
#
# Run from a host tmux session:
#   tmux new-session -d -s mp-exp2 "bash ablation/adaptation_and_inference_cost/run_all.sh"
#
# Use a separate --output_dir per config (sharing a dir causes step collisions and skips).
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER="${CONTAINER:-subspace}"
LOG="${REPO_DIR}/logs/exp2_cost.log"
mkdir -p "${REPO_DIR}/logs"

# Measured optimum on this machine (RTX 4070 Ti SUPER 16GB); see HARDWARE.md
NUM_ENGINES="${NUM_ENGINES:-2}"
GPU_MEMORY="${GPU_MEMORY:-0.40}"
SEEDS="${SEEDS:-42 1 2}"

# Use the same generation length as the paper ablations (GSM8K default max_tokens=1024).
TRAIN_SAMPLES="${TRAIN_SAMPLES:-200}"
TEST_SAMPLES="${TEST_SAMPLES:-500}"
TL_POP="${TL_POP:-50}"        # reduced population for cost measurement (total time extrapolated to N=1000)
FW_POP="${FW_POP:-8}"         # smaller for FW due to its high cost (linear extrapolation)
EXTRAP="${EXTRAP:-1000}"
ENSEMBLE_K="${ENSEMBLE_K:-1,5,10}"

BASE=results/ablation/2_cost

RUN() {  # RUN <description> <command inside container>
  echo "=================== $1 | $(date '+%F %T') ===================" >> "$LOG"
  docker exec \
    -e HF_HOME=/workspace/.hf_cache \
    -e VLLM_SWAP_SPACE_GB=0 \
    -e VLLM_USE_V1=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    "$CONTAINER" bash -lc "$2" >> "$LOG" 2>&1
  echo "=================== DONE: $1 (exit=$?) ===================" >> "$LOG"
}

echo "=== EXP2 START $(date '+%F %T') (engines=${NUM_ENGINES} gpu_mem=${GPU_MEMORY}) ===" >> "$LOG"

# ---------- (1) Subspace: TL-RandOpt ----------
for seed in ${SEEDS}; do
  RUN "TL-RandOpt seed=${seed}" "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_cost.py \
  --method tl --seed ${seed} \
  --train_samples ${TRAIN_SAMPLES} --test_samples ${TEST_SAMPLES} \
  --population_size ${TL_POP} --extrapolate_to ${EXTRAP} \
  --ensemble_k '${ENSEMBLE_K}' \
  --num_engines ${NUM_ENGINES} --gpu_memory ${GPU_MEMORY} \
  --output_dir ${BASE}/tl_seed${seed}
"
done

# ---------- (2) Full-Weight RandOpt (small N + linear extrapolation) ----------
for seed in ${SEEDS}; do
  RUN "FW-RandOpt seed=${seed}" "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_cost.py \
  --method fw --seed ${seed} \
  --train_samples ${TRAIN_SAMPLES} --test_samples ${TEST_SAMPLES} \
  --population_size ${FW_POP} --extrapolate_to ${EXTRAP} \
  --ensemble_k '1' \
  --num_engines ${NUM_ENGINES} --gpu_memory ${GPU_MEMORY} \
  --output_dir ${BASE}/fw_seed${seed}
"
done

# ---------- (3) TinyLoRA + GRPO (gradient training cost) ----------
# HF-only training, independent of the engines. Since the goal is cost measurement, it is reduced to 1 epoch / max_new=256
# and extrapolated linearly to the paper setting (3 epochs). eval is not a cost item, so it is skipped.
for seed in ${SEEDS}; do
  RUN "GRPO seed=${seed}" "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_grpo_cost.py \
  --bench_out ${BASE}/grpo_seed${seed} --label grpo_seed${seed} -- \
  --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
  --train_samples ${TRAIN_SAMPLES} --num_epochs 1 --group_size 4 \
  --max_new_tokens 256 --seed ${seed} \
  --skip_base_eval --skip_final_eval \
  --output_dir ${BASE}/grpo_seed${seed}/run
"
done

# ---------- (4) Aggregation ----------
RUN "summarize" "
cd /workspace && python3 ablation/adaptation_and_inference_cost/summarize_exp2.py \
  --root ${BASE} --extrapolate_to ${EXTRAP} \
  --out ablation/adaptation_and_inference_cost/cost_table.md
"

echo "=== EXP2 END $(date '+%F %T') ===" >> "$LOG"
