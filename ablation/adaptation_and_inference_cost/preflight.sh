#!/usr/bin/env bash
# Preflight before the main run: exercise only the **unverified paths** at minimal size.
#
# Already verified: tl path + ensemble (results/ablation/2_cost/_selftest)
# Unverified, checked here:
#   (A) --method fw  : full-weight perturb/restore + OOM check at n=2,g=0.40
#   (B) bench_grpo_cost.py : run_grpo.main() argument passing + peak mem measurement
#   (C) summarize_exp2.py  : summary table when tl/fw/grpo reports are mixed
#
# Run from a host tmux session:
#   tmux new-session -d -s mp-pre "bash ablation/adaptation_and_inference_cost/preflight.sh"
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER="${CONTAINER:-subspace}"
LOG="${REPO_DIR}/logs/exp2_preflight.log"
mkdir -p "${REPO_DIR}/logs"

# Verify with the same engine settings as the main run for a meaningful check (measured optimum in HARDWARE.md).
NUM_ENGINES="${NUM_ENGINES:-2}"
GPU_MEMORY="${GPU_MEMORY:-0.40}"
BASE=results/ablation/2_cost/_preflight

STATUS_FILE="${REPO_DIR}/logs/exp2_preflight_status.txt"
: > "$STATUS_FILE"

RUN() {  # RUN <name> <command inside container>
  echo "=================== $1 | $(date '+%F %T') ===================" >> "$LOG"
  docker exec \
    -e HF_HOME=/workspace/.hf_cache \
    -e VLLM_SWAP_SPACE_GB=0 \
    -e VLLM_USE_V1=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    "$CONTAINER" bash -lc "$2" >> "$LOG" 2>&1
  local rc=$?
  echo "=================== DONE: $1 (exit=${rc}) ===================" >> "$LOG"
  printf '%-28s exit=%d\n' "$1" "$rc" >> "$STATUS_FILE"
  return $rc
}

echo "=== PREFLIGHT START $(date '+%F %T') (engines=${NUM_ENGINES} gpu_mem=${GPU_MEMORY}) ===" >> "$LOG"

# ---------- (A) Full-Weight RandOpt path ----------
# Same scale as the main run's FW_POP=8 with a smaller train set, to check step cost/memory behavior.
RUN "A_fw_path" "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_cost.py \
  --method fw --seed 42 \
  --train_samples 8 --test_samples 8 \
  --population_size 4 --extrapolate_to 1000 \
  --ensemble_k '1,2' \
  --max_tokens 128 \
  --num_engines ${NUM_ENGINES} --gpu_memory ${GPU_MEMORY} \
  --output_dir ${BASE}/fw_seed42
"

# ---------- (B) GRPO cost wrapper ----------
# HF training path that uses no engine. Only checks argument passing and results.json integration.
RUN "B_grpo_wrapper" "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_grpo_cost.py \
  --bench_out ${BASE}/grpo_seed42 --label grpo_seed42 -- \
  --model Qwen/Qwen2.5-0.5B-Instruct --dataset gsm8k \
  --train_samples 8 --num_epochs 1 --group_size 2 \
  --max_new_tokens 64 --seed 42 \
  --skip_base_eval --skip_final_eval \
  --output_dir ${BASE}/grpo_seed42/run
"

# ---------- (C) Aggregation ----------
# Copy the _selftest results into the preflight tree to check that tl reports are aggregated too.
RUN "C_summarize" "
cd /workspace && mkdir -p ${BASE}/tl_seed42 \
  && cp -n results/ablation/2_cost/_selftest/cost_tl_seed42.json ${BASE}/tl_seed42/ 2>/dev/null; \
  python3 ablation/adaptation_and_inference_cost/summarize_exp2.py \
  --root ${BASE} --extrapolate_to 1000 \
  --out ablation/adaptation_and_inference_cost/_preflight_table.md
"

echo "=== PREFLIGHT END $(date '+%F %T') ===" >> "$LOG"
{
  echo "--- summary ---"
  cat "$STATUS_FILE"
} >> "$LOG"
