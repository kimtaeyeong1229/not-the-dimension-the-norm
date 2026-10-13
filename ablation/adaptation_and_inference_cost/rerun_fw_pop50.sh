#!/usr/bin/env bash
# Re-measure FW-RandOpt under the same conditions as TL.
#
# The first run measured FW only for step cost with pop=8 / ensemble_k='1', so K>1 ensemble
# cost was missing (K=10 is impossible with pop=8). TL uses pop=50 / K=1,5,10, so
# the "inference cost" row of the table was asymmetric. Only pop and K are matched to TL; the rest equals the first run.
#
# Previous pop=8 results are kept separately in results/ablation/2_cost/_fw_pop8/
# (the '_' prefix is excluded automatically by summarize_exp2.py).
# Whether s/step matches between pop=8 and pop=50 tests the "measure at small N, extrapolate linearly" assumption.
#
# Run from a host tmux session:
#   tmux new-session -d -s mp-fw50 "bash ablation/adaptation_and_inference_cost/rerun_fw_pop50.sh"
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER="${CONTAINER:-subspace}"
LOG="${REPO_DIR}/logs/exp2_fw50.log"
mkdir -p "${REPO_DIR}/logs"

# Values that must match the first run (run_exp2_cost.sh)
NUM_ENGINES="${NUM_ENGINES:-2}"
GPU_MEMORY="${GPU_MEMORY:-0.40}"
SEEDS="${SEEDS:-42 1 2}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-200}"
TEST_SAMPLES="${TEST_SAMPLES:-500}"
EXTRAP="${EXTRAP:-1000}"

# Changes to match TL (first run: FW_POP=8, ENSEMBLE_K='1')
FW_POP="${FW_POP:-50}"
ENSEMBLE_K="${ENSEMBLE_K:-1,5,10}"

BASE=results/ablation/2_cost

echo "=== FW50 START $(date '+%F %T') (pop=${FW_POP} K=${ENSEMBLE_K} engines=${NUM_ENGINES} gpu_mem=${GPU_MEMORY}) ===" >> "$LOG"

for seed in ${SEEDS}; do
  echo "=================== FW-RandOpt pop=${FW_POP} seed=${seed} | $(date '+%F %T') ===================" >> "$LOG"
  docker exec \
    -e HF_HOME=/workspace/.hf_cache \
    -e VLLM_SWAP_SPACE_GB=0 \
    -e VLLM_USE_V1=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    "$CONTAINER" bash -lc "
cd /workspace && python3 ablation/adaptation_and_inference_cost/bench_cost.py \
  --method fw --seed ${seed} \
  --train_samples ${TRAIN_SAMPLES} --test_samples ${TEST_SAMPLES} \
  --population_size ${FW_POP} --extrapolate_to ${EXTRAP} \
  --ensemble_k '${ENSEMBLE_K}' \
  --num_engines ${NUM_ENGINES} --gpu_memory ${GPU_MEMORY} \
  --output_dir ${BASE}/fw_seed${seed}
" >> "$LOG" 2>&1
  echo "=================== DONE: FW seed=${seed} (exit=$?) ===================" >> "$LOG"
done

# Re-aggregate (underscore directories are excluded automatically, so _fw_pop8 is not mixed in)
echo "=================== summarize | $(date '+%F %T') ===================" >> "$LOG"
docker exec -e HF_HOME=/workspace/.hf_cache "$CONTAINER" bash -lc "
cd /workspace && python3 ablation/adaptation_and_inference_cost/summarize_exp2.py \
  --root ${BASE} --extrapolate_to ${EXTRAP} \
  --out ablation/adaptation_and_inference_cost/cost_table.md
" >> "$LOG" 2>&1
echo "=================== DONE: summarize (exit=$?) ===================" >> "$LOG"

echo "=== FW50 END $(date '+%F %T') ===" >> "$LOG"
