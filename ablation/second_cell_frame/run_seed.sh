#!/usr/bin/env bash
set -uo pipefail
SEED="$1"; MEM="${2:-0.40}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$REPO/results/ablation/second_cell_frame/seed$SEED"; LOG="$REPO/results/ablation/second_cell_frame/logs/run_seed$SEED.log"
run () {  # name, command...
  local name="$1"; shift
  if [ -f "$OUT/$name/results.json" ] || ls "$OUT/$name"/*/results.json >/dev/null 2>&1; then echo "[$(date)] skip $name (done)" | tee -a "$LOG"; return; fi
  echo "[$(date)] start $name (seed $SEED, host $(hostname))" | tee -a "$LOG"
  docker run --rm --gpus all --ipc=host --net=host \
    -e HF_HOME=/workspace/.hf_cache -e VLLM_SWAP_SPACE_GB=0 -e PYTHONPATH=/workspace \
    -v "$REPO":/workspace -v "$OUT":/out subspace \
    bash -lc "cd /workspace && $*" >> "$LOG" 2>&1
  echo "[$(date)] end $name (exit $?)" | tee -a "$LOG"
}
mkdir -p "$OUT"
COMMON="--model Qwen/Qwen2.5-0.5B-Instruct --dataset math500 --train_samples 200 --population_size 1000 --seed $SEED --num_engines 2 --gpu_memory $MEM"
run svd_tiny       "python3 src/run_vllm.py $COMMON --tl_configs tiny --top_k_ratios 0.01,0.04,0.05,0.1 --output_dir /out/svd_tiny"
run r2_per_module  "python3 ablation/norm_matched_control/run_norm_matched.py $COMMON --mode per_module --output_dir /out/r2_per_module"
run r3_m_global    "python3 ablation/norm_matched_control/run_norm_matched.py $COMMON --mode global --map_type m --output_dir /out/r3_m_global"
echo "[$(date)] all done (seed $SEED)" | tee -a "$LOG"
