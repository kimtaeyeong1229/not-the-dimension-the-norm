#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

export VLLM_NO_USAGE_STATS=1
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-0}"

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-results/hyperparameter-sweep-smoke}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/smoke.stdout.log"

echo "==================================================================" | tee -a "$LOG_FILE"
echo "[smoke] Ablation 1 smoke test  $(date -Iseconds)"                    | tee -a "$LOG_FILE"
echo "  MODEL=$MODEL  OUTPUT_DIR=$OUTPUT_DIR"                              | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"

python -u ablation/hyperparameter-sweep/sweep.py \
    --model "$MODEL" \
    --dataset gsm8k \
    --seeds 42 \
    --configs O1_baseline \
    --num_engines 1 \
    --tp 1 \
    --precision bfloat16 \
    --gpu_memory "${GPU_MEMORY:-0.85}" \
    --max_tokens 256 \
    --smoke_population_cap 8 \
    --smoke_test_cap 16 \
    --output_dir "$OUTPUT_DIR" \
    2>&1 | tee -a "$LOG_FILE"

echo "[smoke] done. Inspect: $OUTPUT_DIR/Qwen2.5-0.5B-Instruct_gsm8k/seed_42/O1_baseline/steps/randopt.json"
