#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DATASET="${DATASET:-gsm8k}"
SEEDS="${SEEDS:-42,1,2}"
CONFIGS="${CONFIGS:-O1_baseline,O2_K,O3_N100,O4_N500,O5_N2000,O6_ts50,O7_ts100,O8_ts500,O9_r1,O10_r4,O11_r8,O12_sigma_low,O13_sigma_high}"

NUM_ENGINES="${NUM_ENGINES:-4}"
TP="${TP:-1}"
GPU_MEMORY="${GPU_MEMORY:-0.24}"
VLLM_NUM_GPU_BLOCKS="${VLLM_NUM_GPU_BLOCKS:-80000}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
PRECISION="${PRECISION:-bfloat16}"

OUTPUT_DIR="${OUTPUT_DIR:-results/hyperparameter-sweep}"

export VLLM_NO_USAGE_STATS=1
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export VLLM_NUM_GPU_BLOCKS

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/sweep.stdout.log"

echo "==================================================================" | tee -a "$LOG_FILE"
echo "Ablation 1 sweep launch  $(date -Iseconds)"                          | tee -a "$LOG_FILE"
echo "  MODEL=$MODEL  DATASET=$DATASET"                                    | tee -a "$LOG_FILE"
echo "  SEEDS=$SEEDS"                                                      | tee -a "$LOG_FILE"
echo "  CONFIGS=$CONFIGS"                                                  | tee -a "$LOG_FILE"
echo "  NUM_ENGINES=$NUM_ENGINES  TP=$TP  GPU_MEMORY=$GPU_MEMORY"          | tee -a "$LOG_FILE"
echo "  VLLM_NUM_GPU_BLOCKS=$VLLM_NUM_GPU_BLOCKS  CUDA=$CUDA_DEVICES"      | tee -a "$LOG_FILE"
echo "  MAX_TOKENS=$MAX_TOKENS  PRECISION=$PRECISION"                      | tee -a "$LOG_FILE"
echo "  OUTPUT_DIR=$OUTPUT_DIR"                                            | tee -a "$LOG_FILE"
echo "==================================================================" | tee -a "$LOG_FILE"

python -u ablation/hyperparameter-sweep/sweep.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --seeds "$SEEDS" \
    --configs "$CONFIGS" \
    --num_engines "$NUM_ENGINES" \
    --tp "$TP" \
    --precision "$PRECISION" \
    --gpu_memory "$GPU_MEMORY" \
    --max_tokens "$MAX_TOKENS" \
    --output_dir "$OUTPUT_DIR" \
    2>&1 | tee -a "$LOG_FILE"
