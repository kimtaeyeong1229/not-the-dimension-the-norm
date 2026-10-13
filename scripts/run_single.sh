#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:?Usage: $0 <model_name>}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
NUM_GPUS=$(echo "$CUDA_DEVICES" | awk -F',' '{print NF}')
POPULATION="${POPULATION:-1000}"
TL_CONFIGS="${TL_CONFIGS:-ultra_tiny,tiny,small,medium,large}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

MODEL_SHORT=$(echo "$MODEL" | awk -F'/' '{print $NF}')

echo "============================================"
echo "Model: $MODEL_SHORT"
echo "GPUs: $CUDA_DEVICES ($NUM_GPUS)"
echo "Population: $POPULATION"
echo "============================================"

python src/run_vllm.py \
    --model "$MODEL" \
    --dataset gsm8k \
    --train_samples 200 \
    --population_size "$POPULATION" \
    --tl_configs "$TL_CONFIGS" \
    --tl_sigma_values "0.01,0.05,0.1,0.5,1.0" \
    --fw_sigma_values "0.001,0.002,0.005" \
    --top_k_ratios "0.01,0.02,0.05,0.1" \
    --num_engines "$NUM_GPUS" \
    --max_tokens 1024 \
    --compare_fw \
    --seed 42 \
    --output_dir "$OUTPUT_DIR"
