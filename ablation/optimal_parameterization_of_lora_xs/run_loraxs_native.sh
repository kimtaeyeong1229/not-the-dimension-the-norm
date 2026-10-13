#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/../.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export VLLM_NO_USAGE_STATS=1

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DATASET="${DATASET:-gsm8k}"
TL_CONFIG="${TL_CONFIG:-tiny}"
RANK="${RANK:-2}"
SIGMA_VALUES="${SIGMA_VALUES:-0.01,0.05,0.1,0.5,1.0}"
POPULATION="${POPULATION:-1000}"
SEEDS="${SEEDS:-42}"
TREATMENTS="${1:-${TREATMENTS:-1,2}}"
NUM_ENGINES="${NUM_ENGINES:-1}"
TP="${TP:-1}"
GPU_MEMORY="${GPU_MEMORY:-0.85}"
PRECISION="${PRECISION:-bfloat16}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-200}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
OUT_DIR="${OUT_DIR:-results/optimal_parameterization_of_lora_xs}"

echo "=================================================================="
echo " Native LoRA-XS — R searched directly (no v·P)"
echo "=================================================================="
echo "  Model:        $MODEL"
echo "  Dataset:      $DATASET"
echo "  Config:       $TL_CONFIG  (rank=$RANK, search dim = n_groups × r²)"
echo "  σ_v sweep:    $SIGMA_VALUES"
echo "  Treatments:   $TREATMENTS"
echo "  Seeds:        $SEEDS"
echo "  Population:   $POPULATION"
echo "  Engines:      $NUM_ENGINES (TP=$TP)  gpu_memory=$GPU_MEMORY"
echo "  Output:       $OUT_DIR"
echo "=================================================================="

python -m ablation.optimal_parameterization_of_lora_xs.run_loraxs_native \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --tl_config "$TL_CONFIG" \
    --rank "$RANK" \
    --tl_sigma_values "$SIGMA_VALUES" \
    --population_size "$POPULATION" \
    --seeds "$SEEDS" \
    --treatments "$TREATMENTS" \
    --num_engines "$NUM_ENGINES" \
    --tp "$TP" \
    --gpu_memory "$GPU_MEMORY" \
    --precision "$PRECISION" \
    --train_samples "$TRAIN_SAMPLES" \
    --max_tokens "$MAX_TOKENS" \
    --output_dir "$OUT_DIR"
