#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
NUM_GPUS=$(echo "$CUDA_DEVICES" | awk -F',' '{print NF}')
POPULATION="${POPULATION:-1000}"
TL_CONFIGS="${TL_CONFIGS:-ultra_tiny,tiny,small,medium,large}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"

export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
export VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

MODELS=(
    "Qwen/Qwen2.5-0.5B-Instruct"
    "Qwen/Qwen2.5-1.5B-Instruct"
    "Qwen/Qwen2.5-3B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "Qwen/Qwen2.5-7B-Instruct"
    "allenai/OLMo-2-1124-7B-Instruct"
    "meta-llama/Llama-3.1-8B-Instruct"
)

echo "============================================"
echo "TinyLoRA-RandOpt Full Experiment Suite"
echo "  GPUs: $CUDA_DEVICES ($NUM_GPUS)"
echo "  Population: $POPULATION"
echo "  TinyLoRA configs: $TL_CONFIGS"
echo "  Output: $OUTPUT_DIR"
echo "  Models: ${#MODELS[@]}"
echo "  Resume: enabled (re-run to skip completed steps)"
echo "============================================"

FAILED=()

for MODEL in "${MODELS[@]}"; do
    MODEL_SHORT=$(echo "$MODEL" | awk -F'/' '{print $NF}')
    echo ""
    echo "============================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting: $MODEL_SHORT"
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
        --output_dir "$OUTPUT_DIR" \
        2>&1 | tee -a "${OUTPUT_DIR}/${MODEL_SHORT}_gsm8k/experiment.log" || {
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED: $MODEL_SHORT"
            FAILED+=("$MODEL_SHORT")
            continue
        }

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $MODEL_SHORT"
done

echo ""
echo "============================================"
echo "ALL MODELS COMPLETE"
echo "============================================"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed models: ${FAILED[*]}"
else
    echo "All models succeeded!"
fi
