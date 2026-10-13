#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
POPULATION="${POPULATION:-1000}"
TL_CONFIGS="${TL_CONFIGS:-ultra_tiny,tiny,small,medium,large}"
TL_SIGMAS="${TL_SIGMAS:-0.01,0.05,0.1,0.5,1.0}"
FW_SIGMAS="${FW_SIGMAS:-0.0005,0.001,0.002}"
TOP_K_RATIOS="${TOP_K_RATIOS:-0.01,0.04,0.05,0.1}"
NUM_ENGINES="${NUM_ENGINES:-1}"
GPU_MEMORY="${GPU_MEMORY:-0.85}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES:-0}"
export VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

MODEL_SHORT=$(echo "$MODEL" | awk -F'/' '{print $NF}')

BENCHMARKS=(
    "rocstories"
    "uspto50k"
    "countdown"
    "gsm8k"
    "math500"
    "olympiadbench"
    "mbpp"
)

echo "============================================"
echo "TinyLoRA-RandOpt Full Benchmark Suite"
echo "  Model: $MODEL_SHORT"
echo "  Population: $POPULATION"
echo "  TL configs: $TL_CONFIGS"
echo "  Benchmarks: ${BENCHMARKS[*]}"
echo "  Output: $OUTPUT_DIR"
echo "============================================"

FAILED=()
COMPLETED=()

for DATASET in "${BENCHMARKS[@]}"; do
    RESULT_DIR="${OUTPUT_DIR}/${MODEL_SHORT}_${DATASET}"

    if [ -f "${RESULT_DIR}/results.json" ]; then
        echo ""
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: ${DATASET} (already completed)"
        COMPLETED+=("$DATASET")
        continue
    fi

    echo ""
    echo "============================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting: ${DATASET}"
    echo "============================================"

    python src/run_vllm.py \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --train_samples 200 \
        --population_size "$POPULATION" \
        --tl_configs "$TL_CONFIGS" \
        --tl_sigma_values "$TL_SIGMAS" \
        --fw_sigma_values "$FW_SIGMAS" \
        --top_k_ratios "$TOP_K_RATIOS" \
        --num_engines "$NUM_ENGINES" \
        --gpu_memory "$GPU_MEMORY" \
        --compare_fw \
        --seed "$SEED" \
        --output_dir "$OUTPUT_DIR" \
        2>&1 | tee -a "${RESULT_DIR}/experiment.log" || {
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED: ${DATASET}"
            FAILED+=("$DATASET")
            ray stop --force 2>/dev/null || true
            sleep 5
            continue
        }

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: ${DATASET}"
    COMPLETED+=("$DATASET")

    ray stop --force 2>/dev/null || true
    sleep 5
done

echo ""
echo "============================================"
echo "ALL BENCHMARKS COMPLETE"
echo "============================================"
echo "Completed: ${COMPLETED[*]}"
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed: ${FAILED[*]}"
else
    echo "All benchmarks succeeded!"
fi
