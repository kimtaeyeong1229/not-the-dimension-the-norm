#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/../.."

MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
DATASET=${DATASET:-gsm8k}
LRS=${LRS:-"1e-7 1e-6 1e-5 1e-4 2e-4"}
SEEDS=${SEEDS:-"42 1 2"}
NUM_EPOCHS=${NUM_EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-64}
GROUP_SIZE=${GROUP_SIZE:-4}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-200}
TEST_SAMPLES=${TEST_SAMPLES:-}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
PYTHON=${PYTHON:-python}

MODEL_SHORT=$(basename "$MODEL")
OUT_BASE="results/grpo_baseline/${MODEL_SHORT}_${DATASET}"
mkdir -p "$OUT_BASE"

echo "== TinyLoRA+GRPO sweep =="
echo "model=$MODEL dataset=$DATASET"
echo "lrs=[$LRS] seeds=[$SEEDS]"
echo "epochs=$NUM_EPOCHS batch=$BATCH_SIZE group=$GROUP_SIZE train=$TRAIN_SAMPLES"
echo

for SEED in $SEEDS; do
    for LR in $LRS; do
        OUT_DIR="${OUT_BASE}/lr${LR}_seed${SEED}"
        if [[ -f "$OUT_DIR/results.json" ]]; then
            if "$PYTHON" -c "import json; d=json.load(open('$OUT_DIR/results.json')); exit(0 if d.get('final_accuracy') is not None else 1)" 2>/dev/null; then
                echo "[skip] $OUT_DIR (already complete)"
                continue
            fi
        fi
        echo "[run]  lr=$LR seed=$SEED -> $OUT_DIR"
        TEST_ARGS=""
        if [[ -n "$TEST_SAMPLES" ]]; then
            TEST_ARGS="--test_samples $TEST_SAMPLES"
        fi
        "$PYTHON" ablation/grpo_baseline/run_grpo.py \
            --model "$MODEL" \
            --dataset "$DATASET" \
            --lr "$LR" --seed "$SEED" \
            --num_epochs "$NUM_EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --group_size "$GROUP_SIZE" \
            --train_samples "$TRAIN_SAMPLES" \
            --max_new_tokens "$MAX_NEW_TOKENS" \
            --eval_batch_size "$EVAL_BATCH_SIZE" \
            $TEST_ARGS \
            --output_dir "$OUT_DIR"
        STATUS=$?
        if [[ $STATUS -ne 0 ]]; then
            echo "[fail] lr=$LR seed=$SEED exited with $STATUS — continuing"
        fi
    done
done

echo
echo "== Sweep done. Results: $OUT_BASE =="
