#!/usr/bin/env bash

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [[ $# -gt 0 ]]; then
    METHODS="$1"
else
    METHODS="${METHODS:-r3}"
fi
SEED="${SEED:-42}"
N="${N:-10}"
TEST_SAMPLES="${TEST_SAMPLES:-20}"

for METHOD in $METHODS; do
    echo "=========================================="
    echo "Smoke test:  method=$METHOD  seed=$SEED  N=$N  test=$TEST_SAMPLES"
    echo "=========================================="

    python run_ablation.py \
        --method "$METHOD" --seed "$SEED" \
        --num_engines 1 --gpu_memory 0.85 \
        --population_size "$N" \
        --sigma_values "0.05,0.1" \
        --top_k_ratios "0.1,0.2" \
        --test_samples "$TEST_SAMPLES" \
        --output_subdir "smoke_${METHOD}_seed${SEED}"

    REPO_ROOT="$(cd "$HERE/../.." && pwd)"
    OUT_DIR="$REPO_ROOT/results/importance-of-tinylora/Qwen2.5-0.5B-Instruct_gsm8k/smoke_${METHOD}_seed${SEED}"
    echo ""
    echo "Smoke output: $OUT_DIR/"
    ls -1 "$OUT_DIR/"
    echo ""
done
