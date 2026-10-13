#!/usr/bin/env bash

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

SEEDS=${SEEDS:-"42 1 2"}
METHODS=${METHODS:-"r1 r2 r3 r4"}
NUM_ENGINES=${NUM_ENGINES:-1}
GPU_MEMORY=${GPU_MEMORY:-0.85}
POPULATION_SIZE=${POPULATION_SIZE:-1000}

SKIP_R1_SEED42=${SKIP_R1_SEED42:-1}

echo "=========================================="
echo "Ablation 3: Importance of TinyLoRA (2x2 factorial)"
echo "  SEEDS=$SEEDS"
echo "  METHODS=$METHODS"
echo "  NUM_ENGINES=$NUM_ENGINES, GPU_MEMORY=$GPU_MEMORY"
echo "  POPULATION_SIZE=$POPULATION_SIZE"
echo "  SKIP_R1_SEED42=$SKIP_R1_SEED42"
echo "=========================================="

for seed in $SEEDS; do
    for method in $METHODS; do
        if [[ "$method" == "r1" && "$seed" == "42" && "$SKIP_R1_SEED42" == "1" ]]; then
            echo ""
            echo "--- SKIP: R1 seed=42  (reusing main's tl_randopt_tiny.json) ---"
            continue
        fi
        echo ""
        echo "--- RUN: method=$method  seed=$seed ---"
        python run_ablation.py \
            --method "$method" --seed "$seed" \
            --num_engines "$NUM_ENGINES" --gpu_memory "$GPU_MEMORY" \
            --population_size "$POPULATION_SIZE"
    done
done

REPO_ROOT="$(cd "$HERE/../.." && pwd)"
OUT_BASE="$REPO_ROOT/results/importance-of-tinylora/Qwen2.5-0.5B-Instruct_gsm8k"
echo ""
echo "All runs complete."
echo "Results: $OUT_BASE/"
ls -1 "$OUT_BASE/" 2>/dev/null || true
