#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

PYTHON=${PYTHON:-python}
MODEL_SHORT=Qwen2.5-0.5B-Instruct
OUT_BASE="results/grpo_optparam/${MODEL_SHORT}_gsm8k"
TREATMENTS=${TREATMENTS:-"uniform_mean_s rand_orth_uv"}

echo "== TinyLoRA+GRPO non-SVD parameterization =="
echo "treatments=[$TREATMENTS]  config=FLOP-matched(G8/25ep/KL0.001/lr2e-4)  seed=42"
echo

for T in $TREATMENTS; do
    OUT_DIR="${OUT_BASE}/treatment_${T}_flopmatched_seed42"
    if [[ -f "$OUT_DIR/results.json" ]] && \
       "$PYTHON" -c "import json,sys;d=json.load(open('$OUT_DIR/results.json'));sys.exit(0 if d.get('final_accuracy') is not None else 1)" 2>/dev/null; then
        echo "[skip] $T (already complete)"
        continue
    fi
    echo "[run]  $T -> $OUT_DIR  ($(date '+%F %T'))"
    "$PYTHON" ablation/grpo_optparam/run_grpo_treatment.py --treatment "$T"
    echo "[done] $T exit=$? ($(date '+%F %T'))"
done

echo
echo "== sweep done =="
