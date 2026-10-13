#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

N="${N:-1000}"
SEEDS="${SEEDS:-42 1 2}"
CELLS="${CELLS:-O1 O2 O3 O4 O5 O6 O7 O8 O9 O10 O11 O12}"

if [ -z "${CONDA_PREFIX:-}" ]; then
    for _CONDA_SH in \
        "${CONDA_HOME:-}/etc/profile.d/conda.sh" \
        "${HOME}/miniconda3/etc/profile.d/conda.sh" \
        "${HOME}/anaconda3/etc/profile.d/conda.sh" \
        "/opt/conda/etc/profile.d/conda.sh"; do
        if [ -n "${_CONDA_SH}" ] && [ -f "${_CONDA_SH}" ]; then
            source "${_CONDA_SH}" && conda activate base && break
        fi
    done
fi
PYTHON="${PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export VLLM_NO_USAGE_STATS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OUTPUT_DIR="${OUTPUT_DIR:-results/selective_perturbation}"

echo "============================================"
echo "Selective Perturbation FULL run"
echo "  Population:  ${N}"
echo "  Seeds:       ${SEEDS}"
echo "  Cells:       ${CELLS}"
echo "  num_engines: 1"
echo "  gpu_memory:  0.85"
echo "  CUDA:        ${CUDA_VISIBLE_DEVICES}"
echo "  Output:      ${OUTPUT_DIR}"
echo "============================================"

for SEED in ${SEEDS}; do
    for CELL in ${CELLS}; do
        echo ""
        echo "============================================"
        echo "Cell=${CELL}  Seed=${SEED}"
        echo "============================================"
        "${PYTHON}" ablation/selective_perturbation/run_selective.py \
            --cell "${CELL}" \
            --seed "${SEED}" \
            --population_size "${N}" \
            --num_engines 1 \
            --gpu_memory 0.85 \
            --output_dir "${OUTPUT_DIR}"
    done
done

echo ""
echo "============================================"
echo "ALL DONE — results under ${OUTPUT_DIR}/"
echo "============================================"
