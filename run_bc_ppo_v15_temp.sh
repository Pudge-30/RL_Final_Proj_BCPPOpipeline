#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2"
PYTHON="/home/kinova/anaconda3/envs/kaggle/bin/python"

cd "$PROJECT_DIR"

export PATH="/home/kinova/anaconda3/envs/kaggle/bin:$PATH"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

mkdir -p logs

EXTRA_ARGS=(--resume-stage1-existing)
if [[ "${V15_SMOKE_TEST:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--smoke-test --max-starts 1 --max-variants 1 --max-steps-per-variant 1 --sleep-between-matches 0.1)
fi

"$PYTHON" -m imitation_pipeline.v15_champion_challenger "${EXTRA_ARGS[@]}" "$@"
