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

MODEL_NAME="bc_v6a_from_v3_14000000"
MODEL_PATH="models_imitation/finetuned_v6/${MODEL_NAME}.zip"
BASE_MODEL="models/base_model.zip"
REPORT_ROOT="agent_eval_reports/bc_v6a14_eval_800seeds"
SUBMISSION_ROOT="submission_imitation_eval_v6a14_800seeds"

mkdir -p logs "$REPORT_ROOT/base_model" "$REPORT_ROOT/heuristic_unused"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "[error] missing model: $MODEL_PATH" >&2
  exit 1
fi

if [[ ! -f "$BASE_MODEL" ]]; then
  echo "[error] missing base model: $BASE_MODEL" >&2
  exit 1
fi

echo "[$(date '+%F %T')] evaluating ${MODEL_NAME} vs base_model, seeds=0..799"
echo "[output] ${REPORT_ROOT}/base_model"

"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir models_imitation/finetuned_v6 \
  --base-model "$BASE_MODEL" \
  --submission-root "$SUBMISSION_ROOT" \
  --base-report-dir "$REPORT_ROOT/base_model" \
  --heuristic-report-dir "$REPORT_ROOT/heuristic_unused" \
  --candidates "$MODEL_NAME" \
  --opponents base_model \
  --seeds $(seq -s " " 0 799) \
  --sleep-between-matches 1.0 \
  --keep-existing-submissions

echo "[$(date '+%F %T')] done"
echo "[summary] ${REPORT_ROOT}/base_model/summary.csv"
echo "[results] ${REPORT_ROOT}/base_model/results.json"
