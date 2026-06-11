#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2"
PYTHON="/home/kinova/anaconda3/envs/kaggle/bin/python"
cd "$PROJECT_DIR"

export PATH="/home/kinova/anaconda3/envs/kaggle/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

V8_EPISODES="${V8_EPISODES:-5500}"
V8_MAX_SAMPLES="${V8_MAX_SAMPLES:-7500000}"
V8_VALUE_TRAIN_SAMPLES="${V8_VALUE_TRAIN_SAMPLES:-1500000}"
V8_VALUE_EPOCHS="${V8_VALUE_EPOCHS:-50}"
V8_BC_EPOCHS="${V8_BC_EPOCHS:-500}"
V8_EVAL_SEEDS="${V8_EVAL_SEEDS:-100}"

RAW_DATASET="datasets/imitation/bail_v8_raw_seed8000.npz"
RAW_REPORT="datasets/imitation/bail_v8_raw_seed8000.report.json"
VALUE_MODEL="models_imitation/bail_v8_upper_envelope_value.pt"
VALUE_REPORT="datasets/imitation/bail_v8_upper_envelope_value.report.json"
SELECTED_PREFIX="datasets/imitation/bail_v8_selected"
SELECTED_TOP25="datasets/imitation/bail_v8_selected_top25.npz"
SELECTED_TOP35="datasets/imitation/bail_v8_selected_top35.npz"

BC_V8A="models_imitation/bc_bail_v8a_top25.zip"
BC_V8B="models_imitation/bc_bail_v8b_top35.zip"
BC_V8A_REPORT="models_imitation/bc_bail_v8a_top25.report.json"
BC_V8B_REPORT="models_imitation/bc_bail_v8b_top35.report.json"
TB_BC_DIR="lux_tensorboard/imitation_bc_v8"

EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v8_100seeds"
BC_ONLY_ROOT="$EVAL_ROOT/bc_only"
BC_ONLY_MODELS_DIR="models_imitation/bc_only_v8_for_eval"
SUBMISSION_BC_ONLY="submission_imitation_eval_bc_ppo_v8_bc_only_100seeds"

V6A_14M="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
V6A_125M="models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"
V3_12M="models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip"
V4_14M="models_imitation/finetuned_v4/bc_v4_balanced_expert_14000000.zip"
LONG_BASE="models/long_horizon_vs_base.zip"
GAMMA_BASE="models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
HEURISTIC_MODEL="models/heuristic_model.zip"
BASE_MODEL="models/base_model.zip"

mkdir -p \
  logs \
  datasets/imitation \
  models_imitation \
  "$TB_BC_DIR" \
  "$BC_ONLY_MODELS_DIR" \
  "$BC_ONLY_ROOT/base_model" \
  "$BC_ONLY_ROOT/heuristic"

log_step() {
  echo
  echo "[$(date '+%F %T')] $*"
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[error] missing required file: $path" >&2
    exit 1
  fi
}

log_step "checking V8 input models"
require_file "$BASE_MODEL"
require_file "$LONG_BASE"
require_file "$GAMMA_BASE"
require_file "$HEURISTIC_MODEL"
require_file "$V6A_14M"
require_file "$V6A_125M"
require_file "$V3_12M"
require_file "$V4_14M"

if [[ -f "$RAW_DATASET" ]]; then
  log_step "skip BAIL-style raw trajectory collection because $RAW_DATASET exists"
else
  log_step "collect V8 BAIL-style trajectories with Monte Carlo returns"
  "$PYTHON" -m imitation_pipeline.collect_bail_v8_dataset \
    --experts \
      model:"$V6A_14M":0.32 \
      model:"$V6A_125M":0.22 \
      model:"$V3_12M":0.17 \
      model:"$V4_14M":0.10 \
      model:"$LONG_BASE":0.09 \
      model:"$GAMMA_BASE":0.04 \
      model:"$HEURISTIC_MODEL":0.06 \
    --opponents \
      model:"$BASE_MODEL":0.65 \
      heuristic:0.10 \
      model:"$V6A_14M":0.10 \
      model:"$V6A_125M":0.08 \
      model:"$V3_12M":0.07 \
    --episodes "$V8_EPISODES" \
    --max-samples "$V8_MAX_SAMPLES" \
    --reward-mode competitive \
    --gamma 0.999 \
    --win-bonus 5.0 \
    --terminal-city-diff-coef 0.1 \
    --seed 8000 \
    --deterministic \
    --device cpu \
    --output "$RAW_DATASET" \
    --report "$RAW_REPORT" \
    > logs/v8_collect_bail_raw_seed8000.log 2>&1
fi
require_file "$RAW_DATASET"

if [[ -f "$SELECTED_TOP25" && -f "$SELECTED_TOP35" && -f "$VALUE_MODEL" ]]; then
  log_step "skip BAIL upper-envelope training/filtering because selected datasets already exist"
else
  log_step "train BAIL upper-envelope value model and filter top25/top35 samples"
  "$PYTHON" -m imitation_pipeline.bail_upper_envelope_filter \
    --dataset "$RAW_DATASET" \
    --value-model "$VALUE_MODEL" \
    --report "$VALUE_REPORT" \
    --output-prefix "$SELECTED_PREFIX" \
    --top-fractions 0.25 0.35 \
    --fraction-names top25 top35 \
    --hidden-sizes 256,256 \
    --epochs "$V8_VALUE_EPOCHS" \
    --batch-size 8192 \
    --eval-batch-size 32768 \
    --learning-rate 0.0003 \
    --weight-decay 0.00001 \
    --penalty 1000 \
    --validation-fraction 0.05 \
    --early-stop-patience 6 \
    --max-grad-norm 1.0 \
    --value-train-samples "$V8_VALUE_TRAIN_SAMPLES" \
    --stratify object_action \
    --seed 8100 \
    --device cpu \
    > logs/v8_bail_upper_envelope_filter.log 2>&1
fi
require_file "$SELECTED_TOP25"
require_file "$SELECTED_TOP35"

if [[ -f "$BC_V8A" ]]; then
  log_step "skip V8A top25 BC because $BC_V8A exists"
else
  log_step "BC train V8A top25 BAIL-selected dataset"
  "$PYTHON" -m imitation_pipeline.pretrain_imitation \
    --dataset "$SELECTED_TOP25" \
    --output-model "$BC_V8A" \
    --report "$BC_V8A_REPORT" \
    --opponent model:"$BASE_MODEL" \
    --reward-mode competitive \
    --epochs "$V8_BC_EPOCHS" \
    --bc-batch-size 4096 \
    --eval-batch-size 16384 \
    --bc-learning-rate 0.0001 \
    --validation-fraction 0.05 \
    --early-stop-patience 12 \
    --restore-best \
    --max-grad-norm 0.5 \
    --seed 8200 \
    --device auto \
    --tensorboard-dir "$TB_BC_DIR/v8a_top25" \
    > logs/v8a_bc_bail_top25.log 2>&1
fi
require_file "$BC_V8A"

if [[ -f "$BC_V8B" ]]; then
  log_step "skip V8B top35 BC because $BC_V8B exists"
else
  log_step "BC train V8B top35 BAIL-selected dataset"
  "$PYTHON" -m imitation_pipeline.pretrain_imitation \
    --dataset "$SELECTED_TOP35" \
    --output-model "$BC_V8B" \
    --report "$BC_V8B_REPORT" \
    --opponent model:"$BASE_MODEL" \
    --reward-mode competitive \
    --epochs "$V8_BC_EPOCHS" \
    --bc-batch-size 4096 \
    --eval-batch-size 16384 \
    --bc-learning-rate 0.0001 \
    --validation-fraction 0.05 \
    --early-stop-patience 12 \
    --restore-best \
    --max-grad-norm 0.5 \
    --seed 8201 \
    --device auto \
    --tensorboard-dir "$TB_BC_DIR/v8b_top35" \
    > logs/v8b_bc_bail_top35.log 2>&1
fi
require_file "$BC_V8B"

log_step "prepare BC-only eval model links"
ln -sf ../bc_bail_v8a_top25.zip "$BC_ONLY_MODELS_DIR/bc_bail_v8a_top25_bc_only.zip"
ln -sf ../bc_bail_v8b_top35.zip "$BC_ONLY_MODELS_DIR/bc_bail_v8b_top35_bc_only.zip"

log_step "evaluate V8 BC-only models over ${V8_EVAL_SEEDS} seeds"
if [[ -f "$BC_ONLY_ROOT/base_model/summary.csv" && -f "$BC_ONLY_ROOT/heuristic/summary.csv" ]]; then
  log_step "skip V8 BC-only eval because both summary.csv files already exist"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$BC_ONLY_MODELS_DIR" \
    --base-model "$BASE_MODEL" \
    --submission-root "$SUBMISSION_BC_ONLY" \
    --base-report-dir "$BC_ONLY_ROOT/base_model" \
    --heuristic-report-dir "$BC_ONLY_ROOT/heuristic" \
    --candidates \
      bc_bail_v8a_top25_bc_only \
      bc_bail_v8b_top35_bc_only \
    --opponents base_model heuristic \
    --seeds $(seq 0 $((V8_EVAL_SEEDS - 1))) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v8_bc_only_100seeds.log 2>&1
fi

log_step "done"
echo "Raw BAIL dataset: $RAW_DATASET"
echo "Upper-envelope value model: $VALUE_MODEL"
echo "Selected top25 dataset: $SELECTED_TOP25"
echo "Selected top35 dataset: $SELECTED_TOP35"
echo "V8A BC model: $BC_V8A"
echo "V8B BC model: $BC_V8B"
echo "BC-only reports: $BC_ONLY_ROOT"
