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

V9_EPISODES="${V9_EPISODES:-6500}"
V9_MAX_SAMPLES="${V9_MAX_SAMPLES:-6000000}"
V9_VALUE_TRAIN_SAMPLES="${V9_VALUE_TRAIN_SAMPLES:-1500000}"
V9_VALUE_EPOCHS="${V9_VALUE_EPOCHS:-50}"
V9_BC_EPOCHS="${V9_BC_EPOCHS:-500}"
V9_EVAL_SEEDS="${V9_EVAL_SEEDS:-100}"

RAW_DATASET="datasets/imitation/bail_v9_base_raw_seed9000.npz"
RAW_REPORT="datasets/imitation/bail_v9_base_raw_seed9000.report.json"
PREP_DATASET="datasets/imitation/bail_v9_base_win_top40_binary_seed9000.npz"
PREP_REPORT="datasets/imitation/bail_v9_base_win_top40_binary_seed9000.report.json"
VALUE_MODEL="models_imitation/bail_v9_base_upper_envelope_value.pt"
VALUE_REPORT="datasets/imitation/bail_v9_base_upper_envelope_value.report.json"
SELECTED_PREFIX="datasets/imitation/bail_v9_base_selected"
SELECTED_TOP10="datasets/imitation/bail_v9_base_selected_top10.npz"
SELECTED_TOP15="datasets/imitation/bail_v9_base_selected_top15.npz"
SELECTED_TOP20="datasets/imitation/bail_v9_base_selected_top20.npz"

BC_V9A="models_imitation/bc_bail_v9a_base_top10.zip"
BC_V9B="models_imitation/bc_bail_v9b_base_top15.zip"
BC_V9C="models_imitation/bc_bail_v9c_base_top20.zip"
BC_V9A_REPORT="models_imitation/bc_bail_v9a_base_top10.report.json"
BC_V9B_REPORT="models_imitation/bc_bail_v9b_base_top15.report.json"
BC_V9C_REPORT="models_imitation/bc_bail_v9c_base_top20.report.json"
TB_BC_DIR="lux_tensorboard/imitation_bc_v9"

EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v9_100seeds"
BC_ONLY_ROOT="$EVAL_ROOT/bc_only"
BC_ONLY_MODELS_DIR="models_imitation/bc_only_v9_for_eval"
SUBMISSION_BC_ONLY="submission_imitation_eval_bc_ppo_v9_bc_only_100seeds"

V6A_14M="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
V6A_125M="models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"
V3_12M="models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip"
LONG_BASE="models/long_horizon_vs_base.zip"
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

train_bc() {
  local dataset="$1"
  local output_model="$2"
  local report="$3"
  local seed="$4"
  local log_file="$5"
  local tb_dir="$6"

  if [[ -f "$output_model" ]]; then
    log_step "skip BC because $output_model exists"
    return 0
  fi

  require_file "$dataset"
  log_step "BC train $output_model from $dataset"
  "$PYTHON" -m imitation_pipeline.pretrain_imitation \
    --dataset "$dataset" \
    --output-model "$output_model" \
    --report "$report" \
    --opponent model:"$BASE_MODEL" \
    --reward-mode competitive \
    --epochs "$V9_BC_EPOCHS" \
    --bc-batch-size 4096 \
    --eval-batch-size 16384 \
    --bc-learning-rate 0.0001 \
    --validation-fraction 0.05 \
    --early-stop-patience 12 \
    --restore-best \
    --max-grad-norm 0.5 \
    --seed "$seed" \
    --device auto \
    --tensorboard-dir "$tb_dir" \
    > "$log_file" 2>&1

  require_file "$output_model"
}

log_step "checking V9 input models"
require_file "$BASE_MODEL"
require_file "$V6A_14M"
require_file "$V6A_125M"
require_file "$V3_12M"
require_file "$LONG_BASE"

if [[ -f "$RAW_DATASET" ]]; then
  log_step "skip V9 base-only raw trajectory collection because $RAW_DATASET exists"
else
  log_step "collect V9 base-specialized BAIL trajectories against base_model only"
  "$PYTHON" -m imitation_pipeline.collect_bail_v8_dataset \
    --experts \
      model:"$V6A_14M":0.55 \
      model:"$V6A_125M":0.25 \
      model:"$V3_12M":0.15 \
      model:"$LONG_BASE":0.05 \
    --opponents \
      model:"$BASE_MODEL":1.0 \
    --episodes "$V9_EPISODES" \
    --max-samples "$V9_MAX_SAMPLES" \
    --reward-mode competitive \
    --gamma 0.999 \
    --win-bonus 12.0 \
    --terminal-city-diff-coef 0.4 \
    --seed 9000 \
    --deterministic \
    --device cpu \
    --output "$RAW_DATASET" \
    --report "$RAW_REPORT" \
    > logs/v9_collect_base_raw_seed9000.log 2>&1
fi
require_file "$RAW_DATASET"

if [[ -f "$PREP_DATASET" ]]; then
  log_step "skip V9 episode-level filtering because $PREP_DATASET exists"
else
  log_step "prepare V9 binary-return dataset: wins plus top-score episodes"
  "$PYTHON" -m imitation_pipeline.prepare_bail_v9_dataset \
    --input "$RAW_DATASET" \
    --output "$PREP_DATASET" \
    --report "$PREP_REPORT" \
    --keep-mode win_or_top_score \
    --score-quantile 0.60 \
    --gamma 0.999 \
    --win-bonus 12.0 \
    --loss-penalty 12.0 \
    --tie-bonus 0.0 \
    --score-coef 0.4 \
    --score-scale 1000.0 \
    --score-clip 8.0 \
    --dense-coef 0.0 \
    > logs/v9_prepare_base_binary_dataset.log 2>&1
fi
require_file "$PREP_DATASET"

if [[ -f "$SELECTED_TOP10" && -f "$SELECTED_TOP15" && -f "$SELECTED_TOP20" && -f "$VALUE_MODEL" ]]; then
  log_step "skip V9 upper-envelope training/filtering because selected datasets already exist"
else
  log_step "train V9 base-only upper-envelope value model and filter top10/top15/top20 samples"
  "$PYTHON" -m imitation_pipeline.bail_upper_envelope_filter \
    --dataset "$PREP_DATASET" \
    --returns-key v9_returns \
    --value-model "$VALUE_MODEL" \
    --report "$VALUE_REPORT" \
    --output-prefix "$SELECTED_PREFIX" \
    --top-fractions 0.10 0.15 0.20 \
    --fraction-names top10 top15 top20 \
    --hidden-sizes 256,256 \
    --epochs "$V9_VALUE_EPOCHS" \
    --batch-size 8192 \
    --eval-batch-size 32768 \
    --learning-rate 0.0003 \
    --weight-decay 0.00001 \
    --penalty 1000 \
    --validation-fraction 0.05 \
    --early-stop-patience 6 \
    --max-grad-norm 1.0 \
    --value-train-samples "$V9_VALUE_TRAIN_SAMPLES" \
    --stratify object_action \
    --seed 9100 \
    --device cpu \
    > logs/v9_bail_base_upper_envelope_filter.log 2>&1
fi
require_file "$SELECTED_TOP10"
require_file "$SELECTED_TOP15"
require_file "$SELECTED_TOP20"

train_bc "$SELECTED_TOP10" "$BC_V9A" "$BC_V9A_REPORT" 9200 logs/v9a_bc_base_top10.log "$TB_BC_DIR/v9a_top10"
train_bc "$SELECTED_TOP15" "$BC_V9B" "$BC_V9B_REPORT" 9201 logs/v9b_bc_base_top15.log "$TB_BC_DIR/v9b_top15"
train_bc "$SELECTED_TOP20" "$BC_V9C" "$BC_V9C_REPORT" 9202 logs/v9c_bc_base_top20.log "$TB_BC_DIR/v9c_top20"

log_step "prepare V9 BC-only eval model links"
ln -sf ../bc_bail_v9a_base_top10.zip "$BC_ONLY_MODELS_DIR/bc_bail_v9a_base_top10_bc_only.zip"
ln -sf ../bc_bail_v9b_base_top15.zip "$BC_ONLY_MODELS_DIR/bc_bail_v9b_base_top15_bc_only.zip"
ln -sf ../bc_bail_v9c_base_top20.zip "$BC_ONLY_MODELS_DIR/bc_bail_v9c_base_top20_bc_only.zip"

log_step "evaluate V9 BC-only models over ${V9_EVAL_SEEDS} seeds"
if [[ -f "$BC_ONLY_ROOT/base_model/summary.csv" && -f "$BC_ONLY_ROOT/heuristic/summary.csv" ]]; then
  log_step "skip V9 BC-only eval because both summary.csv files already exist"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$BC_ONLY_MODELS_DIR" \
    --base-model "$BASE_MODEL" \
    --submission-root "$SUBMISSION_BC_ONLY" \
    --base-report-dir "$BC_ONLY_ROOT/base_model" \
    --heuristic-report-dir "$BC_ONLY_ROOT/heuristic" \
    --candidates \
      bc_bail_v9a_base_top10_bc_only \
      bc_bail_v9b_base_top15_bc_only \
      bc_bail_v9c_base_top20_bc_only \
    --opponents base_model heuristic \
    --seeds $(seq 0 $((V9_EVAL_SEEDS - 1))) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v9_bc_only_100seeds.log 2>&1
fi

log_step "done"
echo "Raw base-only BAIL dataset: $RAW_DATASET"
echo "Prepared binary-return dataset: $PREP_DATASET"
echo "Upper-envelope value model: $VALUE_MODEL"
echo "Selected top10 dataset: $SELECTED_TOP10"
echo "Selected top15 dataset: $SELECTED_TOP15"
echo "Selected top20 dataset: $SELECTED_TOP20"
echo "V9A BC model: $BC_V9A"
echo "V9B BC model: $BC_V9B"
echo "V9C BC model: $BC_V9C"
echo "BC-only reports: $BC_ONLY_ROOT"
