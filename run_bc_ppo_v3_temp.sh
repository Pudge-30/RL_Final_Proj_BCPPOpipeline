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

DATASET="datasets/imitation/heuristic_model_oriented_v3_seed3000.npz"
DATASET_REPORT="datasets/imitation/heuristic_model_oriented_v3_seed3000.report.json"
BC_MODEL="models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip"
BC_REPORT="models_imitation/bc_heuristic_model_oriented_v3_seed3000.report.json"
FINETUNE_DIR="models_imitation/finetuned_v3"
TB_BC_DIR="lux_tensorboard/imitation_bc_v3"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v3"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v3_100seeds/all_checkpoints"
SUBMISSION_ROOT="submission_imitation_eval_bc_ppo_v3_100seeds"

mkdir -p logs datasets/imitation models_imitation "$FINETUNE_DIR" "$TB_BC_DIR" "$TB_PPO_DIR" "$EVAL_ROOT/base_model" "$EVAL_ROOT/heuristic"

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

train_stage() {
  local run_name="$1"
  local pretrained="$2"
  local schedule="$3"
  local opponent="$4"
  local run_id="$5"
  local output_model="$FINETUNE_DIR/${run_name}.zip"
  local log_file="logs/${run_name}.log"

  if [[ -f "$output_model" ]]; then
    log_step "skip PPO $run_name because $output_model exists"
    return 0
  fi

  require_file "$pretrained"
  log_step "train PPO $run_name from $pretrained schedule=$schedule"
  "$PYTHON" -m imitation_pipeline.finetune_from_bc \
    --pretrained-model "$pretrained" \
    --run-name "$run_name" \
    --schedule "$schedule" \
    --opponent "$opponent" \
    --run-id "$run_id" \
    "${COMMON_PPO_ARGS[@]}" \
    > "$log_file" 2>&1

  require_file "$output_model"
}

log_step "checking expert and opponent models"
require_file models/heuristic_model.zip
require_file models/long_horizon_vs_base.zip
require_file models/long_horizon_vs_heuristic.zip
require_file models/base_model.zip

if [[ -f "$DATASET" ]]; then
  log_step "skip dataset collection because $DATASET exists"
else
  log_step "collect v3 imitation dataset"
  "$PYTHON" -m imitation_pipeline.collect_imitation_dataset \
    --experts \
      model:models/heuristic_model.zip:0.70 \
      model:models/long_horizon_vs_base.zip:0.20 \
      model:models/long_horizon_vs_heuristic.zip:0.10 \
    --opponent model:models/base_model.zip \
    --reward-mode competitive \
    --episodes 3000 \
    --seed 3000 \
    --deterministic \
    --device cpu \
    --output "$DATASET" \
    --report "$DATASET_REPORT" \
    > logs/v3_collect_heuristic_model_oriented_seed3000.log 2>&1
fi
require_file "$DATASET"

if [[ -f "$BC_MODEL" ]]; then
  log_step "skip BC pretrain because $BC_MODEL exists"
else
  log_step "BC pretrain v3"
  "$PYTHON" -m imitation_pipeline.pretrain_imitation \
    --dataset "$DATASET" \
    --output-model "$BC_MODEL" \
    --report "$BC_REPORT" \
    --opponent model:models/base_model.zip \
    --reward-mode competitive \
    --epochs 500 \
    --bc-batch-size 4096 \
    --eval-batch-size 16384 \
    --bc-learning-rate 0.0001 \
    --validation-fraction 0.05 \
    --early-stop-patience 12 \
    --restore-best \
    --max-grad-norm 0.5 \
    --seed 4000 \
    --device auto \
    --tensorboard-dir "$TB_BC_DIR" \
    > logs/v3_bc_pretrain_heuristic_model_oriented_seed3000.log 2>&1
fi
require_file "$BC_MODEL"

COMMON_PPO_ARGS=(
  --output-dir "$FINETUNE_DIR"
  --tensorboard-dir "$TB_PPO_DIR"
  --reward-mode competitive
  --checkpoint-freq 8192
  --device cpu
  --n-steps 8192
  --batch-size 2048
  --gamma 0.999
  --gae-lambda 0.98
  --clip-range 0.10
  --ent-coef 0.003
  --vf-coef 0.5
  --keep-work-dir
)

BASE_ONLY="model:models/base_model.zip"
BASE90_HEUR10="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic"

train_stage \
  bc_heuristic_model_oriented_v3_2000000 \
  "$BC_MODEL" \
  2000000:0.00005 \
  "$BASE_ONLY" \
  3302

train_stage \
  bc_heuristic_model_oriented_v3_4000000 \
  "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_2000000.zip" \
  4000000:0.000025 \
  "$BASE90_HEUR10" \
  3304

train_stage \
  bc_heuristic_model_oriented_v3_6000000 \
  "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_4000000.zip" \
  6000000:0.000025 \
  "$BASE90_HEUR10" \
  3306

V3_SELFPLAY_LIGHT="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_2000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_4000000.zip"

train_stage \
  bc_heuristic_model_oriented_v3_8000000 \
  "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_6000000.zip" \
  8000000:0.00001 \
  "$V3_SELFPLAY_LIGHT" \
  3308

log_step "evaluate v3 PPO checkpoints against base_model and heuristic over 100 seeds"
"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir "$FINETUNE_DIR" \
  --base-model models/base_model.zip \
  --submission-root "$SUBMISSION_ROOT" \
  --base-report-dir "$EVAL_ROOT/base_model" \
  --heuristic-report-dir "$EVAL_ROOT/heuristic" \
  --candidates \
    bc_heuristic_model_oriented_v3_2000000 \
    bc_heuristic_model_oriented_v3_4000000 \
    bc_heuristic_model_oriented_v3_6000000 \
    bc_heuristic_model_oriented_v3_8000000 \
  --opponents base_model heuristic \
  --seeds $(seq 0 99) \
  --sleep-between-matches 1.0 \
  --keep-existing-submissions \
  > logs/eval_bc_ppo_v3_all_checkpoints_100seeds.log 2>&1

log_step "done"
echo "Models: $FINETUNE_DIR"
echo "Eval reports: $EVAL_ROOT"
echo "Eval log: logs/eval_bc_ppo_v3_all_checkpoints_100seeds.log"
