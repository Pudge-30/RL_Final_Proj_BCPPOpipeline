#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2"
PYTHON="/home/kinova/anaconda3/envs/kaggle/bin/python"
cd "$PROJECT_DIR"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="1"
export MKL_NUM_THREADS="1"
export OPENBLAS_NUM_THREADS="1"
export NUMEXPR_NUM_THREADS="1"

mkdir -p logs models_imitation/finetuned_v2 lux_tensorboard/imitation_finetune_v2 agent_eval_reports/bc_ppo_eval_v2_100seeds/all_checkpoints

COMMON_PPO_ARGS=(
  --output-dir models_imitation/finetuned_v2
  --tensorboard-dir lux_tensorboard/imitation_finetune_v2
  --reward-mode competitive
  --checkpoint-freq 8192
  --device cpu
  --n-steps 8192
  --batch-size 2048
  --gamma 0.999
  --gae-lambda 0.98
  --clip-range 0.15
  --ent-coef 0.01
  --vf-coef 0.5
)

BASE70_HEUR30="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,heuristic,heuristic"
BASE80_HEUR20="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic"
SELFPLAY_LIGHT="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,heuristic,model:models_imitation/finetuned_v2/bc_base_oriented_v2_4000000.zip,model:models_imitation/finetuned_v2/bc_base_oriented_v2_6000000.zip"
BASE_EXPERT_MIX="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,heuristic,heuristic,model:models_imitation/finetuned_v2/bc_base_oriented_v2_4000000.zip,model:models_imitation/finetuned_v2/bc_base_oriented_v2_4000000.zip,model:models_imitation/finetuned_v2/bc_base_oriented_v2_8000000.zip,model:models_imitation/finetuned_v2/bc_base_oriented_v2_8000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_base.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"

train_stage() {
  local run_name="$1"
  local pretrained="$2"
  local schedule="$3"
  local opponent="$4"
  local run_id="$5"
  local final_model="models_imitation/finetuned_v2/${run_name}.zip"
  local log_file="logs/${run_name}.log"

  if [[ -f "$final_model" ]]; then
    echo "[skip] $final_model already exists"
    return 0
  fi

  if [[ ! -f "$pretrained" ]]; then
    echo "[error] missing pretrained model: $pretrained" >&2
    exit 1
  fi

  echo "[train] $run_name from $pretrained schedule=$schedule"
  "$PYTHON" -m imitation_pipeline.finetune_from_bc \
    --pretrained-model "$pretrained" \
    --run-name "$run_name" \
    --schedule "$schedule" \
    --opponent "$opponent" \
    --run-id "$run_id" \
    "${COMMON_PPO_ARGS[@]}" \
    > "$log_file" 2>&1

  if [[ ! -f "$final_model" ]]; then
    echo "[error] expected output not found: $final_model" >&2
    exit 1
  fi
}

train_stage \
  bc_base_oriented_v2_2000000 \
  models_imitation/bc_base_oriented_seed1000.zip \
  2000000:0.0001 \
  "$BASE70_HEUR30" \
  920

train_stage \
  bc_base_oriented_v2_4000000 \
  models_imitation/finetuned_v2/bc_base_oriented_v2_2000000.zip \
  4000000:0.00005 \
  "$BASE80_HEUR20" \
  924

train_stage \
  bc_base_oriented_v2_6000000 \
  models_imitation/finetuned_v2/bc_base_oriented_v2_4000000.zip \
  6000000:0.00005 \
  "$BASE80_HEUR20" \
  926

train_stage \
  bc_base_oriented_v2_8000000 \
  models_imitation/finetuned_v2/bc_base_oriented_v2_6000000.zip \
  8000000:0.000025 \
  "$SELFPLAY_LIGHT" \
  928

train_stage \
  bc_base_oriented_v2_10000000 \
  models_imitation/finetuned_v2/bc_base_oriented_v2_8000000.zip \
  10000000:0.000025 \
  "$SELFPLAY_LIGHT" \
  930

train_stage \
  bc_base_oriented_v2_12000000 \
  models_imitation/finetuned_v2/bc_base_oriented_v2_10000000.zip \
  12000000:0.000025 \
  "$BASE_EXPERT_MIX" \
  932

echo "[eval] starting v2 all-checkpoint 100-seed evaluation"
"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir models_imitation/finetuned_v2 \
  --base-model models/base_model.zip \
  --submission-root submission_imitation_eval_bc_ppo_v2_100seeds \
  --base-report-dir agent_eval_reports/bc_ppo_eval_v2_100seeds/all_checkpoints/base_model \
  --heuristic-report-dir agent_eval_reports/bc_ppo_eval_v2_100seeds/all_checkpoints/heuristic \
  --candidates \
    bc_base_oriented_v2_2000000 \
    bc_base_oriented_v2_4000000 \
    bc_base_oriented_v2_6000000 \
    bc_base_oriented_v2_8000000 \
    bc_base_oriented_v2_10000000 \
    bc_base_oriented_v2_12000000 \
  --opponents base_model heuristic \
  --seeds $(seq 0 99) \
  --sleep-between-matches 1.0 \
  > logs/eval_bc_ppo_v2_all_checkpoints_100seeds.log 2>&1

echo "[done] training and evaluation complete"
