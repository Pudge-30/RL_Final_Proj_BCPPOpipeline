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

BC_MODEL="models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip"
FINETUNE_DIR="models_imitation/finetuned_v3"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v3"

EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v3_100seeds"
ALL_CKPT_ROOT="$EVAL_ROOT/all_checkpoints"
BC_ONLY_ROOT="$EVAL_ROOT/bc_only"
NEW_EVAL_ROOT="$EVAL_ROOT/.new_checkpoints_eval"

SUBMISSION_ALL="submission_imitation_eval_bc_ppo_v3_100seeds"
SUBMISSION_BC_ONLY="submission_imitation_eval_bc_ppo_v3_bc_only_100seeds"
SUBMISSION_NEW="submission_imitation_eval_bc_ppo_v3_new_checkpoints_100seeds"

BC_ONLY_MODELS_DIR="models_imitation/bc_only_v3_for_eval"

mkdir -p \
  logs \
  "$FINETUNE_DIR" \
  "$TB_PPO_DIR" \
  "$BC_ONLY_MODELS_DIR" \
  "$BC_ONLY_ROOT/base_model" \
  "$BC_ONLY_ROOT/heuristic" \
  "$ALL_CKPT_ROOT/base_model" \
  "$ALL_CKPT_ROOT/heuristic" \
  "$NEW_EVAL_ROOT/base_model" \
  "$NEW_EVAL_ROOT/heuristic"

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

merge_eval_dir() {
  local existing_dir="$1"
  local new_dir="$2"

  "$PYTHON" - "$existing_dir" "$new_dir" <<'PY'
import csv
import json
import sys
from pathlib import Path

existing = Path(sys.argv[1])
new = Path(sys.argv[2])
existing.mkdir(parents=True, exist_ok=True)

def load_json(path):
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

def merge_by_candidate(old_rows, new_rows):
    merged = {row["candidate"]: row for row in old_rows}
    for row in new_rows:
        merged[row["candidate"]] = row
    return [merged[name] for name in sorted(merged)]

results = merge_by_candidate(load_json(existing / "results.json"), load_json(new / "results.json"))
summary = merge_by_candidate(load_json(existing / "summary.json"), load_json(new / "summary.json"))

write_json(existing / "results.json", results)
write_json(existing / "summary.json", summary)

csv_path = existing / "summary.csv"
if summary:
    columns = list(summary[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
else:
    csv_path.write_text("", encoding="utf-8")

print(f"[merge] {existing} now has {len(summary)} candidates")
PY
}

log_step "checking required v3 models"
require_file "$BC_MODEL"
require_file "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_8000000.zip"
require_file models/base_model.zip

log_step "evaluate v3 BC-only over 100 seeds"
ln -sf ../bc_heuristic_model_oriented_v3_seed3000.zip \
  "$BC_ONLY_MODELS_DIR/bc_heuristic_model_oriented_v3_bc_only.zip"

if [[ -f "$BC_ONLY_ROOT/base_model/summary.csv" && -f "$BC_ONLY_ROOT/heuristic/summary.csv" ]]; then
  log_step "skip BC-only eval because both summary.csv files already exist"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$BC_ONLY_MODELS_DIR" \
    --base-model models/base_model.zip \
    --submission-root "$SUBMISSION_BC_ONLY" \
    --base-report-dir "$BC_ONLY_ROOT/base_model" \
    --heuristic-report-dir "$BC_ONLY_ROOT/heuristic" \
    --candidates bc_heuristic_model_oriented_v3_bc_only \
    --opponents base_model heuristic \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v3_bc_only_100seeds.log 2>&1
fi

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

BASE90_HEUR10="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic"
V3_PPO_MIX_10M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_6000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_8000000.zip"
V3_PPO_MIX_12M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_8000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_10000000.zip,model:models/long_horizon_vs_base.zip"
V3_PPO_MIX_14M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_10000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_12000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip"
V3_PPO_MIX_16M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_12000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_14000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip"
V3_PPO_MIX_18M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_14000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_16000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip"
V3_PPO_MIX_20M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_16000000.zip,model:$FINETUNE_DIR/bc_heuristic_model_oriented_v3_18000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip"

log_step "continue v3 PPO from 8M to 20M, saving every 2M"
train_stage bc_heuristic_model_oriented_v3_10000000 "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_8000000.zip" 10000000:0.00001 "$V3_PPO_MIX_10M" 3310
train_stage bc_heuristic_model_oriented_v3_12000000 "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_10000000.zip" 12000000:0.00001 "$V3_PPO_MIX_12M" 3312
train_stage bc_heuristic_model_oriented_v3_14000000 "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_12000000.zip" 14000000:0.0000075 "$V3_PPO_MIX_14M" 3314
train_stage bc_heuristic_model_oriented_v3_16000000 "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_14000000.zip" 16000000:0.0000075 "$V3_PPO_MIX_16M" 3316
train_stage bc_heuristic_model_oriented_v3_18000000 "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_16000000.zip" 18000000:0.000005 "$V3_PPO_MIX_18M" 3318
train_stage bc_heuristic_model_oriented_v3_20000000 "$FINETUNE_DIR/bc_heuristic_model_oriented_v3_18000000.zip" 20000000:0.000005 "$V3_PPO_MIX_20M" 3320

log_step "evaluate new v3 checkpoints over 100 seeds"
"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir "$FINETUNE_DIR" \
  --base-model models/base_model.zip \
  --submission-root "$SUBMISSION_NEW" \
  --base-report-dir "$NEW_EVAL_ROOT/base_model" \
  --heuristic-report-dir "$NEW_EVAL_ROOT/heuristic" \
  --candidates \
    bc_heuristic_model_oriented_v3_10000000 \
    bc_heuristic_model_oriented_v3_12000000 \
    bc_heuristic_model_oriented_v3_14000000 \
    bc_heuristic_model_oriented_v3_16000000 \
    bc_heuristic_model_oriented_v3_18000000 \
    bc_heuristic_model_oriented_v3_20000000 \
  --opponents base_model heuristic \
  --seeds $(seq 0 99) \
  --sleep-between-matches 1.0 \
  --keep-existing-submissions \
  > logs/eval_bc_ppo_v3_new_checkpoints_100seeds.log 2>&1

log_step "merge new checkpoint eval results into existing all_checkpoints"
merge_eval_dir "$ALL_CKPT_ROOT/base_model" "$NEW_EVAL_ROOT/base_model"
merge_eval_dir "$ALL_CKPT_ROOT/heuristic" "$NEW_EVAL_ROOT/heuristic"

log_step "done"
echo "BC-only reports: $BC_ONLY_ROOT"
echo "Merged all-checkpoint reports: $ALL_CKPT_ROOT"
echo "New checkpoint temporary reports: $NEW_EVAL_ROOT"
