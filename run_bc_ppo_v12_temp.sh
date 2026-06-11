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

FINETUNE_DIR="models_imitation/finetuned_v12"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v12"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v12_100seeds"
DATA_DIR="datasets/imitation/v12"

BASE_MODEL="models/base_model.zip"
V6A_125M="models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"
V6A_14M="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
V9C_BC="models_imitation/bc_bail_v9c_base_top20.zip"

V6_BASE_RESULTS="agent_eval_reports/bc_ppo_eval_v6_100seeds/all_checkpoints/base_model/results.json"
V10_BASE_RESULTS="agent_eval_reports/bc_ppo_eval_v10_100seeds/all_checkpoints/v10b_pure_sparse/base_model/results.json"
V11_BASE_RESULTS="agent_eval_reports/bc_ppo_eval_v11_100seeds/all_checkpoints/base_model/results.json"

HARD_SEEDS="$EVAL_ROOT/hard_seeds/v6_v10_v11_failure_seed_union.txt"
TEACHER_REPLAY="$DATA_DIR/v12_teacher_v6a14_hard_seed_replay.npz"
TEACHER_REPLAY_REPORT="$DATA_DIR/v12_teacher_v6a14_hard_seed_replay.report.json"

mkdir -p logs "$FINETUNE_DIR" "$TB_PPO_DIR" "$EVAL_ROOT/all_checkpoints/base_model" "$EVAL_ROOT/hard_seeds" "$DATA_DIR"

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

build_base_heavy_opponents() {
  local items=()
  local i
  for i in $(seq 1 19); do
    items+=("model:$BASE_MODEL")
  done
  items+=("model:$V6A_14M")
  local IFS=,
  echo "${items[*]}"
}

train_branch() {
  local run_name="$1"
  local start_model="$2"
  local reward_mode="$3"
  local kl_coef="$4"
  local bc_coef="$5"
  local hard_seed_prob="$6"
  local run_id="$7"
  local output_model="$FINETUNE_DIR/${run_name}.zip"

  if [[ -f "$output_model" ]]; then
    log_step "skip $run_name because $output_model exists"
    return 0
  fi

  log_step "train V12 branch $run_name"
  "$PYTHON" -m imitation_pipeline.v12_finetune_ppo_kl_bc \
    --pretrained-model "$start_model" \
    --teacher-model "$V6A_14M" \
    --bc-replay "$TEACHER_REPLAY" \
    --hard-seed-file "$HARD_SEEDS" \
    --run-name "$run_name" \
    --output-dir "$FINETUNE_DIR" \
    --tensorboard-dir "$TB_PPO_DIR" \
    --schedule \
      250000:0.0000010 \
      250000:0.0000010 \
      250000:0.00000075 \
      250000:0.00000075 \
      250000:0.0000005 \
      250000:0.0000005 \
      250000:0.0000005 \
      250000:0.0000005 \
    --opponent "$OPPONENT_POOL" \
    --reward-mode "$reward_mode" \
    --checkpoint-freq 250000 \
    --run-id "$run_id" \
    --device cpu \
    --n-steps 8192 \
    --batch-size 2048 \
    --gamma 0.999 \
    --gae-lambda 0.98 \
    --clip-range 0.05 \
    --ent-coef 0.0005 \
    --vf-coef 0.5 \
    --target-kl 0.03 \
    --kl-coef "$kl_coef" \
    --bc-coef "$bc_coef" \
    --hard-seed-prob "$hard_seed_prob" \
    --keep-work-dir \
    > "logs/${run_name}.log" 2>&1

  require_file "$output_model"
}

prepare_eval_links() {
  log_step "prepare V12 checkpoint links for evaluation"
  local eval_models_dir="$FINETUNE_DIR/eval_checkpoints"
  mkdir -p "$eval_models_dir"
  rm -f "$eval_models_dir"/bc_v12*.zip

  local branches=(
    bc_v12a_v6a125_kl_bc_sparse002
    bc_v12b_v9c_bc_kl_bc_puresparse
  )
  local steps=(0250000 0500000 0750000 1000000 1250000 1500000 1750000 2000000)

  V12_CANDIDATES=()
  local branch step idx src dst name
  for branch in "${branches[@]}"; do
    idx=0
    for step in "${steps[@]}"; do
      name="${branch}_${step}"
      src="$FINETUNE_DIR/.work_${branch}/phase_$(printf '%02d' "$idx").zip"
      dst="$eval_models_dir/${name}.zip"
      require_file "$src"
      ln -sf "../.work_${branch}/phase_$(printf '%02d' "$idx").zip" "$dst"
      V12_CANDIDATES+=("$name")
      idx=$((idx + 1))
    done
  done
}

eval_summary_complete() {
  local summary="$EVAL_ROOT/all_checkpoints/base_model/summary.csv"
  if [[ ! -f "$summary" ]]; then
    return 1
  fi
  "$PYTHON" - "$summary" "${V12_CANDIDATES[@]}" <<'PY_COMPLETE'
import csv
import sys
from pathlib import Path

summary = Path(sys.argv[1])
expected = set(sys.argv[2:])
with summary.open(newline="", encoding="utf-8") as f:
    actual = {row["candidate"] for row in csv.DictReader(f)}
missing = sorted(expected - actual)
if missing:
    print(f"[eval] existing summary missing {len(missing)} candidates")
    sys.exit(1)
print(f"[eval] existing summary complete with {len(actual)} candidates")
PY_COMPLETE
}

write_manifest() {
  log_step "write V12 manifest"
  {
    echo "# V12 Temporary Training Manifest"
    echo
    echo "V12 contains two branches:"
    echo
    echo "- V12A: starts from V6A 12.5M, uses sparse_mix_002, teacher KL and BC replay."
    echo "- V12B: starts from V9C BC-only, uses pure_sparse, teacher KL and BC replay."
    echo
    echo "Hard seed union: \`$HARD_SEEDS\`"
    echo "Teacher replay report: \`$TEACHER_REPLAY_REPORT\`"
    echo
    echo "Checkpoint candidates for 100-seed vs base_model evaluation:"
    echo
    for name in "${V12_CANDIDATES[@]}"; do
      echo "- \`$name\`"
    done
  } > "$EVAL_ROOT/V12_MANIFEST.md"
}

log_step "checking V12 inputs"
require_file "$BASE_MODEL"
require_file "$V6A_125M"
require_file "$V6A_14M"
require_file "$V9C_BC"
require_file "$V6_BASE_RESULTS"
require_file "$V10_BASE_RESULTS"
require_file "$V11_BASE_RESULTS"

log_step "extract V6/V10/V11 failed-seed union"
"$PYTHON" -m imitation_pipeline.v12_extract_hard_seeds \
  --output "$HARD_SEEDS" \
  --results "$V6_BASE_RESULTS" "$V10_BASE_RESULTS" "$V11_BASE_RESULTS"

if [[ -f "$TEACHER_REPLAY" ]]; then
  log_step "skip teacher hard-seed replay collection because $TEACHER_REPLAY exists"
else
  log_step "collect teacher V6A14 hard-seed replay"
  "$PYTHON" -m imitation_pipeline.v12_collect_teacher_replay \
    --teacher-model "$V6A_14M" \
    --base-model "$BASE_MODEL" \
    --seed-file "$HARD_SEEDS" \
    --output "$TEACHER_REPLAY" \
    --report "$TEACHER_REPLAY_REPORT" \
    --reward-mode pure_sparse \
    --device cpu \
    --deterministic \
    --max-samples 250000 \
    > logs/collect_v12_teacher_hard_seed_replay.log 2>&1
fi
require_file "$TEACHER_REPLAY"

OPPONENT_POOL="$(build_base_heavy_opponents)"
echo "[opponents] 19 base_model slots + V6A14 teacher/champion slot"

train_branch bc_v12a_v6a125_kl_bc_sparse002 "$V6A_125M" sparse_mix_002 0.010 0.010 0.60 120101
train_branch bc_v12b_v9c_bc_kl_bc_puresparse "$V9C_BC" pure_sparse 0.020 0.015 0.70 120201

log_step "plot V12 reward curves"
"$PYTHON" -m imitation_pipeline.v12_plot_reward_curves --output-dir "$FINETUNE_DIR"

prepare_eval_links
write_manifest

log_step "evaluate all V12 checkpoints vs base_model over 100 seeds"
if eval_summary_complete; then
  log_step "skip V12 eval because summary.csv already contains every candidate"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$FINETUNE_DIR/eval_checkpoints" \
    --base-model "$BASE_MODEL" \
    --submission-root submission_imitation_eval_bc_ppo_v12_all_checkpoints_100seeds \
    --base-report-dir "$EVAL_ROOT/all_checkpoints/base_model" \
    --heuristic-report-dir "$EVAL_ROOT/all_checkpoints/heuristic_unused" \
    --candidates "${V12_CANDIDATES[@]}" \
    --opponents base_model \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v12_all_checkpoints_base_100seeds.log 2>&1
fi

log_step "done"
echo "V12 models: $FINETUNE_DIR"
echo "V12 eval report: $EVAL_ROOT/all_checkpoints/base_model"
echo "V12 manifest: $EVAL_ROOT/V12_MANIFEST.md"
echo "Checkpoints scheduled for eval: 16 total (2 branches x 8 checkpoints)"
