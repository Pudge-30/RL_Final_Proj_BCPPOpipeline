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

FINETUNE_DIR="models_imitation/finetuned_v13"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v13"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v13_100seeds"
FAST_SUBMISSION_ROOT="submission_imitation_eval_bc_ppo_v13_fast_gate"
PROMOTION_SUBMISSION_ROOT="submission_imitation_eval_bc_ppo_v13_promotion_100seeds"

BASE_MODEL="models/base_model.zip"
CHAMPION="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
V6A_125M="models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"
V12A_050="models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_0500000.zip"
V12A_125="models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_1250000.zip"
V12B_125="models_imitation/finetuned_v12/eval_checkpoints/bc_v12b_v9c_bc_kl_bc_puresparse_1250000.zip"
HARD_SEEDS="agent_eval_reports/bc_ppo_eval_v12_100seeds/hard_seeds/v6_v10_v11_failure_seed_union.txt"
TEACHER_REPLAY="datasets/imitation/v12/v12_teacher_v6a14_hard_seed_replay.npz"

ROUNDS="${V13_ROUNDS:-6}"
CHUNK_STEPS="${V13_CHUNK_STEPS:-100000}"
FAST_SEEDS=($(seq 0 19))
PROMOTION_SEEDS=($(seq 0 99))

mkdir -p logs "$FINETUNE_DIR" "$TB_PPO_DIR" "$EVAL_ROOT" "$EVAL_ROOT/fast_candidates" "$EVAL_ROOT/promotion_candidates"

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

build_league_opponents() {
  local items=()
  local i
  for i in $(seq 1 15); do
    items+=("model:$BASE_MODEL")
  done
  items+=("model:$CHAMPION")
  items+=("model:$CHAMPION")
  items+=("model:$V12A_125")
  items+=("model:$V12A_050")
  items+=("model:$V12B_125")
  local IFS=,
  echo "${items[*]}"
}

train_chunk() {
  local branch="$1"
  local parent_model="$2"
  local round="$3"
  local reward_mode="$4"
  local lr="$5"
  local clip="$6"
  local ent="$7"
  local kl="$8"
  local bc="$9"
  local hard_prob="${10}"
  local run_id="${11}"
  local run_name="bc_v13_${branch}_r$(printf '%02d' "$round")"
  local output_model="$FINETUNE_DIR/${run_name}.zip"

  if [[ -f "$output_model" ]]; then
    log_step "skip existing $run_name" >&2
  else
    log_step "train challenger $branch round=$round parent=$parent_model lr=$lr clip=$clip ent=$ent kl=$kl bc=$bc" >&2
    "$PYTHON" -m imitation_pipeline.v12_finetune_ppo_kl_bc \
      --pretrained-model "$parent_model" \
      --teacher-model "$CHAMPION" \
      --bc-replay "$TEACHER_REPLAY" \
      --hard-seed-file "$HARD_SEEDS" \
      --run-name "$run_name" \
      --output-dir "$FINETUNE_DIR" \
      --tensorboard-dir "$TB_PPO_DIR" \
      --schedule "${CHUNK_STEPS}:${lr}" \
      --opponent "$OPPONENT_POOL" \
      --reward-mode "$reward_mode" \
      --checkpoint-freq "$CHUNK_STEPS" \
      --run-id "$run_id" \
      --device cpu \
      --n-steps 8192 \
      --batch-size 2048 \
      --gamma 0.999 \
      --gae-lambda 0.98 \
      --clip-range "$clip" \
      --ent-coef "$ent" \
      --vf-coef 0.5 \
      --target-kl 0.03 \
      --kl-coef "$kl" \
      --bc-coef "$bc" \
      --hard-seed-prob "$hard_prob" \
      --keep-work-dir \
      > "logs/${run_name}.log" 2>&1
  fi

  require_file "$output_model"
  echo "$output_model"
}

prepare_round_eval_links() {
  local round="$1"
  shift
  local eval_models_dir="$EVAL_ROOT/fast_candidates/round_$(printf '%02d' "$round")"
  mkdir -p "$eval_models_dir"
  rm -f "$eval_models_dir"/*.zip

  ROUND_CANDIDATES=()
  local model_path name
  for model_path in "$@"; do
    name="$(basename "$model_path" .zip)"
    ln -sf "../../../../$model_path" "$eval_models_dir/${name}.zip"
    ROUND_CANDIDATES+=("$name")
  done
}

run_fast_eval_and_gate() {
  local round="$1"
  local eval_models_dir="$EVAL_ROOT/fast_candidates/round_$(printf '%02d' "$round")"
  local report_dir="$EVAL_ROOT/fast_round_$(printf '%02d' "$round")/base_model"
  local gate_dir="$EVAL_ROOT/fast_round_$(printf '%02d' "$round")/gate"

  log_step "fast eval round=$round candidates=${ROUND_CANDIDATES[*]}"
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$eval_models_dir" \
    --base-model "$BASE_MODEL" \
    --submission-root "$FAST_SUBMISSION_ROOT/round_$(printf '%02d' "$round")" \
    --base-report-dir "$report_dir" \
    --heuristic-report-dir "$EVAL_ROOT/fast_round_$(printf '%02d' "$round")/heuristic_unused" \
    --candidates "${ROUND_CANDIDATES[@]}" \
    --opponents base_model \
    --seeds "${FAST_SEEDS[@]}" \
    --sleep-between-matches 0.5 \
    --keep-existing-submissions \
    > "logs/eval_v13_fast_round_$(printf '%02d' "$round").log" 2>&1

  "$PYTHON" -m imitation_pipeline.v13_gate \
    --summary "$report_dir/summary.csv" \
    --output-dir "$gate_dir" \
    --mode fast \
    --win-threshold 0.625 \
    --min-side-threshold 0.55 \
    --wilson-threshold 0.0 \
    --champion-rate 0.64
}

append_gate_passed() {
  local round="$1"
  local passed_file="$EVAL_ROOT/fast_round_$(printf '%02d' "$round")/gate/fast_gate_passed.txt"
  if [[ -s "$passed_file" ]]; then
    cat "$passed_file" >> "$EVAL_ROOT/promotion_candidates/gate_passed_all.txt"
  else
    local best_file="$EVAL_ROOT/fast_round_$(printf '%02d' "$round")/gate/fast_best.txt"
    if [[ -s "$best_file" ]]; then
      cat "$best_file" >> "$EVAL_ROOT/promotion_candidates/gate_best_fallback.txt"
    fi
  fi
}

prepare_promotion_eval_links() {
  local promotion_models_dir="$EVAL_ROOT/promotion_candidates/models"
  mkdir -p "$promotion_models_dir"
  rm -f "$promotion_models_dir"/*.zip

  local selected="$EVAL_ROOT/promotion_candidates/selected.txt"
  if [[ -s "$EVAL_ROOT/promotion_candidates/gate_passed_all.txt" ]]; then
    sort -u "$EVAL_ROOT/promotion_candidates/gate_passed_all.txt" > "$selected"
  else
    sort -u "$EVAL_ROOT/promotion_candidates/gate_best_fallback.txt" > "$selected"
  fi

  PROMOTION_CANDIDATES=()
  local name src
  while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    src="$FINETUNE_DIR/${name}.zip"
    require_file "$src"
    ln -sf "../../../../$src" "$promotion_models_dir/${name}.zip"
    PROMOTION_CANDIDATES+=("$name")
  done < "$selected"

  if [[ "${#PROMOTION_CANDIDATES[@]}" -eq 0 ]]; then
    echo "[error] no promotion candidates selected" >&2
    exit 1
  fi
}

run_promotion_eval_and_gate() {
  local promotion_models_dir="$EVAL_ROOT/promotion_candidates/models"
  local report_dir="$EVAL_ROOT/promotion/base_model"
  local gate_dir="$EVAL_ROOT/promotion/gate"

  log_step "promotion eval candidates=${PROMOTION_CANDIDATES[*]}"
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$promotion_models_dir" \
    --base-model "$BASE_MODEL" \
    --submission-root "$PROMOTION_SUBMISSION_ROOT" \
    --base-report-dir "$report_dir" \
    --heuristic-report-dir "$EVAL_ROOT/promotion/heuristic_unused" \
    --candidates "${PROMOTION_CANDIDATES[@]}" \
    --opponents base_model \
    --seeds "${PROMOTION_SEEDS[@]}" \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > "logs/eval_v13_promotion_100seeds.log" 2>&1

  "$PYTHON" -m imitation_pipeline.v13_gate \
    --summary "$report_dir/summary.csv" \
    --output-dir "$gate_dir" \
    --mode promotion \
    --win-threshold 0.66 \
    --min-side-threshold 0.58 \
    --wilson-threshold 0.55 \
    --champion-rate 0.64
}

log_step "checking V13 inputs"
require_file "$BASE_MODEL"
require_file "$CHAMPION"
require_file "$V6A_125M"
require_file "$V12A_050"
require_file "$V12A_125"
require_file "$V12B_125"
require_file "$HARD_SEEDS"
require_file "$TEACHER_REPLAY"

OPPONENT_POOL="$(build_league_opponents)"
echo "[opponents] 15 base_model + 2 champion + V12A125 + V12A050 + V12B125"

rm -f "$EVAL_ROOT/promotion_candidates/gate_passed_all.txt" "$EVAL_ROOT/promotion_candidates/gate_best_fallback.txt"

declare -A CURRENT_MODEL
CURRENT_MODEL[conservative]="$V12A_125"
CURRENT_MODEL[balanced]="$V12A_050"
CURRENT_MODEL[explore]="$V6A_125M"
CURRENT_MODEL[v9diverse]="$V12B_125"

for round in $(seq 1 "$ROUNDS"); do
  round_models=()
  round_models+=("$(train_chunk conservative "${CURRENT_MODEL[conservative]}" "$round" sparse_mix_002 0.0000005 0.03 0.0001 0.020 0.015 0.60 $((130000 + round * 10 + 1)))")
  round_models+=("$(train_chunk balanced "${CURRENT_MODEL[balanced]}" "$round" sparse_mix_002 0.00000075 0.05 0.0005 0.010 0.010 0.60 $((130000 + round * 10 + 2)))")
  round_models+=("$(train_chunk explore "${CURRENT_MODEL[explore]}" "$round" sparse_mix_002 0.0000015 0.07 0.0010 0.005 0.005 0.50 $((130000 + round * 10 + 3)))")
  round_models+=("$(train_chunk v9diverse "${CURRENT_MODEL[v9diverse]}" "$round" pure_sparse 0.0000010 0.05 0.0005 0.020 0.015 0.70 $((130000 + round * 10 + 4)))")

  CURRENT_MODEL[conservative]="${round_models[0]}"
  CURRENT_MODEL[balanced]="${round_models[1]}"
  CURRENT_MODEL[explore]="${round_models[2]}"
  CURRENT_MODEL[v9diverse]="${round_models[3]}"

  prepare_round_eval_links "$round" "${round_models[@]}"
  run_fast_eval_and_gate "$round"
  append_gate_passed "$round"
done

prepare_promotion_eval_links
run_promotion_eval_and_gate

"$PYTHON" -m imitation_pipeline.v13_write_report \
  --report-root "$EVAL_ROOT" \
  --rounds "$ROUNDS" \
  --chunks 4 \
  --chunk-steps "$CHUNK_STEPS"

log_step "done"
echo "V13 models: $FINETUNE_DIR"
echo "V13 report root: $EVAL_ROOT"
echo "V13 final report: $EVAL_ROOT/REPORT.md"
