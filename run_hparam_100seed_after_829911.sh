#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2"
WAIT_PID="${WAIT_PID:-829911}"
POLL_SECONDS="${POLL_SECONDS:-60}"
CONDA_ENV="${CONDA_ENV:-kaggle}"

cd "$PROJECT_DIR"

timestamp() {
  date "+%Y-%m-%d %H:%M:%S"
}

log() {
  echo "[$(timestamp)] $*"
}

activate_conda_env() {
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    return
  fi

  if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    return
  fi

  if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    return
  fi

  echo "Could not find conda initialization script." >&2
  exit 1
}

wait_for_target_pid() {
  if ! kill -0 "$WAIT_PID" 2>/dev/null; then
    log "PID $WAIT_PID is not running; starting queued evaluations now."
    return
  fi

  local args
  args="$(ps -p "$WAIT_PID" -o args= || true)"
  if [[ "$args" != *"imitation_pipeline/evaluate_imitation_models.py"* ]] || [[ "$args" != *"bc_ppo_eval_100seeds/all_checkpoints"* ]]; then
    log "PID $WAIT_PID is running but does not look like the expected eval process."
    log "Observed command: $args"
    log "Starting queued evaluations anyway to avoid waiting on an unrelated process."
    return
  fi

  log "Waiting for PID $WAIT_PID to finish."
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep "$POLL_SECONDS"
  done
  log "PID $WAIT_PID finished."
}

run_eval() {
  local name="$1"
  local logfile="$2"
  shift 2

  log "Starting $name"
  log "Logging to $logfile"
  "$@" >"$logfile" 2>&1
  log "Finished $name"
}

wait_for_target_pid
activate_conda_env

export PYTHONPATH=.

COMMON_HPARAM_CANDIDATES=(
  stable_vs_empty
  stable_vs_base
  stable_vs_heuristic
  explore_vs_empty
  explore_vs_base
  explore_vs_heuristic
  long_horizon_vs_empty
  long_horizon_vs_base
  long_horizon_vs_heuristic
)

SEEDS=($(seq 0 99))

run_eval \
  "hparam_eval_base 100 seeds" \
  "eval_hparam_base_100seeds.log" \
  python3 eval_hparam_vs_base.py \
    --models-dir models \
    --base-model models/base_model.zip \
    --report-dir agent_eval_reports/hparam_eval_base_100_seeds \
    --submission-root submission_hparam_eval_100_seeds \
    --candidates "${COMMON_HPARAM_CANDIDATES[@]}" \
    --seeds "${SEEDS[@]}" \
    --keep-existing-submissions \
    --render-html

run_eval \
  "hparam_eval_heuristic 100 seeds" \
  "eval_hparam_heuristic_100seeds.log" \
  python3 eval_optimization_heuristic_models.py \
    --models-dir models \
    --base-model models/base_model.zip \
    --submission-root submission_hparam_eval_100_seeds \
    --base-report-dir agent_eval_reports/hparam_eval_base_100_seeds_unused \
    --heuristic-report-dir agent_eval_reports/hparam_eval_heuristic_100_seeds \
    --candidates "${COMMON_HPARAM_CANDIDATES[@]}" \
    --opponents heuristic \
    --seeds "${SEEDS[@]}" \
    --keep-existing-submissions \
    --render-html

run_eval \
  "hparam_eval_optimization_base 100 seeds" \
  "eval_hparam_optimization_base_100seeds.log" \
  python3 eval_optimization_base_models.py \
    --models-dir models_optimization \
    --base-model models/base_model.zip \
    --submission-root submission_hparam_optimization_eval_100_seeds \
    --base-report-dir agent_eval_reports/hparam_eval_optimization_base_100_seeds \
    --heuristic-report-dir agent_eval_reports/hparam_eval_optimization_heuristic_100_seeds_unused \
    --opponents base_model \
    --seeds "${SEEDS[@]}" \
    --keep-existing-submissions \
    --render-html

run_eval \
  "hparam_eval_optimization_heuristic 100 seeds" \
  "eval_hparam_optimization_heuristic_100seeds.log" \
  python3 eval_optimization_heuristic_models.py \
    --models-dir models_optimization \
    --base-model models/base_model.zip \
    --submission-root submission_hparam_optimization_eval_100_seeds \
    --base-report-dir agent_eval_reports/hparam_eval_optimization_base_100_seeds_unused \
    --heuristic-report-dir agent_eval_reports/hparam_eval_optimization_heuristic_100_seeds \
    --opponents heuristic \
    --seeds "${SEEDS[@]}" \
    --keep-existing-submissions \
    --render-html

log "All queued 100-seed evaluations finished."
