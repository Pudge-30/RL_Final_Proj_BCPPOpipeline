#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2"
cd "$PROJECT_DIR"

INTERVAL_SECONDS="${INTERVAL_SECONDS:-1800}"
MASTER_LOG="logs/run_bc_ppo_v4_temp.master.log"
EVAL_LOG="logs/eval_bc_ppo_v4_all_checkpoints_100seeds.log"
BC_ONLY_EVAL_LOG="logs/eval_bc_ppo_v4_bc_only_100seeds.log"
COLLECT_LOG="logs/v4_collect_balanced_expert_seed5000.log"
BC_LOG="logs/v4_bc_pretrain_balanced_expert_seed5000.log"
FINETUNE_DIR="models_imitation/finetuned_v4"
REPORT_ROOT="agent_eval_reports/bc_ppo_eval_v4_100seeds"

print_status() {
  echo
  echo "===== $(date '+%F %T') v4 status ====="

  local pids
  pids="$(pgrep -af 'run_bc_ppo_v4_temp|collect_imitation_dataset|pretrain_imitation|finetune_from_bc|eval_optimization_heuristic_models.py|main_lux-ai-2021.py' || true)"
  if [[ -n "$pids" ]]; then
    echo "[process] running"
    echo "$pids"
  else
    echo "[process] no matching v4/training/eval process found"
  fi

  if [[ -f "$MASTER_LOG" ]]; then
    echo
    echo "[master log tail]"
    tail -20 "$MASTER_LOG"
  else
    echo
    echo "[master log] not found: $MASTER_LOG"
  fi

  if pgrep -af 'collect_imitation_dataset' >/dev/null; then
    echo
    echo "[stage] dataset collection"
    [[ -f "$COLLECT_LOG" ]] && tail -10 "$COLLECT_LOG"
  elif pgrep -af 'pretrain_imitation' >/dev/null; then
    echo
    echo "[stage] BC pretrain"
    [[ -f "$BC_LOG" ]] && tail -10 "$BC_LOG"
  elif pgrep -af 'finetune_from_bc' >/dev/null; then
    echo
    echo "[stage] PPO finetune"
    local latest_ppo_log
    latest_ppo_log="$(ls -t logs/bc_v4_balanced_expert_*.log 2>/dev/null | head -1 || true)"
    if [[ -n "$latest_ppo_log" ]]; then
      echo "[ppo log] $latest_ppo_log"
      tail -25 "$latest_ppo_log"
    fi
  elif pgrep -af 'eval_optimization_heuristic_models.py' >/dev/null; then
    echo
    echo "[stage] evaluation"
    if [[ -f "$EVAL_LOG" ]]; then
      echo "[eval log] $EVAL_LOG"
      tail -25 "$EVAL_LOG"
    elif [[ -f "$BC_ONLY_EVAL_LOG" ]]; then
      echo "[eval log] $BC_ONLY_EVAL_LOG"
      tail -25 "$BC_ONLY_EVAL_LOG"
    fi
  else
    echo
    echo "[stage] idle or finished; inspect master log for final status"
  fi

  echo
  echo "[artifacts]"
  local dataset="datasets/imitation/v4_balanced_expert_seed5000.npz"
  local bc_model="models_imitation/bc_v4_balanced_expert_seed5000.zip"
  [[ -f "$dataset" ]] && ls -lh "$dataset" || echo "missing $dataset"
  [[ -f "$bc_model" ]] && ls -lh "$bc_model" || echo "missing $bc_model"
  if [[ -d "$FINETUNE_DIR" ]]; then
    local ckpt_count
    ckpt_count="$(find "$FINETUNE_DIR" -maxdepth 1 -name 'bc_v4_balanced_expert_*.zip' | wc -l)"
    echo "ppo checkpoints: $ckpt_count"
    ls -1 "$FINETUNE_DIR"/bc_v4_balanced_expert_*.zip 2>/dev/null | sed 's#^.*/#  #' || true
  else
    echo "missing $FINETUNE_DIR"
  fi
  if [[ -f "$REPORT_ROOT/all_checkpoints/base_model/summary.csv" ]]; then
    echo
    echo "[base summary]"
    tail -12 "$REPORT_ROOT/all_checkpoints/base_model/summary.csv"
  fi
  if [[ -f "$REPORT_ROOT/all_checkpoints/heuristic/summary.csv" ]]; then
    echo
    echo "[heuristic summary]"
    tail -12 "$REPORT_ROOT/all_checkpoints/heuristic/summary.csv"
  fi
}

while true; do
  print_status
  sleep "$INTERVAL_SECONDS"
done
