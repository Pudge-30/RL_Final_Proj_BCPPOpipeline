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

FINETUNE_DIR="models_imitation/finetuned_v10"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v10"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v10_100seeds"
BC_V9C_MODEL="models_imitation/bc_bail_v9c_base_top20.zip"
BASE_MODEL="models/base_model.zip"

mkdir -p \
  logs \
  "$FINETUNE_DIR" \
  "$TB_PPO_DIR" \
  "$EVAL_ROOT/all_checkpoints/v10a_sparse_mix/base_model" \
  "$EVAL_ROOT/all_checkpoints/v10b_pure_sparse/base_model"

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
  local branch="$1"
  local reward_mode="$2"
  local run_name="$3"
  local pretrained="$4"
  local target_steps="$5"
  local learning_rate="$6"
  local run_id="$7"
  local output_model="$FINETUNE_DIR/${run_name}.zip"
  local log_file="logs/${run_name}.log"

  if [[ -f "$output_model" ]]; then
    log_step "skip $branch PPO $run_name because $output_model exists"
    return 0
  fi

  require_file "$pretrained"
  log_step "train $branch PPO $run_name from $pretrained target=$target_steps lr=$learning_rate reward=$reward_mode"
  "$PYTHON" -m imitation_pipeline.finetune_from_bc \
    --pretrained-model "$pretrained" \
    --run-name "$run_name" \
    --schedule "${target_steps}:${learning_rate}" \
    --opponent "model:$BASE_MODEL" \
    --run-id "$run_id" \
    --reward-mode "$reward_mode" \
    "${COMMON_PPO_ARGS[@]}" \
    > "$log_file" 2>&1

  require_file "$output_model"
}

plot_branch_curve() {
  local prefix="$1"
  local title="$2"
  log_step "plot reward curve for $prefix"
  "$PYTHON" - "$prefix" "$title" <<'PY'
from pathlib import Path
import csv
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

prefix = sys.argv[1]
title = sys.argv[2]
out_dir = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/models_imitation/finetuned_v10")
pattern = re.compile(rf"{re.escape(prefix)}_(\d+)\.reward_curve\.csv$")
files = []
for path in out_dir.glob(f"{prefix}_*.reward_curve.csv"):
    match = pattern.match(path.name)
    if match:
        files.append((int(match.group(1)), path))
files.sort()
if not files:
    raise SystemExit(f"no reward curve files found for {prefix}")

by_step = {}
for target, path in files:
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step = int(float(row["total_timesteps"]))
            by_step[step] = {
                "total_timesteps": step,
                "million_steps": step / 1_000_000,
                "ep_rew_mean": float(row["ep_rew_mean"]),
                "source_checkpoint": target,
            }
rows = [by_step[step] for step in sorted(by_step)]
merged_csv = out_dir / f"{prefix}_full_reward_curve.csv"
with merged_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["total_timesteps", "million_steps", "ep_rew_mean", "source_checkpoint"])
    writer.writeheader()
    writer.writerows(rows)

xs = [row["million_steps"] for row in rows]
ys = [row["ep_rew_mean"] for row in rows]
window = 25
rolling = []
for idx in range(len(ys)):
    lo = max(0, idx - window + 1)
    rolling.append(sum(ys[lo:idx + 1]) / (idx - lo + 1))

fig, ax = plt.subplots(figsize=(12, 6), dpi=160)
ax.plot(xs, ys, color="#9aa8b5", linewidth=0.9, alpha=0.45, label="raw ep_rew_mean")
ax.plot(xs, rolling, color="#1f6f8b", linewidth=2.1, label=f"rolling mean ({window})")
for target, _ in files:
    ax.axvline(target / 1_000_000, color="#d7dde3", linewidth=0.8, linestyle="--", zorder=0)
ax.set_title(title, fontsize=14, pad=12)
ax.set_xlabel("Training timesteps (millions)")
ax.set_ylabel("Episode reward mean")
ax.grid(True, color="#edf1f4", linewidth=0.8)
ax.legend(loc="best")
fig.tight_layout()
png = out_dir / f"{prefix}_full_reward_curve.png"
svg = out_dir / f"{prefix}_full_reward_curve.svg"
fig.savefig(png)
fig.savefig(svg)
plt.close(fig)
print(f"[curve] wrote {merged_csv}")
print(f"[curve] wrote {png}")
print(f"[curve] wrote {svg}")
PY
}

COMMON_PPO_ARGS=(
  --output-dir "$FINETUNE_DIR"
  --tensorboard-dir "$TB_PPO_DIR"
  --checkpoint-freq 8192
  --device cpu
  --n-steps 8192
  --batch-size 2048
  --gamma 0.999
  --gae-lambda 0.98
  --clip-range 0.05
  --ent-coef 0.0005
  --vf-coef 0.5
  --keep-work-dir
)

log_step "checking V10 inputs"
require_file "$BC_V9C_MODEL"
require_file "$BASE_MODEL"

V10A_CANDIDATES=(
  bc_v10a_sparse_mix_0500000
  bc_v10a_sparse_mix_1000000
  bc_v10a_sparse_mix_1500000
  bc_v10a_sparse_mix_2000000
  bc_v10a_sparse_mix_2500000
  bc_v10a_sparse_mix_3000000
)

V10B_CANDIDATES=(
  bc_v10b_pure_sparse_0500000
  bc_v10b_pure_sparse_1000000
  bc_v10b_pure_sparse_1500000
  bc_v10b_pure_sparse_2000000
  bc_v10b_pure_sparse_2500000
  bc_v10b_pure_sparse_3000000
)

log_step "train V10A sparse_mix from V9C BC-only to 3M"
train_stage V10A sparse_mix bc_v10a_sparse_mix_0500000 "$BC_V9C_MODEL" 500000 0.0000025 100101
train_stage V10A sparse_mix bc_v10a_sparse_mix_1000000 "$FINETUNE_DIR/bc_v10a_sparse_mix_0500000.zip" 1000000 0.0000025 100102
train_stage V10A sparse_mix bc_v10a_sparse_mix_1500000 "$FINETUNE_DIR/bc_v10a_sparse_mix_1000000.zip" 1500000 0.0000010 100103
train_stage V10A sparse_mix bc_v10a_sparse_mix_2000000 "$FINETUNE_DIR/bc_v10a_sparse_mix_1500000.zip" 2000000 0.0000010 100104
train_stage V10A sparse_mix bc_v10a_sparse_mix_2500000 "$FINETUNE_DIR/bc_v10a_sparse_mix_2000000.zip" 2500000 0.0000010 100105
train_stage V10A sparse_mix bc_v10a_sparse_mix_3000000 "$FINETUNE_DIR/bc_v10a_sparse_mix_2500000.zip" 3000000 0.0000010 100106
plot_branch_curve bc_v10a_sparse_mix "BC+PPO V10A Reward Curve (sparse_mix)"

log_step "train V10B pure_sparse from V9C BC-only to 3M"
train_stage V10B pure_sparse bc_v10b_pure_sparse_0500000 "$BC_V9C_MODEL" 500000 0.0000010 100201
train_stage V10B pure_sparse bc_v10b_pure_sparse_1000000 "$FINETUNE_DIR/bc_v10b_pure_sparse_0500000.zip" 1000000 0.0000010 100202
train_stage V10B pure_sparse bc_v10b_pure_sparse_1500000 "$FINETUNE_DIR/bc_v10b_pure_sparse_1000000.zip" 1500000 0.0000010 100203
train_stage V10B pure_sparse bc_v10b_pure_sparse_2000000 "$FINETUNE_DIR/bc_v10b_pure_sparse_1500000.zip" 2000000 0.0000010 100204
train_stage V10B pure_sparse bc_v10b_pure_sparse_2500000 "$FINETUNE_DIR/bc_v10b_pure_sparse_2000000.zip" 2500000 0.0000010 100205
train_stage V10B pure_sparse bc_v10b_pure_sparse_3000000 "$FINETUNE_DIR/bc_v10b_pure_sparse_2500000.zip" 3000000 0.0000010 100206
plot_branch_curve bc_v10b_pure_sparse "BC+PPO V10B Reward Curve (pure_sparse)"

log_step "evaluate V10A checkpoints vs base_model over 100 seeds"
if [[ -f "$EVAL_ROOT/all_checkpoints/v10a_sparse_mix/base_model/summary.csv" ]]; then
  log_step "skip V10A eval because summary.csv already exists"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$FINETUNE_DIR" \
    --base-model "$BASE_MODEL" \
    --submission-root submission_imitation_eval_bc_ppo_v10a_sparse_mix_100seeds \
    --base-report-dir "$EVAL_ROOT/all_checkpoints/v10a_sparse_mix/base_model" \
    --heuristic-report-dir "$EVAL_ROOT/all_checkpoints/v10a_sparse_mix/heuristic_unused" \
    --candidates "${V10A_CANDIDATES[@]}" \
    --opponents base_model \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v10a_sparse_mix_base_100seeds.log 2>&1
fi

log_step "evaluate V10B checkpoints vs base_model over 100 seeds"
if [[ -f "$EVAL_ROOT/all_checkpoints/v10b_pure_sparse/base_model/summary.csv" ]]; then
  log_step "skip V10B eval because summary.csv already exists"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$FINETUNE_DIR" \
    --base-model "$BASE_MODEL" \
    --submission-root submission_imitation_eval_bc_ppo_v10b_pure_sparse_100seeds \
    --base-report-dir "$EVAL_ROOT/all_checkpoints/v10b_pure_sparse/base_model" \
    --heuristic-report-dir "$EVAL_ROOT/all_checkpoints/v10b_pure_sparse/heuristic_unused" \
    --candidates "${V10B_CANDIDATES[@]}" \
    --opponents base_model \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v10b_pure_sparse_base_100seeds.log 2>&1
fi

log_step "done"
echo "V10 PPO models: $FINETUNE_DIR"
echo "V10A reports: $EVAL_ROOT/all_checkpoints/v10a_sparse_mix/base_model"
echo "V10B reports: $EVAL_ROOT/all_checkpoints/v10b_pure_sparse/base_model"
echo "V10A curve: $FINETUNE_DIR/bc_v10a_sparse_mix_full_reward_curve.png"
echo "V10B curve: $FINETUNE_DIR/bc_v10b_pure_sparse_full_reward_curve.png"
