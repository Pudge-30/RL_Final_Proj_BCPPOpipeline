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

FINETUNE_DIR="models_imitation/finetuned_v7"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v7"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v7_100seeds"
ALL_CKPT_ROOT="$EVAL_ROOT/all_checkpoints"
SUBMISSION_ALL="submission_imitation_eval_bc_ppo_v7_all_checkpoints_100seeds"

V6A_14M_MODEL="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
V6A_125M_MODEL="models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"

mkdir -p \
  logs \
  "$FINETUNE_DIR" \
  "$TB_PPO_DIR" \
  "$ALL_CKPT_ROOT/base_model" \
  "$ALL_CKPT_ROOT/heuristic"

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
  local target_steps="$3"
  local learning_rate="$4"
  local opponent="$5"
  local run_id="$6"
  local output_model="$FINETUNE_DIR/${run_name}.zip"
  local log_file="logs/${run_name}.log"

  if [[ -f "$output_model" ]]; then
    log_step "skip PPO $run_name because $output_model exists"
    return 0
  fi

  require_file "$pretrained"
  log_step "train PPO $run_name from $pretrained target=$target_steps lr=$learning_rate"
  "$PYTHON" -m imitation_pipeline.finetune_from_bc \
    --pretrained-model "$pretrained" \
    --run-name "$run_name" \
    --schedule "${target_steps}:${learning_rate}" \
    --opponent "$opponent" \
    --run-id "$run_id" \
    "${COMMON_PPO_ARGS[@]}" \
    > "$log_file" 2>&1

  require_file "$output_model"
}

plot_full_curve() {
  log_step "plot v7 reward curve"
  "$PYTHON" - <<'PY'
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out_dir = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/models_imitation/finetuned_v7")
prefix = "bc_v7_from_v6a14"
pattern = re.compile(rf"{re.escape(prefix)}_(\d+)\.reward_curve\.csv$")

files = []
for path in out_dir.glob(f"{prefix}_*.reward_curve.csv"):
    match = pattern.match(path.name)
    if match:
        files.append((int(match.group(1)), path))
files.sort()
if not files:
    raise SystemExit("no v7 reward curve files found")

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
    writer = csv.DictWriter(
        f,
        fieldnames=["total_timesteps", "million_steps", "ep_rew_mean", "source_checkpoint"],
    )
    writer.writeheader()
    writer.writerows(rows)

xs = [row["million_steps"] for row in rows]
ys = [row["ep_rew_mean"] for row in rows]
steps = [row["total_timesteps"] for row in rows]
window = 25
rolling = []
for idx in range(len(ys)):
    lo = max(0, idx - window + 1)
    rolling.append(sum(ys[lo:idx + 1]) / (idx - lo + 1))

best_idx = max(range(len(ys)), key=lambda i: ys[i])
last_25 = sum(ys[-25:]) / min(25, len(ys))
last_100 = sum(ys[-100:]) / min(100, len(ys))

fig, ax = plt.subplots(figsize=(13, 6.5), dpi=160)
ax.plot(xs, ys, color="#9aa8b5", linewidth=0.9, alpha=0.45, label="raw ep_rew_mean")
ax.plot(xs, rolling, color="#1f6f8b", linewidth=2.2, label=f"rolling mean ({window} points)")
for target, _ in files:
    ax.axvline(target / 1_000_000, color="#d7dde3", linewidth=0.8, linestyle="--", zorder=0)
ax.scatter([xs[best_idx]], [ys[best_idx]], color="#c23b22", s=42, zorder=4, label=f"best {ys[best_idx]:.1f} @ {xs[best_idx]:.2f}M")
ax.set_title("BC+PPO v7 Reward Curve (V6A 14M fine refinement)", fontsize=15, pad=12)
ax.set_xlabel("Training timesteps (millions)")
ax.set_ylabel("Episode reward mean")
ax.grid(True, color="#edf1f4", linewidth=0.8)
ax.legend(loc="lower right", frameon=True)
ax.text(
    0.015,
    0.965,
    f"points: {len(rows)}\nrange: {steps[0]:,} - {steps[-1]:,}\nlast: {ys[-1]:.1f}\nlast 25 avg: {last_25:.2f}\nlast 100 avg: {last_100:.2f}",
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#ccd4dc", alpha=0.92),
)
fig.tight_layout()
png = out_dir / f"{prefix}_full_reward_curve.png"
svg = out_dir / f"{prefix}_full_reward_curve.svg"
fig.savefig(png)
fig.savefig(svg)
plt.close(fig)

summary_rows = []
targets = [target for target, _ in files]
starts = [rows[0]["total_timesteps"] - 1] + targets[:-1]
for start, end in zip(starts, targets):
    seg = [row for row in rows if start < row["total_timesteps"] <= end]
    if not seg:
        continue
    vals = [row["ep_rew_mean"] for row in seg]
    summary_rows.append({
        "segment": f"{start + 1}-{end}",
        "points": len(seg),
        "first_step": seg[0]["total_timesteps"],
        "last_step": seg[-1]["total_timesteps"],
        "first_reward": vals[0],
        "last_reward": vals[-1],
        "mean_reward": sum(vals) / len(vals),
        "max_reward": max(vals),
        "min_reward": min(vals),
    })

summary_csv = out_dir / f"{prefix}_full_reward_curve_summary.csv"
with summary_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)

print(f"[curve] wrote {merged_csv}")
print(f"[curve] wrote {summary_csv}")
print(f"[curve] wrote {png}")
print(f"[curve] wrote {svg}")
PY
}

log_step "checking v7 inputs"
require_file "$V6A_14M_MODEL"
require_file "$V6A_125M_MODEL"
require_file models/base_model.zip
require_file models/long_horizon_vs_base.zip
require_file models_optimization/long_horizon_vs_base_gamma9993_slow.zip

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
  --clip-range 0.05
  --ent-coef 0.001
  --vf-coef 0.5
  --keep-work-dir
)

B="model:models/base_model.zip"
LH_BASE="model:models/long_horizon_vs_base.zip"
GAMMA_BASE="model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
V6A_125M="model:$V6A_125M_MODEL"
BASE11="$B,$B,$B,$B,$B,$B,$B,$B,$B,$B,$B"

# 11/14 ~= 78.6% base_model. The remaining slots keep long-horizon pressure
# and one strong history/self checkpoint without making the pool too broad.
V7_OPP_0="$BASE11,$LH_BASE,$GAMMA_BASE,$V6A_125M"
V7_OPP_1425="$BASE11,$LH_BASE,$GAMMA_BASE,model:$FINETUNE_DIR/bc_v7_from_v6a14_14250000.zip"
V7_OPP_1450="$BASE11,$LH_BASE,$GAMMA_BASE,model:$FINETUNE_DIR/bc_v7_from_v6a14_14500000.zip"
V7_OPP_1475="$BASE11,$LH_BASE,$GAMMA_BASE,model:$FINETUNE_DIR/bc_v7_from_v6a14_14750000.zip"
V7_OPP_1500="$BASE11,$LH_BASE,$GAMMA_BASE,model:$FINETUNE_DIR/bc_v7_from_v6a14_15000000.zip"
V7_OPP_1550="$BASE11,$LH_BASE,$GAMMA_BASE,model:$FINETUNE_DIR/bc_v7_from_v6a14_15500000.zip"

log_step "train V7 from V6A 14M, fine-grained base-focused refinement"
train_stage bc_v7_from_v6a14_14250000 "$V6A_14M_MODEL" 14250000 0.0000025 "$V7_OPP_0" 7701
train_stage bc_v7_from_v6a14_14500000 "$FINETUNE_DIR/bc_v7_from_v6a14_14250000.zip" 14500000 0.0000025 "$V7_OPP_1425" 7702
train_stage bc_v7_from_v6a14_14750000 "$FINETUNE_DIR/bc_v7_from_v6a14_14500000.zip" 14750000 0.0000015 "$V7_OPP_1450" 7703
train_stage bc_v7_from_v6a14_15000000 "$FINETUNE_DIR/bc_v7_from_v6a14_14750000.zip" 15000000 0.0000015 "$V7_OPP_1475" 7704
train_stage bc_v7_from_v6a14_15500000 "$FINETUNE_DIR/bc_v7_from_v6a14_15000000.zip" 15500000 0.0000010 "$V7_OPP_1500" 7705
train_stage bc_v7_from_v6a14_16000000 "$FINETUNE_DIR/bc_v7_from_v6a14_15500000.zip" 16000000 0.0000010 "$V7_OPP_1550" 7706

plot_full_curve

V7_CANDIDATES=(
  bc_v7_from_v6a14_14250000
  bc_v7_from_v6a14_14500000
  bc_v7_from_v6a14_14750000
  bc_v7_from_v6a14_15000000
  bc_v7_from_v6a14_15500000
  bc_v7_from_v6a14_16000000
)

log_step "evaluate all V7 checkpoints against base_model and heuristic over 100 seeds"
if [[ -f "$ALL_CKPT_ROOT/base_model/summary.csv" && -f "$ALL_CKPT_ROOT/heuristic/summary.csv" ]]; then
  log_step "skip all-checkpoint eval because both summary.csv files already exist"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$FINETUNE_DIR" \
    --base-model models/base_model.zip \
    --submission-root "$SUBMISSION_ALL" \
    --base-report-dir "$ALL_CKPT_ROOT/base_model" \
    --heuristic-report-dir "$ALL_CKPT_ROOT/heuristic" \
    --candidates "${V7_CANDIDATES[@]}" \
    --opponents base_model heuristic \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v7_all_checkpoints_100seeds.log 2>&1
fi

log_step "done"
echo "PPO models: $FINETUNE_DIR"
echo "All-checkpoint reports: $ALL_CKPT_ROOT"
echo "Reward curve: $FINETUNE_DIR/bc_v7_from_v6a14_full_reward_curve.png"
