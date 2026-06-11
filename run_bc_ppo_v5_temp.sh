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

BC_MODEL="models_imitation/bc_base_oriented_seed1000.zip"
FINETUNE_DIR="models_imitation/finetuned_v5"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v5"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v5_100seeds"
ALL_CKPT_ROOT="$EVAL_ROOT/all_checkpoints"
SUBMISSION_ALL="submission_imitation_eval_bc_ppo_v5_100seeds"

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

plot_full_curve() {
  log_step "plot full v5 reward curve"
  "$PYTHON" - <<'PY'
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out_dir = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/models_imitation/finetuned_v5")
pattern = re.compile(r"bc_v5_base_focused_(\d+)\.reward_curve\.csv$")
files = []
for path in out_dir.glob("bc_v5_base_focused_*.reward_curve.csv"):
    match = pattern.match(path.name)
    if match:
        files.append((int(match.group(1)), path))
files.sort()
if not files:
    raise SystemExit("no v5 reward curve files found")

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
merged_csv = out_dir / "bc_v5_base_focused_full_reward_curve.csv"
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
for mark in [2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20]:
    ax.axvline(mark, color="#d7dde3", linewidth=0.8, linestyle="--", zorder=0)
ax.scatter([xs[best_idx]], [ys[best_idx]], color="#c23b22", s=42, zorder=4, label=f"best {ys[best_idx]:.1f} @ {xs[best_idx]:.2f}M")
ax.set_title("BC+PPO v5 Base-Focused Reward Curve (0-20M)", fontsize=15, pad=12)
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
png = out_dir / "bc_v5_base_focused_full_reward_curve.png"
svg = out_dir / "bc_v5_base_focused_full_reward_curve.svg"
fig.savefig(png)
fig.savefig(svg)
plt.close(fig)

summary_rows = []
marks = [2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20]
for idx, end in enumerate(marks):
    start = 0 if idx == 0 else marks[idx - 1]
    seg = [row for row in rows if start * 1_000_000 < row["total_timesteps"] <= end * 1_000_000]
    if not seg:
        continue
    vals = [row["ep_rew_mean"] for row in seg]
    summary_rows.append({
        "segment": f"{start}-{end}M",
        "points": len(seg),
        "first_step": seg[0]["total_timesteps"],
        "last_step": seg[-1]["total_timesteps"],
        "first_reward": vals[0],
        "last_reward": vals[-1],
        "mean_reward": sum(vals) / len(vals),
        "max_reward": max(vals),
        "min_reward": min(vals),
    })

summary_csv = out_dir / "bc_v5_base_focused_full_reward_curve_summary.csv"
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

log_step "checking v5 inputs"
require_file "$BC_MODEL"
require_file models/base_model.zip
require_file models/long_horizon_vs_base.zip
require_file models_optimization/long_horizon_vs_base_gamma9993_slow.zip
require_file models/heuristic_model.zip
require_file models_imitation/finetuned_v2/bc_base_oriented_v2_6000000.zip
require_file models_imitation/finetuned_v2/bc_base_oriented_v2_24000000.zip
require_file models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip
require_file models_imitation/finetuned_v4/bc_v4_balanced_expert_14000000.zip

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

B="model:models/base_model.zip"
LH_BASE="model:models/long_horizon_vs_base.zip"
GAMMA_BASE="model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
HEUR_MODEL="model:models/heuristic_model.zip"
V2_6M="model:models_imitation/finetuned_v2/bc_base_oriented_v2_6000000.zip"
V2_24M="model:models_imitation/finetuned_v2/bc_base_oriented_v2_24000000.zip"
V3_12M="model:models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip"
V4_14M="model:models_imitation/finetuned_v4/bc_v4_balanced_expert_14000000.zip"

# V5 focuses on base_model. Historical strong checkpoints are introduced only
# after early base adaptation, and self-play enters around the dense 10M-14M window.
BASE_ONLY="$B"
BASE90_LH10="$B,$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE"
BASE80_EXPERT20="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$GAMMA_BASE"
BASE70_HISTORY30="$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$GAMMA_BASE,$V2_6M"
BASE65_HISTORY35="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_6M,$V3_12M,$V4_14M"
BASE_GAUNTLET_10M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_6M,$V3_12M,$V4_14M,model:$FINETUNE_DIR/bc_v5_base_focused_8000000.zip"
BASE_GAUNTLET_11M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_6M,$V3_12M,$V4_14M,model:$FINETUNE_DIR/bc_v5_base_focused_10000000.zip"
BASE_GAUNTLET_12M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_6M,$V3_12M,$V4_14M,model:$FINETUNE_DIR/bc_v5_base_focused_10000000.zip,model:$FINETUNE_DIR/bc_v5_base_focused_11000000.zip"
BASE_GAUNTLET_13M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_24M,$V3_12M,$V4_14M,model:$FINETUNE_DIR/bc_v5_base_focused_11000000.zip,model:$FINETUNE_DIR/bc_v5_base_focused_12000000.zip"
BASE_GAUNTLET_14M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_24M,$V3_12M,$V4_14M,model:$FINETUNE_DIR/bc_v5_base_focused_12000000.zip,model:$FINETUNE_DIR/bc_v5_base_focused_13000000.zip"
BASE_LATE_16M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_24M,$V3_12M,$V4_14M,$HEUR_MODEL,model:$FINETUNE_DIR/bc_v5_base_focused_12000000.zip,model:$FINETUNE_DIR/bc_v5_base_focused_14000000.zip"
BASE_LATE_18M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_24M,$V3_12M,$V4_14M,$HEUR_MODEL,model:$FINETUNE_DIR/bc_v5_base_focused_14000000.zip,model:$FINETUNE_DIR/bc_v5_base_focused_16000000.zip"
BASE_LATE_20M="$B,$B,$B,$B,$B,$B,$B,$B,$LH_BASE,$LH_BASE,$GAMMA_BASE,$V2_24M,$V3_12M,$V4_14M,$HEUR_MODEL,model:$FINETUNE_DIR/bc_v5_base_focused_16000000.zip,model:$FINETUNE_DIR/bc_v5_base_focused_18000000.zip"

log_step "train v5 PPO from v2 BC-only to 20M, base-focused"
train_stage bc_v5_base_focused_2000000 "$BC_MODEL" 2000000:0.00005 "$BASE_ONLY" 5502
train_stage bc_v5_base_focused_4000000 "$FINETUNE_DIR/bc_v5_base_focused_2000000.zip" 4000000:0.000025 "$BASE90_LH10" 5504
train_stage bc_v5_base_focused_6000000 "$FINETUNE_DIR/bc_v5_base_focused_4000000.zip" 6000000:0.000025 "$BASE80_EXPERT20" 5506
train_stage bc_v5_base_focused_8000000 "$FINETUNE_DIR/bc_v5_base_focused_6000000.zip" 8000000:0.00001 "$BASE70_HISTORY30" 5508
train_stage bc_v5_base_focused_10000000 "$FINETUNE_DIR/bc_v5_base_focused_8000000.zip" 10000000:0.00001 "$BASE65_HISTORY35" 5510
train_stage bc_v5_base_focused_11000000 "$FINETUNE_DIR/bc_v5_base_focused_10000000.zip" 11000000:0.0000075 "$BASE_GAUNTLET_10M" 5511
train_stage bc_v5_base_focused_12000000 "$FINETUNE_DIR/bc_v5_base_focused_11000000.zip" 12000000:0.0000075 "$BASE_GAUNTLET_11M" 5512
train_stage bc_v5_base_focused_13000000 "$FINETUNE_DIR/bc_v5_base_focused_12000000.zip" 13000000:0.0000075 "$BASE_GAUNTLET_12M" 5513
train_stage bc_v5_base_focused_14000000 "$FINETUNE_DIR/bc_v5_base_focused_13000000.zip" 14000000:0.0000075 "$BASE_GAUNTLET_13M" 5514
train_stage bc_v5_base_focused_16000000 "$FINETUNE_DIR/bc_v5_base_focused_14000000.zip" 16000000:0.000005 "$BASE_GAUNTLET_14M" 5516
train_stage bc_v5_base_focused_18000000 "$FINETUNE_DIR/bc_v5_base_focused_16000000.zip" 18000000:0.0000025 "$BASE_LATE_16M" 5518
train_stage bc_v5_base_focused_20000000 "$FINETUNE_DIR/bc_v5_base_focused_18000000.zip" 20000000:0.0000025 "$BASE_LATE_18M" 5520

plot_full_curve

log_step "evaluate all v5 checkpoints against base_model over 100 seeds"
"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir "$FINETUNE_DIR" \
  --base-model models/base_model.zip \
  --submission-root "$SUBMISSION_ALL" \
  --base-report-dir "$ALL_CKPT_ROOT/base_model" \
  --heuristic-report-dir "$ALL_CKPT_ROOT/heuristic" \
  --candidates \
    bc_v5_base_focused_2000000 \
    bc_v5_base_focused_4000000 \
    bc_v5_base_focused_6000000 \
    bc_v5_base_focused_8000000 \
    bc_v5_base_focused_10000000 \
    bc_v5_base_focused_11000000 \
    bc_v5_base_focused_12000000 \
    bc_v5_base_focused_13000000 \
    bc_v5_base_focused_14000000 \
    bc_v5_base_focused_16000000 \
    bc_v5_base_focused_18000000 \
    bc_v5_base_focused_20000000 \
  --opponents base_model \
  --seeds $(seq 0 99) \
  --sleep-between-matches 1.0 \
  --keep-existing-submissions \
  > logs/eval_bc_ppo_v5_base_model_100seeds.log 2>&1

log_step "evaluate all v5 checkpoints against heuristic over 100 seeds"
"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir "$FINETUNE_DIR" \
  --base-model models/base_model.zip \
  --submission-root "$SUBMISSION_ALL" \
  --base-report-dir "$ALL_CKPT_ROOT/base_model" \
  --heuristic-report-dir "$ALL_CKPT_ROOT/heuristic" \
  --candidates \
    bc_v5_base_focused_2000000 \
    bc_v5_base_focused_4000000 \
    bc_v5_base_focused_6000000 \
    bc_v5_base_focused_8000000 \
    bc_v5_base_focused_10000000 \
    bc_v5_base_focused_11000000 \
    bc_v5_base_focused_12000000 \
    bc_v5_base_focused_13000000 \
    bc_v5_base_focused_14000000 \
    bc_v5_base_focused_16000000 \
    bc_v5_base_focused_18000000 \
    bc_v5_base_focused_20000000 \
  --opponents heuristic \
  --seeds $(seq 0 99) \
  --sleep-between-matches 1.0 \
  --keep-existing-submissions \
  > logs/eval_bc_ppo_v5_heuristic_100seeds.log 2>&1

log_step "done"
echo "BC source: $BC_MODEL"
echo "PPO models: $FINETUNE_DIR"
echo "All-checkpoint reports: $ALL_CKPT_ROOT"
echo "Reward curve: $FINETUNE_DIR/bc_v5_base_focused_full_reward_curve.png"
