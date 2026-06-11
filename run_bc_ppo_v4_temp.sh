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

DATASET="datasets/imitation/v4_balanced_expert_seed5000.npz"
DATASET_REPORT="datasets/imitation/v4_balanced_expert_seed5000.report.json"
BC_MODEL="models_imitation/bc_v4_balanced_expert_seed5000.zip"
BC_REPORT="models_imitation/bc_v4_balanced_expert_seed5000.report.json"
FINETUNE_DIR="models_imitation/finetuned_v4"
TB_BC_DIR="lux_tensorboard/imitation_bc_v4"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v4"

EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v4_100seeds"
BC_ONLY_ROOT="$EVAL_ROOT/bc_only"
ALL_CKPT_ROOT="$EVAL_ROOT/all_checkpoints"
SUBMISSION_BC_ONLY="submission_imitation_eval_bc_ppo_v4_bc_only_100seeds"
SUBMISSION_ALL="submission_imitation_eval_bc_ppo_v4_100seeds"
BC_ONLY_MODELS_DIR="models_imitation/bc_only_v4_for_eval"

mkdir -p \
  logs datasets/imitation models_imitation \
  "$FINETUNE_DIR" "$TB_BC_DIR" "$TB_PPO_DIR" \
  "$BC_ONLY_MODELS_DIR" \
  "$BC_ONLY_ROOT/base_model" "$BC_ONLY_ROOT/heuristic" \
  "$ALL_CKPT_ROOT/base_model" "$ALL_CKPT_ROOT/heuristic"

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
  log_step "plot full v4 reward curve"
  "$PYTHON" - <<'PY'
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out_dir = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/models_imitation/finetuned_v4")
pattern = re.compile(r"bc_v4_balanced_expert_(\d+)\.reward_curve\.csv$")
files = []
for path in out_dir.glob("bc_v4_balanced_expert_*.reward_curve.csv"):
    match = pattern.match(path.name)
    if match:
        files.append((int(match.group(1)), path))
files.sort()
if not files:
    raise SystemExit("no v4 reward curve files found")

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
merged_csv = out_dir / "bc_v4_balanced_expert_full_reward_curve.csv"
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
    rolling.append(sum(ys[lo : idx + 1]) / (idx - lo + 1))

best_idx = max(range(len(ys)), key=lambda i: ys[i])
last_25 = sum(ys[-25:]) / min(25, len(ys))
last_100 = sum(ys[-100:]) / min(100, len(ys))

fig, ax = plt.subplots(figsize=(13, 6.5), dpi=160)
ax.plot(xs, ys, color="#9aa8b5", linewidth=0.9, alpha=0.45, label="raw ep_rew_mean")
ax.plot(xs, rolling, color="#1f6f8b", linewidth=2.2, label=f"rolling mean ({window} points)")
for mark in [2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20]:
    ax.axvline(mark, color="#d7dde3", linewidth=0.8, linestyle="--", zorder=0)
ax.scatter([xs[best_idx]], [ys[best_idx]], color="#c23b22", s=42, zorder=4, label=f"best {ys[best_idx]:.1f} @ {xs[best_idx]:.2f}M")
ax.set_title("BC+PPO v4 Full Reward Curve (0-20M)", fontsize=15, pad=12)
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
png = out_dir / "bc_v4_balanced_expert_full_reward_curve.png"
svg = out_dir / "bc_v4_balanced_expert_full_reward_curve.svg"
fig.savefig(png)
fig.savefig(svg)
plt.close(fig)

summary_rows = []
for end in [2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20]:
    start = 0 if end == 2 else ([2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20][[2, 4, 6, 8, 10, 11, 12, 13, 14, 16, 18, 20].index(end) - 1])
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

summary_csv = out_dir / "bc_v4_balanced_expert_full_reward_curve_summary.csv"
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

log_step "checking required expert, baseline, and historical models"
require_file models/base_model.zip
require_file models/long_horizon_vs_base.zip
require_file models/long_horizon_vs_heuristic.zip
require_file models/heuristic_model.zip
require_file models_optimization/long_horizon_vs_base_gamma9993_slow.zip
require_file models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip

if [[ -f "$DATASET" ]]; then
  log_step "skip v4 dataset collection because $DATASET exists"
else
  log_step "collect v4 masked imitation dataset, target 4M-5M samples"
  "$PYTHON" -m imitation_pipeline.collect_imitation_dataset \
    --experts \
      model:models/long_horizon_vs_base.zip:0.35 \
      model:models/long_horizon_vs_heuristic.zip:0.20 \
      model:models/heuristic_model.zip:0.25 \
      model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip:0.15 \
      model:models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip:0.05 \
    --opponent model:models/base_model.zip \
    --reward-mode competitive \
    --episodes 3500 \
    --max-samples 5000000 \
    --seed 5000 \
    --deterministic \
    --device cpu \
    --output "$DATASET" \
    --report "$DATASET_REPORT" \
    > logs/v4_collect_balanced_expert_seed5000.log 2>&1
fi
require_file "$DATASET"

if [[ -f "$BC_MODEL" ]]; then
  log_step "skip v4 BC pretrain because $BC_MODEL exists"
else
  log_step "BC pretrain v4"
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
    --seed 6000 \
    --device auto \
    --tensorboard-dir "$TB_BC_DIR" \
    > logs/v4_bc_pretrain_balanced_expert_seed5000.log 2>&1
fi
require_file "$BC_MODEL"

log_step "evaluate v4 BC-only over 100 seeds"
ln -sf ../bc_v4_balanced_expert_seed5000.zip "$BC_ONLY_MODELS_DIR/bc_v4_balanced_expert_bc_only.zip"
if [[ -f "$BC_ONLY_ROOT/base_model/summary.csv" && -f "$BC_ONLY_ROOT/heuristic/summary.csv" ]]; then
  log_step "skip v4 BC-only eval because both summary.csv files already exist"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$BC_ONLY_MODELS_DIR" \
    --base-model models/base_model.zip \
    --submission-root "$SUBMISSION_BC_ONLY" \
    --base-report-dir "$BC_ONLY_ROOT/base_model" \
    --heuristic-report-dir "$BC_ONLY_ROOT/heuristic" \
    --candidates bc_v4_balanced_expert_bc_only \
    --opponents base_model heuristic \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v4_bc_only_100seeds.log 2>&1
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
V3_BEST="model:models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip"
V4_MIX_6M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_2000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_4000000.zip"
V4_MIX_8M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_4000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_6000000.zip,model:models/long_horizon_vs_base.zip"
V4_MIX_10M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_6000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_8000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip"
V4_MIX_11M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_8000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_10000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip"
V4_MIX_12M="model:models/base_model.zip,model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_10000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_11000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_base.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
V4_MIX_13M="model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_11000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_12000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
V4_MIX_14M="model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_12000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_13000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
V4_MIX_16M="model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_12000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_14000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
V4_MIX_18M="model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_14000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_16000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"
V4_MIX_20M="model:models/base_model.zip,model:models/base_model.zip,heuristic,$V3_BEST,model:$FINETUNE_DIR/bc_v4_balanced_expert_16000000.zip,model:$FINETUNE_DIR/bc_v4_balanced_expert_18000000.zip,model:models/long_horizon_vs_base.zip,model:models/long_horizon_vs_heuristic.zip,model:models_optimization/long_horizon_vs_base_gamma9993_slow.zip"

log_step "train v4 PPO to 20M with dense checkpoints around 12M"
train_stage bc_v4_balanced_expert_2000000 "$BC_MODEL" 2000000:0.00005 "$BASE90_HEUR10" 4402
train_stage bc_v4_balanced_expert_4000000 "$FINETUNE_DIR/bc_v4_balanced_expert_2000000.zip" 4000000:0.000025 "$BASE90_HEUR10" 4404
train_stage bc_v4_balanced_expert_6000000 "$FINETUNE_DIR/bc_v4_balanced_expert_4000000.zip" 6000000:0.000025 "$V4_MIX_6M" 4406
train_stage bc_v4_balanced_expert_8000000 "$FINETUNE_DIR/bc_v4_balanced_expert_6000000.zip" 8000000:0.00001 "$V4_MIX_8M" 4408
train_stage bc_v4_balanced_expert_10000000 "$FINETUNE_DIR/bc_v4_balanced_expert_8000000.zip" 10000000:0.00001 "$V4_MIX_10M" 4410
train_stage bc_v4_balanced_expert_11000000 "$FINETUNE_DIR/bc_v4_balanced_expert_10000000.zip" 11000000:0.0000075 "$V4_MIX_11M" 4411
train_stage bc_v4_balanced_expert_12000000 "$FINETUNE_DIR/bc_v4_balanced_expert_11000000.zip" 12000000:0.0000075 "$V4_MIX_12M" 4412
train_stage bc_v4_balanced_expert_13000000 "$FINETUNE_DIR/bc_v4_balanced_expert_12000000.zip" 13000000:0.0000075 "$V4_MIX_13M" 4413
train_stage bc_v4_balanced_expert_14000000 "$FINETUNE_DIR/bc_v4_balanced_expert_13000000.zip" 14000000:0.0000075 "$V4_MIX_14M" 4414
train_stage bc_v4_balanced_expert_16000000 "$FINETUNE_DIR/bc_v4_balanced_expert_14000000.zip" 16000000:0.000005 "$V4_MIX_16M" 4416
train_stage bc_v4_balanced_expert_18000000 "$FINETUNE_DIR/bc_v4_balanced_expert_16000000.zip" 18000000:0.000005 "$V4_MIX_18M" 4418
train_stage bc_v4_balanced_expert_20000000 "$FINETUNE_DIR/bc_v4_balanced_expert_18000000.zip" 20000000:0.000005 "$V4_MIX_20M" 4420

plot_full_curve

log_step "evaluate all v4 checkpoints over 100 seeds"
"$PYTHON" eval_optimization_heuristic_models.py \
  --models-dir "$FINETUNE_DIR" \
  --base-model models/base_model.zip \
  --submission-root "$SUBMISSION_ALL" \
  --base-report-dir "$ALL_CKPT_ROOT/base_model" \
  --heuristic-report-dir "$ALL_CKPT_ROOT/heuristic" \
  --candidates \
    bc_v4_balanced_expert_2000000 \
    bc_v4_balanced_expert_4000000 \
    bc_v4_balanced_expert_6000000 \
    bc_v4_balanced_expert_8000000 \
    bc_v4_balanced_expert_10000000 \
    bc_v4_balanced_expert_11000000 \
    bc_v4_balanced_expert_12000000 \
    bc_v4_balanced_expert_13000000 \
    bc_v4_balanced_expert_14000000 \
    bc_v4_balanced_expert_16000000 \
    bc_v4_balanced_expert_18000000 \
    bc_v4_balanced_expert_20000000 \
  --opponents base_model heuristic \
  --seeds $(seq 0 99) \
  --sleep-between-matches 1.0 \
  --keep-existing-submissions \
  > logs/eval_bc_ppo_v4_all_checkpoints_100seeds.log 2>&1

log_step "done"
echo "Dataset: $DATASET"
echo "BC model: $BC_MODEL"
echo "PPO models: $FINETUNE_DIR"
echo "BC-only reports: $BC_ONLY_ROOT"
echo "All-checkpoint reports: $ALL_CKPT_ROOT"
echo "Reward curve: $FINETUNE_DIR/bc_v4_balanced_expert_full_reward_curve.png"
