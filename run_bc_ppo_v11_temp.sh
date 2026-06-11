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

FINETUNE_DIR="models_imitation/finetuned_v11"
TB_PPO_DIR="lux_tensorboard/imitation_finetune_v11"
EVAL_ROOT="agent_eval_reports/bc_ppo_eval_v11_100seeds"
BASE_MODEL="models/base_model.zip"
V6A14_MODEL="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
V10B2_MODEL="models_imitation/finetuned_v10/bc_v10b_pure_sparse_2000000.zip"
V5_12_MODEL="models_imitation/finetuned_v5/bc_v5_base_focused_12000000.zip"
V6_RESULTS="agent_eval_reports/bc_ppo_eval_v6_100seeds/all_checkpoints/base_model/results.json"
V10_RESULTS="agent_eval_reports/bc_ppo_eval_v10_100seeds/all_checkpoints/v10b_pure_sparse/base_model/results.json"

mkdir -p \
  logs \
  "$FINETUNE_DIR" \
  "$TB_PPO_DIR" \
  "$EVAL_ROOT/all_checkpoints/base_model" \
  "$EVAL_ROOT/hard_seeds"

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

build_opponent_pool() {
  local items=()
  local i
  for i in $(seq 1 18); do
    items+=("model:$BASE_MODEL")
  done
  items+=("model:$V6A14_MODEL")
  items+=("model:$V10B2_MODEL")
  items+=("model:$V5_12_MODEL")
  local IFS=,
  echo "${items[*]}"
}

OPPONENT_POOL="$(build_opponent_pool)"

COMMON_PPO_ARGS=(
  --output-dir "$FINETUNE_DIR"
  --tensorboard-dir "$TB_PPO_DIR"
  --checkpoint-freq 8192
  --device cpu
  --n-steps 8192
  --batch-size 2048
  --gamma 0.999
  --gae-lambda 0.98
  --vf-coef 0.5
  --keep-work-dir
)

train_stage() {
  local branch="$1"
  local reward_mode="$2"
  local run_name="$3"
  local pretrained="$4"
  local target_steps="$5"
  local learning_rate="$6"
  local run_id="$7"
  local clip_range="$8"
  local ent_coef="$9"
  local output_model="$FINETUNE_DIR/${run_name}.zip"
  local log_file="logs/${run_name}.log"

  if [[ -f "$output_model" ]]; then
    log_step "skip $branch PPO $run_name because $output_model exists"
    return 0
  fi

  require_file "$pretrained"
  log_step "train $branch PPO $run_name from $pretrained target=$target_steps lr=$learning_rate reward=$reward_mode clip=$clip_range ent=$ent_coef"
  "$PYTHON" -m imitation_pipeline.finetune_from_bc \
    --pretrained-model "$pretrained" \
    --run-name "$run_name" \
    --schedule "${target_steps}:${learning_rate}" \
    --opponent "$OPPONENT_POOL" \
    --run-id "$run_id" \
    --reward-mode "$reward_mode" \
    --clip-range "$clip_range" \
    --ent-coef "$ent_coef" \
    "${COMMON_PPO_ARGS[@]}" \
    > "$log_file" 2>&1

  require_file "$output_model"
}

plot_branch_curve() {
  local prefix="$1"
  local title="$2"
  log_step "plot reward curve for $prefix"
  "$PYTHON" - "$prefix" "$title" <<'PY_PLOT'
from pathlib import Path
import csv
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

prefix = sys.argv[1]
title = sys.argv[2]
out_dir = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/models_imitation/finetuned_v11")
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
PY_PLOT
}

extract_initial_hard_seeds() {
  log_step "extract initial hard seeds from V6A14 and V10B2 prior evaluations"
  "$PYTHON" - <<'PY_HARD'
from pathlib import Path
import json

root = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2")
out_dir = root / "agent_eval_reports/bc_ppo_eval_v11_100seeds/hard_seeds"
out_dir.mkdir(parents=True, exist_ok=True)

sources = [
    (root / "agent_eval_reports/bc_ppo_eval_v6_100seeds/all_checkpoints/base_model/results.json", "bc_v6a_from_v3_14000000"),
    (root / "agent_eval_reports/bc_ppo_eval_v10_100seeds/all_checkpoints/v10b_pure_sparse/base_model/results.json", "bc_v10b_pure_sparse_2000000"),
]
all_hard = set()
details = {}
for path, candidate in sources:
    if not path.exists():
        details[candidate] = {"missing": str(path)}
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = next((item for item in data if item.get("candidate") == candidate), None)
    if entry is None:
        details[candidate] = {"missing_candidate": candidate, "path": str(path)}
        continue
    losses_agent0 = sorted(
        int(result["seed"])
        for result in entry["candidate_as_agent0"]["results"]
        if result.get("winner") != 0
    )
    losses_agent1 = sorted(
        int(result["seed"])
        for result in entry["candidate_as_agent1"]["results"]
        if result.get("winner") != 1
    )
    hard = sorted(set(losses_agent0) | set(losses_agent1))
    all_hard.update(hard)
    details[candidate] = {
        "losses_as_agent0": losses_agent0,
        "losses_as_agent1": losses_agent1,
        "unique_hard_seeds": hard,
        "unique_hard_seed_count": len(hard),
    }

all_hard = sorted(all_hard)
(out_dir / "initial_hard_seeds.txt").write_text("\n".join(str(seed) for seed in all_hard) + ("\n" if all_hard else ""), encoding="utf-8")
(out_dir / "initial_hard_seeds.json").write_text(json.dumps({"sources": details, "union": all_hard}, indent=2), encoding="utf-8")
print(f"[hard-seeds] wrote {out_dir / 'initial_hard_seeds.txt'} count={len(all_hard)}")
PY_HARD
}

write_v11_gate_report() {
  log_step "write V11 ranked summary and gate report"
  "$PYTHON" - <<'PY_REPORT'
from pathlib import Path
import csv
import json
import math

root = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2")
eval_root = root / "agent_eval_reports/bc_ppo_eval_v11_100seeds"
report_dir = eval_root / "all_checkpoints/base_model"
hard_dir = eval_root / "hard_seeds"
summary_csv = report_dir / "summary.csv"
results_json = report_dir / "results.json"
ranked_csv = eval_root / "v11_ranked_summary.csv"
gate_md = eval_root / "V11_GATE_REPORT.md"

if not summary_csv.exists() or not results_json.exists():
    raise SystemExit("missing summary.csv/results.json; evaluation has not completed")

initial_hard_path = hard_dir / "initial_hard_seeds.txt"
initial_hard = set()
if initial_hard_path.exists():
    initial_hard = {int(line.strip()) for line in initial_hard_path.read_text(encoding="utf-8").splitlines() if line.strip()}

results = {item["candidate"]: item for item in json.loads(results_json.read_text(encoding="utf-8"))}

def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    phat = wins / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return (centre - margin) / denom

def branch_of(candidate: str) -> str:
    if candidate.startswith("bc_v11a"):
        return "V11A pure_sparse conservative"
    if candidate.startswith("bc_v11b"):
        return "V11B pure_sparse moderate"
    if candidate.startswith("bc_v11c"):
        return "V11C sparse_mix_002"
    if candidate.startswith("bc_v11d"):
        return "V11D sparse_mix_005"
    return "unknown"

def target_of(candidate: str) -> str:
    tail = candidate.rsplit("_", 1)[-1]
    if tail.isdigit():
        return f"{int(tail) / 1_000_000:.2f}M"
    return tail

def candidate_win_on_result(result: dict, side: str) -> bool:
    if side == "agent0":
        return result.get("winner") == 0
    return result.get("winner") == 1

rows = []
with summary_csv.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        candidate = row["candidate"]
        wins0 = int(row["candidate_as_agent0_wins"])
        wins1 = int(row["candidate_as_agent1_wins"])
        matches = int(row["matches_per_side"])
        total_wins = wins0 + wins1
        total_matches = matches * 2
        total_rate = total_wins / total_matches if total_matches else 0.0
        side0 = float(row["candidate_as_agent0_win_rate"])
        side1 = float(row["candidate_as_agent1_win_rate"])
        item = results.get(candidate)
        hard_wins = 0
        hard_matches = 0
        loss_seeds = set()
        if item:
            for result in item["candidate_as_agent0"]["results"]:
                seed = int(result["seed"])
                if result.get("winner") != 0:
                    loss_seeds.add(seed)
                if seed in initial_hard:
                    hard_matches += 1
                    hard_wins += int(candidate_win_on_result(result, "agent0"))
            for result in item["candidate_as_agent1"]["results"]:
                seed = int(result["seed"])
                if result.get("winner") != 1:
                    loss_seeds.add(seed)
                if seed in initial_hard:
                    hard_matches += 1
                    hard_wins += int(candidate_win_on_result(result, "agent1"))
        hard_rate = hard_wins / hard_matches if hard_matches else 0.0
        loss_path = hard_dir / f"{candidate}_loss_seeds.txt"
        loss_path.write_text("\n".join(str(seed) for seed in sorted(loss_seeds)) + ("\n" if loss_seeds else ""), encoding="utf-8")
        promote = total_rate >= 0.67 and min(side0, side1) >= 0.58 and wilson_lower(total_wins, total_matches) >= 0.60
        rows.append({
            "candidate": candidate,
            "branch": branch_of(candidate),
            "target": target_of(candidate),
            "wins": total_wins,
            "matches": total_matches,
            "win_rate": total_rate,
            "agent0_win_rate": side0,
            "agent1_win_rate": side1,
            "min_side_win_rate": min(side0, side1),
            "wilson_low_95": wilson_lower(total_wins, total_matches),
            "initial_hard_seed_win_rate": hard_rate,
            "initial_hard_seed_matches": hard_matches,
            "unique_loss_seed_count": len(loss_seeds),
            "promote_candidate": promote,
        })

rows.sort(key=lambda r: (r["win_rate"], r["min_side_win_rate"], r["wilson_low_95"]), reverse=True)
with ranked_csv.open("w", newline="", encoding="utf-8") as f:
    fieldnames = list(rows[0].keys()) if rows else []
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

lines = []
lines.append("# V11 Gate Report")
lines.append("")
lines.append("本文件由 `run_bc_ppo_v11_temp.sh` 在 100 seeds 评估后自动生成。")
lines.append("")
lines.append("## Gate 标准")
lines.append("")
lines.append("- 当前 Champion 参考：V6A 14M，vs base_model = 64.0%。")
lines.append("- 晋级阈值：总胜率 >= 67.0%，正反手最低胜率 >= 58.0%，Wilson 95% 下界 >= 60.0%。")
lines.append("- hard-seed 指标基于 V6A 14M 与 V10B 2M 的历史失败 seeds 并集。")
lines.append("")
lines.append("## 排名")
lines.append("")
lines.append("| Rank | Candidate | Branch | Target | Win Rate | agent0/agent1 | Wilson Low | Hard Seed WR | Promote |")
lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
for idx, row in enumerate(rows, start=1):
    lines.append(
        f"| {idx} | `{row['candidate']}` | {row['branch']} | {row['target']} | "
        f"{row['win_rate']*100:.1f}% ({row['wins']}/{row['matches']}) | "
        f"{row['agent0_win_rate']*100:.1f}%/{row['agent1_win_rate']*100:.1f}% | "
        f"{row['wilson_low_95']*100:.1f}% | "
        f"{row['initial_hard_seed_win_rate']*100:.1f}% | "
        f"{'YES' if row['promote_candidate'] else 'no'} |"
    )
lines.append("")
if rows:
    best = rows[0]
    lines.append("## 结论")
    lines.append("")
    lines.append(
        f"当前最佳候选为 `{best['candidate']}`，vs base_model 总胜率为 "
        f"{best['win_rate']*100:.1f}% ({best['wins']}/{best['matches']})。"
    )
    if best["promote_candidate"]:
        lines.append("该候选满足晋级门控，可以替换 Champion。")
    else:
        lines.append("该候选未满足完整晋级门控；如果只高于 V6A 14M 少量百分点，建议保留但不要替换 Champion。")
lines.append("")
lines.append(f"详细排序 CSV：`{ranked_csv.relative_to(root)}`")
lines.append(f"失败 seed 文件目录：`{hard_dir.relative_to(root)}`")
gate_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[v11-report] wrote {ranked_csv}")
print(f"[v11-report] wrote {gate_md}")
PY_REPORT
}

eval_summary_complete() {
  local summary="$EVAL_ROOT/all_checkpoints/base_model/summary.csv"
  if [[ ! -f "$summary" ]]; then
    return 1
  fi
  "$PYTHON" - "$summary" "${V11_CANDIDATES[@]}" <<'PY_EVAL_COMPLETE'
import csv
import sys
from pathlib import Path

summary = Path(sys.argv[1])
expected = set(sys.argv[2:])
with summary.open(newline="", encoding="utf-8") as f:
    actual = {row["candidate"] for row in csv.DictReader(f)}
missing = sorted(expected - actual)
if missing:
    print(f"[eval] existing summary is incomplete; missing {len(missing)} candidates")
    for name in missing:
        print(f"[eval] missing {name}")
    sys.exit(1)
print(f"[eval] existing summary is complete with {len(actual)} candidates")
PY_EVAL_COMPLETE
}

log_step "checking V11 inputs"
require_file "$BASE_MODEL"
require_file "$V6A14_MODEL"
require_file "$V10B2_MODEL"
require_file "$V5_12_MODEL"
require_file "$V6_RESULTS"
require_file "$V10_RESULTS"
extract_initial_hard_seeds

echo "[opponents] base-heavy slots: 18 base_model + V6A14 + V10B2 + V5_12"

V11A_CANDIDATES=(
  bc_v11a_v6a14_pure_sparse_14250000
  bc_v11a_v6a14_pure_sparse_14500000
  bc_v11a_v6a14_pure_sparse_14750000
  bc_v11a_v6a14_pure_sparse_15000000
)
V11B_CANDIDATES=(
  bc_v11b_v6a14_pure_sparse_mid_14250000
  bc_v11b_v6a14_pure_sparse_mid_14500000
  bc_v11b_v6a14_pure_sparse_mid_14750000
  bc_v11b_v6a14_pure_sparse_mid_15000000
)
V11C_CANDIDATES=(
  bc_v11c_v6a14_sparse002_14250000
  bc_v11c_v6a14_sparse002_14500000
  bc_v11c_v6a14_sparse002_14750000
  bc_v11c_v6a14_sparse002_15000000
)
V11D_CANDIDATES=(
  bc_v11d_v6a14_sparse005_14250000
  bc_v11d_v6a14_sparse005_14500000
  bc_v11d_v6a14_sparse005_14750000
  bc_v11d_v6a14_sparse005_15000000
)
V11_CANDIDATES=(
  "${V11A_CANDIDATES[@]}"
  "${V11B_CANDIDATES[@]}"
  "${V11C_CANDIDATES[@]}"
  "${V11D_CANDIDATES[@]}"
)

log_step "train V11A: V6A14 -> pure_sparse conservative"
train_stage V11A pure_sparse bc_v11a_v6a14_pure_sparse_14250000 "$V6A14_MODEL" 14250000 0.0000005 110101 0.03 0.0001
train_stage V11A pure_sparse bc_v11a_v6a14_pure_sparse_14500000 "$FINETUNE_DIR/bc_v11a_v6a14_pure_sparse_14250000.zip" 14500000 0.0000005 110102 0.03 0.0001
train_stage V11A pure_sparse bc_v11a_v6a14_pure_sparse_14750000 "$FINETUNE_DIR/bc_v11a_v6a14_pure_sparse_14500000.zip" 14750000 0.0000005 110103 0.03 0.0001
train_stage V11A pure_sparse bc_v11a_v6a14_pure_sparse_15000000 "$FINETUNE_DIR/bc_v11a_v6a14_pure_sparse_14750000.zip" 15000000 0.0000005 110104 0.03 0.0001
plot_branch_curve bc_v11a_v6a14_pure_sparse "BC+PPO V11A Reward Curve (V6A14 + pure_sparse conservative)"

log_step "train V11B: V6A14 -> pure_sparse moderate"
train_stage V11B pure_sparse bc_v11b_v6a14_pure_sparse_mid_14250000 "$V6A14_MODEL" 14250000 0.0000010 110201 0.05 0.0005
train_stage V11B pure_sparse bc_v11b_v6a14_pure_sparse_mid_14500000 "$FINETUNE_DIR/bc_v11b_v6a14_pure_sparse_mid_14250000.zip" 14500000 0.0000010 110202 0.05 0.0005
train_stage V11B pure_sparse bc_v11b_v6a14_pure_sparse_mid_14750000 "$FINETUNE_DIR/bc_v11b_v6a14_pure_sparse_mid_14500000.zip" 14750000 0.0000005 110203 0.05 0.0005
train_stage V11B pure_sparse bc_v11b_v6a14_pure_sparse_mid_15000000 "$FINETUNE_DIR/bc_v11b_v6a14_pure_sparse_mid_14750000.zip" 15000000 0.0000005 110204 0.05 0.0005
plot_branch_curve bc_v11b_v6a14_pure_sparse_mid "BC+PPO V11B Reward Curve (V6A14 + pure_sparse moderate)"

log_step "train V11C: V6A14 -> sparse_mix_002"
train_stage V11C sparse_mix_002 bc_v11c_v6a14_sparse002_14250000 "$V6A14_MODEL" 14250000 0.0000010 110301 0.05 0.0005
train_stage V11C sparse_mix_002 bc_v11c_v6a14_sparse002_14500000 "$FINETUNE_DIR/bc_v11c_v6a14_sparse002_14250000.zip" 14500000 0.0000010 110302 0.05 0.0005
train_stage V11C sparse_mix_002 bc_v11c_v6a14_sparse002_14750000 "$FINETUNE_DIR/bc_v11c_v6a14_sparse002_14500000.zip" 14750000 0.0000005 110303 0.05 0.0005
train_stage V11C sparse_mix_002 bc_v11c_v6a14_sparse002_15000000 "$FINETUNE_DIR/bc_v11c_v6a14_sparse002_14750000.zip" 15000000 0.0000005 110304 0.05 0.0005
plot_branch_curve bc_v11c_v6a14_sparse002 "BC+PPO V11C Reward Curve (V6A14 + 0.02*dense + terminal)"

log_step "train V11D: V6A14 -> sparse_mix_005"
train_stage V11D sparse_mix_005 bc_v11d_v6a14_sparse005_14250000 "$V6A14_MODEL" 14250000 0.0000010 110401 0.05 0.0005
train_stage V11D sparse_mix_005 bc_v11d_v6a14_sparse005_14500000 "$FINETUNE_DIR/bc_v11d_v6a14_sparse005_14250000.zip" 14500000 0.0000010 110402 0.05 0.0005
train_stage V11D sparse_mix_005 bc_v11d_v6a14_sparse005_14750000 "$FINETUNE_DIR/bc_v11d_v6a14_sparse005_14500000.zip" 14750000 0.0000005 110403 0.05 0.0005
train_stage V11D sparse_mix_005 bc_v11d_v6a14_sparse005_15000000 "$FINETUNE_DIR/bc_v11d_v6a14_sparse005_14750000.zip" 15000000 0.0000005 110404 0.05 0.0005
plot_branch_curve bc_v11d_v6a14_sparse005 "BC+PPO V11D Reward Curve (V6A14 + 0.05*dense + terminal)"

log_step "evaluate all V11 checkpoints vs base_model over 100 seeds"
if eval_summary_complete; then
  log_step "skip V11 full eval because summary.csv already contains every V11 candidate"
else
  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$FINETUNE_DIR" \
    --base-model "$BASE_MODEL" \
    --submission-root submission_imitation_eval_bc_ppo_v11_all_checkpoints_100seeds \
    --base-report-dir "$EVAL_ROOT/all_checkpoints/base_model" \
    --heuristic-report-dir "$EVAL_ROOT/all_checkpoints/heuristic_unused" \
    --candidates "${V11_CANDIDATES[@]}" \
    --opponents base_model \
    --seeds $(seq 0 99) \
    --sleep-between-matches 1.0 \
    --keep-existing-submissions \
    > logs/eval_bc_ppo_v11_all_checkpoints_base_100seeds.log 2>&1
fi

write_v11_gate_report

log_step "done"
echo "V11 PPO models: $FINETUNE_DIR"
echo "V11 base reports: $EVAL_ROOT/all_checkpoints/base_model"
echo "V11 ranked summary: $EVAL_ROOT/v11_ranked_summary.csv"
echo "V11 gate report: $EVAL_ROOT/V11_GATE_REPORT.md"
echo "V11 hard seeds: $EVAL_ROOT/hard_seeds"
