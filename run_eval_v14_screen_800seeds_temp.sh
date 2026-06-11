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

REPORT_ROOT="agent_eval_reports/bc_ppo_eval_v14_screen_800seeds"
MODELS_DIR="$REPORT_ROOT/candidate_models"
BASE_MODEL="models/base_model.zip"
SUBMISSION_ROOT="submission_imitation_eval_v14_screen_800seeds"

STAGE1_DIR="$REPORT_ROOT/stage1_200seeds/base_model"
STAGE2_DIR="$REPORT_ROOT/stage2_400seeds/base_model"
STAGE3_DIR="$REPORT_ROOT/stage3_800seeds/base_model"

SLEEP_BETWEEN_MATCHES="${V14_SLEEP_BETWEEN_MATCHES:-1.0}"

mkdir -p logs "$MODELS_DIR" "$STAGE1_DIR" "$STAGE2_DIR" "$STAGE3_DIR" "$REPORT_ROOT/metadata"

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[error] missing file: $path" >&2
    exit 1
  fi
}

link_candidate() {
  local name="$1"
  local src="$2"
  require_file "$src"
  ln -sf "../../../$src" "$MODELS_DIR/${name}.zip"
}

run_eval() {
  local stage_name="$1"
  local report_dir="$2"
  local candidates_file="$3"
  shift 3
  local seeds=("$@")

  if [[ ! -s "$candidates_file" ]]; then
    echo "[$(date '+%F %T')] ${stage_name}: no candidates, skip"
    return 0
  fi

  mapfile -t candidates < "$candidates_file"
  echo "[$(date '+%F %T')] ${stage_name}: candidates=${candidates[*]}"
  echo "[$(date '+%F %T')] ${stage_name}: seed_count=${#seeds[@]} output=$report_dir"

  "$PYTHON" eval_optimization_heuristic_models.py \
    --models-dir "$MODELS_DIR" \
    --base-model "$BASE_MODEL" \
    --submission-root "$SUBMISSION_ROOT/$stage_name" \
    --base-report-dir "$report_dir" \
    --heuristic-report-dir "$REPORT_ROOT/${stage_name}/heuristic_unused" \
    --candidates "${candidates[@]}" \
    --opponents base_model \
    --seeds "${seeds[@]}" \
    --sleep-between-matches "$SLEEP_BETWEEN_MATCHES" \
    --keep-existing-submissions \
    > "logs/eval_v14_${stage_name}.log" 2>&1
}

select_candidates() {
  local summary="$1"
  local output="$2"
  local min_win="$3"
  local min_side="$4"
  local max_side_gap="$5"
  local require_wilson="$6"

  "$PYTHON" - "$summary" "$output" "$min_win" "$min_side" "$max_side_gap" "$require_wilson" <<'PY'
import csv
import math
import sys
from pathlib import Path

summary = Path(sys.argv[1])
output = Path(sys.argv[2])
min_win = float(sys.argv[3])
min_side = float(sys.argv[4])
max_side_gap = float(sys.argv[5])
require_wilson = float(sys.argv[6])

def wilson_low(wins: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    phat = wins / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return center - half

rows = []
if summary.exists():
    with summary.open(newline="") as f:
        for row in csv.DictReader(f):
            a0 = float(row["candidate_as_agent0_win_rate"])
            a1 = float(row["candidate_as_agent1_win_rate"])
            n = int(row["matches_per_side"])
            w0 = int(row["candidate_as_agent0_wins"])
            w1 = int(row["candidate_as_agent1_wins"])
            avg = (a0 + a1) / 2
            side_gap = abs(a0 - a1)
            combined_low = wilson_low(w0 + w1, n * 2)
            passed = (
                avg >= min_win
                and min(a0, a1) >= min_side
                and side_gap <= max_side_gap
                and combined_low >= require_wilson
            )
            rows.append((passed, avg, combined_low, side_gap, row["candidate"], a0, a1))

rows.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
selected = [name for passed, _avg, _low, _gap, name, _a0, _a1 in rows if passed]
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(selected) + ("\n" if selected else ""), encoding="utf-8")

ranked = output.with_suffix(".ranked.csv")
ranked.write_text(
    "candidate,passed,win_rate,wilson_low,side_gap,agent0,agent1\n"
    + "".join(
        f"{name},{int(passed)},{avg:.6f},{low:.6f},{gap:.6f},{a0:.6f},{a1:.6f}\n"
        for passed, avg, low, gap, name, a0, a1 in rows
    ),
    encoding="utf-8",
)
print(f"[select] summary={summary}")
print(f"[select] selected={len(selected)} output={output}")
for passed, avg, low, gap, name, a0, a1 in rows:
    print(f"[select] {name}: pass={passed} win={avg:.2%} low={low:.2%} side={a0:.2%}/{a1:.2%} gap={gap:.2%}")
PY
}

write_report() {
  "$PYTHON" - "$REPORT_ROOT" <<'PY'
from pathlib import Path
import csv
import json

root = Path(__import__("sys").argv[1])

def read_summary(path: Path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        a0 = float(row["candidate_as_agent0_win_rate"])
        a1 = float(row["candidate_as_agent1_win_rate"])
        row["avg_win_rate"] = (a0 + a1) / 2
    rows.sort(key=lambda r: r["avg_win_rate"], reverse=True)
    return rows

sections = []
sections.append("# V14 候选模型 800 Seeds 分层筛选报告\n")
sections.append("## 1. 筛选目标\n")
sections.append(
    "本轮不训练新模型，只对历史候选 checkpoint 做分层评估，目标是快速找出有可能在完整 800 seeds 中稳定超过 `base_model` 的模型。"
    "筛选流程为 200 seeds 快筛、400 seeds 复筛、800 seeds 最终确认。\n"
)
sections.append("## 2. 候选模型\n")
candidate_file = root / "metadata" / "stage0_all_candidates.txt"
if candidate_file.exists():
    for name in candidate_file.read_text(encoding="utf-8").splitlines():
        if name.strip():
            sections.append(f"- `{name.strip()}`\n")
sections.append("\n## 3. 筛选阈值\n")
sections.append("- Stage1 200 seeds：平均胜率 >= 54%，双边最低胜率 >= 50%。\n")
sections.append("- Stage2 400 seeds：平均胜率 >= 53.5%，双边最低胜率 >= 50%，双边差距 <= 10%，Wilson lower >= 50%。\n")
sections.append("- Stage3 800 seeds：不再筛选，只对 Stage2 晋级模型做最终确认。\n")

for title, rel in [
    ("Stage1 200 seeds", "stage1_200seeds/base_model/summary.csv"),
    ("Stage2 400 seeds", "stage2_400seeds/base_model/summary.csv"),
    ("Stage3 800 seeds", "stage3_800seeds/base_model/summary.csv"),
]:
    rows = read_summary(root / rel)
    sections.append(f"\n## 4. {title} 结果\n")
    if not rows:
        sections.append("该阶段没有结果，可能是没有候选晋级或评估尚未运行。\n")
        continue
    sections.append("| 排名 | 模型 | 平均胜率 | agent0 | agent1 | 胜场 | city tiles agent0/agent1 |\n")
    sections.append("|---:|---|---:|---:|---:|---:|---:|\n")
    for i, row in enumerate(rows, 1):
        a0 = float(row["candidate_as_agent0_win_rate"])
        a1 = float(row["candidate_as_agent1_win_rate"])
        wins = int(row["candidate_as_agent0_wins"]) + int(row["candidate_as_agent1_wins"])
        total = int(row["matches_per_side"]) * 2
        sections.append(
            f"| {i} | `{row['candidate']}` | {row['avg_win_rate']:.2%} | {a0:.2%} | {a1:.2%} | "
            f"{wins}/{total} | {float(row['avg_city_tiles_as_agent0']):.2f}/{float(row['avg_city_tiles_as_agent1']):.2f} |\n"
        )

sections.append("\n## 5. 初步结论\n")
stage3 = read_summary(root / "stage3_800seeds/base_model/summary.csv")
stage2 = read_summary(root / "stage2_400seeds/base_model/summary.csv")
stage1 = read_summary(root / "stage1_200seeds/base_model/summary.csv")
best_rows = stage3 or stage2 or stage1
if best_rows:
    best = best_rows[0]
    stage_name = "800 seeds" if stage3 else "400 seeds" if stage2 else "200 seeds"
    sections.append(
        f"当前已完成阶段中表现最好的是 `{best['candidate']}`，在 {stage_name} 下平均胜率为 {best['avg_win_rate']:.2%}。"
        "最终是否优于 V6A 14M 的 800 seeds 基准，需要以 Stage3 800 seeds 结果为准。\n"
    )
else:
    sections.append("当前还没有可用评估结果。\n")

(root / "REPORT.md").write_text("".join(sections), encoding="utf-8")
print(f"[report] wrote {root / 'REPORT.md'}")
PY
}

require_file "$BASE_MODEL"

echo "[$(date '+%F %T')] preparing V14 candidate model links"
rm -f "$MODELS_DIR"/*.zip

link_candidate "bc_v12a_v6a125_kl_bc_sparse002_1250000" "models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_1250000.zip"
link_candidate "bc_v13_conservative_r01" "models_imitation/finetuned_v13/bc_v13_conservative_r01.zip"
link_candidate "bc_v13_balanced_r02" "models_imitation/finetuned_v13/bc_v13_balanced_r02.zip"
link_candidate "bc_v13_explore_r05" "models_imitation/finetuned_v13/bc_v13_explore_r05.zip"
link_candidate "bc_v6a_from_v3_12500000" "models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"
link_candidate "bc_heuristic_model_oriented_v3_12000000" "models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_12000000.zip"
link_candidate "bc_v4_balanced_expert_14000000" "models_imitation/finetuned_v4/bc_v4_balanced_expert_14000000.zip"

find "$MODELS_DIR" -maxdepth 1 -type l -name '*.zip' -printf '%f\n' | sed 's/.zip$//' | sort > "$REPORT_ROOT/metadata/stage0_all_candidates.txt"
cp "$REPORT_ROOT/metadata/stage0_all_candidates.txt" "$REPORT_ROOT/metadata/stage1_candidates.txt"

mapfile -t STAGE1_SEEDS < <(seq 0 4 796)
mapfile -t STAGE2_SEEDS < <(seq 0 2 798)
mapfile -t STAGE3_SEEDS < <(seq 0 799)

run_eval "stage1_200seeds" "$STAGE1_DIR" "$REPORT_ROOT/metadata/stage1_candidates.txt" "${STAGE1_SEEDS[@]}"
select_candidates "$STAGE1_DIR/summary.csv" "$REPORT_ROOT/metadata/stage2_candidates.txt" 0.54 0.50 1.00 0.00

run_eval "stage2_400seeds" "$STAGE2_DIR" "$REPORT_ROOT/metadata/stage2_candidates.txt" "${STAGE2_SEEDS[@]}"
select_candidates "$STAGE2_DIR/summary.csv" "$REPORT_ROOT/metadata/stage3_candidates.txt" 0.535 0.50 0.10 0.50

run_eval "stage3_800seeds" "$STAGE3_DIR" "$REPORT_ROOT/metadata/stage3_candidates.txt" "${STAGE3_SEEDS[@]}"

write_report

echo "[$(date '+%F %T')] done"
echo "[report] $REPORT_ROOT/REPORT.md"
