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

MODEL="models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
BASE_MODEL="models/base_model.zip"
SUBMISSION_ROOT="submission_imitation_eval_v6a14_deterministic_100seeds"
REPORT_ROOT="agent_eval_reports/bc_ppo_eval_v6_100seeds/deterministic_v6a14"
REPORT_DIR="$REPORT_ROOT/base_model"
STOCHASTIC_SUMMARY="agent_eval_reports/bc_ppo_eval_v6_100seeds/all_checkpoints/base_model/summary.csv"

mkdir -p logs "$REPORT_DIR"

"$PYTHON" - <<'PY'
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from eval_optimization_heuristic_models import (
    ensure_submission,
    opponent_agent,
    patch_submission_main_for_cpu,
    patch_submission_wrapper_stderr_filter,
    run_seed_set,
    write_reports,
)
from lux_ppo_pipeline import prepare_submission


root = Path("/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2")
model_path = root / "models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip"
base_model = root / "models/base_model.zip"
submission_root = root / "submission_imitation_eval_v6a14_deterministic_100seeds"
report_root = root / "agent_eval_reports/bc_ppo_eval_v6_100seeds/deterministic_v6a14"
report_dir = report_root / "base_model"
stochastic_summary = root / "agent_eval_reports/bc_ppo_eval_v6_100seeds/all_checkpoints/base_model/summary.csv"

candidate_name = "bc_v6a_from_v3_14000000_deterministic"
candidate_submission = submission_root / candidate_name
summary_path = report_dir / "summary.csv"

if not model_path.exists():
    raise FileNotFoundError(model_path)
if not base_model.exists():
    raise FileNotFoundError(base_model)
if not stochastic_summary.exists():
    raise FileNotFoundError(stochastic_summary)

base_submission = ensure_submission(
    project_dir=root,
    model_path=base_model,
    submission_root=submission_root,
    name="base_model",
    keep_existing=True,
)

if not summary_path.exists() or os.environ.get("FORCE", "0") == "1":
    prepare_submission(
        project_dir=root,
        model_path=model_path,
        output_dir=candidate_submission,
        keep_existing=True,
    )
    patch_submission_main_for_cpu(candidate_submission)
    patch_submission_wrapper_stderr_filter(candidate_submission)

    agent_policy = candidate_submission / "agent_policy.py"
    text = agent_policy.read_text(encoding="utf-8")
    count = text.count("deterministic=False")
    if count < 2:
        raise RuntimeError(f"expected at least 2 deterministic=False sites, found {count}")
    agent_policy.write_text(text.replace("deterministic=False", "deterministic=True"), encoding="utf-8")
    print(f"[patch] deterministic=True in {agent_policy} sites={count}", flush=True)

    result = run_seed_set(
        project_dir=root,
        candidate_name=candidate_name,
        candidate_submission=candidate_submission,
        opponent_name="base_model",
        opponent_spec=opponent_agent(root, "base_model", base_submission),
        seeds=range(100),
        render_html=False,
        render_root=report_dir / "replays",
        sleep_between_matches=2.0,
    )
    write_reports([result], report_dir)
else:
    print(f"[skip] existing deterministic summary: {summary_path}", flush=True)


def read_row(path: Path, candidate: str | None = None) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if candidate is None:
        if len(rows) != 1:
            raise RuntimeError(f"expected one row in {path}, got {len(rows)}")
        return rows[0]
    for row in rows:
        if row["candidate"] == candidate:
            return row
    raise RuntimeError(f"missing candidate {candidate} in {path}")


def metrics(row: dict[str, str]) -> dict[str, float]:
    wins0 = int(row["candidate_as_agent0_wins"])
    wins1 = int(row["candidate_as_agent1_wins"])
    matches = int(row["matches_per_side"])
    total_matches = matches * 2
    return {
        "agent0_win_rate": float(row["candidate_as_agent0_win_rate"]),
        "agent1_win_rate": float(row["candidate_as_agent1_win_rate"]),
        "wins": wins0 + wins1,
        "matches": total_matches,
        "win_rate": (wins0 + wins1) / total_matches,
        "avg_city_tiles_as_agent0": float(row["avg_city_tiles_as_agent0"]),
        "avg_city_tiles_as_agent1": float(row["avg_city_tiles_as_agent1"]),
    }


stochastic = metrics(read_row(stochastic_summary, "bc_v6a_from_v3_14000000"))
deterministic = metrics(read_row(summary_path, candidate_name))
gap = deterministic["win_rate"] - stochastic["win_rate"]

compare_rows = [
    {"mode": "stochastic", **stochastic},
    {"mode": "deterministic", **deterministic},
]
compare_csv = report_root / "deterministic_vs_stochastic_compare.csv"
with compare_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "mode",
            "win_rate",
            "wins",
            "matches",
            "agent0_win_rate",
            "agent1_win_rate",
            "avg_city_tiles_as_agent0",
            "avg_city_tiles_as_agent1",
        ],
    )
    writer.writeheader()
    writer.writerows(compare_rows)

compare_md = report_root / "DETERMINISTIC_COMPARE.md"
lines = [
    "# V6A 14M Deterministic Eval Compare",
    "",
    "| Mode | vs base_model | agent0 | agent1 | city tiles agent0/agent1 |",
    "|---|---:|---:|---:|---:|",
]
for row in compare_rows:
    lines.append(
        f"| {row['mode']} | {row['win_rate']*100:.1f}% ({int(row['wins'])}/{int(row['matches'])}) | "
        f"{row['agent0_win_rate']*100:.1f}% | {row['agent1_win_rate']*100:.1f}% | "
        f"{row['avg_city_tiles_as_agent0']:.2f}/{row['avg_city_tiles_as_agent1']:.2f} |"
    )
lines += [
    "",
    f"Deterministic minus stochastic: {gap*100:+.1f} percentage points.",
    "",
    f"Deterministic report: `{report_dir.relative_to(root)}`",
    f"Comparison CSV: `{compare_csv.relative_to(root)}`",
]
compare_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

print(f"[compare] wrote {compare_csv}", flush=True)
print(f"[compare] wrote {compare_md}", flush=True)
print(f"[compare] deterministic - stochastic = {gap*100:+.1f} pp", flush=True)
PY

echo "Deterministic report: $REPORT_DIR"
echo "Comparison: $REPORT_ROOT/DETERMINISTIC_COMPARE.md"
