from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from imitation_pipeline.common import resolve_project_path, write_json


PROJECT_DIR = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/kinova/anaconda3/envs/kaggle/bin/python")


@dataclass(frozen=True)
class StartModel:
    key: str
    path: str
    note: str


@dataclass(frozen=True)
class Variant:
    key: str
    reward_mode: str
    lr: float
    clip_range: float
    ent_coef: float
    kl_coef: float
    bc_coef: float
    hard_seed_prob: float
    note: str


@dataclass(frozen=True)
class Candidate:
    name: str
    start: StartModel
    variant: Variant
    steps: int
    model_path: Path


START_MODELS = [
    StartModel(
        key="v13explore",
        path="models_imitation/finetuned_v13/bc_v13_explore_r05.zip",
        note="V14 800 seeds 最强，vs base_model 58.25%",
    ),
    StartModel(
        key="v6a125",
        path="models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip",
        note="V14 800 seeds 第二，vs base_model 57.38%",
    ),
    StartModel(
        key="v13cons",
        path="models_imitation/finetuned_v13/bc_v13_conservative_r01.zip",
        note="V14 800 seeds 第三，正反手较均衡",
    ),
    StartModel(
        key="v12a125",
        path="models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_1250000.zip",
        note="V12/V14 稳定候选",
    ),
]


VARIANTS = [
    Variant(
        key="micro_sparse002",
        reward_mode="sparse_mix_002",
        lr=5e-7,
        clip_range=0.03,
        ent_coef=3e-4,
        kl_coef=0.02,
        bc_coef=0.015,
        hard_seed_prob=0.50,
        note="最保守，小步保留原策略",
    ),
    Variant(
        key="balanced_sparse002",
        reward_mode="sparse_mix_002",
        lr=7.5e-7,
        clip_range=0.05,
        ent_coef=5e-4,
        kl_coef=0.01,
        bc_coef=0.01,
        hard_seed_prob=0.50,
        note="V13 explore 降幅版本",
    ),
    Variant(
        key="explore_sparse002",
        reward_mode="sparse_mix_002",
        lr=1e-6,
        clip_range=0.05,
        ent_coef=1e-3,
        kl_coef=0.005,
        bc_coef=0.005,
        hard_seed_prob=0.40,
        note="适度探索，防止完全局部停滞",
    ),
    Variant(
        key="pure_sparse_guarded",
        reward_mode="pure_sparse",
        lr=7.5e-7,
        clip_range=0.03,
        ent_coef=5e-4,
        kl_coef=0.015,
        bc_coef=0.015,
        hard_seed_prob=0.55,
        note="纯终局胜负，但用 KL/BC 限制漂移",
    ),
]


STEP_GRID = [25_000, 50_000, 100_000, 150_000, 200_000]


def run_command(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=PROJECT_DIR, stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def require_file(path: str | Path) -> Path:
    resolved = resolve_project_path(Path(path))
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved


def build_opponent_pool(base_model: Path, anchor_models: list[Path]) -> str:
    items = [f"model:{base_model}"] * 17
    # 85% base_model, 15% stable anchors.
    for model in anchor_models[:3]:
        items.append(f"model:{model}")
    return ",".join(items)


def generate_candidates(args: argparse.Namespace) -> list[Candidate]:
    starts = START_MODELS[: args.max_starts]
    variants = VARIANTS[: args.max_variants]
    steps_grid = STEP_GRID[: args.max_steps_per_variant]
    candidates: list[Candidate] = []
    output_dir = resolve_project_path(Path(args.output_dir))
    for start in starts:
        for variant in variants:
            for steps in steps_grid:
                name = f"bc_v15_{start.key}_{variant.key}_{steps:06d}"
                candidates.append(Candidate(name, start, variant, steps, output_dir / f"{name}.zip"))
    return candidates


def train_candidate(args: argparse.Namespace, candidate: Candidate, opponent_pool: str) -> None:
    if candidate.model_path.exists() and not args.overwrite:
        print(f"[train] skip existing {candidate.name}", flush=True)
        return
    cmd = [
        str(PYTHON),
        "-m",
        "imitation_pipeline.v12_finetune_ppo_kl_bc",
        "--pretrained-model",
        candidate.start.path,
        "--teacher-model",
        args.teacher_model,
        "--bc-replay",
        args.bc_replay,
        "--hard-seed-file",
        args.hard_seed_file,
        "--run-name",
        candidate.name,
        "--output-dir",
        args.output_dir,
        "--tensorboard-dir",
        args.tensorboard_dir,
        "--schedule",
        f"{candidate.steps}:{candidate.variant.lr:.10f}",
        "--opponent",
        opponent_pool,
        "--reward-mode",
        candidate.variant.reward_mode,
        "--checkpoint-freq",
        str(candidate.steps),
        "--run-id",
        str(args.run_id),
        "--device",
        "cpu",
        "--n-steps",
        str(args.n_steps),
        "--batch-size",
        str(args.batch_size),
        "--gamma",
        "0.999",
        "--gae-lambda",
        "0.98",
        "--clip-range",
        str(candidate.variant.clip_range),
        "--ent-coef",
        str(candidate.variant.ent_coef),
        "--vf-coef",
        "0.5",
        "--target-kl",
        "0.03",
        "--kl-coef",
        str(candidate.variant.kl_coef),
        "--bc-coef",
        str(candidate.variant.bc_coef),
        "--hard-seed-prob",
        str(candidate.variant.hard_seed_prob),
        "--keep-work-dir",
    ]
    if args.overwrite:
        cmd.append("--overwrite")
    print(f"[train] {candidate.name}", flush=True)
    run_command(cmd, resolve_project_path(Path(args.log_dir)) / f"{candidate.name}.log")


def link_models(candidates: list[Candidate], models_dir: Path, selected_names: list[str] | None = None) -> list[str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    for old in models_dir.glob("*.zip"):
        old.unlink()
    names = []
    selected = set(selected_names) if selected_names else None
    for candidate in candidates:
        if selected is not None and candidate.name not in selected:
            continue
        if not candidate.model_path.exists():
            continue
        target = models_dir / f"{candidate.name}.zip"
        target.symlink_to(os.path.relpath(candidate.model_path, models_dir))
        names.append(candidate.name)
    return names


def seeds_for_stage(stage: str, smoke: bool = False) -> list[int]:
    if smoke:
        return [0]
    if stage == "stage1_200seeds":
        return list(range(0, 800, 4))
    if stage == "stage2_400seeds":
        return list(range(0, 800, 2))
    if stage == "stage3_800seeds":
        return list(range(800))
    raise ValueError(stage)


def run_eval_stage(
    args: argparse.Namespace,
    stage: str,
    candidate_names: list[str],
    seeds: list[int],
    report_dir_override: Path | None = None,
    submission_stage: str | None = None,
    log_name: str | None = None,
) -> Path:
    report_root = resolve_project_path(Path(args.report_root))
    models_dir = report_root / "candidate_models"
    report_dir = report_dir_override or report_root / stage / "base_model"
    submission_stage = submission_stage or stage
    log_name = log_name or stage
    if not candidate_names:
        print(f"[eval] {stage}: no candidates", flush=True)
        return report_dir / "summary.csv"
    report_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PYTHON),
        "eval_optimization_heuristic_models.py",
        "--models-dir",
        str(models_dir),
        "--base-model",
        args.base_model,
        "--submission-root",
        f"{args.submission_root}/{submission_stage}",
        "--base-report-dir",
        str(report_dir),
        "--heuristic-report-dir",
        str(report_root / submission_stage / "heuristic_unused"),
        "--candidates",
        *candidate_names,
        "--opponents",
        "base_model",
        "--seeds",
        *[str(seed) for seed in seeds],
        "--sleep-between-matches",
        str(args.sleep_between_matches),
        "--keep-existing-submissions",
    ]
    print(f"[eval] {stage}: candidates={len(candidate_names)} seeds={len(seeds)}", flush=True)
    run_command(cmd, resolve_project_path(Path(args.log_dir)) / f"eval_v15_{log_name}.log")
    return report_dir / "summary.csv"


def completed_candidates(summary_csv: Path) -> set[str]:
    if not summary_csv.exists():
        return set()
    with summary_csv.open(newline="", encoding="utf-8") as f:
        return {row["candidate"] for row in csv.DictReader(f) if row.get("candidate")}


def merge_summary_csv(target_csv: Path, extra_csv: Path, candidate_order: list[str]) -> None:
    rows_by_candidate: dict[str, dict[str, str]] = {}
    fieldnames: list[str] | None = None
    for path in (target_csv, extra_csv):
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = list(reader.fieldnames or [])
            for row in reader:
                candidate = row.get("candidate")
                if candidate:
                    rows_by_candidate[candidate] = row
    if not fieldnames:
        raise FileNotFoundError(f"No summary rows to merge: {target_csv}, {extra_csv}")
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidate_order:
            row = rows_by_candidate.get(candidate)
            if row:
                writer.writerow(row)


def wilson_lower(wins: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    phat = wins / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return (centre - margin) / denom


def read_summary(summary_csv: Path) -> list[dict[str, object]]:
    if not summary_csv.exists():
        return []
    rows = []
    with summary_csv.open(newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            n = int(raw["matches_per_side"])
            w0 = int(raw["candidate_as_agent0_wins"])
            w1 = int(raw["candidate_as_agent1_wins"])
            a0 = float(raw["candidate_as_agent0_win_rate"])
            a1 = float(raw["candidate_as_agent1_win_rate"])
            wins = w0 + w1
            total = 2 * n
            rows.append(
                {
                    "candidate": raw["candidate"],
                    "wins": wins,
                    "total": total,
                    "win_rate": wins / total if total else 0.0,
                    "agent0": a0,
                    "agent1": a1,
                    "side_gap": abs(a0 - a1),
                    "wilson_low": wilson_lower(wins, total),
                    "avg_city_tiles_agent0": float(raw["avg_city_tiles_as_agent0"]),
                    "avg_city_tiles_agent1": float(raw["avg_city_tiles_as_agent1"]),
                }
            )
    rows.sort(key=lambda row: (row["win_rate"], row["wilson_low"], -row["side_gap"]), reverse=True)
    return rows


def select_stage(rows: list[dict[str, object]], stage: str) -> list[str]:
    if stage == "stage1_200seeds":
        selected = [
            row["candidate"]
            for row in rows
            if row["win_rate"] >= 0.60
            and min(row["agent0"], row["agent1"]) >= 0.56
            and row["side_gap"] <= 0.12
        ]
        return [str(name) for name in selected[:8]]
    if stage == "stage2_400seeds":
        selected = [
            row["candidate"]
            for row in rows
            if row["win_rate"] >= 0.62
            and min(row["agent0"], row["agent1"]) >= 0.58
            and row["side_gap"] <= 0.08
            and row["wilson_low"] >= 0.585
        ]
        return [str(name) for name in selected[:4]]
    raise ValueError(stage)


def write_selection(rows: list[dict[str, object]], selected: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(selected) + ("\n" if selected else ""), encoding="utf-8")
    ranked = path.with_suffix(".ranked.csv")
    with ranked.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["candidate", "selected", "win_rate", "wilson_low", "agent0", "agent1", "side_gap", "wins", "total"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "candidate": row["candidate"],
                    "selected": int(str(row["candidate"]) in selected),
                    "win_rate": f"{row['win_rate']:.6f}",
                    "wilson_low": f"{row['wilson_low']:.6f}",
                    "agent0": f"{row['agent0']:.6f}",
                    "agent1": f"{row['agent1']:.6f}",
                    "side_gap": f"{row['side_gap']:.6f}",
                    "wins": row["wins"],
                    "total": row["total"],
                }
            )


def write_report(args: argparse.Namespace, candidates: list[Candidate]) -> None:
    report_root = resolve_project_path(Path(args.report_root))
    lines = [
        "# V15 Champion-Challenger 短训筛选报告",
        "",
        "## 1. 设计",
        "",
        "V15 围绕 V14 800 seeds 中表现最好的历史 checkpoint 做短程 Champion-Challenger 搜索。",
        "起点覆盖 V13 explore r05、V6A 12.5M、V13 conservative r01 和 V12A 1.25M。",
        "每个起点搭配多个 PPO 变体，训练步数集中在 25k-200k，避免长训导致策略漂移。",
        "",
        "## 2. 候选配置",
        "",
        "| 起点 | 变体 | steps | 模型 |",
        "|---|---|---:|---|",
    ]
    for candidate in candidates:
        lines.append(f"| {candidate.start.key} | {candidate.variant.key} | {candidate.steps} | `{candidate.name}` |")
    lines.extend(
        [
            "",
            "## 3. Gate 标准",
            "",
            "- Stage1 200 seeds：平均胜率 >= 60%，双边最低胜率 >= 56%，正反手差距 <= 12%，最多保留 8 个候选。",
            "- Stage2 400 seeds：平均胜率 >= 62%，双边最低胜率 >= 58%，正反手差距 <= 8%，Wilson 95% lower >= 58.5%，最多保留 4 个候选。",
            "- Stage3 800 seeds：最终确认；只有 800 seeds 胜率超过 64% 的模型才建议替换 champion。",
            "",
            "## 4. 分阶段结果",
            "",
        ]
    )
    for stage in ("stage1_200seeds", "stage2_400seeds", "stage3_800seeds"):
        rows = read_summary(report_root / stage / "base_model" / "summary.csv")
        lines.extend([f"### {stage}", ""])
        if not rows:
            lines.append("无结果。")
            lines.append("")
            continue
        lines.append("| 排名 | 模型 | 胜率 | agent0/agent1 | Wilson Low | 胜场 |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for idx, row in enumerate(rows, start=1):
            lines.append(
                f"| {idx} | `{row['candidate']}` | {row['win_rate']:.2%} | "
                f"{row['agent0']:.2%}/{row['agent1']:.2%} | {row['wilson_low']:.2%} | "
                f"{row['wins']}/{row['total']} |"
            )
        lines.append("")
    stage3_rows = read_summary(report_root / "stage3_800seeds" / "base_model" / "summary.csv")
    lines.extend(["## 5. 结论", ""])
    if stage3_rows:
        best = stage3_rows[0]
        lines.append(
            f"当前 V15 最强候选是 `{best['candidate']}`，800 seeds 胜率为 {best['win_rate']:.2%}，"
            f"Wilson 95% 下界为 {best['wilson_low']:.2%}。是否替换 champion 取决于其是否超过 64% 目标线。"
        )
    else:
        lines.append("Stage3 尚未产生结果，当前只能根据 Stage1/Stage2 判断。")
    report_root.joinpath("REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] wrote {report_root / 'REPORT.md'}", flush=True)


def write_metadata(args: argparse.Namespace, candidates: list[Candidate], opponent_pool: str) -> None:
    report_root = resolve_project_path(Path(args.report_root))
    payload = {
        "starts": [asdict(start) for start in START_MODELS[: args.max_starts]],
        "variants": [asdict(variant) for variant in VARIANTS[: args.max_variants]],
        "step_grid": STEP_GRID[: args.max_steps_per_variant],
        "candidates": [
            {
                "name": candidate.name,
                "start": candidate.start.key,
                "variant": candidate.variant.key,
                "steps": candidate.steps,
                "model_path": str(candidate.model_path),
            }
            for candidate in candidates
        ],
        "opponent_pool": opponent_pool,
        "stage_seeds": {
            "stage1_200seeds": seeds_for_stage("stage1_200seeds", args.smoke_test),
            "stage2_400seeds": seeds_for_stage("stage2_400seeds", args.smoke_test),
            "stage3_800seeds": seeds_for_stage("stage3_800seeds", args.smoke_test),
        },
    }
    write_json(report_root / "metadata" / "config.json", payload)


def run_pipeline(args: argparse.Namespace) -> None:
    for required in [args.base_model, args.teacher_model, args.bc_replay, args.hard_seed_file]:
        require_file(required)
    for start in START_MODELS[: args.max_starts]:
        require_file(start.path)

    output_dir = resolve_project_path(Path(args.output_dir))
    report_root = resolve_project_path(Path(args.report_root))
    models_dir = report_root / "candidate_models"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    resolve_project_path(Path(args.log_dir)).mkdir(parents=True, exist_ok=True)

    anchor_models = [require_file("models_imitation/finetuned_v13/bc_v13_explore_r05.zip"), require_file("models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip"), require_file("models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_1250000.zip")]
    opponent_pool = build_opponent_pool(require_file(args.base_model), anchor_models)
    candidates = generate_candidates(args)
    write_metadata(args, candidates, opponent_pool)

    if args.smoke_test:
        candidates = candidates[:1]

    for idx, candidate in enumerate(candidates, start=1):
        print(f"[pipeline] train {idx}/{len(candidates)} {candidate.name}", flush=True)
        train_candidate(args, candidate, opponent_pool)

    stage1_names = link_models(candidates, models_dir)
    stage1_summary = report_root / "stage1_200seeds" / "base_model" / "summary.csv"
    if args.resume_stage1_existing:
        completed = completed_candidates(stage1_summary)
        pending_stage1_names = [name for name in stage1_names if name not in completed]
        if completed and pending_stage1_names:
            resume_stage = "stage1_200seeds_resume_from_existing"
            print(
                f"[resume] stage1 existing={len(completed)} pending={len(pending_stage1_names)}; "
                "evaluating pending candidates only",
                flush=True,
            )
            resume_summary = run_eval_stage(
                args,
                "stage1_200seeds",
                pending_stage1_names,
                seeds_for_stage("stage1_200seeds", args.smoke_test),
                report_dir_override=report_root / resume_stage / "base_model",
                submission_stage=resume_stage,
                log_name=resume_stage,
            )
            merge_summary_csv(stage1_summary, resume_summary, stage1_names)
            summary1 = stage1_summary
        elif completed and not pending_stage1_names:
            print(f"[resume] stage1 already complete: {len(completed)} candidates", flush=True)
            summary1 = stage1_summary
        else:
            summary1 = run_eval_stage(args, "stage1_200seeds", stage1_names, seeds_for_stage("stage1_200seeds", args.smoke_test))
    else:
        summary1 = run_eval_stage(args, "stage1_200seeds", stage1_names, seeds_for_stage("stage1_200seeds", args.smoke_test))
    rows1 = read_summary(summary1)
    stage2_names = select_stage(rows1, "stage1_200seeds")
    write_selection(rows1, stage2_names, report_root / "metadata" / "stage2_candidates.txt")

    link_models(candidates, models_dir, stage2_names)
    summary2 = run_eval_stage(args, "stage2_400seeds", stage2_names, seeds_for_stage("stage2_400seeds", args.smoke_test))
    rows2 = read_summary(summary2)
    stage3_names = select_stage(rows2, "stage2_400seeds")
    write_selection(rows2, stage3_names, report_root / "metadata" / "stage3_candidates.txt")

    link_models(candidates, models_dir, stage3_names)
    run_eval_stage(args, "stage3_800seeds", stage3_names, seeds_for_stage("stage3_800seeds", args.smoke_test))
    write_report(args, candidates)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V15 Champion-Challenger short PPO search with multi-stage gates.")
    parser.add_argument("--output-dir", default="models_imitation/finetuned_v15")
    parser.add_argument("--tensorboard-dir", default="lux_tensorboard/imitation_finetune_v15")
    parser.add_argument("--report-root", default="agent_eval_reports/bc_ppo_eval_v15_800seeds")
    parser.add_argument("--submission-root", default="submission_imitation_eval_v15")
    parser.add_argument("--log-dir", default="logs/v15")
    parser.add_argument("--base-model", default="models/base_model.zip")
    parser.add_argument("--teacher-model", default="models_imitation/finetuned_v13/bc_v13_explore_r05.zip")
    parser.add_argument("--bc-replay", default="datasets/imitation/v12/v12_teacher_v6a14_hard_seed_replay.npz")
    parser.add_argument("--hard-seed-file", default="agent_eval_reports/bc_ppo_eval_v12_100seeds/hard_seeds/v6_v10_v11_failure_seed_union.txt")
    parser.add_argument("--sleep-between-matches", type=float, default=1.0)
    parser.add_argument("--n-steps", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--run-id", type=int, default=150000)
    parser.add_argument("--max-starts", type=int, default=4)
    parser.add_argument("--max-variants", type=int, default=3)
    parser.add_argument("--max-steps-per-variant", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume-stage1-existing", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
