#!/usr/bin/env python3
"""Generate report.md for 100-seed eval dirs and pick top-5 hyperparameter models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class CandidateStats:
    candidate: str
    baseline: str
    wins: int
    losses: int
    ties: int
    matches: int
    win_rate: float
    non_tie_win_rate: float
    agent0_win_rate: float
    agent1_win_rate: float
    position_gap: float
    avg_city_tiles: float
    avg_units: float
    avg_research: float
    avg_steps: float

    @property
    def record(self) -> str:
        return f"{self.wins}/{self.losses}/{self.ties}"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def candidate_stats_from_result(item: Dict[str, Any]) -> CandidateStats:
    as0 = item["candidate_as_agent0"]["summary"]
    as1 = item["candidate_as_agent1"]["summary"]
    wins = as0["agent0_wins"] + as1["agent1_wins"]
    losses = as0["agent1_wins"] + as1["agent0_wins"]
    ties = as0["ties"] + as1["ties"]
    matches = as0["matches"] + as1["matches"]
    win_rate = wins / matches if matches else 0.0
    non_tie = matches - ties
    non_tie_win_rate = wins / non_tie if non_tie else 0.0
    city_tiles = [r["team0"]["city_tiles"] for r in item["candidate_as_agent0"]["results"]]
    city_tiles += [r["team1"]["city_tiles"] for r in item["candidate_as_agent1"]["results"]]
    units = [r["team0"]["units"] for r in item["candidate_as_agent0"]["results"]]
    units += [r["team1"]["units"] for r in item["candidate_as_agent1"]["results"]]
    research = [r["team0"]["research"] for r in item["candidate_as_agent0"]["results"]]
    research += [r["team1"]["research"] for r in item["candidate_as_agent1"]["results"]]
    steps = [r["steps"] for r in item["candidate_as_agent0"]["results"]]
    steps += [r["steps"] for r in item["candidate_as_agent1"]["results"]]
    return CandidateStats(
        candidate=item["candidate"],
        baseline=item["baseline"],
        wins=wins,
        losses=losses,
        ties=ties,
        matches=matches,
        win_rate=win_rate,
        non_tie_win_rate=non_tie_win_rate,
        agent0_win_rate=as0["agent0_win_rate"],
        agent1_win_rate=as1["agent1_win_rate"],
        position_gap=as1["agent1_win_rate"] - as0["agent0_win_rate"],
        avg_city_tiles=mean(city_tiles) if city_tiles else 0.0,
        avg_units=mean(units) if units else 0.0,
        avg_research=mean(research) if research else 0.0,
        avg_steps=mean(steps) if steps else 0.0,
    )


def stats_from_results(results: Sequence[Dict[str, Any]]) -> List[CandidateStats]:
    return [candidate_stats_from_result(item) for item in results]


def stats_from_summary(summary: Sequence[Dict[str, Any]]) -> List[CandidateStats]:
    rows: List[CandidateStats] = []
    for row in summary:
        wins = row["candidate_as_agent0_wins"] + row["candidate_as_agent1_wins"]
        per_side = row["matches_per_side"]
        matches = per_side * 2
        losses = matches - wins - row["ties_as_agent0"] - row["ties_as_agent1"]
        ties = row["ties_as_agent0"] + row["ties_as_agent1"]
        win_rate = wins / matches if matches else 0.0
        non_tie = matches - ties
        rows.append(
            CandidateStats(
                candidate=row["candidate"],
                baseline=row["baseline"],
                wins=wins,
                losses=losses,
                ties=ties,
                matches=matches,
                win_rate=win_rate,
                non_tie_win_rate=wins / non_tie if non_tie else 0.0,
                agent0_win_rate=row["candidate_as_agent0_win_rate"],
                agent1_win_rate=row["candidate_as_agent1_win_rate"],
                position_gap=row["candidate_as_agent1_win_rate"] - row["candidate_as_agent0_win_rate"],
                avg_city_tiles=(row["avg_city_tiles_as_agent0"] + row["avg_city_tiles_as_agent1"]) / 2,
                avg_units=0.0,
                avg_research=0.0,
                avg_steps=0.0,
            )
        )
    return rows


def load_stats(report_dir: Path) -> List[CandidateStats]:
    results_path = report_dir / "results.json"
    summary_path = report_dir / "summary.json"
    if results_path.exists():
        return stats_from_results(load_json(results_path))
    if summary_path.exists():
        return stats_from_summary(load_json(summary_path))
    raise FileNotFoundError(f"No results.json or summary.json in {report_dir}")


def rank_stats(rows: Iterable[CandidateStats]) -> List[CandidateStats]:
    return sorted(
        rows,
        key=lambda row: (row.wins, row.win_rate, row.avg_city_tiles),
        reverse=True,
    )


def series_name(candidate: str) -> str:
    if candidate.startswith("long_horizon_vs_base"):
        return "Long Horizon vs Base"
    if candidate.startswith("long_horizon_vs_heuristic"):
        return "Long Horizon vs Heuristic"
    if candidate.startswith("stable_vs_heuristic"):
        return "Stable vs Heuristic"
    if candidate.startswith("stable_vs_"):
        return "Stable"
    if candidate.startswith("explore_vs_"):
        return "Explore"
    if candidate.startswith("long_horizon_vs_"):
        return "Long Horizon"
    if candidate.startswith("bc_weighted_seed1000"):
        return "BC+PPO Finetune"
    return "Other"


def training_opponent(candidate: str) -> str:
    if "_vs_empty" in candidate:
        return "empty"
    if "_vs_base" in candidate:
        return "base_model"
    if "_vs_heuristic" in candidate:
        return "heuristic"
    return "unknown"


def render_ranking_table(rows: Sequence[CandidateStats], include_steps: bool = True) -> str:
    header = (
        "| 排名 | 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 |"
    )
    sep = "|---:|---|---:|---:|---:|---:|---:|"
    if include_steps:
        header += " 平均步数 |"
        sep += "---:|"
    lines = [header, sep]
    for idx, row in enumerate(rows, start=1):
        line = (
            f"| {idx} | `{row.candidate}` | {row.record} | {pct(row.win_rate)} | "
            f"{pct(row.agent0_win_rate)} | {pct(row.agent1_win_rate)} | {row.avg_city_tiles:.2f} |"
        )
        if include_steps:
            line += f" {row.avg_steps:.1f} |"
        lines.append(line)
    return "\n".join(lines)


def render_single_opponent_report(
    title: str,
    report_dir: Path,
    opponent: str,
    seeds: int,
) -> str:
    rows = rank_stats(load_stats(report_dir))
    total_matches = sum(row.matches for row in rows)
    best = rows[0]
    most_balanced = min(rows, key=lambda row: abs(row.position_gap))
    most_expansion = max(rows, key=lambda row: row.avg_city_tiles)
    worst = rows[-1]

    series_groups: Dict[str, List[CandidateStats]] = {}
    for row in rows:
        series_groups.setdefault(series_name(row.candidate), []).append(row)

    lines = [
        f"# {title}",
        "",
        "## 1. 评估概览",
        "",
        f"本报告基于 `{report_dir.relative_to(PROJECT_DIR)}/results.json` 的 100-seed 评估结果生成。",
        f"对手为 `{opponent}`；每个候选模型使用 {seeds} 个随机 seed，正反手各一局，因此每个候选 {seeds * 2} 局，总计 {total_matches} 局。",
        "",
        f"综合表现最好的是 `{best.candidate}`，战绩 {best.record}，综合胜率 {pct(best.win_rate)}。",
        f"先后手最均衡的是 `{most_balanced.candidate}`，agent0/agent1 胜率差值为 {pct(abs(most_balanced.position_gap))}。",
        f"平均城市格数最高的是 `{most_expansion.candidate}`，达到 {most_expansion.avg_city_tiles:.2f}。",
        "",
        "## 2. 综合排名",
        "",
        render_ranking_table(rows),
        "",
        "## 3. 关键结论",
        "",
        f"### 首选模型：`{best.candidate}`",
        "",
        (
            f"`{best.candidate}` 对 `{opponent}` 取得 {best.wins}/{best.matches} 胜，综合胜率 {pct(best.win_rate)}，"
            f"作为 agent0 胜率 {pct(best.agent0_win_rate)}，作为 agent1 胜率 {pct(best.agent1_win_rate)}。"
        ),
        "",
        f"### 最均衡模型：`{most_balanced.candidate}`",
        "",
        (
            f"`{most_balanced.candidate}` 的 agent0/agent1 胜率分别为 "
            f"{pct(most_balanced.agent0_win_rate)} / {pct(most_balanced.agent1_win_rate)}，差值 {pct(most_balanced.position_gap)}。"
        ),
        "",
        f"### 风险最高模型：`{worst.candidate}`",
        "",
        f"`{worst.candidate}` 当前战绩 {worst.record}，综合胜率 {pct(worst.win_rate)}，排名末位。",
        "",
        "## 4. 系列对比",
        "",
    ]
    for series, group in sorted(series_groups.items()):
        avg_wr = mean(row.win_rate for row in group)
        avg_city = mean(row.avg_city_tiles for row in group)
        best_in_group = max(group, key=lambda row: row.win_rate)
        lines.extend(
            [
                f"### {series}",
                "",
                (
                    f"该系列共 {len(group)} 个模型，平均综合胜率 {pct(avg_wr)}，"
                    f"平均城市格数 {avg_city:.2f}。组内最佳为 `{best_in_group.candidate}`，"
                    f"战绩 {best_in_group.record}，综合胜率 {pct(best_in_group.win_rate)}。"
                ),
                "",
            ]
        )

    opponent_groups: Dict[str, List[CandidateStats]] = {}
    for row in rows:
        opponent_groups.setdefault(training_opponent(row.candidate), []).append(row)
    lines.extend(["## 5. 训练对手对比", "", "| 训练对手 | 模型数 | 平均综合胜率 | 组内最佳 |", "|---|---:|---:|---|"])
    for train_opp, group in sorted(opponent_groups.items()):
        best_in_group = max(group, key=lambda row: row.win_rate)
        lines.append(
            f"| `{train_opp}` | {len(group)} | {pct(mean(row.win_rate for row in group))} | "
            f"`{best_in_group.candidate}` ({best_in_group.wins}/{best_in_group.matches}) |"
        )

    lines.extend(
        [
            "",
            "## 6. 先后手偏差分析",
            "",
            "| 模型 | agent0 胜率 | agent1 胜率 | 差值(agent1-agent0) |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in sorted(rows, key=lambda row: abs(row.position_gap), reverse=True):
        lines.append(
            f"| `{row.candidate}` | {pct(row.agent0_win_rate)} | {pct(row.agent1_win_rate)} | {pct(row.position_gap)} |"
        )

    lines.extend(["", "## 7. 推荐选择", "", "如果目标是提升当前对手胜率，建议优先考虑：", ""])
    for idx, row in enumerate(rows[:3], start=1):
        lines.append(
            f"{idx}. `{row.candidate}`：{row.wins}/{row.matches} 胜，综合胜率 {pct(row.win_rate)}，"
            f"agent0/agent1 为 {pct(row.agent0_win_rate)} / {pct(row.agent1_win_rate)}。"
        )
    lines.extend(
        [
            "",
            "## 8. 后续实验建议",
            "",
            "建议优先抽查排名前三和先后手差异最大的模型 replay，重点看早期建城、夜晚燃料、单位卡死、研究节奏和终局资源转换。",
            "如需提交前验证，可对首选模型追加更多 seed 或做交叉对局。",
            "",
        ]
    )
    return "\n".join(lines)


def render_bc_ppo_report(report_root: Path, seeds: int) -> str:
    base_rows = rank_stats(load_stats(report_root / "base_model"))
    heur_rows = rank_stats(load_stats(report_root / "heuristic"))
    heur_by_name = {row.candidate: row for row in heur_rows}

    combined: List[Tuple[CandidateStats, CandidateStats]] = []
    for base_row in base_rows:
        heur_row = heur_by_name[base_row.candidate]
        combined.append((base_row, heur_row))
    combined.sort(
        key=lambda pair: (pair[0].win_rate + pair[1].win_rate, pair[0].wins + pair[1].wins),
        reverse=True,
    )
    best_base, best_heur = combined[0]

    lines = [
        "# BC+PPO 全 Checkpoint 100-Seed 评估报告",
        "",
        "## 1. 评估概览",
        "",
        "本报告基于 `agent_eval_reports/bc_ppo_eval_100seeds/all_checkpoints/` 下 100-seed 评估结果生成。",
        "共 9 个 BC+PPO checkpoint，分别对战 `base_model` 与 `heuristic`；每个对手 100 个 seed，正反手各一局。",
        "",
        f"双对手平均胜率最高的是 `{best_base.candidate}`：对 base_model {pct(best_base.win_rate)}，对 heuristic {pct(best_heur.win_rate)}。",
        "",
        "## 2. 综合排名",
        "",
        "| 排名 | Checkpoint | 对 base_model | 对 heuristic | 双对手平均 | base 胜/负 | heuristic 胜/负 | 平均城市格数 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, (base_row, heur_row) in enumerate(combined, start=1):
        avg_wr = (base_row.win_rate + heur_row.win_rate) / 2
        avg_city = (base_row.avg_city_tiles + heur_row.avg_city_tiles) / 2
        ckpt = base_row.candidate.replace("bc_weighted_seed1000_finetune_v1_", "")
        lines.append(
            f"| {idx} | `{ckpt}` | {pct(base_row.win_rate)} | {pct(heur_row.win_rate)} | {pct(avg_wr)} | "
            f"{base_row.wins}/{base_row.losses} | {heur_row.wins}/{heur_row.losses} | {avg_city:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. 关键结论",
            "",
            f"### 最佳综合 checkpoint：`{best_base.candidate.replace('bc_weighted_seed1000_finetune_v1_', '')}`",
            "",
            (
                f"- 对 `base_model`：{best_base.wins}/{best_base.matches} 胜，胜率 {pct(best_base.win_rate)}。\n"
                f"- 对 `heuristic`：{best_heur.wins}/{best_heur.matches} 胜，胜率 {pct(best_heur.win_rate)}。\n"
                f"- 双对手平均胜率 {(best_base.win_rate + best_heur.win_rate) / 2:.1%}。"
            ),
            "",
            "## 4. 推荐选择",
            "",
        ]
    )
    for idx, (base_row, heur_row) in enumerate(combined[:3], start=1):
        ckpt = base_row.candidate.replace("bc_weighted_seed1000_finetune_v1_", "")
        lines.append(
            f"{idx}. `{ckpt}`：base {pct(base_row.win_rate)}，heuristic {pct(heur_row.win_rate)}，"
            f"平均 {pct((base_row.win_rate + heur_row.win_rate) / 2)}。"
        )
    lines.append("")
    return "\n".join(lines)


def select_top5_models() -> List[Dict[str, Any]]:
    base = {row.candidate: row for row in load_stats(PROJECT_DIR / "agent_eval_reports/hparam_eval_base_100_seeds")}
    heur = {row.candidate: row for row in load_stats(PROJECT_DIR / "agent_eval_reports/hparam_eval_heuristic_100_seeds")}
    opt_base = {
        row.candidate: row
        for row in load_stats(PROJECT_DIR / "agent_eval_reports/hparam_eval_optimization_base_100_seeds")
    }
    opt_heur = {
        row.candidate: row
        for row in load_stats(PROJECT_DIR / "agent_eval_reports/hparam_eval_optimization_heuristic_100_seeds")
    }

    matrix_dual = []
    for name in base:
        if name in heur:
            dual_wr = (base[name].win_rate + heur[name].win_rate) / 2
            matrix_dual.append((dual_wr, name, base[name], heur[name]))
    matrix_dual.sort(reverse=True)

    opt_base_ranked = sorted(opt_base.values(), key=lambda row: row.win_rate, reverse=True)
    opt_heur_ranked = sorted(opt_heur.values(), key=lambda row: row.win_rate, reverse=True)

    selected: List[Dict[str, Any]] = []
    used: set[str] = set()

    def add_pick(
        name: str,
        reason: str,
        model_path: Path,
        metrics: Dict[str, Any],
    ) -> None:
        if name in used:
            return
        used.add(name)
        selected.append(
            {
                "rank": len(selected) + 1,
                "candidate": name,
                "model_path": str(model_path.relative_to(PROJECT_DIR)),
                "reason": reason,
                "metrics": metrics,
            }
        )

    def model_path_for(name: str) -> Path:
        if name in opt_base or name in opt_heur or name.startswith(("long_horizon_vs_base_", "stable_vs_heuristic_")):
            return PROJECT_DIR / "models_optimization" / f"{name}.zip"
        return PROJECT_DIR / "models" / f"{name}.zip"

    # 2 best optimization-vs-base models
    for row in opt_base_ranked[:2]:
        if len(selected) >= 2:
            break
        add_pick(
            row.candidate,
            "optimization 组对 base_model 胜率前列",
            model_path_for(row.candidate),
            {
                "vs_base_model": row.win_rate,
                "wins": row.wins,
                "matches": row.matches,
            },
        )

    # 2 best optimization-vs-heuristic models
    for row in opt_heur_ranked[:2]:
        if sum(1 for item in selected if item["candidate"] in opt_heur) >= 2:
            break
        add_pick(
            row.candidate,
            "optimization 组对 heuristic 胜率前列",
            model_path_for(row.candidate),
            {
                "vs_heuristic": row.win_rate,
                "wins": row.wins,
                "matches": row.matches,
            },
        )

    # fill to 5 with best dual-eval matrix models
    for dual_wr, name, base_row, heur_row in matrix_dual:
        if len(selected) >= 5:
            break
        add_pick(
            name,
            "hparam matrix 组双对手平均胜率前列",
            model_path_for(name),
            {
                "vs_base_model": base_row.win_rate,
                "vs_heuristic": heur_row.win_rate,
                "dual_average": dual_wr,
            },
        )

    # if still short, add next best from either optimization leaderboard
    for row in opt_base_ranked + opt_heur_ranked:
        if len(selected) >= 5:
            break
        add_pick(
            row.candidate,
            "补足第 5 名：剩余候选中胜率最高",
            model_path_for(row.candidate),
            {"win_rate": row.win_rate, "baseline": row.baseline},
        )

    return selected[:5]


def render_top5_report(selected: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "# 100-Seed 超参数模型 Top-5 选择报告",
        "",
        "本报告综合以下四个目录的 100-seed 评估结果：",
        "",
        "- `hparam_eval_base_100_seeds`（matrix 模型 vs base_model）",
        "- `hparam_eval_heuristic_100_seeds`（matrix 模型 vs heuristic）",
        "- `hparam_eval_optimization_base_100_seeds`（optimization 模型 vs base_model）",
        "- `hparam_eval_optimization_heuristic_100_seeds`（optimization 模型 vs heuristic）",
        "",
        "选择策略：",
        "",
        "1. 从 optimization-vs-base 榜单取前 2 名；",
        "2. 从 optimization-vs-heuristic 榜单取前 2 名；",
        "3. 用 hparam matrix 双对手平均胜率最高的模型补足到 5 个。",
        "",
        "## 入选模型",
        "",
        "| 排名 | 模型 | 模型路径 | 入选理由 | 关键指标 |",
        "|---:|---|---|---|---|",
    ]
    for item in selected:
        metrics = ", ".join(f"{key}={pct(value)}" if isinstance(value, float) and value <= 1 else f"{key}={value}" for key, value in item["metrics"].items())
        lines.append(
            f"| {item['rank']} | `{item['candidate']}` | `{item['model_path']}` | {item['reason']} | {metrics} |"
        )
    lines.extend(
        [
            "",
            "## 使用建议",
            "",
            "这 5 个模型可作为后续 imitation 数据集、BC 微调对手池或提交前交叉评估的核心候选。",
            "若只追求单一对手极限性能，请同时参考各子目录 `report.md` 中的分榜排名。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    seeds = 100
    report_jobs = [
        (
            PROJECT_DIR / "agent_eval_reports/hparam_eval_base_100_seeds",
            render_single_opponent_report(
                "超参数模型对抗 base_model 评估报告（100 seeds）",
                PROJECT_DIR / "agent_eval_reports/hparam_eval_base_100_seeds",
                "base_model",
                seeds,
            ),
        ),
        (
            PROJECT_DIR / "agent_eval_reports/hparam_eval_heuristic_100_seeds",
            render_single_opponent_report(
                "超参数模型对抗 heuristic 评估报告（100 seeds）",
                PROJECT_DIR / "agent_eval_reports/hparam_eval_heuristic_100_seeds",
                "heuristic",
                seeds,
            ),
        ),
        (
            PROJECT_DIR / "agent_eval_reports/hparam_eval_optimization_base_100_seeds",
            render_single_opponent_report(
                "Optimization 模型对抗 base_model 评估报告（100 seeds）",
                PROJECT_DIR / "agent_eval_reports/hparam_eval_optimization_base_100_seeds",
                "base_model",
                seeds,
            ),
        ),
        (
            PROJECT_DIR / "agent_eval_reports/hparam_eval_optimization_heuristic_100_seeds",
            render_single_opponent_report(
                "Optimization 模型对抗 heuristic 评估报告（100 seeds）",
                PROJECT_DIR / "agent_eval_reports/hparam_eval_optimization_heuristic_100_seeds",
                "heuristic",
                seeds,
            ),
        ),
    ]

    bc_root = PROJECT_DIR / "agent_eval_reports/bc_ppo_eval_100seeds"
    bc_report = render_bc_ppo_report(bc_root / "all_checkpoints", seeds)
    report_jobs.append((bc_root, bc_report))
    report_jobs.append((bc_root / "all_checkpoints", bc_report))

    for report_dir, content in report_jobs:
        report_dir.mkdir(parents=True, exist_ok=True)
        out = report_dir / "report.md"
        out.write_text(content, encoding="utf-8")
        print(f"[report] wrote {out.relative_to(PROJECT_DIR)}")

    selected = select_top5_models()
    selection_dir = PROJECT_DIR / "agent_eval_reports"
    selection_json = selection_dir / "selected_models_top5_100seeds.json"
    selection_json.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    selection_md = selection_dir / "selected_models_top5_100seeds.md"
    selection_md.write_text(render_top5_report(selected), encoding="utf-8")
    print(f"[report] wrote {selection_json.relative_to(PROJECT_DIR)}")
    print(f"[report] wrote {selection_md.relative_to(PROJECT_DIR)}")
    print("[top5]")
    for item in selected:
        print(f"  {item['rank']}. {item['candidate']}")


if __name__ == "__main__":
    main()
