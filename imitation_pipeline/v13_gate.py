from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from imitation_pipeline.common import resolve_project_path


def wilson_lower(wins: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    phat = wins / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return (centre - margin) / denom


def load_summary(summary_csv: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with summary_csv.open(newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            wins0 = int(raw["candidate_as_agent0_wins"])
            wins1 = int(raw["candidate_as_agent1_wins"])
            matches_per_side = int(raw["matches_per_side"])
            total_wins = wins0 + wins1
            total_matches = matches_per_side * 2
            side0 = float(raw["candidate_as_agent0_win_rate"])
            side1 = float(raw["candidate_as_agent1_win_rate"])
            rows.append(
                {
                    "candidate": raw["candidate"],
                    "baseline": raw["baseline"],
                    "wins": total_wins,
                    "matches": total_matches,
                    "win_rate": total_wins / total_matches if total_matches else 0.0,
                    "agent0_win_rate": side0,
                    "agent1_win_rate": side1,
                    "min_side_win_rate": min(side0, side1),
                    "wilson_low_95": wilson_lower(total_wins, total_matches),
                    "avg_city_tiles": (
                        float(raw["avg_city_tiles_as_agent0"]) + float(raw["avg_city_tiles_as_agent1"])
                    )
                    / 2,
                }
            )
    rows.sort(key=lambda row: (row["win_rate"], row["min_side_win_rate"], row["wilson_low_95"]), reverse=True)
    return rows


def write_ranked_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate",
        "baseline",
        "wins",
        "matches",
        "win_rate",
        "agent0_win_rate",
        "agent1_win_rate",
        "min_side_win_rate",
        "wilson_low_95",
        "avg_city_tiles",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_gate_report(
    rows: list[dict[str, object]],
    passed: list[dict[str, object]],
    output_dir: Path,
    mode: str,
    win_threshold: float,
    min_side_threshold: float,
    wilson_threshold: float,
    champion_rate: float,
) -> None:
    lines = [
        f"# V13 {mode.title()} Gate Report",
        "",
        "## Gate",
        "",
        f"- win_rate >= {win_threshold * 100:.1f}%",
        f"- min_side_win_rate >= {min_side_threshold * 100:.1f}%",
        f"- Wilson lower >= {wilson_threshold * 100:.1f}%",
        f"- current champion reference = {champion_rate * 100:.1f}%",
        "",
        "## Ranking",
        "",
        "| Rank | Candidate | Win Rate | agent0/agent1 | Wilson Low | Avg City Tiles | Gate |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    passed_names = {str(row["candidate"]) for row in passed}
    for idx, row in enumerate(rows, start=1):
        name = str(row["candidate"])
        lines.append(
            f"| {idx} | `{name}` | {float(row['win_rate']) * 100:.1f}% "
            f"({int(row['wins'])}/{int(row['matches'])}) | "
            f"{float(row['agent0_win_rate']) * 100:.1f}%/{float(row['agent1_win_rate']) * 100:.1f}% | "
            f"{float(row['wilson_low_95']) * 100:.1f}% | "
            f"{float(row['avg_city_tiles']):.2f} | "
            f"{'PASS' if name in passed_names else 'no'} |"
        )
    if rows:
        best = rows[0]
        lines.extend(
            [
                "",
                "## Best",
                "",
                f"Best candidate: `{best['candidate']}`, win_rate={float(best['win_rate']) * 100:.1f}%.",
            ]
        )
    output_dir.joinpath(f"{mode}_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply V13 Champion-Challenger gate to an eval summary.csv.")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["fast", "promotion"], default="fast")
    parser.add_argument("--win-threshold", type=float, default=0.625)
    parser.add_argument("--min-side-threshold", type=float, default=0.55)
    parser.add_argument("--wilson-threshold", type=float, default=0.0)
    parser.add_argument("--champion-rate", type=float, default=0.64)
    args = parser.parse_args()

    summary = resolve_project_path(args.summary)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_summary(summary)
    passed = [
        row
        for row in rows
        if float(row["win_rate"]) >= args.win_threshold
        and float(row["min_side_win_rate"]) >= args.min_side_threshold
        and float(row["wilson_low_95"]) >= args.wilson_threshold
    ]

    write_ranked_csv(rows, output_dir / f"{args.mode}_ranked_summary.csv")
    output_dir.joinpath(f"{args.mode}_gate_passed.txt").write_text(
        "\n".join(str(row["candidate"]) for row in passed) + ("\n" if passed else ""),
        encoding="utf-8",
    )
    output_dir.joinpath(f"{args.mode}_best.txt").write_text(
        (str(rows[0]["candidate"]) + "\n") if rows else "",
        encoding="utf-8",
    )
    output_dir.joinpath(f"{args.mode}_gate.json").write_text(
        json.dumps({"rows": rows, "passed": passed}, indent=2),
        encoding="utf-8",
    )
    write_gate_report(
        rows=rows,
        passed=passed,
        output_dir=output_dir,
        mode=args.mode,
        win_threshold=args.win_threshold,
        min_side_threshold=args.min_side_threshold,
        wilson_threshold=args.wilson_threshold,
        champion_rate=args.champion_rate,
    )
    print(f"[gate] mode={args.mode} rows={len(rows)} passed={len(passed)} output={output_dir}", flush=True)
    if rows:
        print(f"[gate] best={rows[0]['candidate']} win_rate={float(rows[0]['win_rate']) * 100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
