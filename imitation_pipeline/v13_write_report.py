from __future__ import annotations

import argparse
import csv
from pathlib import Path

from imitation_pipeline.common import resolve_project_path


def load_ranked(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a compact V13 manifest/report.")
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--chunk-steps", type=int, required=True)
    args = parser.parse_args()

    root = resolve_project_path(args.report_root)
    promotion = load_ranked(root / "promotion/gate/promotion_ranked_summary.csv")
    fast_reports = sorted(root.glob("fast_round_*/gate/fast_ranked_summary.csv"))

    lines = [
        "# BC+PPO V13 Gated League PBT Report",
        "",
        "## Configuration",
        "",
        f"- rounds: {args.rounds}",
        f"- challengers per round: {args.chunks}",
        f"- chunk steps: {args.chunk_steps}",
        "- fast gate: 20 seeds, win_rate >= 62.5%, min side >= 55.0%",
        "- promotion gate: 100 seeds, win_rate >= 66.0%, min side >= 58.0%, Wilson lower >= 55.0%",
        "- champion reference: V6A 14M, vs base_model = 64.0%",
        "",
        "## Fast Gate Outputs",
        "",
    ]
    for report in fast_reports:
        lines.append(f"- `{report}`")

    lines.extend(["", "## Promotion Evaluation", ""])
    if promotion:
        lines.append("| Rank | Candidate | Win Rate | agent0/agent1 | Wilson Low |")
        lines.append("|---:|---|---:|---:|---:|")
        for idx, row in enumerate(promotion, start=1):
            lines.append(
                f"| {idx} | `{row['candidate']}` | {float(row['win_rate']) * 100:.1f}% "
                f"({row['wins']}/{row['matches']}) | "
                f"{float(row['agent0_win_rate']) * 100:.1f}%/{float(row['agent1_win_rate']) * 100:.1f}% | "
                f"{float(row['wilson_low_95']) * 100:.1f}% |"
            )
    else:
        lines.append("Promotion evaluation has not produced ranked results yet.")

    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[v13-report] wrote {root / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
