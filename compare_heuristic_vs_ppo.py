import argparse
import subprocess
import sys
from pathlib import Path


def run_evaluation(agent0: str, agent1: str, seeds: list[int], output_path: Path, render_html: bool) -> None:
    command = [
        sys.executable,
        "evaluate_agents.py",
        "--agent0",
        agent0,
        "--agent1",
        agent1,
        "--seeds",
        *[str(seed) for seed in seeds],
        "--json-out",
        str(output_path),
    ]
    if render_html:
        command.append("--render-html")
        command.extend(["--render-dir", str(output_path.with_suffix("").as_posix() + "_replays")])

    print("[compare] " + " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare heuristic agent against the PPO baseline in both player orders.")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(20)))
    parser.add_argument("--output-dir", type=Path, default=Path("agent_eval_reports"))
    parser.add_argument("--render-html", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_evaluation(
        "heuristic",
        "ppo",
        args.seeds,
        args.output_dir / "heuristic_vs_ppo.json",
        args.render_html,
    )
    run_evaluation(
        "ppo",
        "heuristic",
        args.seeds,
        args.output_dir / "ppo_vs_heuristic.json",
        args.render_html,
    )
    print(f"Saved reports to {args.output_dir}")


if __name__ == "__main__":
    main()
