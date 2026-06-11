import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


DEFAULT_CANDIDATES = (
    "stable_vs_empty",
    "stable_vs_base",
    "stable_vs_heuristic",
    "explore_vs_empty",
    "explore_vs_base",
    "explore_vs_heuristic",
    "long_horizon_vs_empty",
    "long_horizon_vs_base",
    "long_horizon_vs_heuristic",
)


def resolve_project_path(project_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_dir / path


def agent_main(project_dir: Path, submission_dir: Path) -> str:
    try:
        relative_path = (submission_dir / "main.py").relative_to(project_dir)
        return f"./{relative_path.as_posix()}"
    except ValueError:
        return str(submission_dir / "main.py")


def ensure_submission(
    project_dir: Path,
    model_path: Path,
    submission_root: Path,
    name: str,
    keep_existing: bool,
) -> Path:
    from lux_ppo_pipeline import prepare_submission

    submission_dir = submission_root / name
    prepare_submission(
        project_dir=project_dir,
        model_path=model_path,
        output_dir=submission_dir,
        keep_existing=keep_existing,
    )
    return submission_dir


def run_seed_set(
    project_dir: Path,
    candidate_name: str,
    candidate_submission: Path,
    base_submission: Path,
    seeds: Iterable[int],
    render_html: bool,
    render_root: Path,
) -> Dict[str, Any]:
    from evaluate_agents import run_match, summarize

    seeds = list(seeds)
    candidate_as_agent0 = []
    candidate_as_agent1 = []

    for seed in seeds:
        print(f"[eval] {candidate_name} vs base_model seed={seed}")
        candidate_as_agent0.append(
            run_match(
                agent_main(project_dir, candidate_submission),
                agent_main(project_dir, base_submission),
                seed,
                render_html=render_html,
                render_dir=render_root / f"{candidate_name}_vs_base_model",
            )
        )

        print(f"[eval] base_model vs {candidate_name} seed={seed}")
        candidate_as_agent1.append(
            run_match(
                agent_main(project_dir, base_submission),
                agent_main(project_dir, candidate_submission),
                seed,
                render_html=render_html,
                render_dir=render_root / f"base_model_vs_{candidate_name}",
            )
        )

    return {
        "candidate": candidate_name,
        "baseline": "base_model",
        "seeds": seeds,
        "candidate_as_agent0": {
            "agent0": candidate_name,
            "agent1": "base_model",
            "summary": summarize(candidate_as_agent0),
            "results": candidate_as_agent0,
        },
        "candidate_as_agent1": {
            "agent0": "base_model",
            "agent1": candidate_name,
            "summary": summarize(candidate_as_agent1),
            "results": candidate_as_agent1,
        },
    }


def write_reports(results: List[Dict[str, Any]], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    full_path = report_dir / "results.json"
    full_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    summary = []
    for item in results:
        as_agent0 = item["candidate_as_agent0"]["summary"]
        as_agent1 = item["candidate_as_agent1"]["summary"]
        summary.append(
            {
                "candidate": item["candidate"],
                "baseline": item["baseline"],
                "candidate_as_agent0_win_rate": as_agent0["agent0_win_rate"],
                "candidate_as_agent1_win_rate": as_agent1["agent1_win_rate"],
                "candidate_as_agent0_wins": as_agent0["agent0_wins"],
                "candidate_as_agent1_wins": as_agent1["agent1_wins"],
                "matches_per_side": as_agent0["matches"],
                "ties_as_agent0": as_agent0["ties"],
                "ties_as_agent1": as_agent1["ties"],
                "avg_city_tiles_as_agent0": as_agent0["agent0_avg_city_tiles"],
                "avg_city_tiles_as_agent1": as_agent1["agent1_avg_city_tiles"],
            }
        )

    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = report_dir / "summary.csv"
    columns = [
        "candidate",
        "baseline",
        "candidate_as_agent0_win_rate",
        "candidate_as_agent1_win_rate",
        "candidate_as_agent0_wins",
        "candidate_as_agent1_wins",
        "matches_per_side",
        "ties_as_agent0",
        "ties_as_agent1",
        "avg_city_tiles_as_agent0",
        "avg_city_tiles_as_agent1",
    ]
    csv_lines = [",".join(columns)]
    for row in summary:
        csv_lines.append(",".join(str(row[column]) for column in columns))
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    print(f"[report] {full_path}")
    print(f"[report] {summary_path}")
    print(f"[report] {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hparam models against base_model over multiple seeds.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--base-model", type=Path, default=Path("models/base_model.zip"))
    parser.add_argument("--report-dir", type=Path, default=Path("agent_eval_reports/hparam_eval"))
    parser.add_argument("--submission-root", type=Path, default=Path("submission_hparam_eval"))
    parser.add_argument("--candidates", nargs="*", default=list(DEFAULT_CANDIDATES))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    parser.add_argument("--keep-existing-submissions", action="store_true")
    parser.add_argument("--render-html", action="store_true")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    models_dir = resolve_project_path(project_dir, args.models_dir)
    base_model = resolve_project_path(project_dir, args.base_model)
    report_dir = resolve_project_path(project_dir, args.report_dir)
    submission_root = resolve_project_path(project_dir, args.submission_root)

    if not base_model.exists():
        raise FileNotFoundError(f"Base model not found: {base_model}")

    candidate_models = {}
    for candidate in args.candidates:
        model_path = models_dir / f"{candidate}.zip"
        if not model_path.exists():
            raise FileNotFoundError(f"Candidate model not found: {model_path}")
        candidate_models[candidate] = model_path

    report_dir.mkdir(parents=True, exist_ok=True)
    base_submission = ensure_submission(
        project_dir,
        base_model,
        submission_root,
        "base_model",
        args.keep_existing_submissions,
    )

    results = []
    for candidate_name, model_path in candidate_models.items():
        candidate_submission = ensure_submission(
            project_dir,
            model_path,
            submission_root,
            candidate_name,
            args.keep_existing_submissions,
        )
        result = run_seed_set(
            project_dir=project_dir,
            candidate_name=candidate_name,
            candidate_submission=candidate_submission,
            base_submission=base_submission,
            seeds=args.seeds,
            render_html=args.render_html,
            render_root=report_dir / "replays",
        )
        results.append(result)
        write_reports(results, report_dir)


if __name__ == "__main__":
    main()
