import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


OPPONENTS = ("base_model", "heuristic")


def resolve_project_path(project_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_dir / path


def agent_main(project_dir: Path, submission_dir: Path) -> str:
    try:
        relative_path = (submission_dir / "main.py").relative_to(project_dir)
        return f"./{relative_path.as_posix()}"
    except ValueError:
        return str(submission_dir / "main.py")


def default_candidates(models_dir: Path) -> List[str]:
    from train_hparam_optimization import OPTIMIZATION_CONFIGS

    existing = {path.stem for path in models_dir.glob("*_vs_heuristic*.zip")}
    ordered = [config.name for config in OPTIMIZATION_CONFIGS if config.name in existing]
    return ordered + sorted(existing - set(ordered))


def select_candidates(candidates: List[str], start_index: int, max_candidates: int) -> List[str]:
    selected = candidates[start_index:] if start_index else list(candidates)
    if max_candidates > 0:
        selected = selected[:max_candidates]
    return selected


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
    patch_submission_main_for_cpu(submission_dir)
    patch_submission_wrapper_stderr_filter(submission_dir)
    return submission_dir


def patch_submission_main_for_cpu(submission_dir: Path) -> None:
    main_path = submission_dir / "main_lux-ai-2021.py"
    if not main_path.exists():
        return

    text = main_path.read_text(encoding="utf-8")
    updated = text.replace('PPO.load(f"model.zip")', 'PPO.load("model.zip", device="cpu")')
    updated = updated.replace("PPO.load('model.zip')", 'PPO.load("model.zip", device="cpu")')
    if updated != text:
        main_path.write_text(updated, encoding="utf-8")


def patch_submission_wrapper_stderr_filter(submission_dir: Path) -> None:
    wrapper_path = submission_dir / "main.py"
    if not wrapper_path.exists():
        return

    text = wrapper_path.read_text(encoding="utf-8")
    if "IGNORED_STDERR_FRAGMENTS" not in text:
        text = text.replace(
            "q = None\n",
            """q = None
IGNORED_STDERR_FRAGMENTS = (
    "Gym has been unmaintained since 2022",
    "Please upgrade to Gymnasium",
    "Users of this version of Gym should be able to simply replace",
    "See the migration guide at https://gymnasium.farama.org/introduction/migration_guide/",
    "Running in inference-only mode.",
)


def should_forward_stderr(line):
    return not any(fragment in line for fragment in IGNORED_STDERR_FRAGMENTS)


""",
        )
        text = text.replace(
            "            print(line.decode(), file=sys.stderr, end='')",
            "            decoded = line.decode()\n"
            "            if should_forward_stderr(decoded):\n"
            "                print(decoded, file=sys.stderr, end='')",
        )
        wrapper_path.write_text(text, encoding="utf-8")


def opponent_agent(project_dir: Path, opponent: str, base_submission: Path) -> str:
    if opponent == "base_model":
        return agent_main(project_dir, base_submission)
    if opponent == "heuristic":
        return "./heuristic_agent.py"
    raise ValueError(f"Unknown opponent: {opponent}")


def report_dir_for_opponent(base_report_dir: Path, heuristic_report_dir: Path, opponent: str) -> Path:
    if opponent == "base_model":
        return base_report_dir
    if opponent == "heuristic":
        return heuristic_report_dir
    raise ValueError(f"Unknown opponent: {opponent}")


def run_seed_set(
    project_dir: Path,
    candidate_name: str,
    candidate_submission: Path,
    opponent_name: str,
    opponent_spec: str,
    seeds: Iterable[int],
    render_html: bool,
    render_root: Path,
    sleep_between_matches: float,
) -> Dict[str, Any]:
    from evaluate_agents import run_match, summarize

    seeds = list(seeds)
    candidate_agent = agent_main(project_dir, candidate_submission)
    candidate_as_agent0 = []
    candidate_as_agent1 = []

    for seed in seeds:
        print(f"[eval] {candidate_name} vs {opponent_name} seed={seed}", flush=True)
        candidate_as_agent0.append(
            run_match(
                candidate_agent,
                opponent_spec,
                seed,
                render_html=render_html,
                render_dir=render_root / f"{candidate_name}_vs_{opponent_name}",
            )
        )
        time.sleep(sleep_between_matches)

        print(f"[eval] {opponent_name} vs {candidate_name} seed={seed}", flush=True)
        candidate_as_agent1.append(
            run_match(
                opponent_spec,
                candidate_agent,
                seed,
                render_html=render_html,
                render_dir=render_root / f"{opponent_name}_vs_{candidate_name}",
            )
        )
        time.sleep(sleep_between_matches)

    return {
        "candidate": candidate_name,
        "baseline": opponent_name,
        "seeds": seeds,
        "candidate_as_agent0": {
            "agent0": candidate_name,
            "agent1": opponent_name,
            "summary": summarize(candidate_as_agent0),
            "results": candidate_as_agent0,
        },
        "candidate_as_agent1": {
            "agent0": opponent_name,
            "agent1": candidate_name,
            "summary": summarize(candidate_as_agent1),
            "results": candidate_as_agent1,
        },
    }


def write_reports(results: List[Dict[str, Any]], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    results_path = report_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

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
    columns = list(summary[0].keys()) if summary else []
    csv_lines = [",".join(columns)] if columns else []
    for row in summary:
        csv_lines.append(",".join(str(row[column]) for column in columns))
    csv_path.write_text(("\n".join(csv_lines) + "\n") if csv_lines else "", encoding="utf-8")

    print(f"[report] {results_path}", flush=True)
    print(f"[report] {summary_path}", flush=True)
    print(f"[report] {csv_path}", flush=True)


def evaluate_opponent(
    project_dir: Path,
    submission_root: Path,
    base_submission: Path,
    report_dir: Path,
    opponent_name: str,
    candidate_models: Dict[str, Path],
    seeds: Iterable[int],
    keep_existing_submissions: bool,
    render_html: bool,
    sleep_between_matches: float,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    opponent_spec = opponent_agent(project_dir, opponent_name, base_submission)
    results = []

    for candidate_name, model_path in candidate_models.items():
        candidate_submission = ensure_submission(
            project_dir,
            model_path,
            submission_root,
            candidate_name,
            keep_existing_submissions,
        )
        result = run_seed_set(
            project_dir=project_dir,
            candidate_name=candidate_name,
            candidate_submission=candidate_submission,
            opponent_name=opponent_name,
            opponent_spec=opponent_spec,
            seeds=seeds,
            render_html=render_html,
            render_root=report_dir / "replays",
            sleep_between_matches=sleep_between_matches,
        )
        results.append(result)
        write_reports(results, report_dir)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(
        description="Evaluate heuristic-trained optimization models against base_model and heuristic."
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models_optimization"))
    parser.add_argument("--base-model", type=Path, default=Path("models/base_model.zip"))
    parser.add_argument("--submission-root", type=Path, default=Path("submission_hparam_optimization_eval"))
    parser.add_argument("--base-report-dir", type=Path, default=Path("agent_eval_reports/hparam_eval_optimization_base"))
    parser.add_argument(
        "--heuristic-report-dir",
        type=Path,
        default=Path("agent_eval_reports/hparam_eval_optimization_heuristic"),
    )
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=0, help="0 or negative means evaluate all selected models.")
    parser.add_argument("--opponents", nargs="*", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    parser.add_argument("--sleep-between-matches", type=float, default=1.0)
    parser.add_argument("--keep-existing-submissions", action="store_true")
    parser.add_argument("--render-html", action="store_true")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    models_dir = resolve_project_path(project_dir, args.models_dir)
    base_model = resolve_project_path(project_dir, args.base_model)
    submission_root = resolve_project_path(project_dir, args.submission_root)
    base_report_dir = resolve_project_path(project_dir, args.base_report_dir)
    heuristic_report_dir = resolve_project_path(project_dir, args.heuristic_report_dir)

    if not models_dir.exists():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")
    if not base_model.exists():
        raise FileNotFoundError(f"Base model not found: {base_model}")

    candidate_names = args.candidates if args.candidates is not None else default_candidates(models_dir)
    candidate_names = select_candidates(candidate_names, args.start_index, args.max_candidates)
    if not candidate_names:
        raise ValueError("No candidates selected.")

    candidate_models = {}
    for candidate in candidate_names:
        model_path = models_dir / f"{candidate}.zip"
        if not model_path.exists():
            raise FileNotFoundError(f"Candidate model not found: {model_path}")
        candidate_models[candidate] = model_path

    print(f"[models] evaluating {len(candidate_models)} models", flush=True)
    print(f"[models] seeds={args.seeds}", flush=True)
    print(f"[models] opponents={args.opponents}", flush=True)
    for candidate in candidate_models:
        print(f"[models] {candidate}", flush=True)

    base_submission = ensure_submission(
        project_dir,
        base_model,
        submission_root,
        "base_model",
        args.keep_existing_submissions,
    )

    for opponent in args.opponents:
        evaluate_opponent(
            project_dir=project_dir,
            submission_root=submission_root,
            base_submission=base_submission,
            report_dir=report_dir_for_opponent(base_report_dir, heuristic_report_dir, opponent),
            opponent_name=opponent,
            candidate_models=candidate_models,
            seeds=args.seeds,
            keep_existing_submissions=args.keep_existing_submissions,
            render_html=args.render_html,
            sleep_between_matches=args.sleep_between_matches,
        )


if __name__ == "__main__":
    main()
