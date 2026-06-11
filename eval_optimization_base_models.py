import argparse
import os
from pathlib import Path
from typing import Dict, List

from eval_optimization_heuristic_models import (
    OPPONENTS,
    ensure_submission,
    evaluate_opponent,
    report_dir_for_opponent,
    resolve_project_path,
)


def default_base_candidates(models_dir: Path) -> List[str]:
    from train_hparam_optimization import OPTIMIZATION_CONFIGS

    existing = {path.stem for path in models_dir.glob("long_horizon_vs_base*.zip")}
    ordered = [
        config.name
        for config in OPTIMIZATION_CONFIGS
        if config.group == "long_horizon_vs_base" and config.name in existing
    ]
    return ordered + sorted(existing - set(ordered))


def select_candidates(candidates: List[str], start_index: int, max_candidates: int) -> List[str]:
    selected = candidates[start_index:] if start_index else list(candidates)
    if max_candidates > 0:
        selected = selected[:max_candidates]
    return selected


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(
        description="Evaluate long_horizon_vs_base optimization models against base_model and heuristic."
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
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(21)))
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

    candidate_names = args.candidates if args.candidates is not None else default_base_candidates(models_dir)
    candidate_names = select_candidates(candidate_names, args.start_index, args.max_candidates)
    if not candidate_names:
        raise ValueError("No long_horizon_vs_base candidates selected.")

    candidate_models: Dict[str, Path] = {}
    for candidate in candidate_names:
        model_path = models_dir / f"{candidate}.zip"
        if not model_path.exists():
            raise FileNotFoundError(f"Candidate model not found: {model_path}")
        candidate_models[candidate] = model_path

    print(f"[models] evaluating {len(candidate_models)} long_horizon_vs_base models", flush=True)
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
