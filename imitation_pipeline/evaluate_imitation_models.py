from __future__ import annotations

import argparse
from pathlib import Path

from eval_optimization_heuristic_models import evaluate_opponent
from imitation_pipeline.common import resolve_project_path
from lux_ppo_pipeline import prepare_submission


def parse_candidate(raw: str) -> tuple[str, Path]:
    if "=" in raw:
        name, path_text = raw.split("=", 1)
        return name, resolve_project_path(Path(path_text))
    path = resolve_project_path(Path(raw))
    return path.stem, path


def ensure_base_submission(base_model: Path, submission_root: Path, keep_existing: bool) -> Path:
    base_submission = submission_root / "base_model"
    prepare_submission(
        project_dir=Path(__file__).resolve().parents[1],
        model_path=base_model,
        output_dir=base_submission,
        keep_existing=keep_existing,
    )
    return base_submission


def summarize_best(report_dir: Path) -> None:
    import json

    summary_path = report_dir / "summary.json"
    if not summary_path.exists():
        return
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    if not rows:
        return
    ranked = sorted(
        rows,
        key=lambda row: (
            row["candidate_as_agent0_wins"] + row["candidate_as_agent1_wins"],
            row["candidate_as_agent0_win_rate"] + row["candidate_as_agent1_win_rate"],
        ),
        reverse=True,
    )
    best = ranked[0]
    print(
        "[eval] best vs {baseline}: {candidate} wins={wins} "
        "agent0_wr={a0:.3f} agent1_wr={a1:.3f}".format(
            baseline=best["baseline"],
            candidate=best["candidate"],
            wins=best["candidate_as_agent0_wins"] + best["candidate_as_agent1_wins"],
            a0=best["candidate_as_agent0_win_rate"],
            a1=best["candidate_as_agent1_win_rate"],
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate imitation fine-tuned models against base_model and heuristic.")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=["bc_multi_expert_finetune=models_imitation/finetuned/bc_multi_expert_finetune.zip"],
        help="Candidate specs as path or name=path.",
    )
    parser.add_argument("--base-model", type=Path, default=Path("models/base_model.zip"))
    parser.add_argument("--opponents", nargs="+", choices=["base_model", "heuristic"], default=["base_model", "heuristic"])
    parser.add_argument("--report-root", type=Path, default=Path("agent_eval_reports/imitation_finetune"))
    parser.add_argument("--submission-root", type=Path, default=Path("submission_imitation_eval"))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(21)))
    parser.add_argument("--keep-existing-submissions", action="store_true")
    parser.add_argument("--render-html", action="store_true")
    parser.add_argument("--sleep-between-matches", type=float, default=1.0)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    candidate_models = dict(parse_candidate(raw) for raw in args.candidates)
    for name, path in candidate_models.items():
        if not path.exists():
            raise FileNotFoundError(f"Candidate model not found for {name}: {path}")

    base_model = resolve_project_path(args.base_model)
    if not base_model.exists():
        raise FileNotFoundError(f"Base model not found: {base_model}")

    report_root = resolve_project_path(args.report_root)
    submission_root = resolve_project_path(args.submission_root)
    base_submission = ensure_base_submission(base_model, submission_root, args.keep_existing_submissions)

    for opponent in args.opponents:
        report_dir = report_root / opponent
        evaluate_opponent(
            project_dir=project_dir,
            submission_root=submission_root,
            base_submission=base_submission,
            report_dir=report_dir,
            opponent_name=opponent,
            candidate_models=candidate_models,
            seeds=args.seeds,
            keep_existing_submissions=args.keep_existing_submissions,
            render_html=args.render_html,
            sleep_between_matches=args.sleep_between_matches,
        )
        summarize_best(report_dir)


if __name__ == "__main__":
    main()
