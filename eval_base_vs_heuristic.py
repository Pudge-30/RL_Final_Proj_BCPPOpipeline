import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

from eval_optimization_heuristic_models import agent_main, ensure_submission


def run_seed_set(
    project_dir: Path,
    base_submission: Path,
    heuristic_submission: Path,
    seeds: Iterable[int],
    render_html: bool,
    render_root: Path,
    sleep_between_matches: float,
) -> Dict[str, Any]:
    from evaluate_agents import run_match, summarize

    seeds = list(seeds)
    base_agent = agent_main(project_dir, base_submission)
    heuristic_agent = agent_main(project_dir, heuristic_submission)
    base_as_agent0 = []
    base_as_agent1 = []

    for seed in seeds:
        print(f"[eval] base_model vs heuristic_model seed={seed}", flush=True)
        base_as_agent0.append(
            run_match(
                base_agent,
                heuristic_agent,
                seed,
                render_html=render_html,
                render_dir=render_root / "base_model_vs_heuristic_model",
            )
        )
        time.sleep(sleep_between_matches)

        print(f"[eval] heuristic_model vs base_model seed={seed}", flush=True)
        base_as_agent1.append(
            run_match(
                heuristic_agent,
                base_agent,
                seed,
                render_html=render_html,
                render_dir=render_root / "heuristic_model_vs_base_model",
            )
        )
        time.sleep(sleep_between_matches)

    return {
        "seeds": seeds,
        "base_model_as_agent0": {
            "agent0": "base_model",
            "agent1": "heuristic_model",
            "summary": summarize(base_as_agent0),
            "results": base_as_agent0,
        },
        "base_model_as_agent1": {
            "agent0": "heuristic_model",
            "agent1": "base_model",
            "summary": summarize(base_as_agent1),
            "results": base_as_agent1,
        },
    }


def write_reports(result: Dict[str, Any], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)

    results_path = report_dir / "results.json"
    results_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    as_agent0 = result["base_model_as_agent0"]["summary"]
    as_agent1 = result["base_model_as_agent1"]["summary"]
    summary = {
        "base_model_vs_heuristic_model": {
            "matches": as_agent0["matches"],
            "base_model_wins": as_agent0["agent0_wins"],
            "heuristic_model_wins": as_agent0["agent1_wins"],
            "ties": as_agent0["ties"],
            "base_model_win_rate": as_agent0["agent0_win_rate"],
            "heuristic_model_win_rate": as_agent0["agent1_win_rate"],
            "avg_steps": as_agent0["avg_steps"],
            "base_model_avg_city_tiles": as_agent0["agent0_avg_city_tiles"],
            "heuristic_model_avg_city_tiles": as_agent0["agent1_avg_city_tiles"],
            "base_model_avg_units": as_agent0["agent0_avg_units"],
            "heuristic_model_avg_units": as_agent0["agent1_avg_units"],
        },
        "heuristic_model_vs_base_model": {
            "matches": as_agent1["matches"],
            "base_model_wins": as_agent1["agent1_wins"],
            "heuristic_model_wins": as_agent1["agent0_wins"],
            "ties": as_agent1["ties"],
            "base_model_win_rate": as_agent1["agent1_win_rate"],
            "heuristic_model_win_rate": as_agent1["agent0_win_rate"],
            "avg_steps": as_agent1["avg_steps"],
            "base_model_avg_city_tiles": as_agent1["agent1_avg_city_tiles"],
            "heuristic_model_avg_city_tiles": as_agent1["agent0_avg_city_tiles"],
            "base_model_avg_units": as_agent1["agent1_avg_units"],
            "heuristic_model_avg_units": as_agent1["agent0_avg_units"],
        },
        "overall": {
            "matches": as_agent0["matches"] + as_agent1["matches"],
            "base_model_wins": as_agent0["agent0_wins"] + as_agent1["agent1_wins"],
            "heuristic_model_wins": as_agent0["agent1_wins"] + as_agent1["agent0_wins"],
            "ties": as_agent0["ties"] + as_agent1["ties"],
        },
    }
    total = summary["overall"]["matches"]
    summary["overall"]["base_model_win_rate"] = summary["overall"]["base_model_wins"] / total if total else 0.0
    summary["overall"]["heuristic_model_win_rate"] = (
        summary["overall"]["heuristic_model_wins"] / total if total else 0.0
    )

    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = report_dir / "summary.csv"
    csv_lines = [
        "side,matches,base_model_wins,heuristic_model_wins,ties,base_model_win_rate,heuristic_model_win_rate,avg_steps,base_model_avg_city_tiles,heuristic_model_avg_city_tiles,base_model_avg_units,heuristic_model_avg_units",
    ]
    for side in ("base_model_vs_heuristic_model", "heuristic_model_vs_base_model"):
        row = summary[side]
        csv_lines.append(
            ",".join(
                str(row[column])
                for column in (
                    "matches",
                    "base_model_wins",
                    "heuristic_model_wins",
                    "ties",
                    "base_model_win_rate",
                    "heuristic_model_win_rate",
                    "avg_steps",
                    "base_model_avg_city_tiles",
                    "heuristic_model_avg_city_tiles",
                    "base_model_avg_units",
                    "heuristic_model_avg_units",
                )
            ).join((f"{side},", ""))
        )
    overall = summary["overall"]
    csv_lines.append(
        "overall,{matches},{base_model_wins},{heuristic_model_wins},{ties},{base_model_win_rate},{heuristic_model_win_rate},,,,,"
        .format(**overall)
    )
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    print(f"[report] {results_path}", flush=True)
    print(f"[report] {summary_path}", flush=True)
    print(f"[report] {csv_path}", flush=True)


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(description="Serially evaluate base_model against heuristic_model.")
    parser.add_argument("--base-model", type=Path, default=Path("models/base_model.zip"))
    parser.add_argument("--heuristic-model", type=Path, default=Path("models/heuristic_model.zip"))
    parser.add_argument("--report-dir", type=Path, default=Path("agent_eval_reports/base_vs_heuristic"))
    parser.add_argument("--submission-root", type=Path, default=Path("submission_base_vs_heuristic"))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(21)))
    parser.add_argument("--keep-existing-submissions", action="store_true")
    parser.add_argument("--render-html", action="store_true")
    parser.add_argument("--sleep-between-matches", type=float, default=1.0)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    base_model = args.base_model if args.base_model.is_absolute() else project_dir / args.base_model
    heuristic_model = args.heuristic_model if args.heuristic_model.is_absolute() else project_dir / args.heuristic_model
    report_dir = args.report_dir if args.report_dir.is_absolute() else project_dir / args.report_dir
    submission_root = args.submission_root if args.submission_root.is_absolute() else project_dir / args.submission_root

    if not base_model.exists():
        raise FileNotFoundError(f"Base model not found: {base_model}")
    if not heuristic_model.exists():
        raise FileNotFoundError(f"Heuristic model not found: {heuristic_model}")

    print(f"[eval] seeds={args.seeds}", flush=True)
    print(f"[eval] base_model={base_model}", flush=True)
    print(f"[eval] heuristic_model={heuristic_model}", flush=True)
    print("[eval] running serially: one match at a time", flush=True)

    base_submission = ensure_submission(
        project_dir,
        base_model,
        submission_root,
        "base_model",
        args.keep_existing_submissions,
    )
    heuristic_submission = ensure_submission(
        project_dir,
        heuristic_model,
        submission_root,
        "heuristic_model",
        args.keep_existing_submissions,
    )

    result = run_seed_set(
        project_dir=project_dir,
        base_submission=base_submission,
        heuristic_submission=heuristic_submission,
        seeds=args.seeds,
        render_html=args.render_html,
        render_root=report_dir / "replays",
        sleep_between_matches=args.sleep_between_matches,
    )
    write_reports(result, report_dir)


if __name__ == "__main__":
    main()
