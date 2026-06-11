import argparse
import json
import re
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


PRESETS = ("stable", "explore", "long_horizon")
OPPONENTS = ("empty", "base", "heuristic")
EVAL_OPPONENTS = ("base_model", "heuristic_model")


class RewardCurveRecorder:
    STEP_RE = re.compile(r"\|\s+total_timesteps\s+\|\s+([0-9.eE+-]+)\s+\|")
    REWARD_RE = re.compile(r"\|\s+ep_rew_mean\s+\|\s+([0-9.eE+-]+)\s+\|")

    def __init__(self, stream) -> None:
        self.stream = stream
        self.buffer = ""
        self.pending_reward = None
        self.points: List[Tuple[int, float]] = []

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self._parse_line(line)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def _parse_line(self, line: str) -> None:
        reward_match = self.REWARD_RE.search(line)
        if reward_match:
            self.pending_reward = float(reward_match.group(1))
            return

        step_match = self.STEP_RE.search(line)
        if step_match and self.pending_reward is not None:
            self.points.append((int(float(step_match.group(1))), self.pending_reward))
            self.pending_reward = None


def write_reward_outputs(points: List[Tuple[int, float]], output_prefix: Path) -> None:
    csv_path = output_prefix.with_suffix(".reward_curve.csv")
    svg_path = output_prefix.with_suffix(".reward_curve.svg")
    csv_path.write_text(
        "total_timesteps,ep_rew_mean\n"
        + "".join(f"{step},{reward}\n" for step, reward in points),
        encoding="utf-8",
    )

    if not points:
        svg_path.write_text("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"520\" />\n", encoding="utf-8")
        print(f"[curve] no reward points captured; wrote {csv_path} and empty {svg_path}")
        return

    width = 900
    height = 520
    left = 72
    right = 28
    top = 42
    bottom = 64
    plot_width = width - left - right
    plot_height = height - top - bottom
    xs = [step for step, _ in points]
    ys = [reward for _, reward in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if min_x == max_x:
        max_x += 1
    if min_y == max_y:
        min_y -= 1.0
        max_y += 1.0

    def x_coord(value: int) -> float:
        return left + (value - min_x) / (max_x - min_x) * plot_width

    def y_coord(value: float) -> float:
        return top + (max_y - value) / (max_y - min_y) * plot_height

    polyline = " ".join(f"{x_coord(step):.2f},{y_coord(reward):.2f}" for step, reward in points)
    title = output_prefix.name
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fbfaf7"/>
  <text x="{left}" y="26" font-family="monospace" font-size="18" fill="#1f2933">{title} reward curve</text>
  <line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#39424e" stroke-width="1.5"/>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#39424e" stroke-width="1.5"/>
  <text x="{left}" y="{height - 22}" font-family="monospace" font-size="12" fill="#39424e">timesteps: {min_x} - {max_x}</text>
  <text x="{left}" y="{top + 16}" font-family="monospace" font-size="12" fill="#39424e">reward: {min_y:.3g} - {max_y:.3g}</text>
  <polyline fill="none" stroke="#d9480f" stroke-width="2.5" points="{polyline}"/>
</svg>
"""
    svg_path.write_text(svg, encoding="utf-8")
    print(f"[curve] {csv_path}")
    print(f"[curve] {svg_path}")


def resolve_project_path(project_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_dir / path


def base_model_timesteps(model_path: Path) -> int:
    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), device="cpu")
    return int(getattr(model, "num_timesteps", 0))


def infer_schedule(base_model_path: Path, fallback_steps: int, fallback_lr: float) -> List[Tuple[int, float]]:
    steps = base_model_timesteps(base_model_path)
    if steps <= 0:
        print(
            f"[warn] Could not read positive num_timesteps from {base_model_path}; "
            f"using fallback_steps={fallback_steps}."
        )
        steps = fallback_steps
    return [(steps, fallback_lr)]


def opponent_spec(name: str, model_paths: Dict[str, Path]) -> str:
    if name == "empty":
        return "empty"
    if name == "heuristic":
        return "heuristic"
    if name == "base":
        return f"model:{model_paths['base_model']}"
    raise ValueError(f"Unknown training opponent: {name}")


def copy_named_model(source_model: Path, target_model: Path) -> None:
    target_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_model, target_model)
    print(f"[model] {target_model}")


def train_one(
    models_dir: Path,
    tensorboard_dir: Path,
    preset_name: str,
    opponent_name: str,
    model_paths: Dict[str, Path],
    checkpoint_freq: int,
    run_id: int,
    reward_mode: str,
    device: str,
    fallback_steps: int,
    keep_work_dirs: bool,
) -> Path:
    from lux_ppo_pipeline import PPOConfig, SWEEP_PRESETS, train_model

    preset = SWEEP_PRESETS[preset_name]
    schedule = infer_schedule(model_paths["base_model"], fallback_steps, preset["schedule"][0][1])
    ppo_config = PPOConfig(
        n_steps=preset["n_steps"],
        batch_size=preset["batch_size"],
        gamma=preset["gamma"],
        gae_lambda=preset["gae_lambda"],
        clip_range=preset["clip_range"],
        ent_coef=preset["ent_coef"],
        vf_coef=preset["vf_coef"],
        device=device,
    )

    run_name = f"{preset_name}_vs_{opponent_name}"
    work_dir = models_dir / f".work_{run_name}"
    print(f"[train] preset={preset_name} opponent={opponent_name} schedule={schedule}")
    reward_recorder = RewardCurveRecorder(sys.stdout)
    with redirect_stdout(reward_recorder):
        trained_model = train_model(
            models_dir=work_dir,
            tensorboard_dir=tensorboard_dir / run_name,
            schedule=schedule,
            checkpoint_freq=checkpoint_freq,
            run_id=run_id,
            opponent=opponent_spec(opponent_name, model_paths),
            ppo_config=ppo_config,
            reward_mode=reward_mode,
            pretrained_model=None,
        )

    final_model = models_dir / f"{run_name}.zip"
    copy_named_model(trained_model, final_model)
    write_reward_outputs(reward_recorder.points, models_dir / run_name)
    if not keep_work_dirs:
        shutil.rmtree(work_dir, ignore_errors=True)
    return final_model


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


def agent_main(project_dir: Path, submission_dir: Path) -> str:
    try:
        relative_path = (submission_dir / "main.py").relative_to(project_dir)
        return f"./{relative_path.as_posix()}"
    except ValueError:
        return str(submission_dir / "main.py")


def evaluate_pair(
    project_dir: Path,
    candidate_name: str,
    candidate_agent: Path,
    opponent_name: str,
    opponent_agent: Path,
    seeds: Iterable[int],
    render_html: bool,
    render_root: Path,
) -> Dict[str, object]:
    from evaluate_agents import run_match, summarize

    seeds = list(seeds)
    forward_results = []
    reverse_results = []
    for seed in seeds:
        print(f"[eval] {candidate_name} vs {opponent_name} seed={seed}")
        forward_results.append(
            run_match(
                agent_main(project_dir, candidate_agent),
                agent_main(project_dir, opponent_agent),
                seed,
                render_html=render_html,
                render_dir=render_root / f"{candidate_name}_vs_{opponent_name}",
            )
        )
        print(f"[eval] {opponent_name} vs {candidate_name} seed={seed}")
        reverse_results.append(
            run_match(
                agent_main(project_dir, opponent_agent),
                agent_main(project_dir, candidate_agent),
                seed,
                render_html=render_html,
                render_dir=render_root / f"{opponent_name}_vs_{candidate_name}",
            )
        )

    return {
        "candidate": candidate_name,
        "opponent": opponent_name,
        "seeds": seeds,
        "candidate_as_agent0": {
            "agent0": candidate_name,
            "agent1": opponent_name,
            "summary": summarize(forward_results),
            "results": forward_results,
        },
        "candidate_as_agent1": {
            "agent0": opponent_name,
            "agent1": candidate_name,
            "summary": summarize(reverse_results),
            "results": reverse_results,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PPO hyperparameter matrix.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--base-model", type=Path, default=Path("models/base_model.zip"))
    parser.add_argument("--heuristic-model", type=Path, default=Path("models/heuristic_model.zip"))
    parser.add_argument("--tensorboard-dir", type=Path, default=Path("lux_tensorboard/hparam_matrix"))
    parser.add_argument("--submission-root", type=Path, default=Path("submission_hparam_matrix"))
    parser.add_argument("--report-dir", type=Path, default=Path("agent_eval_reports/hparam_matrix"))
    parser.add_argument("--presets", nargs="*", choices=PRESETS, default=list(PRESETS))
    parser.add_argument("--opponents", nargs="*", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--eval-opponents", nargs="*", choices=EVAL_OPPONENTS, default=list(EVAL_OPPONENTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    parser.add_argument("--checkpoint-freq", type=int, default=1_000_000)
    parser.add_argument("--run-id", type=int, default=100)
    parser.add_argument("--reward-mode", choices=["default", "competitive"], default="default")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fallback-steps", type=int, default=200_000)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--keep-existing-submissions", action="store_true")
    parser.add_argument("--keep-work-dirs", action="store_true")
    parser.add_argument("--render-html", action="store_true")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    models_dir = resolve_project_path(project_dir, args.models_dir)
    tensorboard_dir = resolve_project_path(project_dir, args.tensorboard_dir)
    submission_root = resolve_project_path(project_dir, args.submission_root)
    report_dir = resolve_project_path(project_dir, args.report_dir)
    model_paths = {
        "base_model": resolve_project_path(project_dir, args.base_model),
        "heuristic_model": resolve_project_path(project_dir, args.heuristic_model),
    }

    for name, path in model_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required {name} not found: {path}")

    models_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    trained_models: Dict[str, Path] = {}
    if not args.skip_train:
        run_id = args.run_id
        for preset_name in args.presets:
            for opponent_name in args.opponents:
                model_name = f"{preset_name}_vs_{opponent_name}"
                trained_models[model_name] = train_one(
                    models_dir=models_dir,
                    tensorboard_dir=tensorboard_dir,
                    preset_name=preset_name,
                    opponent_name=opponent_name,
                    model_paths=model_paths,
                    checkpoint_freq=args.checkpoint_freq,
                    run_id=run_id,
                    reward_mode=args.reward_mode,
                    device=args.device,
                    fallback_steps=args.fallback_steps,
                    keep_work_dirs=args.keep_work_dirs,
                )
                run_id += 1
    else:
        for preset_name in args.presets:
            for opponent_name in args.opponents:
                model_name = f"{preset_name}_vs_{opponent_name}"
                model_path = models_dir / f"{model_name}.zip"
                if model_path.exists():
                    trained_models[model_name] = model_path
                else:
                    print(f"[warn] Skipping missing model: {model_path}")

    if args.skip_eval:
        return

    baseline_submissions = {
        name: ensure_submission(
            project_dir,
            model_path,
            submission_root,
            name,
            args.keep_existing_submissions,
        )
        for name, model_path in model_paths.items()
    }
    candidate_submissions = {
        name: ensure_submission(
            project_dir,
            model_path,
            submission_root,
            name,
            args.keep_existing_submissions,
        )
        for name, model_path in trained_models.items()
    }

    report = []
    for candidate_name, candidate_agent in candidate_submissions.items():
        for opponent_name in args.eval_opponents:
            report.append(
                evaluate_pair(
                    project_dir=project_dir,
                    candidate_name=candidate_name,
                    candidate_agent=candidate_agent,
                    opponent_name=opponent_name,
                    opponent_agent=baseline_submissions[opponent_name],
                    seeds=args.seeds,
                    render_html=args.render_html,
                    render_root=report_dir / "replays",
                )
            )

    report_path = report_dir / "hparam_matrix_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[report] {report_path}")


if __name__ == "__main__":
    main()
