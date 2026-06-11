import argparse
import json
import shutil
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from train_hparam_matrix import RewardCurveRecorder, write_reward_outputs


@dataclass(frozen=True)
class OptimizationConfig:
    name: str
    group: str
    opponent: str
    schedule: List[Tuple[int, float]]
    n_steps: int
    batch_size: int
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    vf_coef: float = 0.5
    reward_mode: str = "competitive"


def make_config(
    group: str,
    opponent: str,
    suffix: str,
    schedule: List[Tuple[int, float]],
    n_steps: int,
    batch_size: int,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    ent_coef: float,
) -> OptimizationConfig:
    return OptimizationConfig(
        name=f"{group}_{suffix}",
        group=group,
        opponent=opponent,
        schedule=schedule,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
    )


LONG_HORIZON_HEURISTIC_CONFIGS = (
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "lr1e4_clip012",
        [(4_000_000, 1e-4), (4_000_000, 5e-5), (4_000_000, 2e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.12,
        0.008,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "lr2e4_ent015",
        [(4_000_000, 2e-4), (4_000_000, 1e-4), (4_000_000, 3e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.15,
        0.015,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "nsteps16384",
        [(4_000_000, 1.5e-4), (4_000_000, 7e-5), (4_000_000, 2e-5)],
        16384,
        4096,
        0.9995,
        0.985,
        0.12,
        0.01,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "gamma9985_fast",
        [(3_000_000, 3e-4), (3_000_000, 1e-4), (3_000_000, 3e-5)],
        8192,
        2048,
        0.9985,
        0.975,
        0.18,
        0.012,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "gamma9997_slow",
        [(5_000_000, 8e-5), (5_000_000, 4e-5), (5_000_000, 1e-5)],
        16384,
        4096,
        0.9997,
        0.99,
        0.10,
        0.006,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "clip020_ent02",
        [(4_000_000, 2e-4), (4_000_000, 1e-4), (4_000_000, 4e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.20,
        0.02,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "clip008_lowent",
        [(4_000_000, 1e-4), (4_000_000, 4e-5), (4_000_000, 1e-5)],
        8192,
        2048,
        0.999,
        0.985,
        0.08,
        0.004,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "nsteps4096_reactive",
        [(3_000_000, 2e-4), (3_000_000, 1e-4), (3_000_000, 3e-5)],
        4096,
        1024,
        0.998,
        0.96,
        0.18,
        0.015,
    ),
    make_config(
        "long_horizon_vs_heuristic",
        "heuristic",
        "long15m_balanced",
        [(5_000_000, 1.5e-4), (5_000_000, 7e-5), (5_000_000, 2e-5)],
        8192,
        2048,
        0.9993,
        0.985,
        0.14,
        0.01,
    ),
)


LONG_HORIZON_BASE_CONFIGS = (
    make_config(
        "long_horizon_vs_base",
        "base",
        "lr2e4_balanced",
        [(4_000_000, 2e-4), (4_000_000, 1e-4), (4_000_000, 3e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.15,
        0.01,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "lr1e4_conservative",
        [(4_000_000, 1e-4), (4_000_000, 5e-5), (4_000_000, 2e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.15,
        0.01,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "lr3e4_fast",
        [(3_000_000, 3e-4), (3_000_000, 1e-4), (3_000_000, 3e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.15,
        0.012,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "gamma9985_fast",
        [(3_000_000, 3e-4), (3_000_000, 1e-4), (3_000_000, 3e-5)],
        8192,
        2048,
        0.9985,
        0.975,
        0.16,
        0.012,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "gamma9993_slow",
        [(5_000_000, 1.5e-4), (5_000_000, 7e-5), (5_000_000, 2e-5)],
        8192,
        2048,
        0.9993,
        0.985,
        0.14,
        0.008,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "clip012_lowent",
        [(4_000_000, 1.5e-4), (4_000_000, 7e-5), (4_000_000, 2e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.12,
        0.006,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "clip018_ent015",
        [(4_000_000, 2e-4), (4_000_000, 1e-4), (4_000_000, 3e-5)],
        8192,
        2048,
        0.999,
        0.98,
        0.18,
        0.015,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "nsteps4096_reactive",
        [(3_000_000, 2e-4), (3_000_000, 1e-4), (3_000_000, 3e-5)],
        4096,
        1024,
        0.9985,
        0.965,
        0.16,
        0.012,
    ),
    make_config(
        "long_horizon_vs_base",
        "base",
        "nsteps16384_smooth",
        [(4_000_000, 1.5e-4), (4_000_000, 7e-5), (4_000_000, 2e-5)],
        16384,
        4096,
        0.9993,
        0.985,
        0.12,
        0.008,
    ),
)


STABLE_HEURISTIC_CONFIGS = (
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "balanced_ent02",
        [(4_000_000, 2e-4), (4_000_000, 1e-4), (4_000_000, 3e-5)],
        4096,
        1024,
        0.997,
        0.96,
        0.18,
        0.02,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "low_entropy",
        [(4_000_000, 2e-4), (4_000_000, 8e-5), (4_000_000, 2e-5)],
        4096,
        1024,
        0.997,
        0.96,
        0.15,
        0.005,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "nsteps8192",
        [(4_000_000, 1.5e-4), (4_000_000, 7e-5), (4_000_000, 2e-5)],
        8192,
        2048,
        0.998,
        0.97,
        0.15,
        0.01,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "gamma995_fast",
        [(3_000_000, 4e-4), (3_000_000, 1.5e-4), (3_000_000, 5e-5)],
        4096,
        1024,
        0.995,
        0.95,
        0.22,
        0.025,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "gamma998_slow",
        [(5_000_000, 1.5e-4), (5_000_000, 7e-5), (5_000_000, 2e-5)],
        4096,
        1024,
        0.998,
        0.97,
        0.15,
        0.006,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "clip012_lowent",
        [(4_000_000, 1.5e-4), (4_000_000, 7e-5), (4_000_000, 2e-5)],
        4096,
        1024,
        0.997,
        0.965,
        0.12,
        0.004,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "clip022_ent03",
        [(4_000_000, 3e-4), (4_000_000, 1e-4), (4_000_000, 3e-5)],
        4096,
        1024,
        0.996,
        0.955,
        0.22,
        0.03,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "nsteps2048_reactive",
        [(3_000_000, 3e-4), (3_000_000, 1e-4), (3_000_000, 3e-5)],
        2048,
        512,
        0.995,
        0.94,
        0.20,
        0.02,
    ),
    make_config(
        "stable_vs_heuristic",
        "heuristic",
        "long15m_mid",
        [(5_000_000, 2e-4), (5_000_000, 8e-5), (5_000_000, 2e-5)],
        4096,
        1024,
        0.997,
        0.965,
        0.18,
        0.012,
    ),
)


OPTIMIZATION_CONFIGS = LONG_HORIZON_HEURISTIC_CONFIGS + STABLE_HEURISTIC_CONFIGS + LONG_HORIZON_BASE_CONFIGS


def resolve_project_path(project_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_dir / path


def opponent_spec(name: str, base_model: Path) -> str:
    if name == "heuristic":
        return "heuristic"
    if name == "base":
        return f"model:{base_model}"
    raise ValueError(f"Unknown opponent: {name}")


def write_config(config: OptimizationConfig, output_path: Path) -> None:
    payload = asdict(config)
    payload["schedule"] = [{"steps": steps, "learning_rate": lr} for steps, lr in config.schedule]
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[config] {output_path}")


def total_training_steps(config: OptimizationConfig) -> int:
    return sum(steps for steps, _ in config.schedule)


def cumulative_schedule_steps(config: OptimizationConfig) -> List[int]:
    total = 0
    totals = []
    for steps, _ in config.schedule:
        total += steps
        totals.append(total)
    return totals


def selected_configs(groups: Sequence[str], configs: Sequence[str]) -> List[OptimizationConfig]:
    selected = list(OPTIMIZATION_CONFIGS)
    if groups:
        group_set = set(groups)
        selected = [config for config in selected if config.group in group_set]
    if configs:
        config_set = set(configs)
        selected = [config for config in selected if config.name in config_set]
    return selected


def train_config(
    config: OptimizationConfig,
    models_dir: Path,
    tensorboard_dir: Path,
    base_model: Path,
    checkpoint_freq: int,
    run_id: int,
    device: str,
    overwrite: bool,
    keep_work_dirs: bool,
) -> Path:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.utils import get_schedule_fn

    from lux_ppo_pipeline import PPOConfig, build_env

    final_model = models_dir / f"{config.name}.zip"
    if final_model.exists() and not overwrite:
        print(f"[skip] {config.name} already exists: {final_model}")
        return final_model

    work_dir = models_dir / f".work_{config.name}"
    if overwrite:
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    ppo_config = PPOConfig(
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        device=device,
    )

    print(f"[train] {config.name}")
    print(f"[train] opponent={config.opponent} schedule={config.schedule}")
    effective_checkpoint_freq = checkpoint_freq
    if effective_checkpoint_freq <= 0:
        effective_checkpoint_freq = config.n_steps
    print(f"[train] checkpoint_freq={effective_checkpoint_freq}")

    resume_model = work_dir / "resume_model.zip"
    final_work_model = work_dir / "model.zip"
    phase_models = [work_dir / f"phase_{idx:02d}.zip" for idx in range(len(config.schedule))]
    cumulative_steps = cumulative_schedule_steps(config)
    resume_candidates = [resume_model, final_work_model] + list(reversed(phase_models))
    run_tensorboard_dir = tensorboard_dir / config.name
    run_tensorboard_dir.mkdir(parents=True, exist_ok=True)

    class ResumeCheckpointCallback(BaseCallback):
        def __init__(self, save_path: Path, save_freq: int):
            super().__init__()
            self.save_path = save_path
            self.save_freq = max(1, save_freq)

        def _on_step(self) -> bool:
            if self.num_timesteps % self.save_freq == 0:
                self.model.save(str(self.save_path))
                print(f"[resume] saved {self.save_path} at {self.num_timesteps} timesteps")
            return True

    env = build_env(opponent=opponent_spec(config.opponent, base_model), reward_mode=config.reward_mode)
    model = None
    for resume_candidate in resume_candidates:
        if not resume_candidate.exists():
            continue
        try:
            model = PPO.load(str(resume_candidate), env=env, tensorboard_log=str(run_tensorboard_dir), device=ppo_config.device)
        except Exception as exc:
            print(f"[resume] could not load {resume_candidate}: {exc}")
            continue
        print(f"[resume] loaded {resume_candidate} at {model.num_timesteps} timesteps")
        break

    if model is None:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=str(run_tensorboard_dir),
            learning_rate=0.001,
            gamma=ppo_config.gamma,
            gae_lambda=ppo_config.gae_lambda,
            batch_size=ppo_config.batch_size,
            n_steps=ppo_config.n_steps,
            clip_range=ppo_config.clip_range,
            ent_coef=ppo_config.ent_coef,
            vf_coef=ppo_config.vf_coef,
            device=ppo_config.device,
        )

    callbacks = [ResumeCheckpointCallback(resume_model, effective_checkpoint_freq)]
    if checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=checkpoint_freq,
                save_path=str(work_dir),
                name_prefix=f"rl_model_{run_id}",
            )
        )
    callback = CallbackList(callbacks)

    reward_recorder = RewardCurveRecorder(sys.stdout)
    with redirect_stdout(reward_recorder):
        print("Training model...")
        for phase_idx, ((_, learning_rate), phase_target) in enumerate(zip(config.schedule, cumulative_steps)):
            current_steps = int(model.num_timesteps)
            if current_steps >= phase_target:
                print(f"[resume] phase {phase_idx + 1}/{len(config.schedule)} already complete at {current_steps} timesteps")
                if not phase_models[phase_idx].exists():
                    model.save(str(phase_models[phase_idx]))
                continue

            remaining_steps = phase_target - current_steps
            print(f"[Train] total_timesteps={remaining_steps}, lr={learning_rate}")
            print(f"[resume] phase {phase_idx + 1}/{len(config.schedule)} target={phase_target}, current={current_steps}")
            model.lr_schedule = get_schedule_fn(learning_rate)
            model.learn(total_timesteps=remaining_steps, callback=callback, reset_num_timesteps=False)
            model.save(str(phase_models[phase_idx]))
            model.save(str(resume_model))
            print(f"[resume] completed phase {phase_idx + 1}/{len(config.schedule)} at {model.num_timesteps} timesteps")

        model.save(path=str(final_work_model))
        print(f"Done training model. Saved to: {final_work_model}")

    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_work_model, final_model)
    print(f"[model] {final_model}")
    write_reward_outputs(reward_recorder.points, models_dir / config.name)
    write_config(config, models_dir / f"{config.name}.config.json")

    if not keep_work_dirs:
        shutil.rmtree(work_dir, ignore_errors=True)
    return final_model


def agent_main(project_dir: Path, submission_dir: Path) -> str:
    try:
        relative_path = (submission_dir / "main.py").relative_to(project_dir)
        return f"./{relative_path.as_posix()}"
    except ValueError:
        return str(submission_dir / "main.py")


def ensure_submission(project_dir: Path, model_path: Path, output_dir: Path, keep_existing: bool) -> Path:
    from lux_ppo_pipeline import prepare_submission

    prepare_submission(
        project_dir=project_dir,
        model_path=model_path,
        output_dir=output_dir,
        keep_existing=keep_existing,
    )
    return output_dir


def evaluate_one(
    project_dir: Path,
    candidate_name: str,
    candidate_model: Path,
    base_model: Path,
    submission_root: Path,
    report_dir: Path,
    seeds: Iterable[int],
    keep_existing_submissions: bool,
    render_html: bool,
) -> List[dict]:
    from evaluate_agents import run_match, summarize

    candidate_submission = ensure_submission(
        project_dir,
        candidate_model,
        submission_root / candidate_name,
        keep_existing_submissions,
    )
    base_submission = ensure_submission(
        project_dir,
        base_model,
        submission_root / "base_model",
        keep_existing_submissions,
    )

    opponents = {
        "base_model": agent_main(project_dir, base_submission),
        "heuristic": "./heuristic_agent.py",
    }
    candidate_agent = agent_main(project_dir, candidate_submission)
    report_items = []
    seeds = list(seeds)

    for opponent_name, opponent_agent in opponents.items():
        forward_results = []
        reverse_results = []
        for seed in seeds:
            print(f"[eval] {candidate_name} vs {opponent_name} seed={seed}")
            forward_results.append(
                run_match(
                    candidate_agent,
                    opponent_agent,
                    seed,
                    render_html=render_html,
                    render_dir=report_dir / "replays" / f"{candidate_name}_vs_{opponent_name}",
                )
            )
            print(f"[eval] {opponent_name} vs {candidate_name} seed={seed}")
            reverse_results.append(
                run_match(
                    opponent_agent,
                    candidate_agent,
                    seed,
                    render_html=render_html,
                    render_dir=report_dir / "replays" / f"{opponent_name}_vs_{candidate_name}",
                )
            )

        report_items.append(
            {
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
        )
    return report_items


def main() -> None:
    parser = argparse.ArgumentParser(description="Train focused PPO optimization variants.")
    parser.add_argument("--models-dir", type=Path, default=Path("models_optimization"))
    parser.add_argument("--base-model", type=Path, default=Path("models/base_model.zip"))
    parser.add_argument("--tensorboard-dir", type=Path, default=Path("lux_tensorboard/hparam_optimization"))
    parser.add_argument("--submission-root", type=Path, default=Path("submission_hparam_optimization"))
    parser.add_argument("--report-dir", type=Path, default=Path("agent_eval_reports/hparam_optimization"))
    parser.add_argument("--groups", nargs="*", default=[], help="Filter by source group, e.g. stable_vs_base.")
    parser.add_argument("--configs", nargs="*", default=[], help="Filter by exact optimization config name.")
    parser.add_argument("--list-configs", action="store_true")
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=0,
        help="0 disables intermediate checkpoints by setting save_freq beyond each run's total steps.",
    )
    parser.add_argument("--run-id", type=int, default=400)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-work-dirs", action="store_true")
    parser.add_argument("--eval", action="store_true", help="Evaluate trained models against base_model and heuristic.")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    parser.add_argument("--keep-existing-submissions", action="store_true")
    parser.add_argument("--render-html", action="store_true")
    args = parser.parse_args()

    if args.list_configs:
        for config in OPTIMIZATION_CONFIGS:
            print(f"{config.name}\tgroup={config.group}\topponent={config.opponent}")
        return

    project_dir = Path(__file__).resolve().parent
    models_dir = resolve_project_path(project_dir, args.models_dir)
    tensorboard_dir = resolve_project_path(project_dir, args.tensorboard_dir)
    submission_root = resolve_project_path(project_dir, args.submission_root)
    report_dir = resolve_project_path(project_dir, args.report_dir)
    base_model = resolve_project_path(project_dir, args.base_model)

    if not base_model.exists():
        raise FileNotFoundError(f"Base model not found: {base_model}")

    configs = selected_configs(args.groups, args.configs)
    if not configs:
        raise ValueError("No optimization configs selected.")

    models_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    trained = []
    run_id = args.run_id
    for config in configs:
        model_path = train_config(
            config=config,
            models_dir=models_dir,
            tensorboard_dir=tensorboard_dir,
            base_model=base_model,
            checkpoint_freq=args.checkpoint_freq,
            run_id=run_id,
            device=args.device,
            overwrite=args.overwrite,
            keep_work_dirs=args.keep_work_dirs,
        )
        trained.append((config.name, model_path))
        run_id += 1

    if args.eval:
        report_dir.mkdir(parents=True, exist_ok=True)
        report = []
        for name, model_path in trained:
            report.extend(
                evaluate_one(
                    project_dir=project_dir,
                    candidate_name=name,
                    candidate_model=model_path,
                    base_model=base_model,
                    submission_root=submission_root,
                    report_dir=report_dir,
                    seeds=args.seeds,
                    keep_existing_submissions=args.keep_existing_submissions,
                    render_html=args.render_html,
                )
            )
        report_path = report_dir / "optimization_eval_results.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[report] {report_path}")


if __name__ == "__main__":
    main()
