from __future__ import annotations

import argparse
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import get_schedule_fn

from imitation_pipeline.common import create_training_env, parse_schedule, resolve_project_path, write_json
from train_hparam_matrix import RewardCurveRecorder, write_reward_outputs


class ResumeCheckpointCallback(BaseCallback):
    def __init__(self, save_path: Path, save_freq: int):
        super().__init__()
        self.save_path = save_path
        self.save_freq = max(1, save_freq)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            self.model.save(str(self.save_path))
            print(f"[resume] saved {self.save_path} at {self.num_timesteps} timesteps", flush=True)
        return True


def cumulative_schedule_steps(schedule: list[tuple[int, float]]) -> list[int]:
    total = 0
    cumulative = []
    for steps, _learning_rate in schedule:
        total += steps
        cumulative.append(total)
    return cumulative


def load_or_create_model(args: argparse.Namespace, env, work_dir: Path, tensorboard_dir: Path):
    resume_candidates = [
        work_dir / "resume_model.zip",
        work_dir / "model.zip",
    ]
    for resume_candidate in resume_candidates:
        if not resume_candidate.exists():
            continue
        try:
            model = PPO.load(str(resume_candidate), env=env, tensorboard_log=str(tensorboard_dir), device=args.device)
        except Exception as exc:
            print(f"[resume] could not load {resume_candidate}: {exc}", flush=True)
            continue
        print(f"[resume] loaded {resume_candidate} at {model.num_timesteps} timesteps", flush=True)
        return model

    pretrained_model = resolve_project_path(args.pretrained_model)
    if not pretrained_model.exists():
        raise FileNotFoundError(f"Pretrained model not found: {pretrained_model}")
    print(f"[finetune] loading pretrained model: {pretrained_model}", flush=True)
    return PPO.load(str(pretrained_model), env=env, tensorboard_log=str(tensorboard_dir), device=args.device)


def apply_runtime_ppo_args(model: PPO, args: argparse.Namespace) -> None:
    model.n_steps = args.n_steps
    model.batch_size = args.batch_size
    model.gamma = args.gamma
    model.gae_lambda = args.gae_lambda
    model.clip_range = get_schedule_fn(args.clip_range)
    model.ent_coef = args.ent_coef
    model.vf_coef = args.vf_coef
    if hasattr(model, "rollout_buffer"):
        model.rollout_buffer.gamma = args.gamma
        model.rollout_buffer.gae_lambda = args.gae_lambda
    print(
        "[finetune] runtime PPO args "
        f"n_steps={args.n_steps} batch_size={args.batch_size} gamma={args.gamma} "
        f"gae_lambda={args.gae_lambda} clip_range={args.clip_range} "
        f"ent_coef={args.ent_coef} vf_coef={args.vf_coef}",
        flush=True,
    )


def finetune(args: argparse.Namespace) -> Path:
    output_dir = resolve_project_path(args.output_dir)
    tensorboard_dir = resolve_project_path(args.tensorboard_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / f".work_{args.run_name}"
    if args.overwrite:
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    final_model = output_dir / f"{args.run_name}.zip"
    if final_model.exists() and not args.overwrite:
        print(f"[skip] model already exists: {final_model}", flush=True)
        return final_model

    schedule = parse_schedule(args.schedule)
    env = create_training_env(opponent=args.opponent, reward_mode=args.reward_mode)
    run_tensorboard_dir = tensorboard_dir / args.run_name
    run_tensorboard_dir.mkdir(parents=True, exist_ok=True)
    model = load_or_create_model(args, env, work_dir, run_tensorboard_dir)
    apply_runtime_ppo_args(model, args)

    checkpoint_freq = args.checkpoint_freq if args.checkpoint_freq > 0 else args.n_steps
    callbacks = [ResumeCheckpointCallback(work_dir / "resume_model.zip", checkpoint_freq)]
    if args.checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=args.checkpoint_freq,
                save_path=str(work_dir),
                name_prefix=f"rl_model_{args.run_id}",
            )
        )
    callback = CallbackList(callbacks)

    cumulative_steps = cumulative_schedule_steps(schedule)
    phase_models = [work_dir / f"phase_{idx:02d}.zip" for idx in range(len(schedule))]
    reward_recorder = RewardCurveRecorder(sys.stdout)
    with redirect_stdout(reward_recorder):
        print(f"[finetune] run={args.run_name} opponent={args.opponent} reward_mode={args.reward_mode}")
        for phase_idx, ((_, learning_rate), phase_target) in enumerate(zip(schedule, cumulative_steps)):
            current_steps = int(model.num_timesteps)
            if current_steps >= phase_target:
                print(f"[resume] phase {phase_idx + 1}/{len(schedule)} already complete at {current_steps}")
                if not phase_models[phase_idx].exists():
                    model.save(str(phase_models[phase_idx]))
                continue

            remaining_steps = phase_target - current_steps
            print(f"[Train] total_timesteps={remaining_steps}, lr={learning_rate}")
            print(f"[resume] phase {phase_idx + 1}/{len(schedule)} target={phase_target}, current={current_steps}")
            model.lr_schedule = get_schedule_fn(learning_rate)
            model.learn(total_timesteps=remaining_steps, callback=callback, reset_num_timesteps=False)
            model.save(str(phase_models[phase_idx]))
            model.save(str(work_dir / "resume_model.zip"))
            print(f"[resume] completed phase {phase_idx + 1}/{len(schedule)} at {model.num_timesteps} timesteps")

        model.save(str(work_dir / "model.zip"))
        print(f"Done fine-tuning model. Saved to: {work_dir / 'model.zip'}")

    shutil.copy2(work_dir / "model.zip", final_model)
    write_reward_outputs(reward_recorder.points, output_dir / args.run_name)
    write_json(
        output_dir / f"{args.run_name}.config.json",
        {
            "run_name": args.run_name,
            "pretrained_model": str(resolve_project_path(args.pretrained_model)),
            "output_model": str(final_model),
            "opponent": args.opponent,
            "reward_mode": args.reward_mode,
            "schedule": [{"steps": steps, "learning_rate": lr} for steps, lr in schedule],
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "device": args.device,
        },
    )

    if not args.keep_work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[finetune] saved final model: {final_model}", flush=True)
    return final_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a behavior-cloned PPO model in an isolated output directory.")
    parser.add_argument("--pretrained-model", type=Path, default=Path("models_imitation/bc_multi_expert.zip"))
    parser.add_argument("--run-name", default="bc_multi_expert_finetune")
    parser.add_argument("--output-dir", type=Path, default=Path("models_imitation/finetuned"))
    parser.add_argument("--tensorboard-dir", type=Path, default=Path("lux_tensorboard/imitation_finetune"))
    parser.add_argument("--schedule", nargs="*", default=["2000000:0.0001", "2000000:0.00005"])
    parser.add_argument("--opponent", default="heuristic,model:models/base_model.zip")
    parser.add_argument("--reward-mode", choices=["default", "competitive", "sparse_mix", "sparse_mix_002", "sparse_mix_005", "pure_sparse"], default="competitive")
    parser.add_argument("--checkpoint-freq", type=int, default=0)
    parser.add_argument("--run-id", type=int, default=900)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-steps", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.98)
    parser.add_argument("--clip-range", type=float, default=0.15)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    args = parser.parse_args()
    finetune(args)


if __name__ == "__main__":
    main()
