from __future__ import annotations

import argparse
import random
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch as th
import torch.nn.functional as F
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import explained_variance, get_schedule_fn

from imitation_pipeline.common import create_training_env, parse_schedule, resolve_project_path, write_json
from train_hparam_matrix import RewardCurveRecorder, write_reward_outputs


class HardSeedWrapper(gym.Env):
    def __init__(self, env, seeds: list[int], hard_seed_prob: float):
        super().__init__()
        self.env = env
        self.seeds = list(seeds)
        self.hard_seed_prob = float(hard_seed_prob)
        self.action_space = env.action_space
        self.observation_space = env.observation_space

    def reset(self):
        self.env.game.configs["seed"] = int(random.choice(self.seeds)) if self.seeds and random.random() < self.hard_seed_prob else None
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        if hasattr(self.env, "close"):
            return self.env.close()
        return None

    def __getattr__(self, name):
        return getattr(self.env, name)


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


class PPOWithTeacherKLBC(PPO):
    def set_teacher_and_bc(self, teacher_model: PPO | None, bc_replay_path: Path | None, kl_coef: float, bc_coef: float):
        self.teacher_model = teacher_model
        self.teacher_kl_coef = float(kl_coef)
        self.bc_coef = float(bc_coef)
        self.bc_data = None
        if bc_replay_path is not None and self.bc_coef > 0:
            data = np.load(str(bc_replay_path))
            self.bc_data = {
                "observations": data["observations"].astype(np.float32),
                "actions": data["actions"].astype(np.int64),
            }

    def _teacher_kl_loss(self, obs: th.Tensor) -> th.Tensor:
        if self.teacher_model is None or self.teacher_kl_coef <= 0:
            return th.zeros((), device=self.device)
        with th.no_grad():
            teacher_dist = self.teacher_model.policy.get_distribution(obs).distribution
        student_dist = self.policy.get_distribution(obs).distribution
        try:
            kl = th.distributions.kl_divergence(teacher_dist, student_dist).mean()
        except NotImplementedError:
            kl = F.kl_div(
                student_dist.logits.log_softmax(dim=-1),
                teacher_dist.logits.softmax(dim=-1),
                reduction="batchmean",
            )
        return self.teacher_kl_coef * kl

    def _bc_replay_loss(self, batch_size: int) -> th.Tensor:
        if self.bc_data is None or self.bc_coef <= 0:
            return th.zeros((), device=self.device)
        n = len(self.bc_data["actions"])
        indices = np.random.randint(0, n, size=min(batch_size, n))
        obs = th.as_tensor(self.bc_data["observations"][indices], dtype=th.float32, device=self.device)
        actions = th.as_tensor(self.bc_data["actions"][indices], dtype=th.long, device=self.device).flatten()
        _values, log_prob, _entropy = self.policy.evaluate_actions(obs, actions)
        return self.bc_coef * (-log_prob.mean())

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf is not None else None

        entropy_losses, pg_losses, value_losses, clip_fractions = [], [], [], []
        teacher_losses, bc_losses, approx_kl_divs = [], [], []
        continue_training = True

        for epoch in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if len(actions.shape) > 1:
                    actions = actions.flatten()
                actions = actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = -th.min(
                    advantages * ratio,
                    advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range),
                ).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(th.mean((th.abs(ratio - 1) > clip_range).float()).item())

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                entropy_loss = -th.mean(entropy) if entropy is not None else -th.mean(-log_prob)
                entropy_losses.append(entropy_loss.item())

                teacher_loss = self._teacher_kl_loss(rollout_data.observations)
                bc_loss = self._bc_replay_loss(int(actions.shape[0]))
                teacher_losses.append(float(teacher_loss.detach().cpu().item()))
                bc_losses.append(float(bc_loss.detach().cpu().item()))

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + teacher_loss + bc_loss
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl)
                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at epoch {epoch} due to reaching max kl: {approx_kl:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs) if approx_kl_divs else 0)
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        self.logger.record("train/teacher_kl_loss", np.mean(teacher_losses) if teacher_losses else 0)
        self.logger.record("train/bc_replay_loss", np.mean(bc_losses) if bc_losses else 0)
        if clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


def cumulative_schedule_steps(schedule: list[tuple[int, float]]) -> list[int]:
    total = 0
    cumulative = []
    for steps, _lr in schedule:
        total += steps
        cumulative.append(total)
    return cumulative


def load_model(args: argparse.Namespace, env, work_dir: Path, tensorboard_dir: Path) -> PPOWithTeacherKLBC:
    for candidate in (work_dir / "resume_model.zip", work_dir / "model.zip"):
        if candidate.exists():
            try:
                model = PPOWithTeacherKLBC.load(str(candidate), env=env, tensorboard_log=str(tensorboard_dir), device=args.device)
                print(f"[resume] loaded {candidate} at {model.num_timesteps}", flush=True)
                return model
            except Exception as exc:
                print(f"[resume] could not load {candidate}: {exc}", flush=True)
    return PPOWithTeacherKLBC.load(
        str(resolve_project_path(args.pretrained_model)),
        env=env,
        tensorboard_log=str(tensorboard_dir),
        device=args.device,
    )


def apply_runtime_args(model: PPOWithTeacherKLBC, args: argparse.Namespace) -> None:
    model.n_steps = args.n_steps
    model.batch_size = args.batch_size
    model.gamma = args.gamma
    model.gae_lambda = args.gae_lambda
    model.clip_range = get_schedule_fn(args.clip_range)
    model.ent_coef = args.ent_coef
    model.vf_coef = args.vf_coef
    model.target_kl = args.target_kl
    if hasattr(model, "rollout_buffer"):
        model.rollout_buffer.gamma = args.gamma
        model.rollout_buffer.gae_lambda = args.gae_lambda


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

    hard_seed_path = resolve_project_path(args.hard_seed_file)
    hard_seeds = [int(line.strip()) for line in hard_seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    env = HardSeedWrapper(create_training_env(opponent=args.opponent, reward_mode=args.reward_mode), hard_seeds, args.hard_seed_prob)

    run_tensorboard_dir = tensorboard_dir / args.run_name
    run_tensorboard_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args, env, work_dir, run_tensorboard_dir)
    apply_runtime_args(model, args)

    teacher = PPO.load(str(resolve_project_path(args.teacher_model)), device=args.device)
    teacher.policy.set_training_mode(False)
    bc_path = resolve_project_path(args.bc_replay)
    model.set_teacher_and_bc(teacher, bc_path, args.kl_coef, args.bc_coef)

    callback = CallbackList(
        [
            ResumeCheckpointCallback(work_dir / "resume_model.zip", args.checkpoint_freq),
            CheckpointCallback(save_freq=args.checkpoint_freq, save_path=str(work_dir), name_prefix=f"rl_model_{args.run_id}"),
        ]
    )

    schedule = parse_schedule(args.schedule)
    branch_start_marker = work_dir / "branch_start_steps.txt"
    if branch_start_marker.exists():
        branch_start_steps = int(branch_start_marker.read_text(encoding="utf-8").strip())
    else:
        branch_start_steps = int(model.num_timesteps)
        branch_start_marker.write_text(str(branch_start_steps), encoding="utf-8")

    phase_models = [work_dir / f"phase_{idx:02d}.zip" for idx in range(len(schedule))]
    branch_phase_targets = [branch_start_steps + steps for steps in cumulative_schedule_steps(schedule)]
    reward_recorder = RewardCurveRecorder(sys.stdout)
    with redirect_stdout(reward_recorder):
        print(
            f"[finetune-v12] run={args.run_name} reward={args.reward_mode} "
            f"kl_coef={args.kl_coef} bc_coef={args.bc_coef} hard_seed_prob={args.hard_seed_prob} "
            f"branch_start_steps={branch_start_steps}"
        )
        for phase_idx, ((_, lr), phase_target) in enumerate(zip(schedule, branch_phase_targets)):
            current_steps = int(model.num_timesteps)
            if current_steps >= phase_target:
                print(f"[resume] phase {phase_idx + 1} already complete at {current_steps} target={phase_target}")
                if not phase_models[phase_idx].exists():
                    model.save(str(phase_models[phase_idx]))
                continue
            model.lr_schedule = get_schedule_fn(lr)
            model.learn(total_timesteps=phase_target - current_steps, callback=callback, reset_num_timesteps=False)
            model.save(str(phase_models[phase_idx]))
            model.save(str(work_dir / "resume_model.zip"))
            print(f"[resume] completed phase {phase_idx + 1}/{len(schedule)} at {model.num_timesteps} target={phase_target}")
        model.save(str(work_dir / "model.zip"))

    shutil.copy2(work_dir / "model.zip", final_model)
    write_reward_outputs(reward_recorder.points, output_dir / args.run_name)
    write_json(
        output_dir / f"{args.run_name}.config.json",
        {
            "run_name": args.run_name,
            "pretrained_model": str(resolve_project_path(args.pretrained_model)),
            "teacher_model": str(resolve_project_path(args.teacher_model)),
            "bc_replay": str(bc_path),
            "opponent": args.opponent,
            "reward_mode": args.reward_mode,
            "schedule": [{"steps": steps, "learning_rate": lr} for steps, lr in schedule],
            "kl_coef": args.kl_coef,
            "bc_coef": args.bc_coef,
            "hard_seed_file": str(hard_seed_path),
            "hard_seed_prob": args.hard_seed_prob,
            "checkpoint_freq": args.checkpoint_freq,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "target_kl": args.target_kl,
            "device": args.device,
        },
    )
    if not args.keep_work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[finetune-v12] saved final model: {final_model}", flush=True)
    return final_model


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 PPO fine-tune with teacher KL and BC replay regularization.")
    parser.add_argument("--pretrained-model", type=Path, required=True)
    parser.add_argument("--teacher-model", type=Path, required=True)
    parser.add_argument("--bc-replay", type=Path, required=True)
    parser.add_argument("--hard-seed-file", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard-dir", type=Path, required=True)
    parser.add_argument("--schedule", nargs="+", required=True)
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--reward-mode", choices=["pure_sparse", "sparse_mix_002"], default="sparse_mix_002")
    parser.add_argument("--checkpoint-freq", type=int, default=250_000)
    parser.add_argument("--run-id", type=int, default=120_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-steps", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.98)
    parser.add_argument("--clip-range", type=float, default=0.05)
    parser.add_argument("--ent-coef", type=float, default=0.0005)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--bc-coef", type=float, default=0.01)
    parser.add_argument("--hard-seed-prob", type=float, default=0.6)
    finetune(parser.parse_args())


if __name__ == "__main__":
    main()
