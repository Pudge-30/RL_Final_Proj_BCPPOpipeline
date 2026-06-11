import argparse
import os
import random
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from kaggle_environments import make
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import get_schedule_fn

from agent_policy import AgentPolicy
from heuristic_agent import agent as heuristic_agent
from luxai2021.env.agent import Agent
from luxai2021.env.lux_env import LuxEnvironment
from luxai2021.game.constants import LuxMatchConfigs_Default


DEFAULT_SCHEDULE: List[Tuple[int, float]] = [
    (6_000_000, 1e-3),
    (6_000_000, 1e-4),
]

SWEEP_PRESETS = {
    "stable": {
        "schedule": [(200_000, 3e-4)],
        "n_steps": 4096,
        "batch_size": 1024,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
    },
    "explore": {
        "schedule": [(200_000, 5e-4)],
        "n_steps": 4096,
        "batch_size": 1024,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.03,
        "vf_coef": 0.5,
    },
    "long_horizon": {
        "schedule": [(200_000, 2e-4)],
        "n_steps": 8192,
        "batch_size": 2048,
        "gamma": 0.999,
        "gae_lambda": 0.98,
        "clip_range": 0.15,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
    },
}


@dataclass
class PPOConfig:
    n_steps: int = 2048 * 8
    batch_size: int = 2048 * 8
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    device: str = "auto"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_schedule(raw_schedule: Sequence[str]) -> List[Tuple[int, float]]:
    if not raw_schedule:
        return DEFAULT_SCHEDULE

    parsed = []
    for item in raw_schedule:
        try:
            steps_text, lr_text = item.split(":")
            parsed.append((int(steps_text), float(lr_text)))
        except ValueError as exc:
            raise ValueError(f"无效 schedule 项: {item}，应为 steps:lr，例如 2000000:0.001") from exc
    return parsed


class HeuristicOpponentAgent(Agent):
    def process_turn(self, game, team):
        state = game.to_state_object()
        observation = {
            "player": team,
            "step": state["turn"],
            "width": game.map.width,
            "height": game.map.height,
            "updates": self._state_to_updates(state),
        }
        configuration = {"width": game.map.width, "height": game.map.height}
        action_strings = heuristic_agent(observation, configuration)
        actions = []
        for action_string in action_strings:
            action = game.action_from_string(action_string, team)
            if action is not None:
                actions.append(action)
        return actions

    def _state_to_updates(self, state):
        updates = [
            str(self.team),
            f"{len(state['map'][0])} {len(state['map'])}",
        ]
        for team, team_state in state["teamStates"].items():
            updates.append(f"rp {team} {team_state['researchPoints']}")

        for y, row in enumerate(state["map"]):
            for x, cell in enumerate(row):
                if "type" in cell:
                    updates.append(f"r {cell['type']} {x} {y} {cell['amount']}")

        for team, team_state in state["teamStates"].items():
            for unit_id, unit in team_state["units"].items():
                cargo = unit["cargo"]
                updates.append(
                    f"u {unit['type']} {team} {unit_id} {unit['x']} {unit['y']} {unit['cooldown']} "
                    f"{cargo['wood']} {cargo['coal']} {cargo['uranium']}"
                )

        for city_id, city in state["cities"].items():
            updates.append(f"c {city['team']} {city_id} {city['fuel']} {city['lightupkeep']}")
            for city_cell in city["cityCells"]:
                updates.append(
                    f"ct {city['team']} {city_id} {city_cell['x']} {city_cell['y']} {city_cell['cooldown']}"
                )

        for y, row in enumerate(state["map"]):
            for x, cell in enumerate(row):
                if "road" in cell:
                    updates.append(f"ccd {x} {y} {cell['road']}")
        updates.append("D_DONE")
        return updates


class ModelOpponentAgent(AgentPolicy):
    def __init__(self, model_path: Path):
        model = PPO.load(str(model_path), device="cpu")
        super().__init__(mode="inference", model=model)


class OpponentPoolAgent(Agent):
    def __init__(self, opponent_specs: Sequence[str]):
        super().__init__()
        self.opponent_specs = list(opponent_specs)
        self.active_agent = None

    def set_team(self, team):
        super().set_team(team)
        if self.active_agent is not None:
            self.active_agent.set_team(team)

    def set_controller(self, match_controller):
        super().set_controller(match_controller)
        if self.active_agent is not None:
            self.active_agent.set_controller(match_controller)

    def game_start(self, game):
        self.active_agent = build_opponent_agent(random.choice(self.opponent_specs))
        self.active_agent.set_team(self.team)
        self.active_agent.set_controller(self.match_controller)
        self.active_agent.game_start(game)

    def process_turn(self, game, team):
        return self.active_agent.process_turn(game, team)


def build_opponent_agent(opponent: str) -> Agent:
    if opponent == "empty":
        return Agent()
    if opponent == "heuristic":
        return HeuristicOpponentAgent()
    if opponent.startswith("model:"):
        return ModelOpponentAgent(Path(opponent.split(":", 1)[1]))
    raise ValueError(f"未知 opponent: {opponent}")


def parse_opponent_specs(opponent: str) -> List[str]:
    return [item.strip() for item in opponent.split(",") if item.strip()]


def build_env(opponent: str = "empty", reward_mode: str = "default") -> LuxEnvironment:
    configs = LuxMatchConfigs_Default
    opponent_specs = parse_opponent_specs(opponent)
    if len(opponent_specs) == 1:
        opponent_agent = build_opponent_agent(opponent_specs[0])
    else:
        opponent_agent = OpponentPoolAgent(opponent_specs)
    player = AgentPolicy(mode="train", reward_mode=reward_mode)
    return LuxEnvironment(configs=configs, learning_agent=player, opponent_agent=opponent_agent)


def train_model(
    models_dir: Path,
    tensorboard_dir: Path,
    schedule: Iterable[Tuple[int, float]],
    checkpoint_freq: int,
    run_id: int,
    opponent: str,
    ppo_config: PPOConfig,
    reward_mode: str,
    pretrained_model: Path | None = None,
) -> Path:
    ensure_dir(models_dir)
    ensure_dir(tensorboard_dir)
    env = build_env(opponent=opponent, reward_mode=reward_mode)

    if pretrained_model is not None:
        model = PPO.load(str(pretrained_model), env=env, tensorboard_log=str(tensorboard_dir), device=ppo_config.device)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=str(tensorboard_dir),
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

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=str(models_dir),
        name_prefix=f"rl_model_{run_id}",
    )

    print("Training model...")
    for steps, learning_rate in schedule:
        print(f"[Train] total_timesteps={steps}, lr={learning_rate}")
        model.lr_schedule = get_schedule_fn(learning_rate)
        model.learn(total_timesteps=steps, callback=checkpoint_callback, reset_num_timesteps=False)

    model_path = models_dir / "model.zip"
    model.save(path=str(model_path))
    print(f"Done training model. Saved to: {model_path}")
    return model_path


def run_hparam_sweep(
    project_dir: Path,
    base_models_dir: Path,
    base_tensorboard_dir: Path,
    checkpoint_freq: int,
    run_id: int,
    opponent: str,
    device: str,
    reward_mode: str,
) -> None:
    for offset, (name, preset) in enumerate(SWEEP_PRESETS.items()):
        print(f"[Sweep] preset={name}")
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
        train_model(
            models_dir=project_dir / f"{base_models_dir}_{name}",
            tensorboard_dir=project_dir / f"{base_tensorboard_dir}_{name}",
            schedule=preset["schedule"],
            checkpoint_freq=checkpoint_freq,
            run_id=run_id + offset,
            opponent=opponent,
            ppo_config=ppo_config,
            reward_mode=reward_mode,
            pretrained_model=None,
        )


def localize_package(git_url: str, branch: str, folder: str, target_root: Path) -> None:
    dst = target_root / folder
    if dst.exists():
        print(f"Already localized {dst}")
        return

    tmpdir = Path(tempfile.mkdtemp())
    try:
        subprocess.run(
            ["git", "clone", "--depth=1", git_url, str(tmpdir), "-b", branch],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        shutil.move(str(tmpdir / folder), str(dst))
        print(f"Localized: {dst}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def prepare_submission(
    project_dir: Path,
    model_path: Path,
    output_dir: Path,
    keep_existing: bool = False,
) -> Path:
    if output_dir.exists() and not keep_existing:
        shutil.rmtree(output_dir)
    ensure_dir(output_dir)

    localize_package("https://github.com/glmcdona/LuxPythonEnvGym.git", "main", "luxai2021", project_dir)
    localize_package("https://github.com/glmcdona/LuxPythonEnvGym.git", "main", "kaggle_submissions", project_dir)
    localize_package("https://github.com/DLR-RM/stable-baselines3.git", "master", "stable_baselines3", project_dir)

    base_submission = project_dir / "kaggle_submissions"
    if not base_submission.exists():
        raise FileNotFoundError("未找到 kaggle_submissions 目录，无法继续打包。")

    for item in base_submission.iterdir():
        dst = output_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    for dep in ["luxai2021", "stable_baselines3"]:
        src = project_dir / dep
        dst = output_dir / dep
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    shutil.copy2(project_dir / "agent_policy.py", output_dir / "agent_policy.py")
    shutil.copy2(model_path, output_dir / "model.zip")
    print(f"Prepared submission folder: {output_dir}")
    return output_dir


def self_play_check(submission_dir: Path, seed: int = 5621242) -> None:
    env = make(
        "lux_ai_2021",
        configuration={"seed": seed, "loglevel": 2, "annotations": True},
        debug=True,
    )
    main_script = str(submission_dir / "main.py")
    _steps = env.run([main_script, main_script])
    print("Self-play check completed.")


def make_tarball(submission_dir: Path, output_tar: Path) -> Path:
    with tarfile.open(output_tar, "w:gz") as tar:
        for item in submission_dir.iterdir():
            tar.add(item, arcname=item.name)
    print(f"Created tarball: {output_tar}")
    return output_tar


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Lux PPO notebook with a Python script.")
    parser.add_argument(
        "--mode",
        choices=["train", "package", "all", "sweep"],
        default="all",
        help="train: 仅训练; package: 仅打包(需已有模型); all: 训练+打包; sweep: 跑三组短训练参数实验",
    )
    parser.add_argument(
        "--schedule",
        nargs="*",
        default=[],
        help="学习率日程，格式为 steps:lr，可传多个，如 2000000:0.001 2000000:0.0001",
    )
    parser.add_argument("--checkpoint-freq", type=int, default=1_000_000)
    parser.add_argument("--run-id", type=int, default=1)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--tensorboard-dir", type=Path, default=Path("lux_tensorboard"))
    parser.add_argument("--model-path", type=Path, default=Path("models/model.zip"))
    parser.add_argument("--submission-dir", type=Path, default=Path("submission_build"))
    parser.add_argument("--tar-path", type=Path, default=Path("submission.tar.gz"))
    parser.add_argument("--self-play-check", action="store_true", help="打包后执行一次自对弈检查")
    parser.add_argument("--keep-existing", action="store_true", help="保留既有 submission-dir 内容")
    parser.add_argument(
        "--opponent",
        default="empty",
        help="训练对手策略，可用 empty、heuristic、model:path，或逗号分隔组成 opponent pool",
    )
    parser.add_argument("--n-steps", type=int, default=PPOConfig.n_steps)
    parser.add_argument("--batch-size", type=int, default=PPOConfig.batch_size)
    parser.add_argument("--gamma", type=float, default=PPOConfig.gamma)
    parser.add_argument("--gae-lambda", type=float, default=PPOConfig.gae_lambda)
    parser.add_argument("--clip-range", type=float, default=PPOConfig.clip_range)
    parser.add_argument("--ent-coef", type=float, default=PPOConfig.ent_coef)
    parser.add_argument("--vf-coef", type=float, default=PPOConfig.vf_coef)
    parser.add_argument("--device", default=PPOConfig.device)
    parser.add_argument("--reward-mode", choices=["default", "competitive"], default="default")
    parser.add_argument("--pretrained-model", type=Path, default=None, help="从 imitation warm-start 或历史 PPO 模型继续微调")

    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    schedule = parse_schedule(args.schedule)
    ppo_config = PPOConfig(
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        device=args.device,
    )

    model_path = args.model_path
    if args.mode == "sweep":
        run_hparam_sweep(
            project_dir=project_dir,
            base_models_dir=args.models_dir,
            base_tensorboard_dir=args.tensorboard_dir,
            checkpoint_freq=args.checkpoint_freq,
            run_id=args.run_id,
            opponent=args.opponent,
            device=args.device,
            reward_mode=args.reward_mode,
        )
        return

    if args.mode in ("train", "all"):
        model_path = train_model(
            models_dir=project_dir / args.models_dir,
            tensorboard_dir=project_dir / args.tensorboard_dir,
            schedule=schedule,
            checkpoint_freq=args.checkpoint_freq,
            run_id=args.run_id,
            opponent=args.opponent,
            ppo_config=ppo_config,
            reward_mode=args.reward_mode,
            pretrained_model=(
                args.pretrained_model
                if args.pretrained_model is None or args.pretrained_model.is_absolute()
                else project_dir / args.pretrained_model
            ),
        )

    if args.mode in ("package", "all"):
        resolved_model_path = model_path if model_path.is_absolute() else project_dir / model_path
        if not resolved_model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {resolved_model_path}")

        submission_dir = prepare_submission(
            project_dir=project_dir,
            model_path=resolved_model_path,
            output_dir=project_dir / args.submission_dir,
            keep_existing=args.keep_existing,
        )

        if args.self_play_check:
            self_play_check(submission_dir)

        make_tarball(submission_dir=submission_dir, output_tar=project_dir / args.tar_path)


if __name__ == "__main__":
    main()
