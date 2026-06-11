import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

from lux_ppo_pipeline import build_env
from luxai2021.game.constants import Constants


def _unit_action_code(action) -> Optional[int]:
    if action.action == Constants.ACTIONS.MOVE:
        direction_to_code = {
            Constants.DIRECTIONS.CENTER: 0,
            Constants.DIRECTIONS.NORTH: 1,
            Constants.DIRECTIONS.WEST: 2,
            Constants.DIRECTIONS.SOUTH: 3,
            Constants.DIRECTIONS.EAST: 4,
        }
        return direction_to_code.get(action.direction)
    if action.action == Constants.ACTIONS.TRANSFER:
        return 5
    if action.action == Constants.ACTIONS.BUILD_CITY:
        return 6
    return None


def _city_action_code(action) -> Optional[int]:
    if action.action == Constants.ACTIONS.BUILD_WORKER:
        return 0
    if action.action == Constants.ACTIONS.BUILD_CART:
        return 1
    if action.action == Constants.ACTIONS.RESEARCH:
        return 2
    return None


def action_to_code(action, unit, city_tile) -> Optional[int]:
    if action is None:
        return None
    if city_tile is not None:
        return _city_action_code(action)
    if unit is not None:
        return _unit_action_code(action)
    return None


def collect_heuristic_dataset(output_path: Path, episodes: int, opponent: str, reward_mode: str) -> None:
    env = build_env(opponent=opponent, reward_mode=reward_mode)
    observations = []
    labels = []

    for episode in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            unit, city_tile, team, _is_new_turn = env.last_observation_object
            heuristic_actions = env.match_controller.agents[1].process_turn(env.game, team)
            selected_action = None
            for action in heuristic_actions:
                if unit is not None and getattr(action, "unit_id", None) == unit.id:
                    selected_action = action
                    break
                if city_tile is not None and getattr(action, "x", None) == city_tile.pos.x and action.y == city_tile.pos.y:
                    selected_action = action
                    break

            action_code = action_to_code(selected_action, unit, city_tile)
            if action_code is not None:
                observations.append(obs.astype(np.float32))
                labels.append(action_code)

            fallback_code = 0
            obs, _reward, done, _info = env.step(action_code if action_code is not None else fallback_code)

        print(f"[Collect] episode={episode + 1}/{episodes}, samples={len(labels)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, observations=np.asarray(observations, dtype=np.float32), actions=np.asarray(labels))
    print(f"Saved heuristic dataset: {output_path} ({len(labels)} samples)")


def train_warm_start(dataset_path: Path, output_model: Path, epochs: int, batch_size: int, learning_rate: float) -> None:
    data = np.load(dataset_path)
    observations = torch.as_tensor(data["observations"], dtype=torch.float32)
    actions = torch.as_tensor(data["actions"], dtype=torch.long)

    env = build_env()
    model = PPO("MlpPolicy", env, verbose=1, device="auto")
    observations = observations.to(model.device)
    actions = actions.to(model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        permutation = torch.randperm(len(actions))
        total_loss = 0.0
        for start in range(0, len(actions), batch_size):
            batch_idx = permutation[start : start + batch_size]
            distribution = model.policy.get_distribution(observations[batch_idx])
            logits = distribution.distribution.logits
            loss = F.cross_entropy(logits, actions[batch_idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_idx)
        print(f"[WarmStart] epoch={epoch + 1}/{epochs}, loss={total_loss / len(actions):.4f}")

    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model))
    print(f"Saved warm-start model: {output_model}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect heuristic trajectories and warm-start a PPO policy.")
    parser.add_argument("--mode", choices=["collect", "train", "all"], default="all")
    parser.add_argument("--dataset-path", type=Path, default=Path("models/heuristic_dataset.npz"))
    parser.add_argument("--output-model", type=Path, default=Path("models/imitation_warm_start.zip"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--opponent", default="heuristic")
    parser.add_argument("--reward-mode", choices=["default", "competitive"], default="default")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    dataset_path = args.dataset_path if args.dataset_path.is_absolute() else project_dir / args.dataset_path
    output_model = args.output_model if args.output_model.is_absolute() else project_dir / args.output_model

    if args.mode in ("collect", "all"):
        collect_heuristic_dataset(dataset_path, args.episodes, args.opponent, args.reward_mode)
    if args.mode in ("train", "all"):
        train_warm_start(dataset_path, output_model, args.epochs, args.batch_size, args.learning_rate)


if __name__ == "__main__":
    main()
