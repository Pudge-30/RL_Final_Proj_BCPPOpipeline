from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
from stable_baselines3 import PPO

from agent_policy import AgentPolicy
from lux_ppo_pipeline import build_env
from luxai2021.game.constants import Constants


PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ExpertSpec:
    kind: str
    value: str
    weight: float
    name: str


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_DIR / path


def parse_weighted_expert(raw: str) -> ExpertSpec:
    if raw == "heuristic" or raw.startswith("heuristic:"):
        parts = raw.split(":")
        if len(parts) > 2:
            raise argparse.ArgumentTypeError(f"Invalid heuristic expert spec: {raw}")
        weight = float(parts[1]) if len(parts) == 2 and parts[1] else 1.0
        return ExpertSpec(kind="heuristic", value="heuristic", weight=weight, name="heuristic")

    if not raw.startswith("model:"):
        raise argparse.ArgumentTypeError(f"Expert must be 'heuristic[:weight]' or 'model:path[:weight]': {raw}")

    payload = raw[len("model:") :]
    path_text = payload
    weight = 1.0
    if ":" in payload:
        maybe_path, maybe_weight = payload.rsplit(":", 1)
        try:
            weight = float(maybe_weight)
            path_text = maybe_path
        except ValueError:
            path_text = payload

    if not path_text:
        raise argparse.ArgumentTypeError(f"Missing model path in expert spec: {raw}")

    model_path = resolve_project_path(Path(path_text))
    name = model_path.stem
    return ExpertSpec(kind="model", value=str(model_path), weight=weight, name=name)


def normalize_experts(experts: Sequence[ExpertSpec]) -> List[ExpertSpec]:
    if not experts:
        raise ValueError("At least one expert is required.")
    total_weight = sum(expert.weight for expert in experts)
    if total_weight <= 0:
        raise ValueError("Expert weights must sum to a positive value.")
    return [
        ExpertSpec(kind=expert.kind, value=expert.value, weight=expert.weight / total_weight, name=expert.name)
        for expert in experts
    ]


def choose_expert(experts: Sequence[ExpertSpec], rng: random.Random) -> ExpertSpec:
    threshold = rng.random()
    cumulative = 0.0
    for expert in experts:
        cumulative += expert.weight
        if threshold <= cumulative:
            return expert
    return experts[-1]


def load_expert_model(expert: ExpertSpec, cache: dict[str, PPO], device: str) -> PPO:
    if expert.kind != "model":
        raise ValueError(f"Cannot load non-model expert: {expert}")
    if expert.value not in cache:
        model_path = Path(expert.value)
        if not model_path.exists():
            raise FileNotFoundError(f"Expert model not found: {model_path}")
        cache[expert.value] = PPO.load(str(model_path), device=device)
    return cache[expert.value]


def create_training_env(opponent: str, reward_mode: str):
    return build_env(opponent=opponent, reward_mode=reward_mode)


def unit_action_code(action) -> Optional[int]:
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


def city_action_code(action) -> Optional[int]:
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
        return city_action_code(action)
    if unit is not None:
        return unit_action_code(action)
    return None


def select_matching_action(actions: Iterable, unit, city_tile):
    for action in actions or []:
        if unit is not None and getattr(action, "unit_id", None) == unit.id:
            return action
        if city_tile is not None and getattr(action, "x", None) == city_tile.pos.x and getattr(action, "y", None) == city_tile.pos.y:
            return action
    return None


def legal_fallback_action(mask: np.ndarray, preferred: int = 0) -> int:
    if 0 <= preferred < len(mask) and mask[preferred]:
        return preferred
    legal = np.flatnonzero(mask)
    return int(legal[0]) if len(legal) else 0


def expert_metadata(experts: Sequence[ExpertSpec]) -> list[dict[str, object]]:
    return [
        {
            "kind": expert.kind,
            "value": expert.value,
            "weight": expert.weight,
            "name": expert.name,
        }
        for expert in experts
    ]


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def parse_schedule(raw_schedule: Sequence[str]) -> list[tuple[int, float]]:
    if not raw_schedule:
        return [(2_000_000, 1e-4), (2_000_000, 5e-5)]
    schedule = []
    for item in raw_schedule:
        try:
            steps_text, lr_text = item.split(":")
            schedule.append((int(steps_text), float(lr_text)))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid schedule item '{item}', expected steps:lr") from exc
    return schedule


def ppo_kwargs_from_args(args: argparse.Namespace) -> dict[str, object]:
    ppo_batch_size = getattr(args, "ppo_batch_size", None)
    if ppo_batch_size is None:
        ppo_batch_size = getattr(args, "batch_size", 2048)
    return {
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "batch_size": ppo_batch_size,
        "n_steps": args.n_steps,
        "clip_range": args.clip_range,
        "ent_coef": args.ent_coef,
        "vf_coef": args.vf_coef,
        "device": args.device,
    }


def make_empty_ppo(env, args: argparse.Namespace, tensorboard_log: Optional[Path] = None) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        verbose=args.verbose,
        tensorboard_log=str(tensorboard_log) if tensorboard_log else None,
        learning_rate=args.learning_rate,
        **ppo_kwargs_from_args(args),
    )


def describe_policy_space() -> dict[str, object]:
    policy = AgentPolicy()
    return {
        "observation_shape": policy.observation_shape,
        "action_space_n": policy.action_space.n,
        "unit_actions": ["center", "north", "west", "south", "east", "transfer", "build_city"],
        "city_actions": ["spawn_worker", "spawn_cart", "research"],
    }
