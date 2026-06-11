from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from imitation_pipeline.collect_imitation_dataset import masked_model_action_code
from imitation_pipeline.common import create_training_env, legal_fallback_action, resolve_project_path, write_json


def final_stats(game: object, team: int) -> dict[str, float]:
    opponent = (team + 1) % 2
    state = game.state

    def city_tiles_for(target_team: int) -> int:
        return sum(len(city.city_cells) for city in game.cities.values() if city.team == target_team)

    def city_fuel_for(target_team: int) -> float:
        return sum(float(city.fuel) for city in game.cities.values() if city.team == target_team)

    return {
        "own_city_tiles": city_tiles_for(team),
        "opp_city_tiles": city_tiles_for(opponent),
        "own_units": len(state["teamStates"][team]["units"]),
        "opp_units": len(state["teamStates"][opponent]["units"]),
        "own_research": float(state["teamStates"][team]["researchPoints"]),
        "opp_research": float(state["teamStates"][opponent]["researchPoints"]),
        "own_city_fuel": city_fuel_for(team),
        "opp_city_fuel": city_fuel_for(opponent),
    }


def terminal_score(stats: dict[str, float]) -> float:
    return (
        (stats["own_city_tiles"] - stats["opp_city_tiles"]) * 1000.0
        + (stats["own_units"] - stats["opp_units"])
        + (stats["own_city_fuel"] - stats["opp_city_fuel"]) / 1000.0
        + (stats["own_research"] - stats["opp_research"]) / 200.0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect V12 teacher replay from hard seeds.")
    parser.add_argument("--teacher-model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--seed-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reward-mode", default="pure_sparse")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--min-tie-city-diff", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=250_000)
    args = parser.parse_args()

    output = resolve_project_path(args.output)
    report = resolve_project_path(args.report)
    seed_file = resolve_project_path(args.seed_file)
    teacher_path = resolve_project_path(args.teacher_model)
    opponent = "model:" + str(resolve_project_path(args.base_model))

    seeds = [int(line.strip()) for line in seed_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not seeds:
        raise RuntimeError(f"empty hard seed file: {seed_file}")

    teacher = PPO.load(str(teacher_path), device=args.device)
    observations, actions, action_masks, object_types, seed_rows, episode_indices = [], [], [], [], [], []
    kept_episodes, skipped_episodes = [], []
    action_counts = Counter()

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        env = create_training_env(opponent=opponent, reward_mode=args.reward_mode)
        env.game.configs["seed"] = seed

        episode_obs, episode_actions, episode_masks, episode_types = [], [], [], []
        obs = env.reset()
        done = False
        while not done:
            unit, city_tile, team, _is_new_turn = env.last_observation_object
            mask = env.learning_agent.get_action_mask(env.game, unit=unit, city_tile=city_tile, team=team)
            action_code = masked_model_action_code(teacher, obs, mask, deterministic=args.deterministic)
            if action_code is None or not (0 <= action_code < len(mask)) or not bool(mask[action_code]):
                step_action = legal_fallback_action(mask, preferred=0)
            else:
                episode_obs.append(np.asarray(obs, dtype=np.float32))
                episode_actions.append(int(action_code))
                episode_masks.append(np.asarray(mask, dtype=bool))
                episode_types.append(1 if city_tile is not None else 0)
                action_counts[int(action_code)] += 1
                step_action = int(action_code)
            obs, _reward, done, _info = env.step(step_action)

        stats = final_stats(env.game, env.learning_agent.team)
        score = terminal_score(stats)
        city_diff = stats["own_city_tiles"] - stats["opp_city_tiles"]
        keep = score > 0 or (score == 0 and city_diff >= args.min_tie_city_diff)
        row = {"seed": seed, "score": score, "city_diff": city_diff, "samples": len(episode_actions), "kept": keep}
        if keep:
            episode_idx = len(kept_episodes)
            observations.extend(episode_obs)
            actions.extend(episode_actions)
            action_masks.extend(episode_masks)
            object_types.extend(episode_types)
            seed_rows.extend([seed] * len(episode_actions))
            episode_indices.extend([episode_idx] * len(episode_actions))
            kept_episodes.append(row)
        else:
            skipped_episodes.append(row)
        print(f"[teacher-replay] seed={seed} keep={keep} score={score:.2f} kept_samples={len(actions)}", flush=True)
        if args.max_samples and len(actions) >= args.max_samples:
            break

    if not actions:
        raise RuntimeError("no teacher replay samples collected")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        action_masks=np.asarray(action_masks, dtype=bool),
        object_types=np.asarray(object_types, dtype=np.int8),
        seeds=np.asarray(seed_rows, dtype=np.int64),
        episode_indices=np.asarray(episode_indices, dtype=np.int64),
    )
    write_json(
        report,
        {
            "dataset": str(output),
            "teacher_model": str(teacher_path),
            "base_model": str(resolve_project_path(args.base_model)),
            "seed_file": str(seed_file),
            "input_seed_count": len(seeds),
            "kept_episode_count": len(kept_episodes),
            "skipped_episode_count": len(skipped_episodes),
            "samples": len(actions),
            "action_counts": dict(sorted(action_counts.items())),
            "kept_episodes": kept_episodes,
            "skipped_episodes": skipped_episodes,
            "deterministic": args.deterministic,
            "reward_mode": args.reward_mode,
        },
    )
    print(f"[teacher-replay] wrote {output}", flush=True)
    print(f"[teacher-replay] wrote {report}", flush=True)


if __name__ == "__main__":
    main()
