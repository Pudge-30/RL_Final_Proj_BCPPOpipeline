from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from imitation_pipeline.collect_imitation_dataset import masked_model_action_code
from imitation_pipeline.common import (
    PROJECT_DIR,
    ExpertSpec,
    action_to_code,
    choose_expert,
    create_training_env,
    describe_policy_space,
    expert_metadata,
    legal_fallback_action,
    load_expert_model,
    normalize_experts,
    parse_weighted_expert,
    resolve_project_path,
    select_matching_action,
    write_json,
)
from lux_ppo_pipeline import HeuristicOpponentAgent


def opponent_spec(expert: ExpertSpec) -> str:
    if expert.kind == "heuristic":
        return "heuristic"
    return f"model:{expert.value}"


def expert_action_code(expert, obs, mask, env, unit, city_tile, model_cache, heuristic_cache, deterministic: bool, device: str):
    if expert.kind == "model":
        model = load_expert_model(expert, model_cache, device)
        action_code = masked_model_action_code(model, obs, mask, deterministic)
        return action_code, "model_masked_predict"

    agent = heuristic_cache.get("agent")
    if agent is None:
        agent = HeuristicOpponentAgent()
        heuristic_cache["agent"] = agent
    agent.set_team(env.learning_agent.team)
    agent.set_controller(env.match_controller)
    actions = agent.process_turn(env.game, env.learning_agent.team)
    selected_action = select_matching_action(actions, unit, city_tile)
    action_code = action_to_code(selected_action, unit, city_tile)
    return action_code, "heuristic_match"


def team_snapshot(game, team: int) -> dict[str, float]:
    if game is None:
        return {
            "research": 0.0,
            "units": 0.0,
            "city_tiles": 0.0,
            "city_fuel": 0.0,
            "city_light_upkeep": 0.0,
        }

    team_state = game.state["teamStates"][team]
    units = float(len(team_state["units"]))
    research = float(min(team_state["researchPoints"], 200.0))
    city_tiles = 0.0
    city_fuel = 0.0
    city_light_upkeep = 0.0
    for city in game.cities.values():
        if city.team != team:
            continue
        city_fuel += float(city.fuel)
        city_light_upkeep += float(city.get_light_upkeep())
        city_tiles += float(len(city.city_cells))
    return {
        "research": research,
        "units": units,
        "city_tiles": city_tiles,
        "city_fuel": city_fuel,
        "city_light_upkeep": city_light_upkeep,
    }


def terminal_score(own: dict[str, float], opponent: dict[str, float]) -> float:
    return (
        (own["city_tiles"] - opponent["city_tiles"]) * 1000.0
        + (own["units"] - opponent["units"])
        + (own["city_fuel"] - opponent["city_fuel"]) / 1000.0
        + (own["research"] - opponent["research"]) / 200.0
    )


def discounted_returns(step_rewards: Sequence[float], gamma: float, terminal_extra: float) -> list[float]:
    returns = [0.0] * len(step_rewards)
    running = float(terminal_extra)
    for index in range(len(step_rewards) - 1, -1, -1):
        running = float(step_rewards[index]) + gamma * running
        returns[index] = running
    return returns


def collect_dataset(args: argparse.Namespace) -> None:
    output_path = resolve_project_path(args.output)
    report_path = resolve_project_path(args.report)
    experts = normalize_experts([parse_weighted_expert(raw) for raw in args.experts])
    opponents = normalize_experts([parse_weighted_expert(raw) for raw in args.opponents])
    rng = random.Random(args.seed)
    model_cache = {}

    observations = []
    actions = []
    action_masks = []
    object_types = []
    seeds = []
    episode_indices = []
    turn_numbers = []
    expert_ids = []
    expert_weights = []
    opponent_ids = []
    immediate_rewards = []
    returns = []
    terminal_scores = []
    terminal_winners = []
    action_sources = []

    skipped_illegal = 0
    skipped_missing = 0
    fallback_steps = 0
    total_decisions = 0
    action_counts = Counter()
    object_counts = Counter()
    expert_sample_counts = Counter()
    expert_episode_counts = Counter()
    opponent_episode_counts = Counter()
    source_counts = Counter()
    samples_per_episode = []
    episode_reports = []

    stop_after_episode = False
    for episode_idx in range(args.episodes):
        episode_seed = args.seed + episode_idx
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        torch.manual_seed(episode_seed)

        episode_expert = choose_expert(experts, rng)
        episode_opponent = choose_expert(opponents, rng)
        expert_episode_counts[episode_expert.name] += 1
        opponent_episode_counts[episode_opponent.name] += 1

        env = create_training_env(opponent=opponent_spec(episode_opponent), reward_mode=args.reward_mode)
        obs = env.reset()
        done = False
        recording_enabled = not args.max_samples or len(actions) < args.max_samples
        heuristic_cache = {}
        episode_sample_indices = []
        episode_sample_step_indices = []
        episode_step_rewards = []

        while not done:
            unit, city_tile, team, _is_new_turn = env.last_observation_object
            mask = env.learning_agent.get_action_mask(env.game, unit=unit, city_tile=city_tile, team=team)
            active_expert = choose_expert(experts, rng) if args.mix_per_decision else episode_expert
            action_code, source = expert_action_code(
                active_expert,
                obs,
                mask,
                env,
                unit,
                city_tile,
                model_cache,
                heuristic_cache,
                args.deterministic,
                args.device,
            )
            source_counts[source] += 1
            total_decisions += 1

            action_is_legal = action_code is not None and 0 <= action_code < len(mask) and bool(mask[action_code])
            should_record = recording_enabled and action_is_legal
            if should_record:
                object_type = "city_tile" if city_tile is not None else "unit"
                sample_index = len(actions)
                observations.append(np.asarray(obs, dtype=np.float32))
                actions.append(int(action_code))
                action_masks.append(np.asarray(mask, dtype=bool))
                object_types.append(1 if city_tile is not None else 0)
                seeds.append(episode_seed)
                episode_indices.append(episode_idx)
                turn_numbers.append(int(getattr(env.game, "state", {}).get("turn", 0)))
                expert_ids.append(active_expert.name)
                expert_weights.append(active_expert.weight)
                opponent_ids.append(episode_opponent.name)
                immediate_rewards.append(0.0)
                returns.append(0.0)
                terminal_scores.append(0.0)
                terminal_winners.append(-1)
                action_sources.append(source)

                episode_sample_indices.append(sample_index)
                episode_sample_step_indices.append(len(episode_step_rewards))
                action_counts[int(action_code)] += 1
                object_counts[object_type] += 1
                expert_sample_counts[active_expert.name] += 1
                step_action = int(action_code)
                if args.max_samples and len(actions) >= args.max_samples:
                    recording_enabled = False
                    stop_after_episode = True
            else:
                if action_is_legal:
                    step_action = int(action_code)
                else:
                    if recording_enabled:
                        if action_code is None:
                            skipped_missing += 1
                        else:
                            skipped_illegal += 1
                    fallback_steps += 1
                    step_action = legal_fallback_action(mask, preferred=0)

            obs, reward, done, _info = env.step(step_action)
            episode_step_rewards.append(float(reward))
            if should_record:
                immediate_rewards[episode_sample_indices[-1]] = float(reward)

        own = team_snapshot(env.game, env.learning_agent.team)
        enemy_team = (env.learning_agent.team + 1) % 2
        enemy = team_snapshot(env.game, enemy_team)
        score = terminal_score(own, enemy)
        winner = 1 if score > 0 else 0 if score < 0 else -1
        terminal_extra = (
            args.win_bonus if winner == 1 else -args.win_bonus if winner == 0 else 0.0
        ) + args.terminal_city_diff_coef * (own["city_tiles"] - enemy["city_tiles"])
        episode_returns = discounted_returns(episode_step_rewards, args.gamma, terminal_extra)

        for sample_index, step_index in zip(episode_sample_indices, episode_sample_step_indices):
            returns[sample_index] = episode_returns[step_index]
            terminal_scores[sample_index] = score
            terminal_winners[sample_index] = winner

        episode_samples = len(episode_sample_indices)
        samples_per_episode.append(episode_samples)
        episode_reports.append(
            {
                "episode_index": episode_idx,
                "seed": episode_seed,
                "expert": episode_expert.name,
                "opponent": episode_opponent.name,
                "samples": episode_samples,
                "steps": len(episode_step_rewards),
                "winner": winner,
                "terminal_score": score,
                "own_city_tiles": own["city_tiles"],
                "opponent_city_tiles": enemy["city_tiles"],
            }
        )
        print(
            f"[collect-bail] episode={episode_idx + 1}/{args.episodes} "
            f"expert={episode_expert.name} opponent={episode_opponent.name} "
            f"samples={episode_samples} total={len(actions)} winner={winner} score={score:.2f}",
            flush=True,
        )
        if stop_after_episode:
            break

    if not actions:
        raise RuntimeError("No valid BAIL imitation samples were collected.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        action_masks=np.asarray(action_masks, dtype=bool),
        object_types=np.asarray(object_types, dtype=np.int8),
        seeds=np.asarray(seeds, dtype=np.int64),
        episode_indices=np.asarray(episode_indices, dtype=np.int64),
        turn_numbers=np.asarray(turn_numbers, dtype=np.int16),
        expert_ids=np.asarray(expert_ids),
        expert_weights=np.asarray(expert_weights, dtype=np.float32),
        opponent_ids=np.asarray(opponent_ids),
        immediate_rewards=np.asarray(immediate_rewards, dtype=np.float32),
        returns=np.asarray(returns, dtype=np.float32),
        terminal_scores=np.asarray(terminal_scores, dtype=np.float32),
        terminal_winners=np.asarray(terminal_winners, dtype=np.int8),
        action_sources=np.asarray(action_sources),
    )

    return_values = np.asarray(returns, dtype=np.float32)
    report = {
        "dataset": str(output_path),
        "episodes_requested": args.episodes,
        "episodes_completed": len(samples_per_episode),
        "samples": len(actions),
        "max_samples": args.max_samples,
        "total_decisions": total_decisions,
        "skipped_illegal": skipped_illegal,
        "skipped_missing": skipped_missing,
        "fallback_steps": fallback_steps,
        "illegal_or_missing_rate": (skipped_illegal + skipped_missing) / total_decisions if total_decisions else 0.0,
        "return_mean": float(return_values.mean()),
        "return_std": float(return_values.std()),
        "return_min": float(return_values.min()),
        "return_max": float(return_values.max()),
        "action_counts": dict(sorted(action_counts.items())),
        "object_counts": dict(object_counts),
        "expert_sample_counts": dict(expert_sample_counts),
        "expert_episode_counts": dict(expert_episode_counts),
        "opponent_episode_counts": dict(opponent_episode_counts),
        "source_counts": dict(source_counts),
        "samples_per_episode": samples_per_episode,
        "episode_reports_tail": episode_reports[-50:],
        "experts": expert_metadata(experts),
        "opponents": expert_metadata(opponents),
        "policy_space": describe_policy_space(),
        "seed": args.seed,
        "gamma": args.gamma,
        "win_bonus": args.win_bonus,
        "terminal_city_diff_coef": args.terminal_city_diff_coef,
        "reward_mode": args.reward_mode,
        "deterministic": args.deterministic,
        "mix_per_decision": args.mix_per_decision,
    }
    write_json(report_path, report)
    print(f"[collect-bail] saved dataset: {output_path}", flush=True)
    print(f"[collect-bail] saved report: {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect V8 BAIL-style trajectories with Monte Carlo returns.")
    parser.add_argument("--experts", nargs="+", required=True)
    parser.add_argument("--opponents", nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("datasets/imitation/bail_v8_raw.npz"))
    parser.add_argument("--report", type=Path, default=Path("datasets/imitation/bail_v8_raw.report.json"))
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--reward-mode", choices=["default", "competitive"], default="competitive")
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--win-bonus", type=float, default=5.0)
    parser.add_argument("--terminal-city-diff-coef", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--mix-per-decision", action="store_true")
    args = parser.parse_args()

    if args.max_samples < 0:
        raise ValueError("--max-samples must be non-negative")
    PROJECT_DIR.joinpath("datasets", "imitation").mkdir(parents=True, exist_ok=True)
    collect_dataset(args)


if __name__ == "__main__":
    main()
