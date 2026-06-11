from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from imitation_pipeline.common import (
    PROJECT_DIR,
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


def masked_model_action_code(model, obs, mask: np.ndarray, deterministic: bool) -> int | None:
    legal_actions = np.flatnonzero(mask)
    if len(legal_actions) == 0:
        return None

    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=model.device).reshape(1, -1)
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=model.device).reshape(1, -1)

    model.policy.eval()
    with torch.no_grad():
        distribution = model.policy.get_distribution(obs_tensor)
        logits = distribution.distribution.logits
        masked_logits = logits.masked_fill(~mask_tensor, -1e9)
        if deterministic:
            return int(torch.argmax(masked_logits, dim=1).item())
        return int(torch.distributions.Categorical(logits=masked_logits).sample().item())


def expert_action_code(expert, obs, mask, env, unit, city_tile, model_cache, deterministic: bool, device: str):
    if expert.kind == "model":
        model = load_expert_model(expert, model_cache, device)
        action_code = masked_model_action_code(model, obs, mask, deterministic)
        return action_code, "model_masked_predict"

    opponent_agent = env.match_controller.agents[1]
    actions = opponent_agent.process_turn(env.game, env.learning_agent.team)
    selected_action = select_matching_action(actions, unit, city_tile)
    action_code = action_to_code(selected_action, unit, city_tile)
    return action_code, "heuristic_match"


def collect_dataset(args: argparse.Namespace) -> None:
    output_path = resolve_project_path(args.output)
    report_path = resolve_project_path(args.report)
    experts = normalize_experts([parse_weighted_expert(raw) for raw in args.experts])
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    model_cache = {}

    observations = []
    actions = []
    action_masks = []
    object_types = []
    seeds = []
    episode_indices = []
    expert_ids = []
    expert_weights = []

    skipped_illegal = 0
    skipped_missing = 0
    fallback_steps = 0
    action_counts = Counter()
    object_counts = Counter()
    expert_sample_counts = Counter()
    expert_episode_counts = Counter()
    source_counts = Counter()
    samples_per_episode = []

    for episode_idx in range(args.episodes):
        episode_seed = args.seed + episode_idx
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        episode_expert = choose_expert(experts, rng)
        expert_episode_counts[episode_expert.name] += 1
        env = create_training_env(opponent=args.opponent, reward_mode=args.reward_mode)
        obs = env.reset()
        done = False
        episode_samples = 0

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
                args.deterministic,
                args.device,
            )
            source_counts[source] += 1

            should_record = action_code is not None and 0 <= action_code < len(mask) and bool(mask[action_code])
            if should_record:
                object_type = "city_tile" if city_tile is not None else "unit"
                observations.append(np.asarray(obs, dtype=np.float32))
                actions.append(int(action_code))
                action_masks.append(np.asarray(mask, dtype=bool))
                object_types.append(1 if city_tile is not None else 0)
                seeds.append(episode_seed)
                episode_indices.append(episode_idx)
                expert_ids.append(active_expert.name)
                expert_weights.append(active_expert.weight)
                action_counts[int(action_code)] += 1
                object_counts[object_type] += 1
                expert_sample_counts[active_expert.name] += 1
                episode_samples += 1
                step_action = int(action_code)
            else:
                if action_code is None:
                    skipped_missing += 1
                else:
                    skipped_illegal += 1
                fallback_steps += 1
                step_action = legal_fallback_action(mask, preferred=0)

            obs, _reward, done, _info = env.step(step_action)
            if args.max_samples and len(actions) >= args.max_samples:
                done = True

        samples_per_episode.append(episode_samples)
        print(
            f"[collect] episode={episode_idx + 1}/{args.episodes} "
            f"expert={episode_expert.name} samples={episode_samples} total={len(actions)}",
            flush=True,
        )
        if args.max_samples and len(actions) >= args.max_samples:
            break

    if not actions:
        raise RuntimeError("No valid imitation samples were collected.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        action_masks=np.asarray(action_masks, dtype=bool),
        object_types=np.asarray(object_types, dtype=np.int8),
        seeds=np.asarray(seeds, dtype=np.int64),
        episode_indices=np.asarray(episode_indices, dtype=np.int64),
        expert_ids=np.asarray(expert_ids),
        expert_weights=np.asarray(expert_weights, dtype=np.float32),
    )

    total_decisions = len(actions) + skipped_illegal + skipped_missing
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
        "action_counts": dict(sorted(action_counts.items())),
        "object_counts": dict(object_counts),
        "expert_sample_counts": dict(expert_sample_counts),
        "expert_episode_counts": dict(expert_episode_counts),
        "source_counts": dict(source_counts),
        "samples_per_episode": samples_per_episode,
        "experts": expert_metadata(experts),
        "policy_space": describe_policy_space(),
        "seed": args.seed,
        "opponent": args.opponent,
        "reward_mode": args.reward_mode,
        "deterministic": args.deterministic,
        "mix_per_decision": args.mix_per_decision,
        "numpy_rng_state": str(np_rng.bit_generator.state.get("state", "")),
    }
    write_json(report_path, report)
    print(f"[collect] saved dataset: {output_path}", flush=True)
    print(f"[collect] saved report: {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect weighted multi-expert imitation data without touching active training runs.")
    parser.add_argument(
        "--experts",
        nargs="+",
        required=True,
        help="Experts in 'model:path[:weight]' or 'heuristic[:weight]' format.",
    )
    parser.add_argument("--output", type=Path, default=Path("datasets/imitation/multi_expert_dataset.npz"))
    parser.add_argument("--report", type=Path, default=Path("datasets/imitation/multi_expert_dataset.report.json"))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--opponent", default="heuristic")
    parser.add_argument("--reward-mode", choices=["default", "competitive"], default="competitive")
    parser.add_argument("--seed", type=int, default=1000)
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
