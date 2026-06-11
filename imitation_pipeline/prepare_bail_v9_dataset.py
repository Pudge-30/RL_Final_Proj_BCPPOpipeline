from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from imitation_pipeline.common import resolve_project_path


def counts(values: np.ndarray) -> dict[str, int]:
    counter = Counter(str(item) for item in values.tolist())
    return dict(sorted(counter.items()))


def episode_table(episode_indices: np.ndarray, winners: np.ndarray, scores: np.ndarray, turns: np.ndarray):
    episodes = np.unique(episode_indices)
    rows = []
    for episode in episodes:
        indices = np.flatnonzero(episode_indices == episode)
        rows.append(
            {
                "episode": int(episode),
                "samples": int(len(indices)),
                "winner": int(winners[indices[0]]),
                "score": float(scores[indices[0]]),
                "first_turn": int(turns[indices].min()) if len(turns) else 0,
                "last_turn": int(turns[indices].max()) if len(turns) else 0,
            }
        )
    return rows


def choose_episodes(rows: list[dict[str, object]], mode: str, score_quantile: float) -> tuple[set[int], float]:
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float32)
    threshold = float(np.quantile(scores, score_quantile)) if len(scores) else 0.0
    selected = set()
    for row in rows:
        episode = int(row["episode"])
        winner = int(row["winner"])
        score = float(row["score"])
        if mode == "wins_only":
            keep = winner == 1
        elif mode == "top_score":
            keep = score >= threshold
        elif mode == "win_or_top_score":
            keep = winner == 1 or score >= threshold
        else:
            raise ValueError(f"Unsupported keep mode: {mode}")
        if keep:
            selected.add(episode)
    return selected, threshold


def compute_v9_returns(
    episode_indices: np.ndarray,
    turn_numbers: np.ndarray,
    winners: np.ndarray,
    scores: np.ndarray,
    dense_returns: np.ndarray,
    gamma: float,
    win_bonus: float,
    loss_penalty: float,
    tie_bonus: float,
    score_coef: float,
    score_scale: float,
    score_clip: float,
    dense_coef: float,
) -> np.ndarray:
    final_turn_by_episode = {}
    for episode in np.unique(episode_indices):
        episode_mask = episode_indices == episode
        final_turn_by_episode[int(episode)] = int(turn_numbers[episode_mask].max()) if len(turn_numbers) else 0

    final_turns = np.asarray([final_turn_by_episode[int(ep)] for ep in episode_indices], dtype=np.float32)
    remaining_turns = np.maximum(final_turns - turn_numbers.astype(np.float32), 0.0)
    terminal = np.where(winners == 1, win_bonus, np.where(winners == 0, -loss_penalty, tie_bonus)).astype(np.float32)
    score_term = np.clip(scores.astype(np.float32) / float(score_scale), -score_clip, score_clip) * float(score_coef)
    discounted_terminal = (terminal + score_term) * np.power(float(gamma), remaining_turns)
    return (discounted_terminal + dense_coef * dense_returns.astype(np.float32)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare V9 base-specialized BAIL dataset with episode filtering and binary returns.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--keep-mode", choices=["wins_only", "top_score", "win_or_top_score"], default="win_or_top_score")
    parser.add_argument("--score-quantile", type=float, default=0.60, help="0.60 keeps roughly the top 40%% score episodes for score-based modes.")
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--win-bonus", type=float, default=12.0)
    parser.add_argument("--loss-penalty", type=float, default=12.0)
    parser.add_argument("--tie-bonus", type=float, default=0.0)
    parser.add_argument("--score-coef", type=float, default=0.4)
    parser.add_argument("--score-scale", type=float, default=1000.0)
    parser.add_argument("--score-clip", type=float, default=8.0)
    parser.add_argument("--dense-coef", type=float, default=0.0)
    args = parser.parse_args()

    input_path = resolve_project_path(args.input)
    output_path = resolve_project_path(args.output)
    report_path = resolve_project_path(args.report)
    data = np.load(input_path, allow_pickle=True)

    required = ["actions", "episode_indices", "turn_numbers", "terminal_winners", "terminal_scores", "returns"]
    missing = [key for key in required if key not in data.files]
    if missing:
        raise ValueError(f"Dataset is missing required keys: {missing}")

    total = len(data["actions"])
    episode_indices = data["episode_indices"].astype(np.int64)
    turn_numbers = data["turn_numbers"].astype(np.int64)
    winners = data["terminal_winners"].astype(np.int8)
    scores = data["terminal_scores"].astype(np.float32)
    dense_returns = data["returns"].astype(np.float32)

    rows = episode_table(episode_indices, winners, scores, turn_numbers)
    selected_episodes, threshold = choose_episodes(rows, args.keep_mode, args.score_quantile)
    sample_mask = np.asarray([int(ep) in selected_episodes for ep in episode_indices], dtype=bool)
    selected_indices = np.flatnonzero(sample_mask)
    if len(selected_indices) == 0:
        raise RuntimeError("Episode-level filtering produced an empty dataset.")

    v9_returns = compute_v9_returns(
        episode_indices=episode_indices,
        turn_numbers=turn_numbers,
        winners=winners,
        scores=scores,
        dense_returns=dense_returns,
        gamma=args.gamma,
        win_bonus=args.win_bonus,
        loss_penalty=args.loss_penalty,
        tie_bonus=args.tie_bonus,
        score_coef=args.score_coef,
        score_scale=args.score_scale,
        score_clip=args.score_clip,
        dense_coef=args.dense_coef,
    )

    payload = {}
    for key in data.files:
        arr = data[key]
        if getattr(arr, "shape", None) is not None and len(arr.shape) > 0 and arr.shape[0] == total:
            payload[key] = arr[selected_indices]
        else:
            payload[key] = arr
    payload["dense_returns"] = dense_returns[selected_indices]
    payload["v9_returns"] = v9_returns[selected_indices]
    payload["returns"] = v9_returns[selected_indices]
    payload["v9_episode_selected_indices"] = selected_indices.astype(np.int64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)

    selected_rows = [row for row in rows if int(row["episode"]) in selected_episodes]
    selected_returns = v9_returns[selected_indices]
    report = {
        "input": str(input_path),
        "output": str(output_path),
        "raw_samples": int(total),
        "selected_samples": int(len(selected_indices)),
        "raw_episodes": int(len(rows)),
        "selected_episodes": int(len(selected_rows)),
        "keep_mode": args.keep_mode,
        "score_quantile": args.score_quantile,
        "score_threshold": threshold,
        "return_mean": float(selected_returns.mean()),
        "return_std": float(selected_returns.std()),
        "return_min": float(selected_returns.min()),
        "return_max": float(selected_returns.max()),
        "winner_counts": counts(winners[selected_indices]),
        "expert_counts": counts(payload["expert_ids"]) if "expert_ids" in payload else {},
        "opponent_counts": counts(payload["opponent_ids"]) if "opponent_ids" in payload else {},
        "args": vars(args),
        "selected_episode_examples": selected_rows[:20],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[v9-prepare] wrote {output_path} samples={len(selected_indices)} episodes={len(selected_rows)}", flush=True)
    print(f"[v9-prepare] wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
