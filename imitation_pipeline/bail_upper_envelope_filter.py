from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imitation_pipeline.common import PROJECT_DIR, resolve_project_path


class UpperEnvelopeValueNet(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(last_dim, hidden_size))
            layers.append(nn.ReLU())
            last_dim = hidden_size
        layers.append(nn.Linear(last_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations).squeeze(-1)


def penalty_loss(predicted: torch.Tensor, target: torch.Tensor, penalty: float) -> torch.Tensor:
    diff = predicted - target
    weights = torch.where(diff >= 0, torch.ones_like(diff), torch.full_like(diff, penalty))
    return (weights * diff.square()).mean()


def parse_hidden_sizes(raw: str) -> list[int]:
    return [int(item) for item in raw.split(",") if item.strip()]


def counts(values: np.ndarray) -> dict[str, int]:
    counter = Counter(str(item) for item in values.tolist())
    return dict(sorted(counter.items()))


def action_counts(actions: np.ndarray) -> dict[str, int]:
    counter = Counter(int(item) for item in actions.tolist())
    return {str(key): int(value) for key, value in sorted(counter.items())}


def object_counts(object_types: np.ndarray) -> dict[str, int]:
    labels = np.where(object_types.astype(int) == 1, "city_tile", "unit")
    return counts(labels)


def train_value_model(args: argparse.Namespace, observations: np.ndarray, returns: np.ndarray):
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    total = len(returns)
    sample_count = min(total, args.value_train_samples) if args.value_train_samples > 0 else total
    fit_indices = rng.choice(total, size=sample_count, replace=False) if sample_count < total else np.arange(total)
    rng.shuffle(fit_indices)
    split_at = int(len(fit_indices) * (1.0 - args.validation_fraction))
    train_indices = fit_indices[:split_at]
    val_indices = fit_indices[split_at:] if split_at < len(fit_indices) else fit_indices[:0]

    return_mean = float(returns[fit_indices].mean())
    return_std = float(returns[fit_indices].std())
    if return_std < 1e-6:
        return_std = 1.0
    normalized_returns = (returns - return_mean) / return_std

    model = UpperEnvelopeValueNet(observations.shape[1], parse_hidden_sizes(args.hidden_sizes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_state = None
    best_val = float("inf")
    patience_left = args.early_stop_patience
    history = []

    train_targets_np = normalized_returns[train_indices].astype(np.float32)
    val_targets_np = normalized_returns[val_indices].astype(np.float32) if len(val_indices) else train_targets_np[:0]

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_indices)
        model.train()
        total_loss = 0.0
        total_seen = 0
        for start in range(0, len(train_indices), args.batch_size):
            batch_indices = train_indices[start : start + args.batch_size]
            obs_batch = torch.as_tensor(observations[batch_indices], dtype=torch.float32, device=device)
            target_batch = torch.as_tensor(normalized_returns[batch_indices], dtype=torch.float32, device=device)
            predicted = model(obs_batch)
            loss = penalty_loss(predicted, target_batch, args.penalty)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            batch_size = len(batch_indices)
            total_loss += loss.item() * batch_size
            total_seen += batch_size

        model.eval()
        val_loss = 0.0
        val_seen = 0
        eval_indices = val_indices if len(val_indices) else train_indices[: min(len(train_indices), args.batch_size * 8)]
        eval_targets = val_targets_np if len(val_indices) else normalized_returns[eval_indices].astype(np.float32)
        with torch.no_grad():
            for offset, start in enumerate(range(0, len(eval_indices), args.eval_batch_size)):
                batch_indices = eval_indices[start : start + args.eval_batch_size]
                obs_batch = torch.as_tensor(observations[batch_indices], dtype=torch.float32, device=device)
                target_np = eval_targets[start : start + len(batch_indices)]
                target_batch = torch.as_tensor(target_np, dtype=torch.float32, device=device)
                loss = penalty_loss(model(obs_batch), target_batch, args.penalty)
                val_loss += loss.item() * len(batch_indices)
                val_seen += len(batch_indices)

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_seen, 1),
            "validation_loss": val_loss / max(val_seen, 1),
            "train_samples": int(len(train_indices)),
            "validation_samples": int(len(val_indices)),
        }
        history.append(row)
        print(
            "[bail-value] epoch={epoch}/{epochs} train_loss={train_loss:.5f} val_loss={validation_loss:.5f}".format(
                epochs=args.epochs,
                **row,
            ),
            flush=True,
        )

        if row["validation_loss"] < best_val:
            best_val = row["validation_loss"]
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
            patience_left = args.early_stop_patience
        elif args.early_stop_patience > 0:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[bail-value] early stopping at epoch {epoch}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    value_model_path = resolve_project_path(args.value_model)
    value_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": observations.shape[1],
            "hidden_sizes": parse_hidden_sizes(args.hidden_sizes),
            "return_mean": return_mean,
            "return_std": return_std,
            "penalty": args.penalty,
            "history": history,
        },
        value_model_path,
    )
    print(f"[bail-value] saved value model: {value_model_path}", flush=True)
    return model, normalized_returns.astype(np.float32), return_mean, return_std, history, value_model_path


def predict_values(model: nn.Module, observations: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    predictions = np.empty(len(observations), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            end = min(start + batch_size, len(observations))
            obs_batch = torch.as_tensor(observations[start:end], dtype=torch.float32, device=device)
            predictions[start:end] = model(obs_batch).detach().cpu().numpy().astype(np.float32)
            if start and start % max(batch_size * 20, 1) == 0:
                print(f"[bail-value] predicted {start}/{len(observations)} values", flush=True)
    return predictions


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.asarray([], dtype=np.int64)
    if k >= len(scores):
        return np.arange(len(scores), dtype=np.int64)
    selected = np.argpartition(scores, -k)[-k:]
    return selected[np.argsort(scores[selected])[::-1]]


def select_fraction(
    scores: np.ndarray,
    fraction: float,
    stratify: str,
    actions: np.ndarray,
    object_types: np.ndarray,
) -> np.ndarray:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("--top-fractions values must be in (0, 1].")

    if stratify == "none":
        k = max(1, int(math.ceil(len(scores) * fraction)))
        return np.sort(top_k_indices(scores, k))

    if stratify != "object_action":
        raise ValueError(f"Unsupported stratify mode: {stratify}")

    selected_parts = []
    buckets = object_types.astype(np.int64) * 100 + actions.astype(np.int64)
    for bucket in np.unique(buckets):
        bucket_indices = np.flatnonzero(buckets == bucket)
        k = max(1, int(math.ceil(len(bucket_indices) * fraction)))
        local = top_k_indices(scores[bucket_indices], k)
        selected_parts.append(bucket_indices[local])
    return np.sort(np.concatenate(selected_parts).astype(np.int64))


def write_selected_dataset(
    data,
    output_path: Path,
    selected: np.ndarray,
    scores: np.ndarray,
    predicted_values: np.ndarray,
) -> None:
    payload = {}
    total = len(data["actions"])
    for key in data.files:
        arr = data[key]
        if getattr(arr, "shape", None) is not None and len(arr.shape) > 0 and arr.shape[0] == total:
            payload[key] = arr[selected]
        else:
            payload[key] = arr
    payload["bail_scores"] = scores[selected].astype(np.float32)
    payload["bail_predicted_values"] = predicted_values[selected].astype(np.float32)
    payload["bail_selected_indices"] = selected.astype(np.int64)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BAIL upper-envelope value model and filter imitation samples.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--value-model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--top-fractions", nargs="+", type=float, default=[0.25, 0.35])
    parser.add_argument("--fraction-names", nargs="*", default=[])
    parser.add_argument("--returns-key", default="returns")
    parser.add_argument("--hidden-sizes", default="256,256")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=32768)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--penalty", type=float, default=1000.0)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--value-train-samples", type=int, default=1_500_000)
    parser.add_argument("--stratify", choices=["none", "object_action"], default="object_action")
    parser.add_argument("--seed", type=int, default=8100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dataset_path = resolve_project_path(args.dataset)
    report_path = resolve_project_path(args.report)
    output_prefix = resolve_project_path(args.output_prefix)
    data = np.load(dataset_path, allow_pickle=True)
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.int64)
    object_types = data["object_types"].astype(np.int64) if "object_types" in data.files else np.zeros(len(actions), dtype=np.int64)
    returns = data[args.returns_key].astype(np.float32)

    if len(observations) != len(actions) or len(actions) != len(returns):
        raise ValueError("Dataset observations/actions/returns length mismatch.")

    model, normalized_returns, return_mean, return_std, history, value_model_path = train_value_model(args, observations, returns)
    predicted_values = predict_values(model, observations, torch.device(args.device), args.eval_batch_size)
    scores = normalized_returns - predicted_values

    if args.fraction_names and len(args.fraction_names) != len(args.top_fractions):
        raise ValueError("--fraction-names length must match --top-fractions.")

    selected_reports = []
    for index, fraction in enumerate(args.top_fractions):
        name = args.fraction_names[index] if args.fraction_names else f"top{int(round(fraction * 100))}"
        selected = select_fraction(scores, fraction, args.stratify, actions, object_types)
        output_path = output_prefix.with_name(f"{output_prefix.name}_{name}.npz")
        write_selected_dataset(data, output_path, selected, scores, predicted_values)
        selected_returns = returns[selected]
        selected_report = {
            "name": name,
            "fraction": fraction,
            "output": str(output_path),
            "samples": int(len(selected)),
            "score_mean": float(scores[selected].mean()),
            "score_min": float(scores[selected].min()),
            "score_max": float(scores[selected].max()),
            "return_mean": float(selected_returns.mean()),
            "return_std": float(selected_returns.std()),
            "return_min": float(selected_returns.min()),
            "return_max": float(selected_returns.max()),
            "action_counts": action_counts(actions[selected]),
            "object_counts": object_counts(object_types[selected]),
        }
        if "expert_ids" in data.files:
            selected_report["expert_counts"] = counts(data["expert_ids"][selected])
        if "opponent_ids" in data.files:
            selected_report["opponent_counts"] = counts(data["opponent_ids"][selected])
        selected_reports.append(selected_report)
        print(f"[bail-filter] wrote {output_path} samples={len(selected)}", flush=True)

    report = {
        "dataset": str(dataset_path),
        "raw_samples": int(len(actions)),
        "value_model": str(value_model_path),
        "return_mean": return_mean,
        "return_std": return_std,
        "raw_return_min": float(returns.min()),
        "raw_return_max": float(returns.max()),
        "raw_return_mean": float(returns.mean()),
        "raw_return_std": float(returns.std()),
        "raw_score_mean": float(scores.mean()),
        "raw_score_std": float(scores.std()),
        "raw_score_min": float(scores.min()),
        "raw_score_max": float(scores.max()),
        "raw_action_counts": action_counts(actions),
        "raw_object_counts": object_counts(object_types),
        "history": history,
        "selected": selected_reports,
        "args": vars(args),
    }
    if "expert_ids" in data.files:
        report["raw_expert_counts"] = counts(data["expert_ids"])
    if "opponent_ids" in data.files:
        report["raw_opponent_counts"] = counts(data["opponent_ids"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[bail-filter] saved report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
