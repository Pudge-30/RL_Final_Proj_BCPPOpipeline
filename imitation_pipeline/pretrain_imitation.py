from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

from imitation_pipeline.common import create_training_env, describe_policy_space, make_empty_ppo, resolve_project_path, write_json


def load_dataset(dataset_path: Path):
    data = np.load(dataset_path, allow_pickle=True)
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.int64)
    masks = data["action_masks"].astype(bool) if "action_masks" in data.files else None
    if len(observations) != len(actions):
        raise ValueError("Dataset observations/actions length mismatch.")
    return observations, actions, masks, data.files


def masked_cross_entropy(logits: torch.Tensor, actions: torch.Tensor, masks: torch.Tensor | None) -> torch.Tensor:
    if masks is not None:
        logits = logits.masked_fill(~masks, -1e9)
    return F.cross_entropy(logits, actions)


def evaluate_accuracy(model: PPO, observations: torch.Tensor, actions: torch.Tensor, masks: torch.Tensor | None, batch_size: int):
    correct = 0
    total = 0
    total_loss = 0.0
    model.policy.eval()
    with torch.no_grad():
        for start in range(0, len(actions), batch_size):
            end = start + batch_size
            obs_batch = observations[start:end]
            action_batch = actions[start:end]
            mask_batch = masks[start:end] if masks is not None else None
            distribution = model.policy.get_distribution(obs_batch)
            logits = distribution.distribution.logits
            loss = masked_cross_entropy(logits, action_batch, mask_batch)
            if mask_batch is not None:
                logits = logits.masked_fill(~mask_batch, -1e9)
            predictions = torch.argmax(logits, dim=1)
            correct += int((predictions == action_batch).sum().item())
            total += len(action_batch)
            total_loss += loss.item() * len(action_batch)
    model.policy.train()
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


def train_behavior_clone(args: argparse.Namespace) -> None:
    dataset_path = resolve_project_path(args.dataset)
    output_model = resolve_project_path(args.output_model)
    report_path = resolve_project_path(args.report)
    tensorboard_dir = resolve_project_path(args.tensorboard_dir) if args.tensorboard_dir else None

    observations_np, actions_np, masks_np, dataset_keys = load_dataset(dataset_path)
    rng = np.random.default_rng(args.seed)
    indices = np.arange(len(actions_np))
    rng.shuffle(indices)
    split_at = int(len(indices) * (1.0 - args.validation_fraction))
    train_indices = indices[:split_at]
    val_indices = indices[split_at:] if split_at < len(indices) else indices[:0]

    env = create_training_env(opponent=args.opponent, reward_mode=args.reward_mode)
    if args.init_model:
        model = PPO.load(str(resolve_project_path(args.init_model)), env=env, tensorboard_log=str(tensorboard_dir) if tensorboard_dir else None, device=args.device)
    else:
        model = make_empty_ppo(env, args, tensorboard_log=tensorboard_dir)

    device = model.device
    observations = torch.as_tensor(observations_np, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions_np, dtype=torch.long, device=device)
    masks = torch.as_tensor(masks_np, dtype=torch.bool, device=device) if masks_np is not None else None
    train_indices_t = torch.as_tensor(train_indices, dtype=torch.long, device=device)
    val_indices_t = torch.as_tensor(val_indices, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.bc_learning_rate, weight_decay=args.weight_decay)

    history = []
    best_val_loss = float("inf")
    best_state = None
    patience_left = args.early_stop_patience

    for epoch in range(args.epochs):
        epoch_indices = train_indices.copy()
        rng.shuffle(epoch_indices)
        total_loss = 0.0
        total_seen = 0
        model.policy.train()

        for start in range(0, len(epoch_indices), args.bc_batch_size):
            batch_indices_np = epoch_indices[start : start + args.bc_batch_size]
            batch_indices = torch.as_tensor(batch_indices_np, dtype=torch.long, device=device)
            distribution = model.policy.get_distribution(observations[batch_indices])
            logits = distribution.distribution.logits
            mask_batch = masks[batch_indices] if masks is not None else None
            loss = masked_cross_entropy(logits, actions[batch_indices], mask_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), args.max_grad_norm)
            optimizer.step()

            batch_size = len(batch_indices_np)
            total_loss += loss.item() * batch_size
            total_seen += batch_size

        train_metrics = evaluate_accuracy(
            model,
            observations[train_indices_t],
            actions[train_indices_t],
            masks[train_indices_t] if masks is not None else None,
            args.eval_batch_size,
        )
        val_metrics = (
            evaluate_accuracy(
                model,
                observations[val_indices_t],
                actions[val_indices_t],
                masks[val_indices_t] if masks is not None else None,
                args.eval_batch_size,
            )
            if len(val_indices)
            else {"loss": train_metrics["loss"], "accuracy": train_metrics["accuracy"]}
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(total_seen, 1),
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
        }
        history.append(row)
        print(
            "[bc] epoch={epoch}/{epochs} train_loss={train_loss:.4f} "
            "train_acc={train_accuracy:.3f} val_loss={validation_loss:.4f} val_acc={validation_accuracy:.3f}".format(
                epochs=args.epochs,
                **row,
            ),
            flush=True,
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.policy.state_dict().items()}
            patience_left = args.early_stop_patience
        elif args.early_stop_patience > 0:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[bc] early stopping at epoch {epoch + 1}", flush=True)
                break

    if args.restore_best and best_state is not None:
        model.policy.load_state_dict(best_state)

    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model))
    report = {
        "dataset": str(dataset_path),
        "output_model": str(output_model),
        "samples": int(len(actions_np)),
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(val_indices)),
        "dataset_keys": list(dataset_keys),
        "history": history,
        "policy_space": describe_policy_space(),
        "args": vars(args),
    }
    write_json(report_path, report)
    print(f"[bc] saved model: {output_model}", flush=True)
    print(f"[bc] saved report: {report_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavior clone a PPO policy from multi-expert imitation data.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/imitation/multi_expert_dataset.npz"))
    parser.add_argument("--output-model", type=Path, default=Path("models_imitation/bc_multi_expert.zip"))
    parser.add_argument("--report", type=Path, default=Path("models_imitation/bc_multi_expert.report.json"))
    parser.add_argument("--init-model", type=Path, default=None)
    parser.add_argument("--opponent", default="heuristic")
    parser.add_argument("--reward-mode", choices=["default", "competitive"], default="competitive")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--bc-batch-size", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--bc-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--restore-best", action="store_true")
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tensorboard-dir", type=Path, default=Path("lux_tensorboard/imitation_bc"))
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--n-steps", type=int, default=8192)
    parser.add_argument("--ppo-batch-size", type=int, default=2048)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.98)
    parser.add_argument("--clip-range", type=float, default=0.15)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    args = parser.parse_args()

    train_behavior_clone(args)


if __name__ == "__main__":
    main()
