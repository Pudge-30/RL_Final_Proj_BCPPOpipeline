# Imitation + PPO Fine-Tuning Pipeline

This directory contains an isolated side-channel pipeline. It does not modify
`train_hparam_optimization.py` or write to the active optimization output
directories by default.

## 1. Collect Multi-Expert Data

```bash
python3 -m imitation_pipeline.collect_imitation_dataset \
  --experts \
    model:models/long_horizon_vs_base.zip:0.5 \
    model:models/long_horizon_vs_heuristic.zip:0.3 \
    model:models_optimization/long_horizon_vs_heuristic_long15m_balanced.zip:0.2 \
  --episodes 200 \
  --opponent heuristic \
  --reward-mode competitive \
  --output datasets/imitation/multi_expert_dataset.npz \
  --report datasets/imitation/multi_expert_dataset.report.json
```

Expert specs use `model:path[:weight]` or `heuristic[:weight]`. By default, one
expert is sampled per episode so each trajectory has a consistent policy.

## 2. Behavior Clone

```bash
python3 -m imitation_pipeline.pretrain_imitation \
  --dataset datasets/imitation/multi_expert_dataset.npz \
  --output-model models_imitation/bc_multi_expert.zip \
  --epochs 20 \
  --bc-batch-size 2048 \
  --device cpu \
  --restore-best
```

The saved model is a regular Stable-Baselines3 PPO zip and can be loaded with
`PPO.load(...)`.

## 3. PPO Fine-Tune

```bash
python3 -m imitation_pipeline.finetune_from_bc \
  --pretrained-model models_imitation/bc_multi_expert.zip \
  --run-name bc_multi_expert_finetune \
  --opponent heuristic,model:models/base_model.zip \
  --reward-mode competitive \
  --schedule 2000000:0.0001 2000000:0.00005 \
  --output-dir models_imitation/finetuned \
  --tensorboard-dir lux_tensorboard/imitation_finetune \
  --device cpu
```

## 4. Evaluate

```bash
python3 -m imitation_pipeline.evaluate_imitation_models \
  --candidates bc_multi_expert_finetune=models_imitation/finetuned/bc_multi_expert_finetune.zip \
  --opponents base_model heuristic \
  --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
```

Reports are written under `agent_eval_reports/imitation_finetune/`.
