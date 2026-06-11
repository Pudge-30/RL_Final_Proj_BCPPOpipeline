# BC+PPO v2 100-Seed 训练与评估报告

## 1. 实验目标

本轮 v2 实验目标是在 v1 的基础上进一步强化对 `base_model` 的适应能力，并修复 v1 数据采集中 model expert 未使用 legal action mask 导致大量 illegal/skipped action 的问题。核心思路是：

- 使用更偏向 `base_model` 对抗能力的专家池采集 BC 数据。
- 用 masked legal action 采样生成更干净的 imitation dataset。
- 从 BC policy warm start，通过分阶段 PPO 微调，逐步加入 `base_model`、`heuristic`、历史 checkpoint 和强专家模型作为 opponent curriculum。
- 使用 100 个 seed，对每个 checkpoint 分别评估 `base_model` 与 `heuristic`，正反手各一局。

评估目录为：

`agent_eval_reports/bc_ppo_eval_v2_100seeds/all_checkpoints/`

模型目录为：

`models_imitation/finetuned_v2/`

## 2. BC 专家数据

BC 数据集为：

`datasets/imitation/base_oriented_weighted_seed1000.npz`

对应报告：

`datasets/imitation/base_oriented_weighted_seed1000.report.json`

采集设置：

| 项目 | 数值 |
|---|---:|
| seed | 1000 |
| opponent | `model:models/base_model.zip` |
| reward mode | `competitive` |
| 有效样本数 | 4,192,859 |
| 总决策数 | 4,192,859 |
| skipped illegal | 0 |
| action 采样方式 | `model_masked_predict` |

v2 的专家池更偏向 `base_model` 方向，同时保留 heuristic 相关专家以避免过拟合单一对手。

| 专家 | 类型 | 权重 | 有效样本数 | episode 数 | 作用 |
|---|---:|---:|---:|---:|---|
| `models/long_horizon_vs_base.zip` | model | 0.35 | 2,006,842 | 1,053 | 主力 base 对抗专家 |
| `models/long_horizon_vs_heuristic.zip` | model | 0.25 | 1,163,253 | 721 | 保留 heuristic 对抗能力 |
| `models_optimization/long_horizon_vs_base_gamma9993_slow.zip` | model | 0.20 | 316,330 | 609 | 补充高 gamma、长视野 base 对抗行为 |
| `models/heuristic_model.zip` | model | 0.20 | 706,434 | 617 | 提供稳定规则化行为分布 |

和 v1 相比，本轮最重要的改进是 `skipped_illegal = 0`。v1 的多专家数据中有 41.31% 的 illegal/missing 决策被跳过，v2 通过 masked legal action 采样消除了这部分数据污染，使 BC 初始化更可靠。

## 3. BC 预训练

BC 模型为：

`models_imitation/bc_base_oriented_seed1000.zip`

训练报告：

`models_imitation/bc_base_oriented_seed1000.report.json`

核心方法：

- 初始化 PPO policy。
- 使用专家数据中的 `observations`、`actions`、`action_masks` 做行为克隆。
- 对非法动作 logits 做 mask 后计算 cross entropy。
- 使用验证集监控，并启用 `restore_best`。

BC 参数：

| 参数 | 值 |
|---|---:|
| epochs | 500 |
| batch size | 4096 |
| eval batch size | 16384 |
| learning rate | 1e-4 |
| validation fraction | 0.05 |
| train samples | 3,983,216 |
| validation samples | 209,643 |
| early stop patience | 12 |
| restore best | true |
| max grad norm | 0.5 |
| seed | 2000 |
| device | auto |

BC 结束时指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.3854 |
| train accuracy | 0.8489 |
| validation loss | 0.3892 |
| validation accuracy | 0.8477 |
| best validation loss | 0.3892 @ epoch 498 |

结论：v2 的 BC 初始化明显更干净，验证准确率约 84.8%，高于 v1 的约 80.8%。这为后续 PPO 微调提供了更好的起点。

## 4. PPO 微调流程

PPO 从以下 BC 模型开始：

`models_imitation/bc_base_oriented_seed1000.zip`

主输出目录：

`models_imitation/finetuned_v2/`

训练脚本：

`bc_ppo_eval_v2_100seeds.sh`

后续 20M、24M 扩展训练使用同一套 `imitation_pipeline.finetune_from_bc` 入口继续 warm start。

共同 PPO 参数如下：

| 参数 | 值 |
|---|---:|
| reward mode | `competitive` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.15 |
| ent_coef | 0.01 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

### 4.1 第一阶段：BC 到 2M

输入：

`models_imitation/bc_base_oriented_seed1000.zip`

输出：

`models_imitation/finetuned_v2/bc_base_oriented_v2_2000000.zip`

设置：

- schedule：`2000000:0.0001`
- opponent pool：`BASE70_HEUR30`
- 对手构成：7 份 `base_model`，3 份 `heuristic`

该阶段目标是让 BC policy 进入真实环境 rollout，同时保持强 base 对抗导向。

### 4.2 第二阶段：2M 到 6M

输出 checkpoint：

- `bc_base_oriented_v2_4000000.zip`
- `bc_base_oriented_v2_6000000.zip`

设置：

| 阶段 | 输入 | 输出 | learning rate | opponent pool |
|---|---|---|---:|---|
| 2M -> 4M | 2M | 4M | 5e-5 | `BASE80_HEUR20` |
| 4M -> 6M | 4M | 6M | 5e-5 | `BASE80_HEUR20` |

`BASE80_HEUR20` 由 4 份 `base_model` 和 1 份 `heuristic` 组成，进一步强化 base 对抗能力。

### 4.3 第三阶段：6M 到 10M，轻量自博弈

输出 checkpoint：

- `bc_base_oriented_v2_8000000.zip`
- `bc_base_oriented_v2_10000000.zip`

设置：

| 阶段 | 输入 | 输出 | learning rate | opponent pool |
|---|---|---|---:|---|
| 6M -> 8M | 6M | 8M | 2.5e-5 | `SELFPLAY_LIGHT` |
| 8M -> 10M | 8M | 10M | 2.5e-5 | `SELFPLAY_LIGHT` |

`SELFPLAY_LIGHT` 包含：

- 6 份 `base_model`
- 2 份 `heuristic`
- 1 份 4M checkpoint
- 1 份 6M checkpoint

该阶段开始引入历史自身 checkpoint，减少对固定 baseline 的过拟合。

### 4.4 第四阶段：10M 到 12M，加入专家混合对手

输出：

`bc_base_oriented_v2_12000000.zip`

设置：

- schedule：`12000000:0.000025`
- opponent pool：`BASE_EXPERT_MIX`

`BASE_EXPERT_MIX` 包含：

- 10 份 `base_model`
- 3 份 `heuristic`
- 2 份 4M checkpoint
- 2 份 8M checkpoint
- 2 份 `models/long_horizon_vs_base.zip`
- 1 份 `models_optimization/long_horizon_vs_base_gamma9993_slow.zip`

目标是在继续保持 base 对抗压力的同时，引入更强的 base 专家和历史自身策略。

### 4.5 第五阶段：12M 到 20M

输出：

`bc_base_oriented_v2_20000000.zip`

输入：

`bc_base_oriented_v2_12000000.zip`

设置：

- schedule：
  - 到 16M：learning rate 2e-5
  - 16M 到 20M：learning rate 1e-5
- opponent pool：`BASE_EXPERT_MIX`

该阶段来自后续补训，目标是继续利用 reward 曲线仍有上升趋势的现象，在较低学习率下压榨性能。

### 4.6 第六阶段：20M 到 24M

输出：

`bc_base_oriented_v2_24000000.zip`

输入：

`bc_base_oriented_v2_20000000.zip`

设置：

- schedule：`24000000:0.000005`
- opponent pool：`BASE_EXPERT_MIX`

这是最后 4M 的低学习率补训。训练 reward 曲线在该阶段刷出了更高峰值，但末尾 reward 有回落，因此最终选择仍应以 100-seed 对战评估为准。

## 5. 100-Seed 评估设置

评估命令使用：

`eval_optimization_heuristic_models.py`

评估设置：

| 项目 | 值 |
|---|---:|
| opponents | `base_model`, `heuristic` |
| seeds | 0 到 99 |
| 每个对手每个 checkpoint | 100 seeds x 正反手 = 200 局 |
| 每个 checkpoint 总局数 | 400 局 |
| sleep_between_matches | 1.0 秒 |
| submission root | `submission_imitation_eval_bc_ppo_v2_100seeds` |

当前 summary 中所有候选模型均为：

- `ties_as_agent0 = 0`
- `ties_as_agent1 = 0`

说明本目录下当前 summary/result 文件不是此前由于 PPO 子进程缺少 `torch` 造成的全平局坏结果。以下排名基于当前 `summary.csv` 和 `results.json`。

## 6. 100-Seed 评估结果

### 6.1 全 checkpoint 对 base_model

| Checkpoint | agent0 WR | agent1 WR | 总胜率 | 胜场 | 平局 | 平均城市格 |
|---|---:|---:|---:|---:|---:|---:|
| 2M | 41% | 52% | 46.5% | 93/200 | 0 | 1.79 |
| 4M | 47% | 44% | 45.5% | 91/200 | 0 | 1.92 |
| 6M | 46% | 60% | 53.0% | 106/200 | 0 | 2.48 |
| 8M | 43% | 54% | 48.5% | 97/200 | 0 | 2.92 |
| 10M | 51% | 47% | 49.0% | 98/200 | 0 | 2.38 |
| 12M | 43% | 56% | 49.5% | 99/200 | 0 | 2.15 |
| 20M | 54% | 49% | 51.5% | 103/200 | 0 | 2.52 |
| 24M | 52% | 53% | 52.5% | 105/200 | 0 | 3.45 |

### 6.2 全 checkpoint 对 heuristic

| Checkpoint | agent0 WR | agent1 WR | 总胜率 | 胜场 | 平局 | 平均城市格 |
|---|---:|---:|---:|---:|---:|---:|
| 2M | 19% | 15% | 17.0% | 34/200 | 0 | 1.86 |
| 4M | 22% | 24% | 23.0% | 46/200 | 0 | 2.19 |
| 6M | 28% | 30% | 29.0% | 58/200 | 0 | 2.73 |
| 8M | 33% | 27% | 30.0% | 60/200 | 0 | 3.29 |
| 10M | 31% | 29% | 30.0% | 60/200 | 0 | 2.99 |
| 12M | 27% | 27% | 27.0% | 54/200 | 0 | 2.97 |
| 20M | 28% | 33% | 30.5% | 61/200 | 0 | 3.57 |
| 24M | 39% | 33% | 36.0% | 72/200 | 0 | 3.96 |

### 6.3 综合排名

| 排名 | Checkpoint | 对 base_model | 对 heuristic | 总胜场 | 双对手平均胜率 | 平均城市格 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 24M | 52.5% | 36.0% | 177/400 | 44.25% | 3.71 |
| 2 | 20M | 51.5% | 30.5% | 164/400 | 41.00% | 3.04 |
| 3 | 6M | 53.0% | 29.0% | 164/400 | 41.00% | 2.61 |
| 4 | 10M | 49.0% | 30.0% | 158/400 | 39.50% | 2.68 |
| 5 | 8M | 48.5% | 30.0% | 157/400 | 39.25% | 3.10 |
| 6 | 12M | 49.5% | 27.0% | 153/400 | 38.25% | 2.56 |
| 7 | 4M | 45.5% | 23.0% | 137/400 | 34.25% | 2.05 |
| 8 | 2M | 46.5% | 17.0% | 127/400 | 31.75% | 1.83 |

## 7. 结果分析

### 7.1 v2 相比 v1 的主要改进

v2 的最大改进不是单纯训练更久，而是 BC 数据质量更高：

- v1 数据中存在大量 illegal/skipped action。
- v2 数据使用 masked legal action 采样，`skipped_illegal = 0`。
- v2 BC 验证准确率达到约 84.8%，高于 v1 的约 80.8%。

这让 PPO warm start 的策略更接近可执行专家策略，也解释了后续 20M、24M 能继续从 reward 训练中获益。

### 7.2 训练步数与评估表现

从 2M 到 24M，综合表现总体上升：

- 2M：31.75%
- 6M：41.00%
- 20M：41.00%
- 24M：44.25%

但提升不是严格单调。6M 在 `base_model` 上达到最高的 53.0%，说明早期模型已经学到较强的 base 对抗模式；后续训练更多改善了对 `heuristic` 的泛化能力和城市扩张能力。

24M checkpoint 的特点：

- 综合胜率最高：44.25%。
- 对 heuristic 最强：36.0%。
- 对 base_model 也保持 52.5%。
- 平均城市格最高：3.71。

这说明 24M 不只是 reward 曲线上的高点，也在 100-seed 对战中体现出更强的泛化和扩张能力。

### 7.3 base_model 与 heuristic 的差异

对 `base_model`：

- 6M 最强，106/200。
- 24M 紧随其后，105/200。
- 20M 为 103/200。

对 `heuristic`：

- 24M 明显最强，72/200。
- 20M 为 61/200。
- 8M 和 10M 均为 60/200。

因此，如果只针对 `base_model`，6M 是一个值得保留的轻量 checkpoint；但如果目标是综合对抗不同类型对手，24M 是更稳妥选择。

## 8. 结论与建议

本轮 v2 训练证明：使用 base-oriented masked imitation dataset 作为 warm start，再配合 base-heavy opponent curriculum，可以显著改善 PPO 微调后的综合表现。

最佳综合 checkpoint 是：

`models_imitation/finetuned_v2/bc_base_oriented_v2_24000000.zip`

推荐用途：

- 作为当前 v2 主模型继续参与后续评估。
- 用于和 v1 最佳 checkpoint、hparam optimization 模型进行横向对比。
- 用于更大 seed 数或更多 opponent pool 的最终筛选。

需要保留的候选模型：

| 模型 | 保留原因 |
|---|---|
| `bc_base_oriented_v2_24000000.zip` | 综合最强，对 heuristic 明显最好，城市扩张能力最高 |
| `bc_base_oriented_v2_6000000.zip` | 对 base_model 最强，可作为专门 base 对抗候选 |
| `bc_base_oriented_v2_20000000.zip` | 综合第二，作为 24M 的稳定性对照 |

后续建议：

1. 对 6M、20M、24M 三个 checkpoint 做更大 seed 的精评估。
2. 加入 v1 最佳 12M/18M、hparam 最佳模型作为交叉对手。
3. 修复/确认所有评估命令中 submission 子进程使用 conda Python，避免再次出现 `torch` import failure 导致的假平局。
4. 如果继续训练，建议只从 24M 低学习率微调，并增加更多强对手，而不是单纯延长对 `BASE_EXPERT_MIX` 的训练。
