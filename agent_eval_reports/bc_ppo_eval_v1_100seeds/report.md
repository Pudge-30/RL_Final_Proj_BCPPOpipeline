# BC+PPO v1 100-Seed 训练与评估报告

## 1. 实验目标

本轮实验目标是用多专家行为克隆作为 PPO warm start，再通过分阶段 PPO 微调提升策略强度。评估目录为：

`agent_eval_reports/bc_ppo_eval_v1_100seeds/`

主要对手包括 `base_model` 与 `heuristic`。每个候选模型对每个对手使用 100 个 seed，正反手各一局，因此每个对手共 200 局。

## 2. BC 专家数据

BC 数据集为：

`datasets/imitation/multi_expert_weighted_seed1000.npz`

对应报告：

`datasets/imitation/multi_expert_weighted_seed1000.report.json`

采集设置：

- episode 数：3000
- seed：1000
- opponent：`heuristic`
- reward mode：`competitive`
- expert 选择方式：按 episode 选择专家，`mix_per_decision=false`
- deterministic：true
- 样本数：1,729,262
- 总决策数：2,946,649
- skipped illegal：1,217,387
- illegal/missing rate：41.31%

本轮 v1 的专家池和权重如下：

| 专家 | 类型 | 权重 | 作用 |
|---|---:|---:|---|
| `heuristic` | rule-based | 0.10 | 保留基础规则策略和城市/worker 行为 |
| `models/long_horizon_vs_base.zip` | model | 0.20 | 提供对 `base_model` 的直接对抗能力 |
| `models_optimization/long_horizon_vs_base_gamma9993_slow.zip` | model | 0.22 | 补充更长视野、更高 gamma 的 base 对战能力 |
| `models/long_horizon_vs_heuristic.zip` | model | 0.20 | 补充对 heuristic 的对抗能力 |
| `models/stable_vs_heuristic.zip` | model | 0.13 | 提供较稳定的 heuristic 对战行为 |
| `models_optimization/long_horizon_vs_heuristic_long15m_balanced.zip` | model | 0.15 | 补充长训练、平衡版 heuristic 对抗能力 |

数据分布上，最终有效样本主要来自：

| 专家 | 有效样本数 |
|---|---:|
| `long_horizon_vs_base` | 629,297 |
| `stable_vs_heuristic` | 361,977 |
| `long_horizon_vs_heuristic` | 260,072 |
| `heuristic` | 219,216 |
| `long_horizon_vs_base_gamma9993_slow` | 156,455 |
| `long_horizon_vs_heuristic_long15m_balanced` | 102,245 |

需要注意：v1 采集阶段 model expert 使用的是未 masked 的 `model.predict`，导致 41.31% 的 model 决策因为 illegal action 被跳过并用 fallback 执行。这会压低有效样本率，也会使 BC 数据对部分局面覆盖不足。后续已单独修复为 masked legal action 采样。

## 3. BC 预训练

BC 模型为：

`models_imitation/bc_multi_expert_weighted_seed1000.zip`

训练报告：

`models_imitation/bc_multi_expert_weighted_seed1000.report.json`

训练脚本：

`imitation_pipeline.pretrain_imitation`

核心方法：

- 初始化一个 PPO `MlpPolicy`。
- 用专家数据中的 `observations`、`actions` 和 `action_masks` 做行为克隆。
- loss 使用 masked cross entropy：非法动作 logits 被 mask 后再计算交叉熵。
- 验证集按随机切分保留 10%。
- 使用 early stopping，并在结束时恢复验证 loss 最优的 policy 参数。

BC 参数：

| 参数 | 值 |
|---|---:|
| epochs | 1000 |
| actual stop epoch | 264 |
| batch size | 2048 |
| eval batch size | 8192 |
| learning rate | 1e-4 |
| validation fraction | 0.10 |
| early stop patience | 5 |
| restore best | true |
| max grad norm | 0.5 |
| seed | 2000 |
| device | auto |

BC 结束时指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.5062 |
| train accuracy | 0.8116 |
| validation loss | 0.5137 |
| validation accuracy | 0.8079 |

BC-only 100-seed 评估结果：

| 对手 | agent0 胜率 | agent1 胜率 | 总胜率 | 胜场 |
|---|---:|---:|---:|---:|
| `base_model` | 35% | 35% | 35.0% | 70/200 |
| `heuristic` | 13% | 14% | 13.5% | 27/200 |

结论：BC 已经能较好拟合专家动作分布，但直接对战强度不足，需要 PPO 微调把 imitation policy 转成能在环境奖励下优化的策略。

## 4. PPO 微调流程

PPO 从 BC 模型继续训练：

`models_imitation/bc_multi_expert_weighted_seed1000.zip`

主输出目录：

`models_imitation/finetuned/`

PPO 训练使用 `competitive` reward，并采用分阶段 opponent curriculum。共同 PPO 参数如下：

| 参数 | 值 |
|---|---:|
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.15 |
| ent_coef | 0.01 |
| vf_coef | 0.5 |
| device | cpu |

### 4.1 第一阶段：BC 到 4M

输入：

`models_imitation/bc_multi_expert_weighted_seed1000.zip`

输出：

`models_imitation/finetuned/bc_weighted_seed1000_finetune_v1_4000000.zip`

设置：

- opponent pool：`heuristic, model:models/base_model.zip`
- schedule：
  - 0 到 2M：learning rate 1e-4
  - 2M 到 4M：learning rate 5e-5

该阶段目标是让 BC policy 先适应真实环境 rollout，并同时面对 heuristic 和 base_model。

### 4.2 第二阶段：4M 到 8M

设置：

- 4M 到 6M：从 4M checkpoint 继续，learning rate 5e-5
- 6M 到 8M：从 6M checkpoint 继续，learning rate 5e-5
- opponent pool 仍为：`heuristic, model:models/base_model.zip`

输出 checkpoint：

- `bc_weighted_seed1000_finetune_v1_6000000.zip`
- `bc_weighted_seed1000_finetune_v1_8000000.zip`

该阶段继续强化对两个主要 baseline 的稳定性。

### 4.3 第三阶段：8M 到 14M，自博弈式扩展

从 8M 后开始加入历史自身 checkpoint 作为对手：

`heuristic, model:models/base_model.zip, model:...4000000.zip, model:...8000000.zip`

learning rate 降到 2.5e-5。

输出 checkpoint：

- `bc_weighted_seed1000_finetune_v1_10000000.zip`
- `bc_weighted_seed1000_finetune_v1_12000000.zip`
- `bc_weighted_seed1000_finetune_v1_14000000.zip`

该阶段的目标是减少只针对固定对手过拟合，并让策略学会处理自身旧版本产生的局面分布。

### 4.4 第四阶段：14M 到 20M，加入专家模型对手

从 16M 起，opponent pool 扩展为：

`heuristic, base_model, 4M checkpoint, 8M checkpoint, 14M checkpoint, long_horizon_vs_base, long_horizon_vs_heuristic, long_horizon_vs_base_gamma9993_slow, long_horizon_vs_heuristic_long15m_balanced`

learning rate 继续使用 2.5e-5。

输出 checkpoint：

- `bc_weighted_seed1000_finetune_v1_16000000.zip`
- `bc_weighted_seed1000_finetune_v1_18000000.zip`
- `bc_weighted_seed1000_finetune_v1_20000000.zip`

该阶段目标是提高策略的泛化能力，但从最终评估看，过宽的 opponent pool 并没有继续带来稳定收益，20M 出现明显回退。

## 5. 100-Seed 评估结果

### 5.1 全 checkpoint 对 base_model

| Checkpoint | agent0 WR | agent1 WR | 总胜率 | 胜场 |
|---|---:|---:|---:|---:|
| 4M | 48% | 50% | 49.0% | 98/200 |
| 6M | 46% | 52% | 49.0% | 98/200 |
| 8M | 47% | 52% | 49.5% | 99/200 |
| 10M | 49% | 56% | 52.5% | 105/200 |
| 12M | 49% | 58% | 53.5% | 107/200 |
| 14M | 53% | 40% | 46.5% | 93/200 |
| 16M | 47% | 49% | 48.0% | 96/200 |
| 18M | 49% | 58% | 53.5% | 107/200 |
| 20M | 50% | 43% | 46.5% | 93/200 |

### 5.2 全 checkpoint 对 heuristic

| Checkpoint | agent0 WR | agent1 WR | 总胜率 | 胜场 |
|---|---:|---:|---:|---:|
| 4M | 27% | 26% | 26.5% | 53/200 |
| 6M | 24% | 26% | 25.0% | 50/200 |
| 8M | 27% | 37% | 32.0% | 64/200 |
| 10M | 28% | 33% | 30.5% | 61/200 |
| 12M | 29% | 34% | 31.5% | 63/200 |
| 14M | 21% | 31% | 26.0% | 52/200 |
| 16M | 28% | 28% | 28.0% | 56/200 |
| 18M | 29% | 32% | 30.5% | 61/200 |
| 20M | 20% | 29% | 24.5% | 49/200 |

### 5.3 综合排名

| 排名 | Checkpoint | 对 base_model | 对 heuristic | 双对手平均 |
|---:|---|---:|---:|---:|
| 1 | 12M | 53.5% | 31.5% | 42.5% |
| 2 | 18M | 53.5% | 30.5% | 42.0% |
| 3 | 10M | 52.5% | 30.5% | 41.5% |
| 4 | 8M | 49.5% | 32.0% | 40.8% |
| 5 | 16M | 48.0% | 28.0% | 38.0% |
| 6 | 4M | 49.0% | 26.5% | 37.8% |
| 7 | 6M | 49.0% | 25.0% | 37.0% |
| 8 | 14M | 46.5% | 26.0% | 36.3% |
| 9 | 20M | 46.5% | 24.5% | 35.5% |

## 6. 结论

本轮 v1 训练证明了 BC warm start 对 PPO 有明显帮助：BC-only 对 `base_model` 只有 35.0% 总胜率，PPO 微调后 10M、12M、18M 均超过 52%，其中 12M 和 18M 达到 53.5%。

最佳综合 checkpoint 是：

`models_imitation/finetuned/bc_weighted_seed1000_finetune_v1_12000000.zip`

如果主要目标是击败 `base_model`，12M 和 18M 是本轮最值得保留的两个 checkpoint；12M 的 heuristic 表现略好，因此综合选择 12M。

本轮主要问题是 BC 数据采集阶段 model expert 未使用 masked legal action 采样，导致 41.31% 决策被判定为 illegal/skipped。这个问题会降低专家数据效率，也可能让 BC 初始化策略偏弱。后续应使用已修复的 masked expert 数据，并将专家池权重更多向 `long_horizon_vs_base`、`long_horizon_vs_heuristic`、`long_horizon_vs_base_gamma9993_slow` 和 `heuristic_model` 倾斜，以更直接服务于击败 `base_model` 的目标。
