# BC+PPO v9 100-Seed 训练与评估报告

## 1. 实验目标

v9 的目标是在 v8 BAIL-style 筛选失败后，进一步做 **base-specialized BAIL**：不再追求同时覆盖 `base_model` 与 `heuristic`，而是专门围绕 `base_model` 构造专家轨迹、筛选样本、训练 BC，并从最强 BC-only 分支继续 PPO 微调。

和 v8 的主要区别：

- v8 使用多对手轨迹池，目标更综合；v9 只对战 `base_model` 采集轨迹。
- v8 的筛选仍保留较多 dense reward 信息；v9 在 episode 级别先筛出胜局或高分局，再使用 binary-return 风格的 V9 return。
- v9 专门优化对 `base_model` 的胜率，因此 PPO 全 checkpoint 评估只跑 `vs base_model 100 seeds`。
- v9 的专家池以历史强 PPO checkpoint 为主，不再混入 heuristic_model 作为主专家。

主要目录：

- raw dataset：`datasets/imitation/bail_v9_base_raw_seed9000.npz`
- episode-filtered dataset：`datasets/imitation/bail_v9_base_win_top40_binary_seed9000.npz`
- upper-envelope value model：`models_imitation/bail_v9_base_upper_envelope_value.pt`
- selected datasets：`datasets/imitation/bail_v9_base_selected_top10.npz`、`top15.npz`、`top20.npz`
- BC 模型：`models_imitation/bc_bail_v9a_base_top10.zip`、`models_imitation/bc_bail_v9b_base_top15.zip`、`models_imitation/bc_bail_v9c_base_top20.zip`
- PPO 模型：`models_imitation/finetuned_v9/`
- 评估结果：`agent_eval_reports/bc_ppo_eval_v9_100seeds/`
- reward 曲线：`models_imitation/finetuned_v9/bc_v9c_base_top20_full_reward_curve.png`

本轮流程已完成：

| 阶段 | 时间 |
|---|---:|
| V9 轨迹采集开始 | 2026-06-01 09:42 |
| V9 BC-only 评估完成 | 2026-06-01 13:13 |
| V9C PPO 训练开始 | 2026-06-01 13:51 |
| V9C PPO 训练完成 | 2026-06-01 20:15 |
| V9C 全 checkpoint vs base 评估完成 | 2026-06-01 22:17 |

## 2. V9 Base-Specialized BAIL 数据构造

### 2.1 原始轨迹池

v9 共采集 6500 个 episode，全部对战 `base_model`，得到 4,614,575 个有效 imitation samples。非法或缺失动作数为 0。

专家池权重如下：

| 专家 | 权重 |
|---|---:|
| V6A 14M | 0.55 |
| V6A 12.5M | 0.25 |
| V3 12M | 0.15 |
| `long_horizon_vs_base` | 0.05 |

实际采样统计：

| 专家 | episode 数 | 样本数 | 样本占比 |
|---|---:|---:|---:|
| V6A 14M | 3574 | 2,207,003 | 47.83% |
| V6A 12.5M | 1595 | 1,058,070 | 22.93% |
| V3 12M | 989 | 689,238 | 14.94% |
| `long_horizon_vs_base` | 342 | 660,264 | 14.31% |

原始 return 统计：

| 指标 | 值 |
|---|---:|
| mean | 10.90 |
| std | 14.94 |
| min | -37.81 |
| max | 66.69 |

### 2.2 Episode-Level 过滤

v9 先把 raw dataset 过滤成 `win_or_top_score` 数据集：

- 保留胜局；
- 或保留 score 位于 top 40% 的局；
- V9 return 使用 `win_bonus=12.0`、`loss_penalty=12.0`、`score_coef=0.4`、`score_clip=8.0`、`dense_coef=0.0`。

过滤后数据：

| 指标 | 值 |
|---|---:|
| raw episodes | 6500 |
| selected episodes | 3330 |
| raw samples | 4,614,575 |
| selected samples | 2,654,325 |
| selected return mean | 12.24 |
| selected return std | 1.53 |
| selected return min/max | 8.38 / 15.20 |
| selected winner_counts | 全部为 1 |

这一步是 v9 的关键改动：样本池不再混入失败轨迹，而是先把行为分布限制在对 `base_model` 已经赢或接近赢的 episode 上。

### 2.3 Upper-Envelope 筛选

在 episode-filtered dataset 上训练 upper-envelope value model，设置如下：

| 参数 | 值 |
|---|---:|
| hidden sizes | 256,256 |
| epochs | 50 |
| batch size | 8192 |
| learning rate | 3e-4 |
| weight decay | 1e-5 |
| validation fraction | 0.05 |
| value train samples | 1,500,000 |
| stratify | `object_action` |
| penalty | 1000 |

训练完成后得到三个分支：

| 分支 | 保留比例 | 样本数 |
|---|---:|---:|
| V9A top10 | 10% | 265,435 |
| V9B top15 | 15% | 398,152 |
| V9C top20 | 20% | 530,868 |

V9C top20 最终效果最好，说明对当前任务而言，top10/top15 过于窄，损失了必要状态覆盖；top20 在样本质量与覆盖之间更平衡。

## 3. BC 训练设置

BC 参数沿用 v2/v3/v8 的主设置：

| 参数 | 值 |
|---|---:|
| epochs | 500 |
| batch size | 4096 |
| learning rate | 1e-4 |
| validation fraction | 0.05 |
| early stop patience | 12 |
| restore best | true |
| max grad norm | 0.5 |
| reward mode | `competitive` |

最终训练精度：

| 模型 | 样本数 | train acc | val acc | val loss |
|---|---:|---:|---:|---:|
| V9A top10 | 265,435 | 0.928 | 0.921 | 0.2266 |
| V9B top15 | 398,152 | 0.927 | 0.922 | 0.2219 |
| V9C top20 | 530,868 | 0.928 | 0.923 | 0.2197 |

从监督学习指标看，V9C top20 也最好：验证 loss 最低、验证 accuracy 最高。

## 4. BC-Only 100-Seed 结果

评估设置：

| 项目 | 设置 |
|---|---|
| seeds | 0-99 |
| 每个对手每个模型 | 正反手各 100 局，共 200 局 |
| 对手 | `base_model`、`heuristic` |
| action mode | `deterministic=False`，即 stochastic policy execution |

BC-only 结果如下：

| 模型 | vs base_model | vs heuristic | 双对手平均 | 平均城市格数 vs base |
|---|---:|---:|---:|---:|
| V9A top10 | 45.0% (90/200) | 25.5% (51/200) | 35.25% | 2.84 |
| V9B top15 | 26.0% (52/200) | 13.5% (27/200) | 19.75% | 1.36 |
| V9C top20 | 50.0% (100/200) | 32.5% (65/200) | 41.25% | 3.84 |

结论：

- V9C top20 是 V9 中最强 BC-only，并且明显强于 V8A top25 BC-only。
- V9C 对 `base_model` 达到 50.0%，是目前几版 BAIL/BC 路线中最强的 BC 初始化之一。
- V9B top15 异常偏弱，说明筛选比例不是越小越好；过窄的数据分布会让 BC 策略闭环能力明显下降。
- V9C 对 `heuristic` 也达到 32.5%，虽然 v9 没有专门针对 heuristic 采集，但 top20 保留了较好的通用性。

## 5. PPO 微调设置

PPO 只从 V9C top20 出发，因为它在 BC-only 中明显最强。

共同参数：

| 参数 | 值 |
|---|---:|
| reward mode | `competitive` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.08 |
| ent_coef | 0.0015 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

训练流程：

| 阶段 | 输入 | 输出 checkpoint | target steps | learning rate |
|---|---|---|---:|---:|
| BC -> 2M | V9C BC-only | `bc_v9c_base_top20_2000000` | 2,000,000 | 1e-5 |
| 2M -> 4M | 2M | `bc_v9c_base_top20_4000000` | 4,000,000 | 1e-5 |
| 4M -> 6M | 4M | `bc_v9c_base_top20_6000000` | 6,000,000 | 5e-6 |
| 6M -> 8M | 6M | `bc_v9c_base_top20_8000000` | 8,000,000 | 5e-6 |
| 8M -> 10M | 8M | `bc_v9c_base_top20_10000000` | 10,000,000 | 2.5e-6 |
| 10M -> 12M | 10M | `bc_v9c_base_top20_12000000` | 12,000,000 | 2.5e-6 |
| 12M -> 14M | 12M | `bc_v9c_base_top20_14000000` | 14,000,000 | 2.5e-6 |

对手池设计：

- 每阶段 15 个对手槽位；
- 其中 12 个为 `base_model`，即 80% base_model；
- 剩余 3 个为 `long_horizon_vs_base`、V6A 14M / V6A 12.5M、以及当前 V9C 历史 checkpoint。

这个设置的意图是让训练主要朝 `base_model` best response 优化，同时用少量强历史策略做正则化，避免完全过拟合单一对手。

## 6. Reward 曲线

reward 曲线文件：

- `models_imitation/finetuned_v9/bc_v9c_base_top20_full_reward_curve.csv`
- `models_imitation/finetuned_v9/bc_v9c_base_top20_full_reward_curve_summary.csv`
- `models_imitation/finetuned_v9/bc_v9c_base_top20_full_reward_curve.png`
- `models_imitation/finetuned_v9/bc_v9c_base_top20_full_reward_curve.svg`

分段统计：

| 区间 | 点数 | 平均 reward | 最大 reward | 末尾 reward |
|---|---:|---:|---:|---:|
| 0M-2M | 244 | 28.69 | 32.6 | 30.8 |
| 2M-4M | 244 | 28.83 | 31.6 | 26.4 |
| 4M-6M | 244 | 27.31 | 30.5 | 26.9 |
| 6M-8M | 244 | 28.12 | 31.3 | 28.3 |
| 8M-10M | 244 | 28.51 | 32.5 | 29.7 |
| 10M-12M | 244 | 28.82 | 33.1 | 33.1 |
| 12M-14M | 244 | 29.30 | 33.8 | 28.3 |

reward 曲线总体没有崩溃，12M-14M 的分段均值最高。但这没有转化为胜率提升，说明当前 `competitive` dense reward 对 v9 的 base-specialized 目标仍然存在错配。

## 7. PPO 全 Checkpoint 100-Seed 结果

本轮 all checkpoints 只评估 `vs base_model`，没有重新评估 `vs heuristic`。

| Checkpoint | vs base_model | agent0/agent1 | 平均城市格数 | 说明 |
|---|---:|---:|---:|---|
| V9C BC-only | 50.0% (100/200) | 49.0%/51.0% | 3.84 | PPO 起点 |
| V9C 2M | 51.5% (103/200) | 51.0%/52.0% | 3.36 | PPO 最佳 |
| V9C 4M | 41.5% (83/200) | 46.0%/37.0% | 2.01 | 明显回落 |
| V9C 6M | 44.0% (88/200) | 49.0%/39.0% | 2.03 | 未恢复 |
| V9C 8M | 42.0% (84/200) | 37.0%/47.0% | 2.09 | 低位波动 |
| V9C 10M | 46.5% (93/200) | 48.0%/45.0% | 2.43 | 小幅恢复 |
| V9C 12M | 47.0% (94/200) | 47.0%/47.0% | 2.67 | 仍低于 BC-only |
| V9C 14M | 42.5% (85/200) | 38.0%/47.0% | 2.51 | 后期退化 |

核心结论：

- PPO 最好 checkpoint 是 `V9C 2M`，对 `base_model` 为 51.5%。
- 相比 V9C BC-only 的 50.0%，PPO 只带来 +1.5 pct，收益很小。
- 4M 后胜率明显低于 BC-only，说明继续 PPO 没有沿着 base 胜率方向优化。
- 12M-14M 的 reward 分段均值最高，但胜率并不高，进一步证明 reward 曲线不能替代 100-seed 对战评估。

## 8. 与 V8 和历史强版本对比

| 版本 | 最佳模型 | vs base_model | vs heuristic | 双对手平均 | 说明 |
|---|---|---:|---:|---:|---|
| V8 BC-only | V8A top25 | 42.5% | 23.0% | 32.75% | BAIL 初步有效 |
| V8 PPO | V8A 11M | 54.0% | 27.0% | 40.50% | PPO 有提升但上限不高 |
| V9 BC-only | V9C top20 | 50.0% | 32.5% | 41.25% | BC 起点显著增强 |
| V9 PPO | V9C 2M | 51.5% | 未评估 | 未评估 | PPO 未明显放大优势 |
| V3 PPO | V3 12M | 60.0% | 41.0% | 50.50% | 历史强综合版本 |
| V6A PPO | V6A 14M | 64.0% | 38.0% | 51.00% | 历史最强 base |
| V6A PPO | V6A 12.5M | 60.0% | 44.0% | 52.00% | 历史最强综合 |

v9 的主要成功点是 **BC-only 显著变强**；主要失败点是 **PPO 没有把强 BC 起点转化为更高 base 胜率**。

## 9. 为什么 V9C BC 强，但 PPO 后没有继续变强

### 9.1 V9 的 BC 数据高度贴近 base_model，但 PPO reward 仍是 dense proxy

V9C 的 BC-only 已经能对 base_model 打到 50.0%，说明 base-specialized BAIL 数据构造是有效的。但 PPO 阶段仍使用 `competitive` reward，它鼓励资源、城市、燃料安全、city diff 和终局伪胜负，而不是直接优化真实 100-seed 胜率。

当起点已经较强时，dense reward 的局部改善可能反而破坏原有策略平衡。例如 reward 曲线上 12M-14M 最高，但真实 base 胜率只有 42.5%。

### 9.2 PPO 学习率仍可能偏大，强 BC 起点被快速改写

V9C 2M 已经达到最佳 51.5%，但 4M 立刻跌到 41.5%。这说明 PPO 在早期就可能破坏了 BC 学到的关键行为。即使后续 learning rate 降到 2.5e-6，也只是部分恢复，没有回到 BC-only/2M 水平。

### 9.3 对手池的“历史强 checkpoint”可能与 base-specialized 目标冲突

对手池 80% 是 base_model，但剩余 20% 混入 V6A、long_horizon 和自身历史 checkpoint。这能防止过拟合，但也可能让梯度方向不再纯粹对齐 `base_model`，尤其是在 V9 的目标非常单一时。

### 9.4 评估使用 stochastic action，BC/PPO 的方差可能掩盖真实贪心能力

当前评估调用 `model.predict(obs, deterministic=False)`。这意味着报告中的胜率是随机采样策略的表现，不是 argmax 策略表现。对于 V9C 这种 BC 分布较尖锐的模型，deterministic action 可能更接近专家主动作，值得单独评估。

## 10. 改进方向

### 10.1 对关键 checkpoint 做 deterministic vs stochastic A/B

优先测试：

- V9C BC-only
- V9C 2M
- V9C 12M
- V9C 14M
- V6A 14M 作为对照

建议先跑 30 seeds 快筛，再对领先者跑 100 seeds。若 deterministic 明显更好，后续报告应区分 stochastic policy 与 deterministic execution。

### 10.2 从 V9C BC-only 或 V9C 2M 做低学习率短程 PPO

不要从 14M 继续。更合理的起点是：

- `models_imitation/bc_bail_v9c_base_top20.zip`
- `models_imitation/finetuned_v9/bc_v9c_base_top20_2000000.zip`

建议参数：

| 参数 | 建议 |
|---|---:|
| learning rate | 1e-6 到 2.5e-6 |
| 训练长度 | 1M-3M |
| checkpoint 间隔 | 0.25M 或 0.5M |
| base_model 对手比例 | 90%-100% |
| 评估 | 每个 checkpoint vs base_model 100 seeds |

### 10.3 尝试 sparse-mix reward

当前 dense reward 与真实胜率错配明显。可以新增 reward mode：

```text
reward = 0.1 * competitive_dense_reward + terminal_win_loss
```

其中终局胜负为：

```text
win: +5
loss: -5
tie: 0
```

先从 V9C BC-only / 2M 做短程低学习率实验，避免纯 sparse reward 的 credit assignment 难度过高。

### 10.4 加 BC regularization 或 teacher KL

V9C 的问题不是 BC 不够强，而是 PPO 改坏了已有策略。后续可在 PPO loss 中加入：

- BC regularization：在专家样本上保留交叉熵模仿损失；
- teacher KL：让当前策略不要偏离 V9C BC-only 或 V6A 14M 太远。

这能让 PPO 优化胜率时保留已有强行为，减少 4M 后这种明显退化。

### 10.5 后处理和 action mask 继续加强

Toad Brigade 的经验表明，Lux 里裸策略输出不够，推理阶段需要对城市动作、单位移动、撞车和建城优先级做后处理。当前模型可能学到了合理动作概率，但执行冲突会削弱胜率。后续可加入：

- deterministic/概率排序后的移动冲突解决；
- city tile build/research 的全局上限控制；
- worker build city 的优先级与夜晚安全过滤；
- late-game tie-break 行为。

## 11. 总结

V9 的 base-specialized BAIL 在 **BC 阶段是成功的**：V9C top20 BC-only 对 `base_model` 达到 50.0%，对 `heuristic` 达到 32.5%，明显强于 V8 BC-only。这说明“只围绕 base_model 构造胜局数据 + episode-level binary return + top20 upper-envelope 筛选”能得到更强的模仿初始化。

但 V9 的 PPO 阶段没有成功。最好的 V9C 2M 只有 51.5% base 胜率，之后 4M-14M 普遍低于 BC-only。当前结果说明：当 BC 起点已经很贴近目标对手时，继续使用 dense competitive reward 的常规 PPO 容易破坏已有策略，而不是稳定提高胜率。

下一步不应继续加长 V9C PPO，而应从 V9C BC-only 或 V9C 2M 出发，做 deterministic A/B、低学习率短程 PPO、sparse-mix reward、BC regularization/teacher KL 和推理后处理。目标是保护 V9C 已经学到的 base-specialized 行为，再用更贴近真实胜负的目标做小幅精修。
