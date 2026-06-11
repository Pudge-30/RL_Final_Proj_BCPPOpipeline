# BC+PPO v7 100-Seed 训练与评估报告

## 1. 实验目标

v7 的目标是沿用 v6 报告中的建议：从当前对 `base_model` 表现最强的 V6A 14M checkpoint 出发，做更细粒度、更低学习率的 PPO 微调，尝试在 64.0% base 胜率基础上继续提升。

本轮不是重新采集专家数据，也不是重新训练 BC，而是一次 base-focused 的短程 refinement：

| 项目 | 设置 |
|---|---|
| 起点模型 | `models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip` |
| 起点表现 | vs `base_model` 64.0%，vs `heuristic` 38.0% |
| 训练范围 | 14M -> 16M |
| checkpoint 粒度 | 0.25M / 0.5M |
| 学习率 | `2.5e-6`、`1.5e-6`、`1e-6` |
| 对手池重点 | 约 78.6% `base_model` |
| 评估方式 | 所有 checkpoint 直接进行 100 seeds 全评估 |

主要目录：

- 脚本：`run_bc_ppo_v7_temp.sh`
- PPO 模型：`models_imitation/finetuned_v7/`
- 评估结果：`agent_eval_reports/bc_ppo_eval_v7_100seeds/all_checkpoints/`
- reward 曲线：`models_imitation/finetuned_v7/bc_v7_from_v6a14_full_reward_curve.png`

本轮流程已完成：

| 阶段 | 时间 |
|---|---:|
| V7 训练开始 | 2026-05-31 11:56 |
| V7 训练完成 | 2026-05-31 12:44 |
| 100-seed 评估完成 | 2026-05-31 15:43 |

## 2. 训练参数

v7 继续使用 PPO 微调，整体参数比 v6 更保守。

| 参数 | 值 |
|---|---:|
| reward mode | `competitive` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.05 |
| ent_coef | 0.001 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

与 v6 相比，v7 主要变化是：

- `clip_range` 从 0.08 降到 0.05，进一步限制策略更新幅度。
- `ent_coef` 从 0.0015 降到 0.001，减少探索扰动。
- 学习率从 v6 的 `5e-6 / 2.5e-6` 进一步降到 `2.5e-6 / 1.5e-6 / 1e-6`。
- checkpoint 更密集，14M-15M 区间每 0.25M 保存一次。

## 3. 对手池设计

v7 的对手池保持 70%-80% `base_model` 比例。实际每阶段使用 14 个 opponent slot，其中 11 个为 `base_model`：

| 对手类型 | 数量 | 占比 | 作用 |
|---|---:|---:|---|
| `base_model` | 11 | 78.6% | 主要优化目标 |
| `long_horizon_vs_base` | 1 | 7.1% | 保留长线运营压力 |
| `long_horizon_vs_base_gamma9993_slow` | 1 | 7.1% | 提供偏慢节奏长线分布 |
| 历史或自身 checkpoint | 1 | 7.1% | 减少只针对固定 base 的过拟合 |

第一阶段使用 V6A 12.5M 作为历史对手，后续阶段依次加入上一阶段 V7 自身 checkpoint。

## 4. 训练流程

| 阶段 | 输入模型 | 输出 checkpoint | target steps | learning rate |
|---|---|---|---:|---:|
| 14M -> 14.25M | V6A 14M | `bc_v7_from_v6a14_14250000` | 14,250,000 | 2.5e-6 |
| 14.25M -> 14.5M | V7 14.25M | `bc_v7_from_v6a14_14500000` | 14,500,000 | 2.5e-6 |
| 14.5M -> 14.75M | V7 14.5M | `bc_v7_from_v6a14_14750000` | 14,750,000 | 1.5e-6 |
| 14.75M -> 15M | V7 14.75M | `bc_v7_from_v6a14_15000000` | 15,000,000 | 1.5e-6 |
| 15M -> 15.5M | V7 15M | `bc_v7_from_v6a14_15500000` | 15,500,000 | 1e-6 |
| 15.5M -> 16M | V7 15.5M | `bc_v7_from_v6a14_16000000` | 16,000,000 | 1e-6 |

## 5. 训练奖励曲线

reward 曲线文件：

- `models_imitation/finetuned_v7/bc_v7_from_v6a14_full_reward_curve.csv`
- `models_imitation/finetuned_v7/bc_v7_from_v6a14_full_reward_curve_summary.csv`
- `models_imitation/finetuned_v7/bc_v7_from_v6a14_full_reward_curve.png`

分段统计如下：

| 区间 | 点数 | 平均 reward | 最大 reward | 末尾 reward |
|---|---:|---:|---:|---:|
| 14.00M-14.25M | 30 | 30.11 | 31.1 | 31.0 |
| 14.25M-14.50M | 31 | 29.75 | 32.3 | 30.4 |
| 14.50M-14.75M | 30 | 30.81 | 33.4 | 29.4 |
| 14.75M-15.00M | 31 | 29.17 | 30.3 | 29.8 |
| 15.00M-15.50M | 61 | 30.11 | 32.5 | 29.6 |
| 15.50M-16.00M | 61 | 30.21 | 33.4 | 30.2 |

V7 reward 均值整体维持在 29-31 左右，没有明显上升趋势。需要注意的是，reward 曲线并没有很好预测对战胜率：例如 14.50M-14.75M 和 15.50M-16.00M 的最大 reward 都达到 33.4，但对 `base_model` 评估并没有出现突破。

## 6. 100-Seed 评估设置

评估目录：

- `agent_eval_reports/bc_ppo_eval_v7_100seeds/all_checkpoints/base_model/`
- `agent_eval_reports/bc_ppo_eval_v7_100seeds/all_checkpoints/heuristic/`

评估设置：

| 项目 | 设置 |
|---|---|
| seeds | 0-99 |
| 每个对手每个 checkpoint | 正反手各 100 局，共 200 局 |
| 每个 checkpoint 总局数 | 400 局 |
| 对手 | `base_model`、`heuristic` |
| ties | 本轮 summary 中均为 0 |

## 7. 评估结果

### 7.1 综合排名

| 排名 | Checkpoint | vs base_model | vs heuristic | 双对手平均 | 平均城市格数 |
|---:|---|---:|---:|---:|---:|
| 1 | `v7 15M` | 55.5% (111/200) | 42.0% (84/200) | 48.75% | 4.27 |
| 2 | `v7 15.5M` | 57.0% (114/200) | 39.5% (79/200) | 48.25% | 4.01 |
| 3 | `v7 16M` | 56.5% (113/200) | 39.0% (78/200) | 47.75% | 3.83 |
| 4 | `v7 14.75M` | 57.0% (114/200) | 37.0% (74/200) | 47.00% | 3.86 |
| 5 | `v7 14.25M` | 57.0% (114/200) | 35.5% (71/200) | 46.25% | 4.09 |
| 6 | `v7 14.5M` | 51.0% (102/200) | 40.5% (81/200) | 45.75% | 4.12 |

### 7.2 按训练步数展开

| Checkpoint | vs base_model | vs heuristic | 双对手平均 | base agent0/agent1 | heuristic agent0/agent1 |
|---|---:|---:|---:|---:|---:|
| `v7 14.25M` | 57.0% | 35.5% | 46.25% | 56.0%/58.0% | 33.0%/38.0% |
| `v7 14.5M` | 51.0% | 40.5% | 45.75% | 48.0%/54.0% | 42.0%/39.0% |
| `v7 14.75M` | 57.0% | 37.0% | 47.00% | 54.0%/60.0% | 39.0%/35.0% |
| `v7 15M` | 55.5% | 42.0% | 48.75% | 57.0%/54.0% | 41.0%/43.0% |
| `v7 15.5M` | 57.0% | 39.5% | 48.25% | 57.0%/57.0% | 39.0%/40.0% |
| `v7 16M` | 56.5% | 39.0% | 47.75% | 54.0%/59.0% | 40.0%/38.0% |

## 8. 与 V6 起点对比

v7 的核心问题是：没有继承住 V6A 14M 对 `base_model` 的 64.0% 峰值。

| 模型 | vs base_model | vs heuristic | 双对手平均 | 说明 |
|---|---:|---:|---:|---|
| V6A 12.5M | 60.0% | 44.0% | 52.00% | 当前综合最强 |
| V6A 14M | 64.0% | 38.0% | 51.00% | 当前 base 专项最强，也是 v7 起点 |
| V7 14.25M | 57.0% | 35.5% | 46.25% | 仅 0.25M 后 base 已明显回落 |
| V7 15M | 55.5% | 42.0% | 48.75% | V7 综合最好，但仍低于 V6A |
| V7 15.5M | 57.0% | 39.5% | 48.25% | V7 base 并列最高，但仍低于起点 |

结论很明确：V7 的细粒度低学习率继续微调没有带来突破，反而破坏了 V6A 14M 的 base exploit。即使第一个 0.25M checkpoint 已经足够接近起点，胜率也从 64.0% 降到 57.0%，说明这不是 checkpoint 间隔太粗导致错过峰值，而是继续 PPO 更新本身改变了策略分布。

## 9. 结果分析

### 9.1 V6A 14M 可能是很窄的局部峰值

V6A 14M 的 64.0% base 胜率来自 v3 12M 之后的短程低学习率 refinement。V6 结果已经显示，14M 之后继续到 15M/16M 会下降。V7 用更低学习率和更密 checkpoint 复验了这一点：14M 附近确实存在窄峰，但继续从 14M 出发并不会稳定爬升。

### 9.2 更低学习率不等于更安全

v7 使用了 `2.5e-6` 到 `1e-6` 的学习率，`clip_range=0.05`，`ent_coef=0.001`，看起来已经很保守。但 PPO 是 on-policy 更新，数据分布会随策略变化而变化。即使单步更新幅度小，0.25M 步也足以让策略离开原来的 exploit 区域。

### 9.3 base-heavy 对手池没有直接转化成 base 胜率提升

v7 对手池中 `base_model` 比例达到 78.6%，但最高 base 只有 57.0%。这说明继续提高 base 对手比例并不能简单提升对 base 的胜率。可能原因是：

- V6A 14M 已经学到了对 base 的某些特定 exploit，继续训练反而把这些细节平均掉。
- 加入 long-horizon 和自身 checkpoint 后，训练目标不再完全等同于评估目标。
- PPO reward 与最终 win-rate 仍然不完全一致，城市格数和局面优势不一定转化为最终胜负。

### 9.4 V7 对 heuristic 有一定恢复，但代价太高

V7 15M 对 `heuristic` 达到 42.0%，比 V6A 14M 的 38.0% 高，但仍低于 V6A 12.5M 的 44.0%。同时它对 `base_model` 只有 55.5%，远低于 V6A 14M。因此 V7 15M 不能替代 V6A 12.5M 的综合位置，也不能替代 V6A 14M 的 base 专项位置。

## 10. 关键结论

1. V7 没有超过 V6A 14M。

   当前对 `base_model` 的最强模型仍然是：

   `models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip`

2. V7 最好的 base 结果只有 57.0%。

   V7 14.25M、14.75M、15.5M 都是 57.0%，比 V6A 14M 低 7.0 pct。

3. V7 综合最好的是 15M。

   `bc_v7_from_v6a14_15000000.zip` 的双对手平均为 48.75%，但仍低于 V6A 12.5M 的 52.00% 和 V6A 14M 的 51.00%。

4. V7 验证了一个负结论。

   从 V6A 14M 出发继续 PPO 微调，即使学习率降到 `1e-6` 到 `2.5e-6`，且使用 78.6% base 对手池，也没有继续上升空间。V6A 14M 更像是需要直接保留的峰值，而不是继续训练的良好起点。

## 11. 后续建议

1. 最终候选仍优先保留 V6A。

   - base 专项：`models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip`
   - 综合最强：`models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip`

2. 不建议继续沿 V7 分支加长训练。

   V7 已经覆盖了 14M-16M，并且包含 0.25M/0.5M checkpoint。结果没有显示重新上升趋势，继续加长大概率只是围绕 55%-57% base 胜率波动。

3. 如果继续冲击 75% base 胜率，方向应从“继续 PPO 微调”转向“固定 V6A 14M 做策略选择或数据增强”。

   更值得尝试的方向包括：

   - 对 V6A 14M 做更大 seeds 复评，确认 64.0% 的稳定性和方差。
   - 采集 V6A 14M 对 `base_model` 的获胜轨迹，做小规模行为蒸馏或 DAgger 风格数据增强。
   - 以 V6A 14M、V6A 12.5M、V3 12M 做 ensemble 选择或开局条件路由，而不是继续单模型 PPO。
   - 如果继续 PPO，应回到 V3 12M 或 V6A 12.5M 这类更有可塑性的起点，而不是 V6A 14M。

