# BC+PPO v5 100-Seed 训练与评估报告

## 1. 实验目标

v5 的目标非常明确：不再重新采集专家数据和训练 BC，而是直接使用当前 BC-only 表现最强的 v2 BC 模型作为起点，通过更保守、更偏向 `base_model` 的 PPO curriculum，尝试把对 `base_model` 的胜率推到更高水平。目标是优先提升对 `base_model` 的胜率，理想目标为超过 75%；对 `heuristic` 的评估主要作为辅助诊断，不作为本轮优化重点。

主要目录：

- BC 起点：`models_imitation/bc_base_oriented_seed1000.zip`
- PPO 模型：`models_imitation/finetuned_v5/`
- 奖励曲线：`models_imitation/finetuned_v5/bc_v5_base_focused_full_reward_curve.png`
- 评估结果：`agent_eval_reports/bc_ppo_eval_v5_100seeds/all_checkpoints/`
- 启动脚本：`run_bc_ppo_v5_temp.sh`

本轮流程已经完成：

| 阶段 | 完成时间 |
|---|---:|
| PPO 训练到 20M | 2026-05-30 20:25 |
| 完整 reward 曲线绘制 | 2026-05-30 20:25 |
| `base_model` 100-seed 评估 | 2026-05-30 23:54 |
| `heuristic` 100-seed 评估 | 2026-05-31 02:09 |

## 2. BC 起点

v5 没有重新构造 imitation dataset，也没有重新训练 BC。它直接继承 v2 的 BC-only 模型：

`models_imitation/bc_base_oriented_seed1000.zip`

该 BC 来自 v2 的 base-oriented masked imitation dataset：

`datasets/imitation/base_oriented_weighted_seed1000.npz`

v2 数据的关键特征：

| 项目 | 数值 |
|---|---:|
| 有效样本数 | 4,192,859 |
| skipped illegal | 0 |
| illegal/missing rate | 0.0% |
| action 来源 | masked legal action |

专家池构成：

| 专家 | 设定权重 | 有效样本数 | episode 数 | 作用 |
|---|---:|---:|---:|---|
| `long_horizon_vs_base` | 0.35 | 2,006,842 | 1,053 | 主力 base 对抗专家 |
| `long_horizon_vs_heuristic` | 0.25 | 1,163,253 | 721 | 保留 heuristic 对抗能力 |
| `long_horizon_vs_base_gamma9993_slow` | 0.20 | 316,330 | 609 | 补充高 gamma、长视野 base 行为 |
| `heuristic_model` | 0.20 | 706,434 | 617 | 提供稳定规则化行为 |

v2 BC 训练参数：

| 参数 | 值 |
|---|---:|
| epochs | 500 |
| batch size | 4096 |
| eval batch size | 16384 |
| learning rate | 1e-4 |
| validation fraction | 0.05 |
| early stop patience | 12 |
| restore best | true |
| max grad norm | 0.5 |

v2 BC 指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.3854 |
| train accuracy | 84.89% |
| validation loss | 0.3892 |
| validation accuracy | 84.77% |

v2 BC-only 100-seed 结果：

| 对手 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 |
|---|---:|---:|---:|---:|
| `base_model` | 83/117/0 | 41.5% | 40.0% | 43.0% |
| `heuristic` | 37/163/0 | 18.5% | 14.0% | 23.0% |

这也是选择 v2 BC 作为 v5 起点的直接原因：它是 V1-V4 中 BC-only 对 `base_model` 表现最强的初始化。

## 3. PPO 微调流程

PPO 从 v2 BC-only 模型 warm start，输出到：

`models_imitation/finetuned_v5/`

共同 PPO 参数：

| 参数 | 值 |
|---|---:|
| reward mode | `competitive` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.10 |
| ent_coef | 0.003 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

v5 沿用了 v3/v4 中更保守的 PPO 设置，主要目的是减少 PPO 对 BC 起点的破坏。和 v2 相比，核心变化是：

- `clip_range` 从 0.15 降到 0.10。
- `ent_coef` 从 0.01 降到 0.003。
- 对手池明显偏向 `base_model`，`heuristic` 只在后期作为少量辅助加入。
- 在 10M-14M 周围保存密集 checkpoint。
- 将历史优秀 checkpoint 加入对手池，包括 v2 6M、v2 24M、v3 12M、v4 14M，以及 v5 自身历史 checkpoint。

训练流程：

| 阶段 | 输入 | 输出 | learning rate | opponent pool 设计 |
|---|---|---|---:|---|
| BC -> 2M | v2 BC | `2M` | 5e-5 | 只对 `base_model` |
| 2M -> 4M | 2M | `4M` | 2.5e-5 | 90% `base_model` + 10% `long_horizon_vs_base` |
| 4M -> 6M | 4M | `6M` | 2.5e-5 | 80% `base_model` + long-horizon base experts |
| 6M -> 8M | 6M | `8M` | 1e-5 | base-heavy + `long_horizon_vs_base` + gamma9993 + v2 6M |
| 8M -> 10M | 8M | `10M` | 1e-5 | base-heavy + v2 6M + v3 12M + v4 14M |
| 10M -> 11M | 10M | `11M` | 7.5e-6 | dense checkpoint region + v5 8M self-play |
| 11M -> 12M | 11M | `12M` | 7.5e-6 | dense checkpoint region + v5 10M self-play |
| 12M -> 13M | 12M | `13M` | 7.5e-6 | dense checkpoint region + v5 10M/11M |
| 13M -> 14M | 13M | `14M` | 7.5e-6 | base-heavy + v2 24M + v3 12M + v4 14M + v5 11M/12M |
| 14M -> 16M | 14M | `16M` | 5e-6 | base-heavy + historical strong checkpoints + v5 12M/13M |
| 16M -> 18M | 16M | `18M` | 2.5e-6 | base-heavy + historical strong checkpoints + 少量 `heuristic_model` |
| 18M -> 20M | 18M | `20M` | 2.5e-6 | base-heavy + historical strong checkpoints + 少量 `heuristic_model` |

本轮的核心假设是：v2 BC 提供最稳的 base-oriented closed-loop 起点；保守 PPO 加上 base-heavy curriculum 可以进一步针对 `base_model` 找到更强 exploit。

## 4. 训练奖励曲线

完整曲线文件：

- `models_imitation/finetuned_v5/bc_v5_base_focused_full_reward_curve.csv`
- `models_imitation/finetuned_v5/bc_v5_base_focused_full_reward_curve_summary.csv`
- `models_imitation/finetuned_v5/bc_v5_base_focused_full_reward_curve.png`
- `models_imitation/finetuned_v5/bc_v5_base_focused_full_reward_curve.svg`

分段 reward：

| 区间 | 平均 reward | 最大 reward | 末尾 reward |
|---|---:|---:|---:|
| `0-2M` | 24.80 | 28.4 | 27.1 |
| `2-4M` | 26.23 | 28.6 | 27.1 |
| `4-6M` | 28.82 | 32.1 | 28.7 |
| `6-8M` | 29.36 | 31.4 | 31.3 |
| `8-10M` | 31.05 | 34.1 | 31.9 |
| `10-11M` | 32.40 | 34.8 | 34.2 |
| `11-12M` | 32.80 | 36.0 | 33.8 |
| `12-13M` | 33.28 | 35.4 | 35.2 |
| `13-14M` | 33.11 | 35.2 | 32.9 |
| `14-16M` | 33.12 | 35.1 | 34.0 |
| `16-18M` | 32.78 | 35.3 | 33.3 |
| `18-20M` | 32.58 | 35.1 | 33.4 |

reward 曲线显示 v5 在 8M 后明显进入更高 reward 区间，12M-13M 的分段均值最高，为 33.28。后续 14M-20M 没有继续明显上升，反而略有回落。这和评估结果一致：最佳对局 checkpoint 出现在 12M 附近，而不是最终 20M。

## 5. 100-Seed 全 checkpoint 评估

每个 checkpoint 分别对战 `base_model` 和 `heuristic`。每个对手使用 100 个 seeds，正反手各一局，因此每个 checkpoint 每个对手 200 局，两个对手合计 400 局。

评估目录：

- `agent_eval_reports/bc_ppo_eval_v5_100seeds/all_checkpoints/base_model/`
- `agent_eval_reports/bc_ppo_eval_v5_100seeds/all_checkpoints/heuristic/`

### 5.1 综合排名

| 排名 | Checkpoint | vs base_model | vs heuristic | 双对手平均 | 平均城市格数 |
|---:|---|---:|---:|---:|---:|
| 1 | `12M` | 58.0% (116/200) | 33.0% (66/200) | 45.50% | 3.46 |
| 2 | `11M` | 57.0% (114/200) | 32.5% (65/200) | 44.75% | 3.45 |
| 3 | `13M` | 56.0% (112/200) | 30.5% (61/200) | 43.25% | 3.07 |
| 4 | `18M` | 55.5% (111/200) | 31.0% (62/200) | 43.25% | 3.52 |
| 5 | `20M` | 52.5% (105/200) | 33.5% (67/200) | 43.00% | 3.57 |
| 6 | `16M` | 50.5% (101/200) | 32.0% (64/200) | 41.25% | 3.20 |
| 7 | `14M` | 51.0% (102/200) | 28.5% (57/200) | 39.75% | 3.59 |
| 8 | `10M` | 50.0% (100/200) | 26.5% (53/200) | 38.25% | 2.95 |
| 9 | `6M` | 49.0% (98/200) | 20.5% (41/200) | 34.75% | 2.08 |
| 10 | `8M` | 45.0% (90/200) | 23.0% (46/200) | 34.00% | 2.46 |
| 11 | `2M` | 43.0% (86/200) | 18.5% (37/200) | 30.75% | 1.88 |
| 12 | `4M` | 42.5% (85/200) | 19.0% (38/200) | 30.75% | 1.95 |

### 5.2 按训练步数展开

| Checkpoint | vs base_model | vs heuristic | 双对手平均 | base agent0/agent1 | heuristic agent0/agent1 |
|---|---:|---:|---:|---:|---:|
| `2M` | 43.0% | 18.5% | 30.75% | 46.0%/40.0% | 15.0%/22.0% |
| `4M` | 42.5% | 19.0% | 30.75% | 39.0%/46.0% | 20.0%/18.0% |
| `6M` | 49.0% | 20.5% | 34.75% | 48.0%/50.0% | 23.0%/18.0% |
| `8M` | 45.0% | 23.0% | 34.00% | 41.0%/49.0% | 20.0%/26.0% |
| `10M` | 50.0% | 26.5% | 38.25% | 48.0%/52.0% | 27.0%/26.0% |
| `11M` | 57.0% | 32.5% | 44.75% | 53.0%/61.0% | 30.0%/35.0% |
| `12M` | 58.0% | 33.0% | 45.50% | 59.0%/57.0% | 35.0%/31.0% |
| `13M` | 56.0% | 30.5% | 43.25% | 53.0%/59.0% | 29.0%/32.0% |
| `14M` | 51.0% | 28.5% | 39.75% | 46.0%/56.0% | 26.0%/31.0% |
| `16M` | 50.5% | 32.0% | 41.25% | 48.0%/53.0% | 32.0%/32.0% |
| `18M` | 55.5% | 31.0% | 43.25% | 55.0%/56.0% | 31.0%/31.0% |
| `20M` | 52.5% | 33.5% | 43.00% | 51.0%/54.0% | 33.0%/34.0% |

## 6. 关键结论

### 最佳综合 checkpoint：`12M`

`12M` 的双对手平均胜率为 45.50%，其中：

- vs `base_model`：58.0%。
- vs `heuristic`：33.0%。

### 对 base_model 最强：`12M`

`12M` 对 `base_model` 取得 116/200 胜，胜率 58.0%。这是 v5 的最强 base checkpoint，但没有超过 v3 12M 和 v4 14M 的 60.0%，也没有达到 75% 目标。

### 对 heuristic 最强：`20M`

`20M` 对 `heuristic` 取得 67/200 胜，胜率 33.5%。但它对 `base_model` 只有 52.5%，因此不适合作为本轮主目标模型。

### 训练窗口

v5 的有效窗口集中在 11M-13M：

- `11M`：base 57.0%，heuristic 32.5%。
- `12M`：base 58.0%，heuristic 33.0%。
- `13M`：base 56.0%，heuristic 30.5%。

14M 后没有继续提升。20M 对 heuristic 略有恢复，但 base 胜率已经回落到 52.5%。

## 7. 与 V1-V5 横向比较

| 版本 | BC-only vs base | PPO 最佳 checkpoint | PPO vs base | PPO vs heuristic | 双对手平均 |
|---|---:|---|---:|---:|---:|
| V1 | 35.0% | 12M | 53.5% | 31.5% | 42.5% |
| V2 | 41.5% | 24M 综合最佳；6M 对 base 最强 | 52.5% / 53.0% | 36.0% / 29.0% | 44.25% / 41.0% |
| V3 | 22.0% | 12M | 60.0% | 41.0% | 50.5% |
| V4 | 29.5% | 14M | 60.0% | 36.0% | 48.0% |
| V5 | 沿用 V2 BC | 12M | 58.0% | 33.0% | 45.5% |

v5 的主要结论是：直接使用最强 BC-only 起点，并不保证 PPO 后也最强。v2 BC 的 direct policy 很稳，但 PPO 可塑性不如 v3 的 heuristic-style 初始化。

## 8. 为什么 V5 没有超过 V3/V4

### 8.1 V2 BC-only 强，但 PPO 可塑性有限

v2 BC 的优势是闭环稳定，对 `base_model` 的 BC-only 胜率最高。但它已经偏向 long-horizon base-oriented 行为，PPO 从这个起点继续优化时，更容易在原有策略附近微调，而不是发现新的强 exploit。

相比之下，v3 BC-only 很弱，但 validation accuracy 高，提供了大量局部规则化动作先验。PPO 可以大幅修正它的状态分布偏移，因此从 v3 BC-only 到 v3 12M 的提升非常大：

| 版本 | BC-only vs base | PPO best vs base | 提升 |
|---|---:|---:|---:|
| V2 | 41.5% | 53.0% | +11.5 pct |
| V3 | 22.0% | 60.0% | +38.0 pct |
| V5 | 41.5% 起点 | 58.0% | +16.5 pct |

这说明 BC-only 胜率更像是“直接可用性”指标，不等价于“PPO 后上限”。

### 8.2 base-heavy curriculum 过窄

v5 早期几乎只围绕 `base_model` 和 base-oriented expert 训练。这符合本轮目标，但也带来一个副作用：策略学到的局面分布更窄，泛化压力不足。11M-13M 时 base 胜率达到本轮高点，但继续加入更多历史 checkpoint 后，base 胜率没有继续上升。

这说明当前 base-heavy 对手池可以把模型推到 56%-58%，但不足以产生超过 V3/V4 的新策略形态。

### 8.3 历史优秀 checkpoint 的加入时机有效，但收益有限

v5 没有一开始就加入历史强模型，而是在 6M 后逐步加入 v2 6M、v2 24M、v3 12M、v4 14M，并在 10M-14M 加入 v5 自身 checkpoint。这一设计确实让 10M 后胜率明显跃升：

| 阶段 | vs base_model |
|---|---:|
| 8M | 45.0% |
| 10M | 50.0% |
| 11M | 57.0% |
| 12M | 58.0% |

但收益在 12M 左右饱和。继续加入更多历史/自身 checkpoint 后，训练目标变复杂，反而可能削弱了对 `base_model` 的专门适应。

### 8.4 reward 与胜率不完全一致

v5 的 reward 在 12M-16M 区间保持较高水平，但对战胜率并不单调：

- 12M reward 区间均值较高，base 胜率也最高。
- 14M-16M reward 仍高，但 base 胜率下降到 51.0%-50.5%。
- 20M reward 没有塌陷，但 base 胜率只有 52.5%。

这说明当前 reward shaping 更能反映城市、燃料、存活等训练健康度，但不能直接替代 100-seed 胜率评估。

## 9. 后续建议

1. 保留 v5 12M，但不要作为当前最优主模型。

   v5 12M 是 v5 内部最强 checkpoint，对 `base_model` 58.0%。但当前横向比较中，v3 12M 和 v4 14M 对 `base_model` 都是 60.0%，且 v3 综合表现更好。

2. 后续冲击 75% 不建议继续从 v2 BC-only 起步。

   v5 说明最强 BC-only 起点并没有带来最高 PPO 上限。更有价值的起点是 v3 12M 或 v4 14M 这类 PPO 后已经形成强对局策略的 checkpoint。

3. 如果目标只看 `base_model`，应从 v3 12M 或 v4 14M 分叉做短程低学习率专项微调。

   建议在 0.5M-1M 间隔保存 checkpoint，并周期性做小规模 seed 评估，而不是固定长训到 20M 后再评估。

4. opponent pool 不应过早变宽。

   v5 的 11M-12M 表现最好，说明历史对手和 self-play 的加入是有用的；但继续扩大后没有收益。后续可以维持 70%-80% `base_model`，少量 `long_horizon_vs_base` 和最佳自身 checkpoint，避免过多异质历史模型同时进入。

5. 需要更贴近胜负的训练信号。

   如果目标是 75% base 胜率，当前 reward shaping 的优化方向可能不足。建议提高 win/loss、city tile diff、资源压制等和最终胜率更相关的权重，或者引入评估驱动的 checkpoint selection。

## 10. 总结

v5 完整执行了“直接使用 v2 最强 BC-only 起点 + 保守 PPO + base-focused curriculum + 历史优秀 checkpoint”的方案。训练和评估都已完成，最佳 checkpoint 是：

`models_imitation/finetuned_v5/bc_v5_base_focused_12000000.zip`

最终结果：

- v5 最佳：`12M`
- vs `base_model`：58.0% (116/200)
- vs `heuristic`：33.0% (66/200)
- 双对手平均：45.50%

本轮没有达到 75% 目标，也没有超过 v3/v4 在 `base_model` 上的 60.0%。最重要的经验是：BC-only 强度和 PPO 后上限并不一致。v2 BC 更稳，但 v3-style 初始化和 12M 附近的保守 PPO 修正窗口，仍然是当前最有效的方向。
