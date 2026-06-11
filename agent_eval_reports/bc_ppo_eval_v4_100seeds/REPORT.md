# BC+PPO v4 100-Seed 训练与评估报告

## 1. 实验目标

v4 基于 v3 报告中的结论设计：v3 的 `heuristic_model` 主导数据虽然 BC-only 很弱，但 PPO 微调后可塑性强；v2 的 long-horizon 专家池则更适合产生稳定的 BC closed-loop 行为。因此 v4 尝试组合三版优点：

- 继承 v1 的专家多样性，但继续使用 masked legal action，避免 v1 的 illegal/skipped 数据问题。
- 继承 v2 的 long-horizon 主体，提高早期扩张和长程决策能力。
- 保留 v3 的 `heuristic_model` 规则先验和保守 PPO 参数。
- 加入 v3 最佳 checkpoint `12M` 作为少量历史强策略来源。

主要目录：

- BC 数据：`datasets/imitation/v4_balanced_expert_seed5000.npz`
- BC 模型：`models_imitation/bc_v4_balanced_expert_seed5000.zip`
- PPO 模型：`models_imitation/finetuned_v4/`
- 评估结果：`agent_eval_reports/bc_ppo_eval_v4_100seeds/`

## 2. BC 专家数据

数据集报告：`datasets/imitation/v4_balanced_expert_seed5000.report.json`

采集设置：

| 项目 | 数值 |
|---|---:|
| episodes requested | 3500 |
| episodes completed | 3500 |
| opponent | `model:models/base_model.zip` |
| reward mode | `competitive` |
| seed | 5000 |
| max samples | 5,000,000 |
| 有效样本数 | 4,853,537 |
| 总决策数 | 4,853,537 |
| skipped illegal | 0 |
| skipped missing | 0 |
| illegal/missing rate | 0.0% |
| action 来源 | `model_masked_predict` |

v4 的目标权重来自 v3 报告建议：`long_horizon_vs_base 0.35`、`long_horizon_vs_heuristic 0.20`、`heuristic_model 0.25`、`long_horizon_vs_base_gamma9993_slow 0.15`、v3 最佳 12M checkpoint `0.05`。

实际样本构成如下。由于不同专家的 episode 长度不同，最终样本占比不完全等于设定权重：

| 专家 | 设定权重 | episode 数 | 有效样本数 | 样本占比 |
|---|---:|---:|---:|---:|
| `long_horizon_vs_base` | 0.35 | 1297 | 2,433,469 | 50.1% |
| `long_horizon_vs_heuristic` | 0.20 | 657 | 1,038,246 | 21.4% |
| `heuristic_model` | 0.25 | 859 | 1,003,072 | 20.7% |
| `long_horizon_vs_base_gamma9993_slow` | 0.15 | 520 | 262,931 | 5.4% |
| `bc_heuristic_model_oriented_v3_12000000` | 0.05 | 167 | 115,819 | 2.4% |

关键观察：v4 实际样本中 `long_horizon_vs_base` 占比达到 50.1%，高于设定的 35%。这说明该专家平均 episode 更长、产生更多决策样本。v4 因此比预期更偏向 base-oriented long-horizon 数据。

## 3. BC 预训练

BC 输出模型：`models_imitation/bc_v4_balanced_expert_seed5000.zip`

BC 参数：

| 参数 | 值 |
|---|---:|
| train samples | 4,610,860 |
| validation samples | 242,677 |
| epochs | 500 |
| batch size | 4096 |
| eval batch size | 16384 |
| learning rate | 0.0001 |
| validation fraction | 0.05 |
| early stop patience | 12 |
| restore best | True |
| max grad norm | 0.5 |
| seed | 6000 |
| device | `auto` |

最终 BC 指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.3662 |
| train accuracy | 85.91% |
| validation loss | 0.3682 |
| validation accuracy | 85.90% |

v4 的 BC accuracy 约 85.90%，低于 v3 的 90.25%，但高于/接近 v2 的 84.77%。这符合预期：v4 专家池更混合，标签分布更复杂，动作分类更难；但这种复杂性可能提升 PPO 后的泛化。

## 4. BC-only 评估

BC-only 100-seed 结果：

| 对手 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 |
|---|---:|---:|---:|---:|---:|
| `base_model` | 59/141/0 | 29.5% | 24.0% | 35.0% | 1.84 |
| `heuristic` | 36/164/0 | 18.0% | 12.0% | 24.0% | 1.97 |

横向比较：

| 版本 | vs base_model | vs heuristic | 结论 |
|---|---:|---:|---|
| v2 BC-only | 41.5% | 18.5% | 最强 BC-only，long-horizon 数据最适合直接闭环 |
| v3 BC-only | 22.0% | 10.5% | 最弱 BC-only，但 PPO 可塑性强 |
| v4 BC-only | 29.5% | 18.0% | 比 v3 明显恢复，但仍弱于 v2 |

v4 BC-only 对 `base_model` 没有达到 v2 水平，说明专家池虽然更强、更干净，但 BC-only 仍受限于混专家标签冲突和闭环状态分布偏移。

## 5. PPO 微调流程

PPO 从 v4 BC 模型 warm start，输出到 `models_imitation/finetuned_v4/`。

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

训练流程：

| 阶段 | 输入 | 输出 | learning rate | opponent pool |
|---|---|---|---:|---|
| BC -> 2M | BC | `2M` | 5e-5 | base-heavy + heuristic |
| 2M -> 4M | 2M | `4M` | 2.5e-5 | base-heavy + heuristic |
| 4M -> 6M | 4M | `6M` | 2.5e-5 | base-heavy + v3 12M + v4 self-play |
| 6M -> 8M | 6M | `8M` | 1e-5 | base + heuristic + v3 12M + long_horizon_vs_base |
| 8M -> 10M | 8M | `10M` | 1e-5 | self-play + long-horizon experts |
| 10M -> 11M | 10M | `11M` | 7.5e-6 | dense checkpoint region |
| 11M -> 12M | 11M | `12M` | 7.5e-6 | dense checkpoint region |
| 12M -> 13M | 12M | `13M` | 7.5e-6 | dense checkpoint region |
| 13M -> 14M | 13M | `14M` | 7.5e-6 | dense checkpoint region |
| 14M -> 16M | 14M | `16M` | 5e-6 | low LR, mixed strong opponents |
| 16M -> 18M | 16M | `18M` | 5e-6 | low LR, mixed strong opponents |
| 18M -> 20M | 18M | `20M` | 5e-6 | low LR, mixed strong opponents |

v4 按照 v3 报告建议在 10M-14M 周围保存密集 checkpoint，以验证 v3 中 12M 附近最佳的现象是否复现。

## 6. 训练奖励曲线

完整曲线文件：

- `models_imitation/finetuned_v4/bc_v4_balanced_expert_full_reward_curve.csv`
- `models_imitation/finetuned_v4/bc_v4_balanced_expert_full_reward_curve_summary.csv`
- `models_imitation/finetuned_v4/bc_v4_balanced_expert_full_reward_curve.png`
- `models_imitation/finetuned_v4/bc_v4_balanced_expert_full_reward_curve.svg`

分段 reward：

| 区间 | 平均 reward | 最大 reward | 末尾 reward |
|---|---:|---:|---:|
| `0-2M` | 26.23 | 29.4 | 26.4 |
| `2-4M` | 27.27 | 30.1 | 28.7 |
| `4-6M` | 30.99 | 34.4 | 32.6 |
| `6-8M` | 31.48 | 34.8 | 32.2 |
| `8-10M` | 30.96 | 34.4 | 31.0 |
| `10-11M` | 31.83 | 33.8 | 32.5 |
| `11-12M` | 33.34 | 36.2 | 33.6 |
| `12-13M` | 32.96 | 35.0 | 34.1 |
| `13-14M` | 33.87 | 35.2 | 33.1 |
| `14-16M` | 33.97 | 36.9 | 33.1 |
| `16-18M` | 33.46 | 36.8 | 33.8 |
| `18-20M` | 33.30 | 35.7 | 32.9 |

reward 曲线显示 v4 在 11M-16M 期间 reward 明显高于早期阶段，14M-16M 区间均值最高，达到 33.97。这与最终评估中 14M 表现最好基本一致。

## 7. 100-Seed 全 checkpoint 评估

每个 checkpoint 分别对战 `base_model` 和 `heuristic`，每个对手 100 seeds，正反手各一局，因此每个 checkpoint 每个对手 200 局。

### 7.1 综合排名

| 排名 | Checkpoint | vs base_model | vs heuristic | 双对手平均 | 平均城市格数 |
|---:|---|---:|---:|---:|---:|
| 1 | `14M` | 60.0% (120/200) | 36.0% (72/200) | 48.0% | 4.22 |
| 2 | `16M` | 57.5% (115/200) | 34.5% (69/200) | 46.0% | 3.74 |
| 3 | `6M` | 54.5% (109/200) | 36.5% (73/200) | 45.5% | 4.13 |
| 4 | `13M` | 53.0% (106/200) | 37.0% (74/200) | 45.0% | 3.83 |
| 5 | `10M` | 54.0% (108/200) | 35.0% (70/200) | 44.5% | 3.72 |
| 6 | `18M` | 53.0% (106/200) | 36.0% (72/200) | 44.5% | 3.98 |
| 7 | `12M` | 54.0% (108/200) | 34.0% (68/200) | 44.0% | 3.84 |
| 8 | `20M` | 53.0% (106/200) | 34.0% (68/200) | 43.5% | 3.43 |
| 9 | `11M` | 52.0% (104/200) | 35.0% (70/200) | 43.5% | 3.42 |
| 10 | `8M` | 48.0% (96/200) | 31.0% (62/200) | 39.5% | 3.18 |
| 11 | `4M` | 52.5% (105/200) | 24.0% (48/200) | 38.2% | 2.69 |
| 12 | `2M` | 43.5% (87/200) | 27.5% (55/200) | 35.5% | 2.71 |

### 7.2 按训练步数展开

| Checkpoint | vs base_model | vs heuristic | 双对手平均 | base agent0/agent1 | heuristic agent0/agent1 |
|---|---:|---:|---:|---:|---:|
| `2M` | 43.5% | 27.5% | 35.5% | 35.0%/52.0% | 24.0%/31.0% |
| `4M` | 52.5% | 24.0% | 38.2% | 50.0%/55.0% | 20.0%/28.0% |
| `6M` | 54.5% | 36.5% | 45.5% | 47.0%/62.0% | 38.0%/35.0% |
| `8M` | 48.0% | 31.0% | 39.5% | 43.0%/53.0% | 32.0%/30.0% |
| `10M` | 54.0% | 35.0% | 44.5% | 49.0%/59.0% | 33.0%/37.0% |
| `11M` | 52.0% | 35.0% | 43.5% | 50.0%/54.0% | 36.0%/34.0% |
| `12M` | 54.0% | 34.0% | 44.0% | 50.0%/58.0% | 35.0%/33.0% |
| `13M` | 53.0% | 37.0% | 45.0% | 55.0%/51.0% | 38.0%/36.0% |
| `14M` | 60.0% | 36.0% | 48.0% | 60.0%/60.0% | 36.0%/36.0% |
| `16M` | 57.5% | 34.5% | 46.0% | 57.0%/58.0% | 35.0%/34.0% |
| `18M` | 53.0% | 36.0% | 44.5% | 45.0%/61.0% | 38.0%/34.0% |
| `20M` | 53.0% | 34.0% | 43.5% | 49.0%/57.0% | 29.0%/39.0% |

## 8. 关键结论

### 最佳综合 checkpoint：`14M`

`14M` 的双对手平均胜率为 48.0%：对 `base_model` 为 60.0%，对 `heuristic` 为 36.0%。

### 对 base_model 最强：`14M`

`14M` 对 `base_model` 取得 120/200 胜，胜率 60.0%。

### 对 heuristic 最强：`13M`

`13M` 对 `heuristic` 取得 74/200 胜，胜率 37.0%。

## 9. 与 v3 对比

v3 最佳 checkpoint 是 12M：

- vs `base_model`：60.0%。
- vs `heuristic`：41.0%。
- 双对手平均：50.5%。

v4 最佳 checkpoint 是 `14M`：

- vs `base_model`：60.0%。
- vs `heuristic`：36.0%。
- 双对手平均：48.0%。

v4 的结果没有超过 v3。虽然 v4 的 BC-only 比 v3 明显更好，但 PPO 后最佳结果反而低于 v3。这说明 v4 的专家池更适合生成稳定 BC 行为，却没有提供 v3 那种强 PPO 可塑性。

可能原因：

1. 实际样本分布过度偏向 `long_horizon_vs_base`，其样本占比达到 50.1%，高于预期 35%。这增强了 base 方向，但可能削弱了 heuristic 泛化。
2. v4 的混专家标签更复杂，BC accuracy 低于 v3，PPO 初始策略虽然更稳，但局部动作先验不如 v3 那样容易被 PPO 放大。
3. 对手池较早加入 v3 12M、long-horizon 专家和 self-play，训练目标更复杂，可能没有像 v3 那样在 12M 形成尖锐的 base/heuristic 共同最优点。
4. v4 在 14M 达到 base 60.0%，说明 base 对抗方向是有效的；但 heuristic 最高只有 37.0%，拖低综合表现。

## 10. 后续优化建议

1. 保留 v4 的 BC 数据设计方向，但控制实际样本占比。

   当前 `long_horizon_vs_base` 实际占比过高。下一轮可以降低其 episode 权重，或按样本数做截断/重采样，使最终样本分布更接近设计值。

2. 回到 v3 的 PPO curriculum 做对照。

   v4 的数据更平衡，但 PPO 对手池更复杂。建议用 v4 BC 模型跑一组 v3-style curriculum，验证是数据问题还是 PPO curriculum 问题。

3. 保留 14M 作为 v4 最佳候选。

   v4 的 14M 同时拥有 base 60.0%、heuristic 36.0%，是 v4 最稳的 checkpoint。若要继续微调，建议从 14M 出发，而不是 20M。

4. 针对 heuristic 泛化单独补训。

   v4 的主要短板是 heuristic 胜率没有超过 v3。可以从 14M 出发，用更高比例 `heuristic`、`long_horizon_vs_heuristic`、v3 12M 和 v4 14M self-play 做 2M-4M 低学习率补训。

5. 继续采用密集 checkpoint。

   v4 证明密集保存有价值：最佳点出现在 14M，而不是固定的 12M 或 20M。后续建议在最佳附近每 0.5M-1M 保存。

## 11. 总结

v4 完整执行了 v3 报告建议的组合方案：使用更平衡的专家池、masked 数据、v3 风格保守 PPO 参数，并在 10M-14M 附近密集保存 checkpoint。

最终结果：

- BC-only：base 29.5%，heuristic 18.0%，优于 v3 BC-only，但弱于 v2 BC-only。
- PPO 最佳：`14M`，base 60.0%，heuristic 36.0%，双对手平均 48.0%。
- v4 没有超过 v3 的 12M 综合结果，但验证了 long-horizon 主体可以恢复 BC-only 稳定性，并在 base_model 上达到 60.0%。

下一步最有价值的方向是：以 v4 14M 或 v3 12M 为起点，做更聚焦的 heuristic 泛化补训，而不是继续无差别拉长训练步数。
