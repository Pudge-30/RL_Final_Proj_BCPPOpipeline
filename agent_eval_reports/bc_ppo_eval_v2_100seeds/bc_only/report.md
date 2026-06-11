# BC v2 100-Seed 评估报告

## 1. 评估对象

本报告总结纯 BC 模型 `bc_base_oriented_seed1000` 的 100-seed 评估结果。

模型路径：

`models_imitation/bc_base_oriented_seed1000.zip`

评估输出目录：

`agent_eval_reports/bc_ppo_eval_v2_100seeds/bc_only/`

评估方式：

- 对手：`base_model` 与 `heuristic`
- seed：0-99，共 100 个 seed
- 每个对手正反手各一局，因此每个对手共 200 局
- 结果文件：每个对手目录下的 `results.json`、`summary.json`、`summary.csv`

## 2. BC 数据与训练摘要

本模型使用新的 base-oriented 专家数据训练：

`datasets/imitation/base_oriented_weighted_seed1000.npz`

数据采集特征：

| 指标 | 数值 |
|---|---:|
| episodes | 3000 |
| samples | 4,192,859 |
| total decisions | 4,192,859 |
| skipped illegal | 0 |
| skipped missing | 0 |
| fallback steps | 0 |
| illegal/missing rate | 0.0% |

专家池与权重：

| 专家 | 权重 |
|---|---:|
| `models/long_horizon_vs_base.zip` | 0.35 |
| `models/long_horizon_vs_heuristic.zip` | 0.25 |
| `models_optimization/long_horizon_vs_base_gamma9993_slow.zip` | 0.20 |
| `models/heuristic_model.zip` | 0.20 |

有效样本分布：

| 专家 | 有效样本数 |
|---|---:|
| `long_horizon_vs_base` | 2,006,842 |
| `long_horizon_vs_heuristic` | 1,163,253 |
| `heuristic_model` | 706,434 |
| `long_horizon_vs_base_gamma9993_slow` | 316,330 |

相较 v1 数据，本轮最关键的变化是 model expert 采用 masked legal action 采样，`illegal_or_missing_rate` 从旧数据的 41.31% 降到 0.0%。这显著提高了专家样本利用率，并减少了 fallback action 对数据分布的污染。

BC 训练配置：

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
| seed | 2000 |
| opponent | `model:models/base_model.zip` |
| reward mode | `competitive` |

最终训练指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.3854 |
| train accuracy | 84.89% |
| validation loss | 0.3892 |
| validation accuracy | 84.77% |

训练集和验证集指标接近，说明没有明显过拟合；相比 v1 BC 的验证准确率约 80.79%，新版数据让 imitation accuracy 提升到约 84.77%。

## 3. 对 base_model 的 100-seed 结果

结果文件：

`agent_eval_reports/bc_ppo_eval_v2_100seeds/bc_only/base_model/summary.csv`

| 指标 | 数值 |
|---|---:|
| candidate as agent0 win rate | 40% |
| candidate as agent1 win rate | 43% |
| agent0 wins | 40/100 |
| agent1 wins | 43/100 |
| 总胜率 | 41.5% |
| 总胜场 | 83/200 |
| ties | 0 |
| avg city tiles as agent0 | 2.25 |
| avg city tiles as agent1 | 2.62 |

结论：新版纯 BC 对 `base_model` 的总胜率达到 41.5%。相比 v1 BC-only 对 `base_model` 的 35.0%，提升了 6.5 个百分点，说明 base-oriented 专家池和 masked 数据采集确实改善了纯 BC 初始化质量。

## 4. 对 heuristic 的 100-seed 结果

结果文件：

`agent_eval_reports/bc_ppo_eval_v2_100seeds/bc_only/heuristic/summary.csv`

| 指标 | 数值 |
|---|---:|
| candidate as agent0 win rate | 14% |
| candidate as agent1 win rate | 23% |
| agent0 wins | 14/100 |
| agent1 wins | 23/100 |
| 总胜率 | 18.5% |
| 总胜场 | 37/200 |
| ties | 0 |
| avg city tiles as agent0 | 2.00 |
| avg city tiles as agent1 | 2.34 |

结论：新版纯 BC 对 `heuristic` 的总胜率为 18.5%。相比 v1 BC-only 的 13.5%，提升了 5.0 个百分点。但绝对胜率仍然偏低，说明纯 BC 仍不能稳定复现强专家在长局面中的决策质量，尤其对 heuristic 的长期扩张和生存压力应对仍不足。

## 5. 总结

新版 `bc_base_oriented_seed1000` 纯 BC 模型明显优于 v1 BC：

| 模型 | 对 base_model 总胜率 | 对 heuristic 总胜率 |
|---|---:|---:|
| v1 `bc_multi_expert_weighted_seed1000` | 35.0% | 13.5% |
| v2 `bc_base_oriented_seed1000` | 41.5% | 18.5% |
| 提升 | +6.5 pp | +5.0 pp |

主要收益来自两点：

1. 专家池更偏向击败 `base_model`，其中 `long_horizon_vs_base` 权重最高。
2. model expert 采样修复为 masked legal action，消除了旧数据中 41.31% 的 illegal/skipped 问题。

不过，纯 BC 仍未达到可直接作为最终策略的强度。对 `base_model` 仍低于 50%，对 `heuristic` 仍低于 20%。下一步应使用该模型作为 PPO warm start，优先围绕 `base_model` 做分阶段微调，并在早期 checkpoint 做 100-seed 回归评估，避免 PPO 后期过拟合或性能回退。
