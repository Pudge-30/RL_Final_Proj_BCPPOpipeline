# 超参数模型对抗 base_model 评估报告（100 seeds）

## 1. 评估概览

本报告基于 `agent_eval_reports/hparam_eval_base_100_seeds/results.json` 的 100-seed 评估结果生成。
对手为 `base_model`；每个候选模型使用 100 个随机 seed，正反手各一局，因此每个候选 200 局，总计 1800 局。

综合表现最好的是 `long_horizon_vs_base`，战绩 124/76/0，综合胜率 62.0%。
先后手最均衡的是 `explore_vs_empty`，agent0/agent1 胜率差值为 3.0%。
平均城市格数最高的是 `long_horizon_vs_base`，达到 5.82。

## 2. 综合排名

| 排名 | 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 | 平均步数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `long_horizon_vs_base` | 124/76/0 | 62.0% | 59.0% | 65.0% | 5.82 | 275.2 |
| 2 | `long_horizon_vs_heuristic` | 123/77/0 | 61.5% | 50.0% | 73.0% | 5.56 | 258.7 |
| 3 | `stable_vs_heuristic` | 94/106/0 | 47.0% | 44.0% | 50.0% | 3.77 | 267.3 |
| 4 | `long_horizon_vs_empty` | 89/111/0 | 44.5% | 40.0% | 49.0% | 3.44 | 267.9 |
| 5 | `stable_vs_base` | 87/113/0 | 43.5% | 46.0% | 41.0% | 3.40 | 257.3 |
| 6 | `explore_vs_base` | 87/113/0 | 43.5% | 45.0% | 42.0% | 3.29 | 244.5 |
| 7 | `explore_vs_heuristic` | 75/125/0 | 37.5% | 31.0% | 44.0% | 2.81 | 244.6 |
| 8 | `stable_vs_empty` | 69/131/0 | 34.5% | 32.0% | 37.0% | 2.70 | 254.5 |
| 9 | `explore_vs_empty` | 59/141/0 | 29.5% | 28.0% | 31.0% | 2.05 | 245.2 |

## 3. 关键结论

### 首选模型：`long_horizon_vs_base`

`long_horizon_vs_base` 对 `base_model` 取得 124/200 胜，综合胜率 62.0%，作为 agent0 胜率 59.0%，作为 agent1 胜率 65.0%。

### 最均衡模型：`explore_vs_empty`

`explore_vs_empty` 的 agent0/agent1 胜率分别为 28.0% / 31.0%，差值 3.0%。

### 风险最高模型：`explore_vs_empty`

`explore_vs_empty` 当前战绩 59/141/0，综合胜率 29.5%，排名末位。

## 4. 系列对比

### Explore

该系列共 3 个模型，平均综合胜率 36.8%，平均城市格数 2.71。组内最佳为 `explore_vs_base`，战绩 87/113/0，综合胜率 43.5%。

### Long Horizon

该系列共 1 个模型，平均综合胜率 44.5%，平均城市格数 3.44。组内最佳为 `long_horizon_vs_empty`，战绩 89/111/0，综合胜率 44.5%。

### Long Horizon vs Base

该系列共 1 个模型，平均综合胜率 62.0%，平均城市格数 5.82。组内最佳为 `long_horizon_vs_base`，战绩 124/76/0，综合胜率 62.0%。

### Long Horizon vs Heuristic

该系列共 1 个模型，平均综合胜率 61.5%，平均城市格数 5.56。组内最佳为 `long_horizon_vs_heuristic`，战绩 123/77/0，综合胜率 61.5%。

### Stable

该系列共 2 个模型，平均综合胜率 39.0%，平均城市格数 3.05。组内最佳为 `stable_vs_base`，战绩 87/113/0，综合胜率 43.5%。

### Stable vs Heuristic

该系列共 1 个模型，平均综合胜率 47.0%，平均城市格数 3.77。组内最佳为 `stable_vs_heuristic`，战绩 94/106/0，综合胜率 47.0%。

## 5. 训练对手对比

| 训练对手 | 模型数 | 平均综合胜率 | 组内最佳 |
|---|---:|---:|---|
| `base_model` | 3 | 49.7% | `long_horizon_vs_base` (124/200) |
| `empty` | 3 | 36.2% | `long_horizon_vs_empty` (89/200) |
| `heuristic` | 3 | 48.7% | `long_horizon_vs_heuristic` (123/200) |

## 6. 先后手偏差分析

| 模型 | agent0 胜率 | agent1 胜率 | 差值(agent1-agent0) |
|---|---:|---:|---:|
| `long_horizon_vs_heuristic` | 50.0% | 73.0% | 23.0% |
| `explore_vs_heuristic` | 31.0% | 44.0% | 13.0% |
| `long_horizon_vs_empty` | 40.0% | 49.0% | 9.0% |
| `long_horizon_vs_base` | 59.0% | 65.0% | 6.0% |
| `stable_vs_heuristic` | 44.0% | 50.0% | 6.0% |
| `stable_vs_base` | 46.0% | 41.0% | -5.0% |
| `stable_vs_empty` | 32.0% | 37.0% | 5.0% |
| `explore_vs_base` | 45.0% | 42.0% | -3.0% |
| `explore_vs_empty` | 28.0% | 31.0% | 3.0% |

## 7. 推荐选择

如果目标是提升当前对手胜率，建议优先考虑：

1. `long_horizon_vs_base`：124/200 胜，综合胜率 62.0%，agent0/agent1 为 59.0% / 65.0%。
2. `long_horizon_vs_heuristic`：123/200 胜，综合胜率 61.5%，agent0/agent1 为 50.0% / 73.0%。
3. `stable_vs_heuristic`：94/200 胜，综合胜率 47.0%，agent0/agent1 为 44.0% / 50.0%。

## 8. 后续实验建议

建议优先抽查排名前三和先后手差异最大的模型 replay，重点看早期建城、夜晚燃料、单位卡死、研究节奏和终局资源转换。
如需提交前验证，可对首选模型追加更多 seed 或做交叉对局。
