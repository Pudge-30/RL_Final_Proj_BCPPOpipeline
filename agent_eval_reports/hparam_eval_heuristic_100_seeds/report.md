# 超参数模型对抗 heuristic 评估报告（100 seeds）

## 1. 评估概览

本报告基于 `agent_eval_reports/hparam_eval_heuristic_100_seeds/results.json` 的 100-seed 评估结果生成。
对手为 `heuristic`；每个候选模型使用 100 个随机 seed，正反手各一局，因此每个候选 200 局，总计 1800 局。

综合表现最好的是 `long_horizon_vs_heuristic`，战绩 78/122/0，综合胜率 39.0%。
先后手最均衡的是 `explore_vs_base`，agent0/agent1 胜率差值为 2.0%。
平均城市格数最高的是 `long_horizon_vs_heuristic`，达到 4.24。

## 2. 综合排名

| 排名 | 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 | 平均步数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `long_horizon_vs_heuristic` | 78/122/0 | 39.0% | 38.0% | 40.0% | 4.24 | 303.0 |
| 2 | `long_horizon_vs_base` | 69/131/0 | 34.5% | 30.0% | 39.0% | 3.81 | 310.9 |
| 3 | `stable_vs_heuristic` | 55/145/0 | 27.5% | 25.0% | 30.0% | 3.04 | 289.4 |
| 4 | `explore_vs_base` | 48/152/0 | 24.0% | 23.0% | 25.0% | 2.63 | 275.4 |
| 5 | `stable_vs_base` | 48/152/0 | 24.0% | 22.0% | 26.0% | 2.40 | 272.3 |
| 6 | `long_horizon_vs_empty` | 46/154/0 | 23.0% | 21.0% | 25.0% | 2.90 | 285.8 |
| 7 | `stable_vs_empty` | 34/166/0 | 17.0% | 15.0% | 19.0% | 2.04 | 276.7 |
| 8 | `explore_vs_heuristic` | 31/169/0 | 15.5% | 17.0% | 14.0% | 1.91 | 268.2 |
| 9 | `explore_vs_empty` | 28/172/0 | 14.0% | 16.0% | 12.0% | 1.75 | 264.8 |

## 3. 关键结论

### 首选模型：`long_horizon_vs_heuristic`

`long_horizon_vs_heuristic` 对 `heuristic` 取得 78/200 胜，综合胜率 39.0%，作为 agent0 胜率 38.0%，作为 agent1 胜率 40.0%。

### 最均衡模型：`explore_vs_base`

`explore_vs_base` 的 agent0/agent1 胜率分别为 23.0% / 25.0%，差值 2.0%。

### 风险最高模型：`explore_vs_empty`

`explore_vs_empty` 当前战绩 28/172/0，综合胜率 14.0%，排名末位。

## 4. 系列对比

### Explore

该系列共 3 个模型，平均综合胜率 17.8%，平均城市格数 2.10。组内最佳为 `explore_vs_base`，战绩 48/152/0，综合胜率 24.0%。

### Long Horizon

该系列共 1 个模型，平均综合胜率 23.0%，平均城市格数 2.90。组内最佳为 `long_horizon_vs_empty`，战绩 46/154/0，综合胜率 23.0%。

### Long Horizon vs Base

该系列共 1 个模型，平均综合胜率 34.5%，平均城市格数 3.81。组内最佳为 `long_horizon_vs_base`，战绩 69/131/0，综合胜率 34.5%。

### Long Horizon vs Heuristic

该系列共 1 个模型，平均综合胜率 39.0%，平均城市格数 4.24。组内最佳为 `long_horizon_vs_heuristic`，战绩 78/122/0，综合胜率 39.0%。

### Stable

该系列共 2 个模型，平均综合胜率 20.5%，平均城市格数 2.22。组内最佳为 `stable_vs_base`，战绩 48/152/0，综合胜率 24.0%。

### Stable vs Heuristic

该系列共 1 个模型，平均综合胜率 27.5%，平均城市格数 3.04。组内最佳为 `stable_vs_heuristic`，战绩 55/145/0，综合胜率 27.5%。

## 5. 训练对手对比

| 训练对手 | 模型数 | 平均综合胜率 | 组内最佳 |
|---|---:|---:|---|
| `base_model` | 3 | 27.5% | `long_horizon_vs_base` (69/200) |
| `empty` | 3 | 18.0% | `long_horizon_vs_empty` (46/200) |
| `heuristic` | 3 | 27.3% | `long_horizon_vs_heuristic` (78/200) |

## 6. 先后手偏差分析

| 模型 | agent0 胜率 | agent1 胜率 | 差值(agent1-agent0) |
|---|---:|---:|---:|
| `long_horizon_vs_base` | 30.0% | 39.0% | 9.0% |
| `stable_vs_heuristic` | 25.0% | 30.0% | 5.0% |
| `stable_vs_base` | 22.0% | 26.0% | 4.0% |
| `long_horizon_vs_empty` | 21.0% | 25.0% | 4.0% |
| `stable_vs_empty` | 15.0% | 19.0% | 4.0% |
| `explore_vs_empty` | 16.0% | 12.0% | -4.0% |
| `explore_vs_heuristic` | 17.0% | 14.0% | -3.0% |
| `long_horizon_vs_heuristic` | 38.0% | 40.0% | 2.0% |
| `explore_vs_base` | 23.0% | 25.0% | 2.0% |

## 7. 推荐选择

如果目标是提升当前对手胜率，建议优先考虑：

1. `long_horizon_vs_heuristic`：78/200 胜，综合胜率 39.0%，agent0/agent1 为 38.0% / 40.0%。
2. `long_horizon_vs_base`：69/200 胜，综合胜率 34.5%，agent0/agent1 为 30.0% / 39.0%。
3. `stable_vs_heuristic`：55/200 胜，综合胜率 27.5%，agent0/agent1 为 25.0% / 30.0%。

## 8. 后续实验建议

建议优先抽查排名前三和先后手差异最大的模型 replay，重点看早期建城、夜晚燃料、单位卡死、研究节奏和终局资源转换。
如需提交前验证，可对首选模型追加更多 seed 或做交叉对局。
