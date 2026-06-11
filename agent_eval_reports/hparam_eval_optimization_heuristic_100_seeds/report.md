# Optimization 模型对抗 heuristic 评估报告（100 seeds）

## 1. 评估概览

本报告基于 `agent_eval_reports/hparam_eval_optimization_heuristic_100_seeds/results.json` 的 100-seed 评估结果生成。
对手为 `heuristic`；每个候选模型使用 100 个随机 seed，正反手各一局，因此每个候选 200 局，总计 3600 局。

综合表现最好的是 `long_horizon_vs_heuristic_nsteps16384`，战绩 56/144/0，综合胜率 28.0%。
先后手最均衡的是 `stable_vs_heuristic_low_entropy`，agent0/agent1 胜率差值为 1.0%。
平均城市格数最高的是 `long_horizon_vs_heuristic_nsteps16384`，达到 3.06。

## 2. 综合排名

| 排名 | 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 | 平均步数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `long_horizon_vs_heuristic_nsteps16384` | 56/144/0 | 28.0% | 25.0% | 31.0% | 3.06 | 335.1 |
| 2 | `long_horizon_vs_heuristic_clip008_lowent` | 53/147/0 | 26.5% | 25.0% | 28.0% | 2.43 | 330.6 |
| 3 | `long_horizon_vs_heuristic_long15m_balanced` | 50/150/0 | 25.0% | 18.0% | 32.0% | 2.94 | 338.1 |
| 4 | `long_horizon_vs_heuristic_lr2e4_ent015` | 49/151/0 | 24.5% | 23.0% | 26.0% | 2.33 | 338.2 |
| 5 | `long_horizon_vs_heuristic_lr1e4_clip012` | 48/152/0 | 24.0% | 22.0% | 26.0% | 2.34 | 338.4 |
| 6 | `long_horizon_vs_heuristic_clip020_ent02` | 47/153/0 | 23.5% | 17.0% | 30.0% | 2.29 | 344.2 |
| 7 | `stable_vs_heuristic_clip012_lowent` | 45/155/0 | 22.5% | 19.0% | 26.0% | 2.40 | 341.9 |
| 8 | `long_horizon_vs_heuristic_gamma9985_fast` | 45/155/0 | 22.5% | 24.0% | 21.0% | 2.21 | 340.1 |
| 9 | `long_horizon_vs_heuristic_gamma9997_slow` | 43/157/0 | 21.5% | 19.0% | 24.0% | 2.28 | 331.2 |
| 10 | `stable_vs_heuristic_gamma998_slow` | 38/162/0 | 19.0% | 18.0% | 20.0% | 2.08 | 349.1 |
| 11 | `stable_vs_heuristic_long15m_mid` | 33/167/0 | 16.5% | 13.0% | 20.0% | 1.78 | 352.6 |
| 12 | `stable_vs_heuristic_nsteps8192` | 32/168/0 | 16.0% | 19.0% | 13.0% | 1.69 | 347.0 |
| 13 | `long_horizon_vs_heuristic_nsteps4096_reactive` | 31/169/0 | 15.5% | 14.0% | 17.0% | 1.90 | 342.1 |
| 14 | `stable_vs_heuristic_low_entropy` | 25/175/0 | 12.5% | 13.0% | 12.0% | 1.44 | 349.8 |
| 15 | `stable_vs_heuristic_gamma995_fast` | 24/176/0 | 12.0% | 10.0% | 14.0% | 1.51 | 349.0 |
| 16 | `stable_vs_heuristic_clip022_ent03` | 24/176/0 | 12.0% | 11.0% | 13.0% | 1.42 | 349.8 |
| 17 | `stable_vs_heuristic_balanced_ent02` | 23/177/0 | 11.5% | 10.0% | 13.0% | 1.48 | 347.6 |
| 18 | `stable_vs_heuristic_nsteps2048_reactive` | 17/183/0 | 8.5% | 5.0% | 12.0% | 1.16 | 347.5 |

## 3. 关键结论

### 首选模型：`long_horizon_vs_heuristic_nsteps16384`

`long_horizon_vs_heuristic_nsteps16384` 对 `heuristic` 取得 56/200 胜，综合胜率 28.0%，作为 agent0 胜率 25.0%，作为 agent1 胜率 31.0%。

### 最均衡模型：`stable_vs_heuristic_low_entropy`

`stable_vs_heuristic_low_entropy` 的 agent0/agent1 胜率分别为 13.0% / 12.0%，差值 -1.0%。

### 风险最高模型：`stable_vs_heuristic_nsteps2048_reactive`

`stable_vs_heuristic_nsteps2048_reactive` 当前战绩 17/183/0，综合胜率 8.5%，排名末位。

## 4. 系列对比

### Long Horizon vs Heuristic

该系列共 9 个模型，平均综合胜率 23.4%，平均城市格数 2.42。组内最佳为 `long_horizon_vs_heuristic_nsteps16384`，战绩 56/144/0，综合胜率 28.0%。

### Stable vs Heuristic

该系列共 9 个模型，平均综合胜率 14.5%，平均城市格数 1.66。组内最佳为 `stable_vs_heuristic_clip012_lowent`，战绩 45/155/0，综合胜率 22.5%。

## 5. 训练对手对比

| 训练对手 | 模型数 | 平均综合胜率 | 组内最佳 |
|---|---:|---:|---|
| `heuristic` | 18 | 19.0% | `long_horizon_vs_heuristic_nsteps16384` (56/200) |

## 6. 先后手偏差分析

| 模型 | agent0 胜率 | agent1 胜率 | 差值(agent1-agent0) |
|---|---:|---:|---:|
| `long_horizon_vs_heuristic_long15m_balanced` | 18.0% | 32.0% | 14.0% |
| `long_horizon_vs_heuristic_clip020_ent02` | 17.0% | 30.0% | 13.0% |
| `stable_vs_heuristic_clip012_lowent` | 19.0% | 26.0% | 7.0% |
| `stable_vs_heuristic_long15m_mid` | 13.0% | 20.0% | 7.0% |
| `stable_vs_heuristic_nsteps2048_reactive` | 5.0% | 12.0% | 7.0% |
| `long_horizon_vs_heuristic_nsteps16384` | 25.0% | 31.0% | 6.0% |
| `stable_vs_heuristic_nsteps8192` | 19.0% | 13.0% | -6.0% |
| `long_horizon_vs_heuristic_gamma9997_slow` | 19.0% | 24.0% | 5.0% |
| `long_horizon_vs_heuristic_lr1e4_clip012` | 22.0% | 26.0% | 4.0% |
| `stable_vs_heuristic_gamma995_fast` | 10.0% | 14.0% | 4.0% |
| `long_horizon_vs_heuristic_clip008_lowent` | 25.0% | 28.0% | 3.0% |
| `long_horizon_vs_heuristic_lr2e4_ent015` | 23.0% | 26.0% | 3.0% |
| `long_horizon_vs_heuristic_gamma9985_fast` | 24.0% | 21.0% | -3.0% |
| `long_horizon_vs_heuristic_nsteps4096_reactive` | 14.0% | 17.0% | 3.0% |
| `stable_vs_heuristic_balanced_ent02` | 10.0% | 13.0% | 3.0% |
| `stable_vs_heuristic_gamma998_slow` | 18.0% | 20.0% | 2.0% |
| `stable_vs_heuristic_clip022_ent03` | 11.0% | 13.0% | 2.0% |
| `stable_vs_heuristic_low_entropy` | 13.0% | 12.0% | -1.0% |

## 7. 推荐选择

如果目标是提升当前对手胜率，建议优先考虑：

1. `long_horizon_vs_heuristic_nsteps16384`：56/200 胜，综合胜率 28.0%，agent0/agent1 为 25.0% / 31.0%。
2. `long_horizon_vs_heuristic_clip008_lowent`：53/200 胜，综合胜率 26.5%，agent0/agent1 为 25.0% / 28.0%。
3. `long_horizon_vs_heuristic_long15m_balanced`：50/200 胜，综合胜率 25.0%，agent0/agent1 为 18.0% / 32.0%。

## 8. 后续实验建议

建议优先抽查排名前三和先后手差异最大的模型 replay，重点看早期建城、夜晚燃料、单位卡死、研究节奏和终局资源转换。
如需提交前验证，可对首选模型追加更多 seed 或做交叉对局。
