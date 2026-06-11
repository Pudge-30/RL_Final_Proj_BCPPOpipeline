# Optimization 模型对抗 base_model 评估报告（100 seeds）

## 1. 评估概览

本报告基于 `agent_eval_reports/hparam_eval_optimization_base_100_seeds/results.json` 的 100-seed 评估结果生成。
对手为 `base_model`；每个候选模型使用 100 个随机 seed，正反手各一局，因此每个候选 200 局，总计 1800 局。

综合表现最好的是 `long_horizon_vs_base_gamma9993_slow`，战绩 106/94/0，综合胜率 53.0%。
先后手最均衡的是 `long_horizon_vs_base_lr3e4_fast`，agent0/agent1 胜率差值为 2.0%。
平均城市格数最高的是 `long_horizon_vs_base_gamma9993_slow`，达到 3.46。

## 2. 综合排名

| 排名 | 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 | 平均步数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `long_horizon_vs_base_gamma9993_slow` | 106/94/0 | 53.0% | 48.0% | 58.0% | 3.46 | 303.9 |
| 2 | `long_horizon_vs_base_gamma9985_fast` | 95/105/0 | 47.5% | 44.0% | 51.0% | 1.45 | 313.4 |
| 3 | `long_horizon_vs_base_lr3e4_fast` | 94/106/0 | 47.0% | 46.0% | 48.0% | 1.76 | 317.8 |
| 4 | `long_horizon_vs_base_lr2e4_balanced` | 93/107/0 | 46.5% | 44.0% | 49.0% | 1.67 | 321.6 |
| 5 | `long_horizon_vs_base_clip018_ent015` | 88/112/0 | 44.0% | 41.0% | 47.0% | 1.63 | 316.6 |
| 6 | `long_horizon_vs_base_nsteps4096_reactive` | 83/117/0 | 41.5% | 38.0% | 45.0% | 1.31 | 326.8 |
| 7 | `long_horizon_vs_base_clip012_lowent` | 82/118/0 | 41.0% | 37.0% | 45.0% | 1.42 | 321.3 |
| 8 | `long_horizon_vs_base_lr1e4_conservative` | 81/119/0 | 40.5% | 39.0% | 42.0% | 1.73 | 311.3 |
| 9 | `long_horizon_vs_base_nsteps16384_smooth` | 76/124/0 | 38.0% | 31.0% | 45.0% | 1.75 | 315.7 |

## 3. 关键结论

### 首选模型：`long_horizon_vs_base_gamma9993_slow`

`long_horizon_vs_base_gamma9993_slow` 对 `base_model` 取得 106/200 胜，综合胜率 53.0%，作为 agent0 胜率 48.0%，作为 agent1 胜率 58.0%。

### 最均衡模型：`long_horizon_vs_base_lr3e4_fast`

`long_horizon_vs_base_lr3e4_fast` 的 agent0/agent1 胜率分别为 46.0% / 48.0%，差值 2.0%。

### 风险最高模型：`long_horizon_vs_base_nsteps16384_smooth`

`long_horizon_vs_base_nsteps16384_smooth` 当前战绩 76/124/0，综合胜率 38.0%，排名末位。

## 4. 系列对比

### Long Horizon vs Base

该系列共 9 个模型，平均综合胜率 44.3%，平均城市格数 1.80。组内最佳为 `long_horizon_vs_base_gamma9993_slow`，战绩 106/94/0，综合胜率 53.0%。

## 5. 训练对手对比

| 训练对手 | 模型数 | 平均综合胜率 | 组内最佳 |
|---|---:|---:|---|
| `base_model` | 9 | 44.3% | `long_horizon_vs_base_gamma9993_slow` (106/200) |

## 6. 先后手偏差分析

| 模型 | agent0 胜率 | agent1 胜率 | 差值(agent1-agent0) |
|---|---:|---:|---:|
| `long_horizon_vs_base_nsteps16384_smooth` | 31.0% | 45.0% | 14.0% |
| `long_horizon_vs_base_gamma9993_slow` | 48.0% | 58.0% | 10.0% |
| `long_horizon_vs_base_clip012_lowent` | 37.0% | 45.0% | 8.0% |
| `long_horizon_vs_base_gamma9985_fast` | 44.0% | 51.0% | 7.0% |
| `long_horizon_vs_base_nsteps4096_reactive` | 38.0% | 45.0% | 7.0% |
| `long_horizon_vs_base_clip018_ent015` | 41.0% | 47.0% | 6.0% |
| `long_horizon_vs_base_lr2e4_balanced` | 44.0% | 49.0% | 5.0% |
| `long_horizon_vs_base_lr1e4_conservative` | 39.0% | 42.0% | 3.0% |
| `long_horizon_vs_base_lr3e4_fast` | 46.0% | 48.0% | 2.0% |

## 7. 推荐选择

如果目标是提升当前对手胜率，建议优先考虑：

1. `long_horizon_vs_base_gamma9993_slow`：106/200 胜，综合胜率 53.0%，agent0/agent1 为 48.0% / 58.0%。
2. `long_horizon_vs_base_gamma9985_fast`：95/200 胜，综合胜率 47.5%，agent0/agent1 为 44.0% / 51.0%。
3. `long_horizon_vs_base_lr3e4_fast`：94/200 胜，综合胜率 47.0%，agent0/agent1 为 46.0% / 48.0%。

## 8. 后续实验建议

建议优先抽查排名前三和先后手差异最大的模型 replay，重点看早期建城、夜晚燃料、单位卡死、研究节奏和终局资源转换。
如需提交前验证，可对首选模型追加更多 seed 或做交叉对局。
