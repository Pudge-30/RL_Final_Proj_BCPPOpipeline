# 100-Seed 超参数模型 Top-5 选择报告

本报告综合以下四个目录的 100-seed 评估结果：

- `hparam_eval_base_100_seeds`（matrix 模型 vs base_model）
- `hparam_eval_heuristic_100_seeds`（matrix 模型 vs heuristic）
- `hparam_eval_optimization_base_100_seeds`（optimization 模型 vs base_model）
- `hparam_eval_optimization_heuristic_100_seeds`（optimization 模型 vs heuristic）

选择策略：

1. 从 optimization-vs-base 榜单取前 2 名；
2. 从 optimization-vs-heuristic 榜单取前 2 名；
3. 用 hparam matrix 双对手平均胜率最高的模型补足到 5 个。

## 入选模型

| 排名 | 模型 | 模型路径 | 入选理由 | 关键指标 |
|---:|---|---|---|---|
| 1 | `long_horizon_vs_base_gamma9993_slow` | `models_optimization/long_horizon_vs_base_gamma9993_slow.zip` | optimization 组对 base_model 胜率前列 | vs_base_model=53.0%, wins=106, matches=200 |
| 2 | `long_horizon_vs_base_gamma9985_fast` | `models_optimization/long_horizon_vs_base_gamma9985_fast.zip` | optimization 组对 base_model 胜率前列 | vs_base_model=47.5%, wins=95, matches=200 |
| 3 | `long_horizon_vs_heuristic_nsteps16384` | `models_optimization/long_horizon_vs_heuristic_nsteps16384.zip` | optimization 组对 heuristic 胜率前列 | vs_heuristic=28.0%, wins=56, matches=200 |
| 4 | `long_horizon_vs_heuristic_clip008_lowent` | `models_optimization/long_horizon_vs_heuristic_clip008_lowent.zip` | optimization 组对 heuristic 胜率前列 | vs_heuristic=26.5%, wins=53, matches=200 |
| 5 | `long_horizon_vs_heuristic` | `models/long_horizon_vs_heuristic.zip` | hparam matrix 组双对手平均胜率前列 | vs_base_model=61.5%, vs_heuristic=39.0%, dual_average=50.2% |

## 使用建议

这 5 个模型可作为后续 imitation 数据集、BC 微调对手池或提交前交叉评估的核心候选。
若只追求单一对手极限性能，请同时参考各子目录 `report.md` 中的分榜排名。
