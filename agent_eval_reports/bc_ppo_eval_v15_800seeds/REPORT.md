# V15 Champion-Challenger 短训筛选报告

## 1. 设计

V15 围绕 V14 800 seeds 中表现最好的历史 checkpoint 做短程 Champion-Challenger 搜索。
起点覆盖 V13 explore r05、V6A 12.5M、V13 conservative r01 和 V12A 1.25M。
每个起点搭配多个 PPO 变体，训练步数集中在 25k-200k，避免长训导致策略漂移。

## 2. 候选配置

| 起点 | 变体 | steps | 模型 |
|---|---|---:|---|
| v13explore | micro_sparse002 | 25000 | `bc_v15_v13explore_micro_sparse002_025000` |
| v13explore | micro_sparse002 | 50000 | `bc_v15_v13explore_micro_sparse002_050000` |
| v13explore | micro_sparse002 | 100000 | `bc_v15_v13explore_micro_sparse002_100000` |
| v13explore | balanced_sparse002 | 25000 | `bc_v15_v13explore_balanced_sparse002_025000` |
| v13explore | balanced_sparse002 | 50000 | `bc_v15_v13explore_balanced_sparse002_050000` |
| v13explore | balanced_sparse002 | 100000 | `bc_v15_v13explore_balanced_sparse002_100000` |
| v13explore | explore_sparse002 | 25000 | `bc_v15_v13explore_explore_sparse002_025000` |
| v13explore | explore_sparse002 | 50000 | `bc_v15_v13explore_explore_sparse002_050000` |
| v13explore | explore_sparse002 | 100000 | `bc_v15_v13explore_explore_sparse002_100000` |
| v6a125 | micro_sparse002 | 25000 | `bc_v15_v6a125_micro_sparse002_025000` |
| v6a125 | micro_sparse002 | 50000 | `bc_v15_v6a125_micro_sparse002_050000` |
| v6a125 | micro_sparse002 | 100000 | `bc_v15_v6a125_micro_sparse002_100000` |
| v6a125 | balanced_sparse002 | 25000 | `bc_v15_v6a125_balanced_sparse002_025000` |
| v6a125 | balanced_sparse002 | 50000 | `bc_v15_v6a125_balanced_sparse002_050000` |
| v6a125 | balanced_sparse002 | 100000 | `bc_v15_v6a125_balanced_sparse002_100000` |
| v6a125 | explore_sparse002 | 25000 | `bc_v15_v6a125_explore_sparse002_025000` |
| v6a125 | explore_sparse002 | 50000 | `bc_v15_v6a125_explore_sparse002_050000` |
| v6a125 | explore_sparse002 | 100000 | `bc_v15_v6a125_explore_sparse002_100000` |
| v13cons | micro_sparse002 | 25000 | `bc_v15_v13cons_micro_sparse002_025000` |
| v13cons | micro_sparse002 | 50000 | `bc_v15_v13cons_micro_sparse002_050000` |
| v13cons | micro_sparse002 | 100000 | `bc_v15_v13cons_micro_sparse002_100000` |
| v13cons | balanced_sparse002 | 25000 | `bc_v15_v13cons_balanced_sparse002_025000` |
| v13cons | balanced_sparse002 | 50000 | `bc_v15_v13cons_balanced_sparse002_050000` |
| v13cons | balanced_sparse002 | 100000 | `bc_v15_v13cons_balanced_sparse002_100000` |
| v13cons | explore_sparse002 | 25000 | `bc_v15_v13cons_explore_sparse002_025000` |
| v13cons | explore_sparse002 | 50000 | `bc_v15_v13cons_explore_sparse002_050000` |
| v13cons | explore_sparse002 | 100000 | `bc_v15_v13cons_explore_sparse002_100000` |
| v12a125 | micro_sparse002 | 25000 | `bc_v15_v12a125_micro_sparse002_025000` |
| v12a125 | micro_sparse002 | 50000 | `bc_v15_v12a125_micro_sparse002_050000` |
| v12a125 | micro_sparse002 | 100000 | `bc_v15_v12a125_micro_sparse002_100000` |
| v12a125 | balanced_sparse002 | 25000 | `bc_v15_v12a125_balanced_sparse002_025000` |
| v12a125 | balanced_sparse002 | 50000 | `bc_v15_v12a125_balanced_sparse002_050000` |
| v12a125 | balanced_sparse002 | 100000 | `bc_v15_v12a125_balanced_sparse002_100000` |
| v12a125 | explore_sparse002 | 25000 | `bc_v15_v12a125_explore_sparse002_025000` |
| v12a125 | explore_sparse002 | 50000 | `bc_v15_v12a125_explore_sparse002_050000` |
| v12a125 | explore_sparse002 | 100000 | `bc_v15_v12a125_explore_sparse002_100000` |

## 3. Gate 标准

- Stage1 200 seeds：平均胜率 >= 60%，双边最低胜率 >= 56%，正反手差距 <= 12%，最多保留 8 个候选。
- Stage2 400 seeds：平均胜率 >= 62%，双边最低胜率 >= 58%，正反手差距 <= 8%，Wilson 95% lower >= 58.5%，最多保留 4 个候选。
- Stage3 800 seeds：最终确认；只有 800 seeds 胜率超过 64% 的模型才建议替换 champion。

## 4. 分阶段结果

### stage1_200seeds

| 排名 | 模型 | 胜率 | agent0/agent1 | Wilson Low | 胜场 |
|---:|---|---:|---:|---:|---:|
| 1 | `bc_v15_v13cons_balanced_sparse002_050000` | 60.75% | 58.50%/63.00% | 55.88% | 243/400 |
| 2 | `bc_v15_v13cons_balanced_sparse002_100000` | 60.50% | 58.50%/62.50% | 55.63% | 242/400 |
| 3 | `bc_v15_v6a125_balanced_sparse002_050000` | 59.50% | 59.50%/59.50% | 54.62% | 238/400 |
| 4 | `bc_v15_v12a125_explore_sparse002_100000` | 58.50% | 55.50%/61.50% | 53.61% | 234/400 |
| 5 | `bc_v15_v13cons_balanced_sparse002_025000` | 58.50% | 53.50%/63.50% | 53.61% | 234/400 |
| 6 | `bc_v15_v6a125_explore_sparse002_050000` | 58.25% | 56.00%/60.50% | 53.36% | 233/400 |
| 7 | `bc_v15_v13cons_micro_sparse002_100000` | 58.00% | 61.50%/54.50% | 53.11% | 232/400 |
| 8 | `bc_v15_v13explore_micro_sparse002_025000` | 58.00% | 54.00%/62.00% | 53.11% | 232/400 |
| 9 | `bc_v15_v12a125_balanced_sparse002_100000` | 57.75% | 55.50%/60.00% | 52.86% | 231/400 |
| 10 | `bc_v15_v6a125_micro_sparse002_050000` | 57.50% | 55.50%/59.50% | 52.61% | 230/400 |
| 11 | `bc_v15_v13explore_explore_sparse002_100000` | 57.25% | 58.00%/56.50% | 52.36% | 229/400 |
| 12 | `bc_v15_v12a125_micro_sparse002_025000` | 57.25% | 55.50%/59.00% | 52.36% | 229/400 |
| 13 | `bc_v15_v12a125_balanced_sparse002_050000` | 57.00% | 55.50%/58.50% | 52.10% | 228/400 |
| 14 | `bc_v15_v12a125_explore_sparse002_025000` | 57.00% | 54.50%/59.50% | 52.10% | 228/400 |
| 15 | `bc_v15_v13explore_balanced_sparse002_025000` | 56.75% | 53.50%/60.00% | 51.85% | 227/400 |
| 16 | `bc_v15_v13explore_balanced_sparse002_100000` | 56.25% | 54.50%/58.00% | 51.35% | 225/400 |
| 17 | `bc_v15_v13cons_explore_sparse002_050000` | 56.00% | 55.50%/56.50% | 51.10% | 224/400 |
| 18 | `bc_v15_v6a125_micro_sparse002_100000` | 56.00% | 54.50%/57.50% | 51.10% | 224/400 |
| 19 | `bc_v15_v12a125_balanced_sparse002_025000` | 56.00% | 52.50%/59.50% | 51.10% | 224/400 |
| 20 | `bc_v15_v12a125_explore_sparse002_050000` | 56.00% | 52.00%/60.00% | 51.10% | 224/400 |
| 21 | `bc_v15_v13explore_explore_sparse002_050000` | 56.00% | 51.50%/60.50% | 51.10% | 224/400 |
| 22 | `bc_v15_v6a125_balanced_sparse002_100000` | 55.75% | 55.50%/56.00% | 50.85% | 223/400 |
| 23 | `bc_v15_v13cons_explore_sparse002_025000` | 55.50% | 55.00%/56.00% | 50.60% | 222/400 |
| 24 | `bc_v15_v13explore_micro_sparse002_050000` | 55.25% | 56.00%/54.50% | 50.35% | 221/400 |
| 25 | `bc_v15_v6a125_balanced_sparse002_025000` | 55.25% | 54.00%/56.50% | 50.35% | 221/400 |
| 26 | `bc_v15_v6a125_explore_sparse002_100000` | 54.75% | 52.50%/57.00% | 49.85% | 219/400 |
| 27 | `bc_v15_v6a125_explore_sparse002_025000` | 54.75% | 51.00%/58.50% | 49.85% | 219/400 |
| 28 | `bc_v15_v13explore_micro_sparse002_100000` | 54.50% | 52.00%/57.00% | 49.60% | 218/400 |
| 29 | `bc_v15_v12a125_micro_sparse002_050000` | 54.25% | 50.00%/58.50% | 49.35% | 217/400 |
| 30 | `bc_v15_v13cons_explore_sparse002_100000` | 54.00% | 53.50%/54.50% | 49.10% | 216/400 |
| 31 | `bc_v15_v13explore_explore_sparse002_025000` | 54.00% | 51.50%/56.50% | 49.10% | 216/400 |
| 32 | `bc_v15_v13cons_micro_sparse002_025000` | 54.00% | 51.00%/57.00% | 49.10% | 216/400 |
| 33 | `bc_v15_v6a125_micro_sparse002_025000` | 53.75% | 48.00%/59.50% | 48.85% | 215/400 |
| 34 | `bc_v15_v12a125_micro_sparse002_100000` | 53.50% | 53.00%/54.00% | 48.60% | 214/400 |
| 35 | `bc_v15_v13explore_balanced_sparse002_050000` | 53.50% | 50.50%/56.50% | 48.60% | 214/400 |
| 36 | `bc_v15_v13cons_micro_sparse002_050000` | 51.75% | 52.50%/51.00% | 46.86% | 207/400 |

### stage2_400seeds

| 排名 | 模型 | 胜率 | agent0/agent1 | Wilson Low | 胜场 |
|---:|---|---:|---:|---:|---:|
| 1 | `bc_v15_v13cons_balanced_sparse002_100000` | 57.25% | 57.50%/57.00% | 53.80% | 458/800 |
| 2 | `bc_v15_v13cons_balanced_sparse002_050000` | 54.12% | 50.75%/57.50% | 50.66% | 433/800 |

### stage3_800seeds

无结果。

## 5. 结论

Stage3 尚未产生结果，当前只能根据 Stage1/Stage2 判断。
