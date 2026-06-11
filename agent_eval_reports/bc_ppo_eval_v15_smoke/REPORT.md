# V15 Champion-Challenger 短训筛选报告

## 1. 设计

V15 围绕 V14 800 seeds 中表现最好的历史 checkpoint 做短程 Champion-Challenger 搜索。
起点覆盖 V13 explore r05、V6A 12.5M、V13 conservative r01 和 V12A 1.25M。
每个起点搭配多个 PPO 变体，训练步数集中在 25k-200k，避免长训导致策略漂移。

## 2. 候选配置

| 起点 | 变体 | steps | 模型 |
|---|---|---:|---|
| v13explore | micro_sparse002 | 25000 | `bc_v15_v13explore_micro_sparse002_025000` |

## 3. 分阶段结果

### stage1_200seeds

| 排名 | 模型 | 胜率 | agent0/agent1 | Wilson Low | 胜场 |
|---:|---|---:|---:|---:|---:|
| 1 | `bc_v15_v13explore_micro_sparse002_025000` | 0.00% | 0.00%/0.00% | 0.00% | 0/2 |

### stage2_400seeds

无结果。

### stage3_800seeds

无结果。

## 4. 结论

Stage3 尚未产生结果，当前只能根据 Stage1/Stage2 判断。
