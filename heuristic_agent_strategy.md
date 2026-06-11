# Heuristic Agent Strategy

This document records the current `heuristic_agent.py` strategy and the latest evaluation results in `agent_eval_reports`.

## Strategy Summary

The current heuristic is intentionally simple and easy to explain:

1. City tiles build workers until the number of workers reaches the city tile cap.
2. Once worker capacity is filled, city tiles research, prioritizing coal research at 50 points and then uranium research at 200 points.
3. Workers leave friendly city tiles before harvesting, so collected wood goes into worker cargo instead of immediately becoming city fuel.
4. Workers prefer wood in the early game.
5. A worker that is not on a friendly city tile and is adjacent to wood can stay in place to harvest.
6. A worker with full cargo (`100`) tries to build a new city near the current position.
7. A worker with high cargo (`>=90`) or insufficient time before night returns to the nearest friendly city.
8. Movement avoids enemy city tiles, reserved target cells, and resource cells as movement destinations.

In short: build workers, collect wood into worker cargo, build nearby cities when full, otherwise keep harvesting or return before night.

## Important Fixes Kept

- The agent reads map width and height from the observation first. This avoids Kaggle callback configurations where `configuration.width` or `configuration.height` may be `-1`.
- Workers on friendly city tiles do not use `CENTER` harvesting. They first move to a non-city tile adjacent to wood.
- Resource cells are not treated as valid movement targets.
- Only workers outside friendly city tiles use stationary harvesting when adjacent to wood.

## Removed Experimental Rules

The current version intentionally removes the more complex experimental rules from earlier iterations:

- No global fuel-ratio safety gate.
- No first-night hard expansion window.
- No low-fuel city targeting.
- No complex anti-isolation build-site scoring.
- No long-term suppression of worker production or city building.

Those rules made the policy harder to describe and often caused the agent to become too conservative.

## Latest Evaluation

Reports:

- `agent_eval_reports/heuristic_vs_ppo.json`
- `agent_eval_reports/ppo_vs_heuristic.json`

Seeds: `0` through `9` in both player orders.

### Heuristic as Player 0

`heuristic` vs `ppo`:

- Matches: `10`
- Heuristic wins: `8`
- PPO wins: `2`
- Heuristic win rate: `80%`
- Average city tiles: heuristic `4.0`, PPO `1.2`
- Average units: heuristic `3.1`, PPO `0.9`
- Average research: heuristic `106.1`, PPO `156.1`
- Average city fuel: heuristic `6392.3`, PPO `512.5`

### Heuristic as Player 1

`ppo` vs `heuristic`:

- Matches: `10`
- PPO wins: `2`
- Heuristic wins: `8`
- Heuristic win rate: `80%`
- Average city tiles: PPO `2.1`, heuristic `5.5`
- Average units: PPO `2.3`, heuristic `3.1`
- Average research: PPO `167.3`, heuristic `135.2`
- Average city fuel: PPO `1142.2`, heuristic `11334.0`

### Combined Result

Across both player orders:

- Total matches: `20`
- Heuristic wins: `16`
- PPO wins: `4`
- Combined heuristic win rate: `80%`

## Interpretation

The simple heuristic currently performs well against this PPO baseline. Its main advantages are:

- Faster practical city expansion.
- Better wood-driven survival.
- Much higher retained city fuel.
- More robust behavior than the PPO agent in many seeds.

The main remaining weakness is research. PPO often reaches higher research totals, while the heuristic wins mostly through wood economy, expansion, and fuel survival. Future improvements should be small and easy to explain, for example:

- Slightly better research timing after the first few workers.
- Simple night safety checks for workers with cargo.
- A minimal rule to avoid building a new city immediately before night.

# Heuristic Agent 策略说明

本文档记录当前 `heuristic_agent.py` 使用的策略，以及 `agent_eval_reports` 中最近一次评估结果。

## 策略概述

当前 heuristic 策略刻意保持简单，便于解释和复现：

1. 城市格优先生产 worker，直到 worker 数量达到城市格上限。
2. worker 容量补满后，城市格执行研究，先到 coal 研究阈值 `50`，再继续向 uranium 阈值 `200` 推进。
3. worker 如果站在己方城市格上，不原地采集，而是先离开城市格，到 wood 附近的空地采集。
4. 前期 worker 优先采 wood。
5. worker 如果不在己方城市格上，并且相邻 wood，则可以原地停留采集。
6. worker 满载，也就是 cargo 达到 `100` 后，会尝试在当前位置附近建新城。
7. worker cargo 较高，也就是 `>=90`，或者夜晚将近且带有资源时，会返回最近的己方城市。
8. 移动时会避开敌方城市格、已被预定的目标格，以及资源格本身。

一句话概括：造 worker，采 wood，把资源装进 worker 背包，满载后就近建城；否则继续采集，或在夜晚前回城。

## 保留的重要修复

- 地图宽高优先从 observation 中读取，避免 Kaggle 回调里 `configuration.width` 或 `configuration.height` 为 `-1` 导致寻路失败。
- 站在己方城市格上的 worker 不使用 `CENTER` 原地采集，而是先移动到 wood 附近的非城市格。
- 资源格本身不会被当作合法移动目标。
- 只有离开己方城市格后的 worker，才会在相邻 wood 时原地采集。

## 已移除的实验性规则

当前版本有意移除了前几轮尝试过的复杂规则：

- 不使用全局 fuel ratio 安全门槛。
- 不使用第一夜硬性扩张窗口。
- 不做低燃料城市定向补给。
- 不使用复杂的防孤岛建城点评分。
- 不长期压制 worker 生产或城市扩张。

这些规则虽然看起来更安全，但会让策略难以描述，而且经常导致 agent 过于保守。

## 最新评估结果

评估报告：

- `agent_eval_reports/heuristic_vs_ppo.json`
- `agent_eval_reports/ppo_vs_heuristic.json`

使用 seed：`0` 到 `9`，并测试了双方先后手。

### Heuristic 作为 Player 0

`heuristic` vs `ppo`：

- 对局数：`10`
- Heuristic 胜场：`8`
- PPO 胜场：`2`
- Heuristic 胜率：`80%`
- 平均城市格：heuristic `4.0`，PPO `1.2`
- 平均单位数：heuristic `3.1`，PPO `0.9`
- 平均研究点：heuristic `106.1`，PPO `156.1`
- 平均城市燃料：heuristic `6392.3`，PPO `512.5`

### Heuristic 作为 Player 1

`ppo` vs `heuristic`：

- 对局数：`10`
- PPO 胜场：`2`
- Heuristic 胜场：`8`
- Heuristic 胜率：`80%`
- 平均城市格：PPO `2.1`，heuristic `5.5`
- 平均单位数：PPO `2.3`，heuristic `3.1`
- 平均研究点：PPO `167.3`，heuristic `135.2`
- 平均城市燃料：PPO `1142.2`，heuristic `11334.0`

### 合并结果

综合两个先后手方向：

- 总对局数：`20`
- Heuristic 胜场：`16`
- PPO 胜场：`4`
- Heuristic 总胜率：`80%`

## 结果解读

当前这个简单 heuristic 对当前 PPO baseline 表现较好。主要优势是：

- 实际城市扩张更快。
- 依赖 wood 的早期经济和生存能力更稳定。
- 最终保留的城市燃料明显更多。
- 在多个 seed 中比 PPO agent 更稳健。

当前主要弱点仍然是研究。PPO 经常能拿到更高研究点，而 heuristic 主要依靠 wood 经济、扩张和燃料生存获胜。后续如果继续改进，应该保持规则简单，例如：

- 在前几个 worker 之后稍微提前研究节奏。
- 给带资源的 worker 增加一个简单的夜晚安全检查。
- 加一个最小规则，避免在夜晚马上到来前建新城。

