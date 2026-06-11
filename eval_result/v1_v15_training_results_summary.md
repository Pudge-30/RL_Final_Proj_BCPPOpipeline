# V1-V15 训练与评估结果汇总

生成时间：2026-06-06

## 说明

本表汇总目前 `agent_eval_reports` 中已经完成的 V1-V15 训练/筛选结果。主指标统一采用对战 `base_model` 的胜率。

需要注意：V1-V13 大多是 100 seeds 评估，每个模型正反手各 100 局，共 200 局；V14/V15 引入了 200/400/800 seeds gate，置信度更高。因此 100 seeds 下的峰值不能直接等同于真实稳定胜率，尤其是 V6A 14M 曾在 100 seeds 达到 64.0%，但 800 seeds 复评只有 52.94%。

## 逐版本汇总表

| 版本 | 主要训练/筛选思路 | BC-only vs base | PPO/筛选最佳模型 | 最佳 vs base | 评估规模 | 结论 |
|---|---|---:|---|---:|---|---|
| V1 | 多专家 weighted BC 后进行 PPO 微调 | 35.00% | `bc_weighted_seed1000_finetune_v1_18000000` | 53.50% | 100 seeds | 初始 BC 较弱，PPO 能明显提升，但未超过 55%。 |
| V2 | 更偏向 base-oriented 专家数据的 BC+PPO | 41.50% | `bc_base_oriented_v2_6000000` | 53.00% | 100 seeds | BC-only 比 V1 强，但 PPO 上限没有同步提高。 |
| V3 | 以 `heuristic_model` 为主的专家池，混入 long-horizon 专家 | 22.00% | `bc_heuristic_model_oriented_v3_12000000` | 60.00% | 100 seeds | BC-only 很差，但 PPO 微调效果明显，首次达到 60%。 |
| V4 | 调整专家池权重，重新采集 masked imitation dataset，再 BC+PPO | 29.50% | `bc_v4_balanced_expert_14000000` | 60.00% | 100 seeds | 与 V3 类似，PPO 后能到 60%，但没有突破。 |
| V5 | 直接使用 V2 最强 BC-only，base-focused 保守 PPO | 未单独新增 | `bc_v5_base_focused_12000000` | 58.00% | 100 seeds | 比 V2 PPO 强，但低于 V3/V4 的 60%。 |
| V6 | 从 V3/V4 强 checkpoint 附近继续低学习率 refinement | 未单独新增 | `bc_v6a_from_v3_14000000` | 64.00% | 100 seeds | 100 seeds 历史峰值，但后续 800 seeds 复评仅 52.94%，高估明显。 |
| V7 | 从 V6A 14M 出发做更细粒度低学习率微调 | 未单独新增 | `bc_v7_from_v6a14_15500000` | 57.00% | 100 seeds | 继续从 V6A 14M 往后训会破坏已有 exploit。 |
| V8 | BAIL-style upper-envelope 数据筛选，BC 后从 V8A top25 做 PPO | 42.50% | `bc_v8a_bail_top25_11000000` | 54.00% | 100 seeds | BAIL-style 未形成强 BC；PPO 也未补足。 |
| V9 | base-specialized BAIL，专门优化对 `base_model` 的 BC 数据 | 50.00% | `bc_v9c_base_top20_2000000` | 51.50% | 100 seeds | BC-only 明显增强，但 dense PPO 几乎没有放大优势。 |
| V10 | 从 V9C BC-only 出发，比较 `sparse_mix` 与 `pure_sparse` PPO | 继承 V9C 50.00% | `bc_v10b_pure_sparse_2000000` | 56.50% | 100 seeds | 稀疏奖励比 V9 dense PPO 更有效，但窗口很窄。 |
| V11 | 从 V6A 14M 出发，低学习率 pure/sparse_mix 终局奖励微调 | 未单独新增 | `bc_v11d_v6a14_sparse005_15000000` | 58.50% | 100 seeds | 稀疏奖励能缓解 mismatch，但仍无法稳定保护 V6A14 峰值。 |
| V12 | 从 V6A12.5M 与 V9C BC-only 出发，加入 teacher KL、BC replay、hard-seed curriculum | 继承 V9C 50.00% | `bc_v12a_v6a125_kl_bc_sparse002_1250000` | 62.50% | 100 seeds | regularized sparse PPO 有效，但 800 seeds 复评为 57.06%。 |
| V13 | Champion-Challenger gate，围绕强候选做短训与 promotion | 未单独新增 | `bc_v13_conservative_r01` | 62.50% | 100 seeds | 100 seeds 表现强；V14 800 seeds 证明 `bc_v13_explore_r05` 更稳。 |
| V14 | 多阶段 200/400/800 seeds 筛选历史优秀模型 | 不适用 | `bc_v13_explore_r05` | 58.25% | 800 seeds | 当前最可信的 800 seeds 最强模型。 |
| V15 | 多优秀起点做 Champion-Challenger 短训，严格 200/400/800 gate | 不适用 | `bc_v15_v13cons_balanced_sparse002_100000` | 57.25% | 400 seeds | Stage1 有两个 60%+ 噪声峰，但 Stage2 回落，无模型进入 Stage3。 |

## 各版本最佳结果明细

| 版本 | 最佳模型 | agent0 | agent1 | 总胜率 | 胜场/对局 | 来源 |
|---|---|---:|---:|---:|---:|---|
| V1 | `bc_weighted_seed1000_finetune_v1_18000000` | 49.00% | 58.00% | 53.50% | 107/200 | `bc_ppo_eval_v1_100seeds/all_checkpoints` |
| V2 | `bc_base_oriented_v2_6000000` | 46.00% | 60.00% | 53.00% | 106/200 | `bc_ppo_eval_v2_100seeds/all_checkpoints` |
| V3 | `bc_heuristic_model_oriented_v3_12000000` | 62.00% | 58.00% | 60.00% | 120/200 | `bc_ppo_eval_v3_100seeds/all_checkpoints` |
| V4 | `bc_v4_balanced_expert_14000000` | 60.00% | 60.00% | 60.00% | 120/200 | `bc_ppo_eval_v4_100seeds/all_checkpoints` |
| V5 | `bc_v5_base_focused_12000000` | 59.00% | 57.00% | 58.00% | 116/200 | `bc_ppo_eval_v5_100seeds/all_checkpoints` |
| V6 | `bc_v6a_from_v3_14000000` | 64.00% | 64.00% | 64.00% | 128/200 | `bc_ppo_eval_v6_100seeds/all_checkpoints` |
| V7 | `bc_v7_from_v6a14_15500000` | 57.00% | 57.00% | 57.00% | 114/200 | `bc_ppo_eval_v7_100seeds/all_checkpoints` |
| V8 | `bc_v8a_bail_top25_11000000` | 55.00% | 53.00% | 54.00% | 108/200 | `bc_ppo_eval_v8_100seeds/all_checkpoints` |
| V9 | `bc_v9c_base_top20_2000000` | 51.00% | 52.00% | 51.50% | 103/200 | `bc_ppo_eval_v9_100seeds/all_checkpoints` |
| V10 | `bc_v10b_pure_sparse_2000000` | 62.00% | 51.00% | 56.50% | 113/200 | `bc_ppo_eval_v10_100seeds/all_checkpoints` |
| V11 | `bc_v11d_v6a14_sparse005_15000000` | 59.00% | 58.00% | 58.50% | 117/200 | `bc_ppo_eval_v11_100seeds/all_checkpoints` |
| V12 | `bc_v12a_v6a125_kl_bc_sparse002_1250000` | 55.00% | 70.00% | 62.50% | 125/200 | `bc_ppo_eval_v12_100seeds/all_checkpoints` |
| V13 | `bc_v13_conservative_r01` | 58.00% | 67.00% | 62.50% | 125/200 | `bc_ppo_eval_v13_100seeds/promotion` |
| V14 | `bc_v13_explore_r05` | 57.63% | 58.88% | 58.25% | 932/1600 | `bc_ppo_eval_v14_screen_800seeds/stage3_800seeds` |
| V15 | `bc_v15_v13cons_balanced_sparse002_100000` | 57.50% | 57.00% | 57.25% | 458/800 | `bc_ppo_eval_v15_800seeds/stage2_400seeds` |

## BC-only 结果汇总

| 版本 | BC-only 模型 | vs base_model | 备注 |
|---|---|---:|---|
| V1 | `bc_multi_expert_weighted_seed1000` | 35.00% | 初始 multi-expert BC。 |
| V2 | `bc_base_oriented_seed1000` | 41.50% | V1-V4 中 BC-only 最强。 |
| V3 | `bc_heuristic_model_oriented_v3_bc_only` | 22.00% | heuristic-heavy 数据导致 BC 直接对 base 表现很差。 |
| V4 | `bc_v4_balanced_expert_bc_only` | 29.50% | BC-only 仍弱。 |
| V8 | `bc_bail_v8a_top25_bc_only` | 42.50% | BAIL-style 有改善但不足。 |
| V9 | `bc_bail_v9c_base_top20_bc_only` | 50.00% | base-specialized BAIL 让 BC-only 达到当前最高。 |

V5/V6/V7/V10/V11/V12/V13/V15 多数直接从已有模型或 checkpoint 出发，没有重新定义一个独立 BC-only 结果。

## 高置信度复评结果

| 模型 | 评估规模 | vs base_model | 说明 |
|---|---:|---:|---|
| `bc_v13_explore_r05` | 800 seeds / 1600 games | 58.25% | 当前最可信的主 champion。 |
| `bc_v6a_from_v3_12500000` | 800 seeds / 1600 games | 57.38% | V6A 12.5M 比 V6A14 复评更稳。 |
| `bc_v13_conservative_r01` | 800 seeds / 1600 games | 57.25% | 稳健候选。 |
| `bc_v12a_v6a125_kl_bc_sparse002_1250000` | 800 seeds / 1600 games | 57.06% | V12 最强点，但 100 seeds 的 62.5% 被高估。 |
| `bc_v6a_from_v3_14000000` | 800 seeds / 1600 games | 52.94% | 100 seeds 的 64.0% 明显高估。 |
| `bc_v15_v13cons_balanced_sparse002_100000` | 400 seeds / 800 games | 57.25% | V15 Stage2 最好，但未过 Stage2 门槛。 |

## 总体结论

1. 100 seeds 下，V6/V12/V13 都曾出现 62%-64% 的高点，但大规模复评后这些峰值并不稳定。
2. 当前最可信的模型是 `bc_v13_explore_r05`，800 seeds 胜率为 58.25%。
3. V9 的 base-specialized BAIL 显著提升了 BC-only，但后续 dense PPO 没有放大优势。
4. V10-V12 证明 sparse reward、teacher KL、BC replay 可以缓解 reward mismatch 和策略漂移，但仍没有稳定超过 60% 的 800 seeds 表现。
5. V15 的严格 gate 有效过滤了 Stage1 噪声峰：两个 60%+ Stage1 候选在 Stage2 回落到 57.25% 和 54.12%，没有进入 Stage3。
6. 后续若继续冲击更高胜率，应以 400/800 seeds gate 为准，不应再用 100 seeds 峰值作为主要依据。
