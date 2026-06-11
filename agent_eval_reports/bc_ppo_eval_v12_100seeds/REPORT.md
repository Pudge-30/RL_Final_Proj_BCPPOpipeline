# BC+PPO V12 训练与评估报告

生成时间：2026-06-03

## 1. 实验目标

V12 的目标是在 V11 发现“从 V6A 14M 继续 PPO 很容易破坏已有 exploit”之后，尝试一种更受约束的局部搜索方式：

- 从更早、更有可塑性的 `V6A 12.5M` 出发，扩大 V6A 峰值附近的搜索范围。
- 从 `V9C BC-only` 出发，验证 base-specialized BAIL 的 BC 初始化能否通过更保守的 PPO 被放大。
- 在 PPO 更新中加入 `teacher KL` 与 `BC replay regularization`，限制策略不要快速偏离 V6A 14M 的强策略分布。
- 使用 hard-seed curriculum，让训练更多看到历史失败地图。

V12 不是重新训练 BC，也不是重新采集完整专家池，而是一次带 teacher regularization 的短程 PPO refinement。

## 2. 使用的模型与数据

### 2.1 起点模型

| 分支 | 起点模型 | 起点背景 |
|---|---|---|
| V12A | `models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip` | V6A 12.5M，vs base_model 60.0%，综合表现较稳 |
| V12B | `models_imitation/bc_bail_v9c_base_top20.zip` | V9C BC-only，base-specialized BAIL 中最强 BC 初始化 |

### 2.2 Teacher 模型

两个分支共同使用：

`models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip`

该模型是此前对 `base_model` 的历史最强点之一，100 seeds 正反手合计胜率为 64.0%。V12 中它承担两个作用：

- 作为 teacher KL 的参考策略，限制 student policy 漂移。
- 作为 hard-seed replay 采集的 teacher，提供 BC replay regularization 数据。

### 2.3 Hard seeds 与 BC replay

hard seeds 来自 V6/V10/V11 历史评估中对 `base_model` 的失败 seeds 并集：

`agent_eval_reports/bc_ppo_eval_v12_100seeds/hard_seeds/v6_v10_v11_failure_seed_union.txt`

统计：

| 项目 | 数量 |
|---|---:|
| hard seeds 输入 | 100 |
| teacher replay 保留 episode | 53 |
| teacher replay 跳过 episode | 47 |
| replay 样本数 | 33,147 |

teacher replay 由 `V6A 14M` 对战 `base_model` 生成，只保留 teacher 胜局，或高 city-diff 平局。数据保存于：

`datasets/imitation/v12/v12_teacher_v6a14_hard_seed_replay.npz`

## 3. 训练方法

V12 使用两个主要机制保护已有策略：

1. **Teacher KL regularization**

   PPO 更新时额外加入 teacher KL loss，使当前策略不要快速偏离 `V6A 14M` teacher 的动作分布。

2. **BC replay regularization**

   每次 PPO update 额外从 hard-seed teacher replay 中采样 observation/action，对 student policy 加入行为克隆损失。

同时使用 hard-seed curriculum：每局 reset 时有一定概率从 hard seeds 中抽取地图 seed，否则使用随机地图。

注意：V12 没有使用在线 gate/promotion 机制。所有 checkpoint 都按固定 schedule 训练完成后统一评估，没有根据中间胜率提前停止或晋级。

## 4. PPO 超参数

两个分支共同参数：

| 参数 | 值 |
|---|---:|
| 总新增步数 | 2M / 分支 |
| checkpoint 间隔 | 0.25M |
| checkpoint 数 | 8 / 分支 |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.05 |
| ent_coef | 0.0005 |
| vf_coef | 0.5 |
| target_kl | 0.03 |
| device | cpu |

学习率 schedule：

| 阶段 | 新增步数 | learning rate |
|---|---:|---:|
| 1 | 0.25M | 1e-6 |
| 2 | 0.25M | 1e-6 |
| 3 | 0.25M | 7.5e-7 |
| 4 | 0.25M | 7.5e-7 |
| 5 | 0.25M | 5e-7 |
| 6 | 0.25M | 5e-7 |
| 7 | 0.25M | 5e-7 |
| 8 | 0.25M | 5e-7 |

分支差异：

| 分支 | reward mode | kl_coef | bc_coef | hard_seed_prob |
|---|---|---:|---:|---:|
| V12A | `sparse_mix_002` | 0.010 | 0.010 | 0.60 |
| V12B | `pure_sparse` | 0.020 | 0.015 | 0.70 |

对手池：

| 对手 | slot 数 | 占比 |
|---|---:|---:|
| `base_model` | 19 | 95.0% |
| `V6A 14M` | 1 | 5.0% |

## 5. 训练流程与耗时

执行脚本：

`run_bc_ppo_v12_temp.sh`

关键模块：

| 模块 | 作用 |
|---|---|
| `imitation_pipeline/v12_extract_hard_seeds.py` | 提取 V6/V10/V11 失败 seeds 并集 |
| `imitation_pipeline/v12_collect_teacher_replay.py` | 采集 V6A14 teacher hard-seed replay |
| `imitation_pipeline/v12_finetune_ppo_kl_bc.py` | 执行 PPO + teacher KL + BC replay regularization |
| `imitation_pipeline/v12_plot_reward_curves.py` | 绘制 V12 奖励曲线 |

时间线：

| 阶段 | 时间 |
|---|---:|
| V12 重新启动 | 2026-06-02 22:30:40 |
| V12A 训练开始 | 2026-06-02 22:30:41 |
| V12B 训练开始 | 2026-06-02 23:30:23 |
| 奖励曲线绘制 | 2026-06-03 00:16:09 |
| 100 seeds 评估开始 | 2026-06-03 00:16:10 |
| 100 seeds 评估完成 | 2026-06-03 04:49:32 |

耗时约：

| 阶段 | 耗时 |
|---|---:|
| V12A 训练 | 约 60 分钟 |
| V12B 训练 | 约 46 分钟 |
| 16 checkpoint 评估 | 约 4 小时 33 分钟 |
| 全流程 | 约 6 小时 19 分钟 |

奖励曲线：

- `models_imitation/finetuned_v12/bc_v12a_v6a125_kl_bc_sparse002_full_reward_curve.png`
- `models_imitation/finetuned_v12/bc_v12b_v9c_bc_kl_bc_puresparse_full_reward_curve.png`

## 6. 评估设置

评估目录：

`agent_eval_reports/bc_ppo_eval_v12_100seeds/all_checkpoints/base_model`

评估设置：

| 项目 | 设置 |
|---|---|
| 对手 | `base_model` |
| seeds | 0-99 |
| 每个 checkpoint 对局 | 正反手各 100 局，共 200 局 |
| checkpoint 数 | 16 |
| 总对局数 | 3200 |
| action | 默认 stochastic action |
| 输出 | `summary.csv`、`summary.json`、`results.json` |

## 7. 评估结果

### 7.1 完整 checkpoint 排名

| 排名 | Checkpoint | 分支 | vs base_model | agent0/agent1 | 平均 city tiles |
|---:|---|---|---:|---:|---:|
| 1 | `bc_v12a_v6a125_kl_bc_sparse002_1250000` | V12A | 62.5% (125/200) | 55.0% / 70.0% | 4.08 |
| 2 | `bc_v12a_v6a125_kl_bc_sparse002_0500000` | V12A | 58.5% (117/200) | 59.0% / 58.0% | 4.15 |
| 3 | `bc_v12b_v9c_bc_kl_bc_puresparse_1250000` | V12B | 57.5% (115/200) | 53.0% / 62.0% | 4.13 |
| 4 | `bc_v12a_v6a125_kl_bc_sparse002_1750000` | V12A | 57.5% (115/200) | 51.0% / 64.0% | 4.08 |
| 5 | `bc_v12b_v9c_bc_kl_bc_puresparse_1750000` | V12B | 55.0% (110/200) | 57.0% / 53.0% | 3.86 |
| 6 | `bc_v12a_v6a125_kl_bc_sparse002_1000000` | V12A | 55.0% (110/200) | 52.0% / 58.0% | 3.67 |
| 7 | `bc_v12a_v6a125_kl_bc_sparse002_2000000` | V12A | 54.0% (108/200) | 52.0% / 56.0% | 3.80 |
| 8 | `bc_v12b_v9c_bc_kl_bc_puresparse_1000000` | V12B | 54.0% (108/200) | 58.0% / 50.0% | 3.96 |
| 9 | `bc_v12a_v6a125_kl_bc_sparse002_1500000` | V12A | 53.0% (106/200) | 51.0% / 55.0% | 3.82 |
| 10 | `bc_v12b_v9c_bc_kl_bc_puresparse_0250000` | V12B | 52.5% (105/200) | 53.0% / 52.0% | 3.58 |
| 11 | `bc_v12b_v9c_bc_kl_bc_puresparse_0750000` | V12B | 52.5% (105/200) | 53.0% / 52.0% | 3.79 |
| 12 | `bc_v12a_v6a125_kl_bc_sparse002_0750000` | V12A | 51.5% (103/200) | 52.0% / 51.0% | 3.98 |
| 13 | `bc_v12b_v9c_bc_kl_bc_puresparse_2000000` | V12B | 51.0% (102/200) | 52.0% / 50.0% | 3.60 |
| 14 | `bc_v12b_v9c_bc_kl_bc_puresparse_1500000` | V12B | 50.0% (100/200) | 54.0% / 46.0% | 3.71 |
| 15 | `bc_v12a_v6a125_kl_bc_sparse002_0250000` | V12A | 49.5% (99/200) | 49.0% / 50.0% | 4.16 |
| 16 | `bc_v12b_v9c_bc_kl_bc_puresparse_0500000` | V12B | 48.5% (97/200) | 51.0% / 46.0% | 3.80 |

### 7.2 分支统计

| 分支 | 平均胜率 | 最佳 checkpoint | 最佳胜率 | 说明 |
|---|---:|---|---:|---|
| V12A | 55.19% | `1250000` | 62.5% | 明显优于 V12B，且接近 V6A 14M 的 64.0% |
| V12B | 52.62% | `1250000` | 57.5% | 相比 V9C BC-only / V9C PPO 有提升，但上限仍不足 |

## 8. 结果分析

### 8.1 V12A 是本轮主要有效分支

V12A 从 `V6A 12.5M` 出发，最佳点为 `1.25M`，对 `base_model` 达到 62.5%。这说明从 V6A 更早阶段重新搜索确实比直接从 V6A 14M 往后推更稳。

对比历史结果：

| 模型 | vs base_model |
|---|---:|
| V6A 12.5M | 60.0% |
| V12A 1.25M | 62.5% |
| V6A 14M | 64.0% |

V12A 1.25M 比起点提升 +2.5 pct，但仍低于 V6A 14M 的 64.0%。因此它不能替代当前 base champion，但它证明了 teacher KL + BC replay + hard-seed curriculum 可以在不完全破坏策略的情况下带来局部收益。

### 8.2 V12A 1.25M 存在正反手不均衡

V12A 1.25M 的总胜率最高，但 agent0/agent1 为 55.0% / 70.0%。这说明该 checkpoint 的强度可能部分来自特定位置或地图分布下的优势，不如 V12A 0.5M 的 59.0% / 58.0% 均衡。

如果只看稳健性，V12A 0.5M 虽然总胜率较低，为 58.5%，但正反手非常均衡，更适合作为稳定对照。

### 8.3 V12B 对 V9C 路线有改进，但仍不是主线候选

V9C BC-only 对 `base_model` 为 50.0%，V9C PPO 最好约 51.5%。V12B 最佳达到 57.5%，说明对于 V9C 这种 BC 起点，teacher KL / BC replay / sparse reward 的组合确实缓解了原先 PPO 会快速破坏 BC 策略的问题。

但 V12B 的上限仍低于 V12A 和 V6A 系列。这说明 V9C 的 base-specialized BC 虽然更强于普通 BAIL BC，但策略基础仍不如 V6A 路线成熟。

### 8.4 Teacher KL 和 BC replay 有帮助，但没有突破历史峰值

V11 从 V6A 14M 出发，低学习率稀疏奖励后最好只有 58.5%，说明直接在尖峰上继续 PPO 容易破坏 exploit。V12A 从 V6A 12.5M 出发，并加入 teacher regularization，最高达到 62.5%，比 V11 更接近历史峰值。

这说明 V12 的方向是有效的，但强度仍不足以超过 V6A 14M。可能原因包括：

- teacher 固定为 V6A 14M，会保护策略，但也可能限制探索超过 teacher 的新行为。
- hard-seed replay 样本量只有 33,147，作为 regularization 足够，但作为强 BC anchor 可能偏小。
- 没有在线 gate，无法在局部最优点附近及时停止或加密搜索。
- V12A 1.25M 的正反手差异较大，说明当前提升未必是稳定策略提升。

## 9. 结论

V12 完成了两个分支、共 16 个 checkpoint 的训练与 100 seeds vs `base_model` 评估。

主要结论：

- V12 最佳 checkpoint 是 `bc_v12a_v6a125_kl_bc_sparse002_1250000`，vs `base_model` 为 62.5% (125/200)。
- V12A 明显强于 V12B，说明从 V6A 12.5M 出发的局部搜索比从 V9C BC-only 出发更有潜力。
- V12B 最佳 57.5%，相比 V9C BC-only 的 50.0% 和 V9C PPO 最好约 51.5% 有明显改善，说明 teacher KL / BC replay 对 V9C 路线有帮助。
- V12 没有超过 V6A 14M 的 64.0%，因此当前不建议替换全局 champion。
- 如果只在 V12 内部选择候选，推荐保留 V12A 1.25M 作为最高胜率候选，V12A 0.5M 作为正反手均衡候选。

推荐保留：

| 用途 | checkpoint | 理由 |
|---|---|---|
| V12 单点最佳 | `models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_1250000.zip` | 62.5%，最接近 V6A 14M |
| V12 稳定候选 | `models_imitation/finetuned_v12/eval_checkpoints/bc_v12a_v6a125_kl_bc_sparse002_0500000.zip` | 58.5%，正反手 59.0% / 58.0% |
| V9C 路线最佳 | `models_imitation/finetuned_v12/eval_checkpoints/bc_v12b_v9c_bc_kl_bc_puresparse_1250000.zip` | 57.5%，验证 V9C + regularized PPO 有效 |

## 10. 后续改进方向

1. 围绕 V12A 1.0M-1.5M 做更细粒度搜索。

   V12A 最佳点出现在 1.25M，建议下一步以 V12A 1.0M 或 1.25M 为中心，每 50k-100k 保存 checkpoint，避免 0.25M 间隔错过更高点。

2. 加入真正的 checkpoint gate。

   当前 V12 是固定训练后统一评估。后续可以先做较小 seeds 快评估，例如 20 seeds，只有超过阈值的 checkpoint 才进入 100 seeds 精评估。

3. 对 V12A 1.25M 做 deterministic/stochastic 对照。

   当前评估使用默认 stochastic action。V12A 1.25M 的正反手差异较大，值得检查 deterministic 是否能降低波动或提升胜率。

4. 扩大 hard-seed replay 或分类型 hard seeds。

   当前 replay 只有 33,147 样本。可以按失败原因拆分，例如开局扩张失败、夜晚燃料失败、末局 city tile 劣势等，再分别采集 teacher 轨迹。

5. 尝试双 teacher 或动态 teacher。

   目前 teacher 固定为 V6A 14M。后续可混合 V6A 14M、V12A 1.25M、V6A 12.5M，降低单一 teacher 对探索方向的限制。

6. 保留 V6A 14M 为当前主 champion。

   在没有超过 64.0% 前，V12 的结果更适合作为分析和后续搜索起点，而不是替换最终模型。
