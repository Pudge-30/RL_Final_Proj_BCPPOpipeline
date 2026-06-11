# BC+PPO V11 训练与评估报告

生成时间：2026-06-02

## 1. 实验目标

V11 的目标是验证一个更保守的 refinement 方向：从此前对 `base_model` 表现最强的 `V6A 14M` checkpoint 出发，只做 14M 到 15M 的短程细粒度 PPO 微调，并把奖励从 dense competitive 进一步转向终局胜负信号。

本轮核心假设有两点：

- `V6A 14M` 已经形成较强的 base-specialized exploit，继续大步 PPO 容易破坏已有策略。
- 使用更低学习率、更小 `clip_range`、更稀疏的 win/loss reward，可能比 dense reward 更适合在局部峰值附近微调。

起点模型：

`models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip`

起点参考表现：

| 模型 | vs base_model | agent0 | agent1 | 说明 |
|---|---:|---:|---:|---|
| V6A 14M | 64.0% (128/200) | 64.0% | 64.0% | 历史 base 专项最强 checkpoint |
| V7 best | 57.0% (114/200) | 最高约 57%-58% | 最高约 59%-60% | 从 V6A 14M 继续 dense PPO 后回落 |
| V10B 2M | 56.5% (113/200) | 62.0% | 51.0% | pure_sparse 从 V9C BC-only 出发的较好结果 |

V11 不是重新采集专家数据，也不是重新训练 BC，而是一次从已知强 PPO checkpoint 出发的低学习率局部搜索。

## 2. 训练流程

临时脚本：

`run_bc_ppo_v11_temp.sh`

模型输出目录：

`models_imitation/finetuned_v11`

评估输出目录：

`agent_eval_reports/bc_ppo_eval_v11_100seeds`

本轮流程：

| 阶段 | 时间 |
|---|---:|
| V11 训练开始 | 2026-06-02 09:33 |
| V11A 训练完成 | 2026-06-02 09:58 |
| V11B 训练完成 | 2026-06-02 10:22 |
| V11C 训练完成 | 2026-06-02 10:46 |
| V11D 训练完成 | 2026-06-02 11:10 |
| 100 seeds 评估完成 | 2026-06-02 20:54 |

训练分成四个分支。每个分支都从 14M 附近出发，在 14.25M、14.5M、14.75M、15M 保存 checkpoint。

| 分支 | reward mode | 学习率 | clip_range | ent_coef | 目的 |
|---|---|---:|---:|---:|---|
| V11A | `pure_sparse` | 全程 `5e-7` | 0.03 | 0.0001 | 极保守稀疏胜负微调 |
| V11B | `pure_sparse` | 前两段 `1e-6`，后两段 `5e-7` | 0.05 | 0.0005 | 稍高探索的稀疏胜负微调 |
| V11C | `sparse_mix_002` | 前两段 `1e-6`，后两段 `5e-7` | 0.05 | 0.0005 | `0.02 * dense + terminal` |
| V11D | `sparse_mix_005` | 前两段 `1e-6`，后两段 `5e-7` | 0.05 | 0.0005 | `0.05 * dense + terminal` |

共同 PPO 参数：

| 参数 | 值 |
|---|---:|
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

## 3. 对手池设计

V11 的 opponent pool 继续以 `base_model` 为核心，但加入少量历史优秀 checkpoint 作为稳定项。

实际 opponent slots：

| 对手 | slot 数 | 占比 | 作用 |
|---|---:|---:|---|
| `base_model` | 18 | 85.7% | 主要优化目标 |
| `V6A 14M` | 1 | 4.8% | 当前 base 专项 champion，提供强策略分布 |
| `V10B 2M` | 1 | 4.8% | pure_sparse 历史较好 checkpoint |
| `V5 12M` | 1 | 4.8% | base-focused 历史 checkpoint |

此外，脚本从 V6A 14M 与 V10B 2M 的历史评估中提取了 76 个 hard seeds，保存在：

`agent_eval_reports/bc_ppo_eval_v11_100seeds/hard_seeds/initial_hard_seeds.txt`

这些 hard seeds 主要用于后续分析和筛查，不改变本轮 100 seeds 标准评估的 seed 集合。

## 4. 评估设置

评估脚本：

`eval_optimization_heuristic_models.py`

评估设置：

| 项目 | 设置 |
|---|---|
| 对手 | `base_model` |
| seeds | 0-99 |
| 每个 checkpoint 对局 | 正反手各 100 局，共 200 局 |
| action | 默认 stochastic action |
| ties | 本轮 summary 中均为 0 |
| 输出 | `summary.csv`、`summary.json`、`results.json` |

本轮评估过程中 Kaggle 环境曾两次在 agent 子进程 stderr 读取处触发 `JSONDecodeError`，因此评估被分段续跑。最终三段结果已合并到：

`agent_eval_reports/bc_ppo_eval_v11_100seeds/all_checkpoints/base_model`

## 5. 评估结果

### 5.1 完整 checkpoint 排名

| 排名 | Checkpoint | 分支 | vs base_model | agent0/agent1 | 平均城市格 agent0/agent1 |
|---:|---|---|---:|---:|---:|
| 1 | `bc_v11d_v6a14_sparse005_15000000` | V11D | 58.5% (117/200) | 59.0% / 58.0% | 3.97 / 4.20 |
| 2 | `bc_v11a_v6a14_pure_sparse_14500000` | V11A | 58.0% (116/200) | 59.0% / 57.0% | 3.70 / 3.49 |
| 3 | `bc_v11c_v6a14_sparse002_14750000` | V11C | 57.5% (115/200) | 55.0% / 60.0% | 3.89 / 4.27 |
| 4 | `bc_v11b_v6a14_pure_sparse_mid_14250000` | V11B | 57.0% (114/200) | 57.0% / 57.0% | 3.48 / 3.80 |
| 5 | `bc_v11b_v6a14_pure_sparse_mid_14750000` | V11B | 57.0% (114/200) | 58.0% / 56.0% | 3.93 / 3.81 |
| 6 | `bc_v11a_v6a14_pure_sparse_15000000` | V11A | 57.0% (114/200) | 48.0% / 66.0% | 3.66 / 4.28 |
| 7 | `bc_v11b_v6a14_pure_sparse_mid_15000000` | V11B | 56.5% (113/200) | 53.0% / 60.0% | 3.48 / 3.88 |
| 8 | `bc_v11d_v6a14_sparse005_14250000` | V11D | 56.5% (113/200) | 51.0% / 62.0% | 3.81 / 3.90 |
| 9 | `bc_v11b_v6a14_pure_sparse_mid_14500000` | V11B | 56.0% (112/200) | 51.0% / 61.0% | 3.74 / 3.82 |
| 10 | `bc_v11c_v6a14_sparse002_14250000` | V11C | 55.5% (111/200) | 52.0% / 59.0% | 4.00 / 3.53 |
| 11 | `bc_v11a_v6a14_pure_sparse_14750000` | V11A | 55.0% (110/200) | 49.0% / 61.0% | 3.21 / 3.83 |
| 12 | `bc_v11a_v6a14_pure_sparse_14250000` | V11A | 52.5% (105/200) | 54.0% / 51.0% | 3.85 / 3.58 |
| 13 | `bc_v11c_v6a14_sparse002_14500000` | V11C | 52.5% (105/200) | 51.0% / 54.0% | 3.71 / 3.47 |
| 14 | `bc_v11d_v6a14_sparse005_14750000` | V11D | 52.5% (105/200) | 46.0% / 59.0% | 3.57 / 3.81 |
| 15 | `bc_v11d_v6a14_sparse005_14500000` | V11D | 51.0% (102/200) | 46.0% / 56.0% | 3.63 / 3.85 |
| 16 | `bc_v11c_v6a14_sparse002_15000000` | V11C | 48.0% (96/200) | 46.0% / 50.0% | 3.53 / 3.79 |

### 5.2 分支统计

| 分支 | 平均胜率 | 最好 checkpoint | 最好胜率 | 现象 |
|---|---:|---|---:|---|
| V11A | 55.6% | `14500000` | 58.0% | 极低学习率能恢复部分胜率，但 15M 出现明显正反手不均衡 |
| V11B | 56.6% | `14250000` / `14750000` | 57.0% | 四个点最稳定，正反手整体较均衡 |
| V11C | 53.4% | `14750000` | 57.5% | `0.02*dense` 有一个较好点，但 15M 明显退化 |
| V11D | 54.5% | `15000000` | 58.5% | 最好单点来自 `0.05*dense`，但中间过程波动较大 |

## 6. 结果分析

### 6.1 V11 没有突破 V6A 14M

V11 最好 checkpoint 是 `bc_v11d_v6a14_sparse005_15000000`，对 `base_model` 为 58.5% (117/200)。这个结果高于 V7 的最好 base 结果，也略高于 V10B 2M 的 56.5%，说明稀疏胜负微调不是完全无效。

但它仍明显低于 V6A 14M 的 64.0% (128/200)。更关键的是，V11 的所有分支在第一个 14.25M checkpoint 都已经低于 V6A 14M：

| 模型 | vs base_model |
|---|---:|
| V6A 14M 起点 | 64.0% |
| V11A 14.25M | 52.5% |
| V11B 14.25M | 57.0% |
| V11C 14.25M | 55.5% |
| V11D 14.25M | 56.5% |

这说明 V6A 14M 的强表现很可能是一个较窄的策略峰值。即使用 `5e-7` 到 `1e-6` 的学习率、`0.03` 到 `0.05` 的 clip、稀疏终局奖励，PPO 更新仍会快速改变策略分布，导致原本针对 `base_model` 的 exploit 被削弱。

### 6.2 pure_sparse 更稳定，但上限不足

V11A 和 V11B 都使用 `pure_sparse`。其中 V11B 的四个 checkpoint 分布在 56.0%-57.0%，是本轮最稳定的分支。它说明 pure_sparse 可以避免 dense reward 的明显目标错配，但终局胜负信号过稀疏，短程更新很难稳定找到更高胜率方向。

V11A 更保守，学习率和探索都更低，但最好也只有 58.0%。15M 虽然总胜率达到 57.0%，但 agent0/agent1 为 48.0%/66.0%，正反手差异过大，不适合作为稳健 candidate。

### 6.3 少量 dense shaping 可能带来局部收益，也可能带来退化

V11C 和 V11D 分别使用 `sparse_mix_002` 与 `sparse_mix_005`。V11D 15M 是本轮最佳单点，达到 58.5%，正反手也比较均衡。但 V11D 的 14.5M 与 14.75M 只有 51.0% 和 52.5%，说明 `0.05*dense` 带来的优化方向不稳定。

V11C 的 14.75M 达到 57.5%，但 15M 下降到 48.0%。这进一步说明，在局部微调阶段，哪怕很小的 dense reward 权重也可能把策略拉离评估目标。

### 6.4 对手池仍然可能过宽

V11 的 base_model 占比已经达到 85.7%，但仍加入了 V6A 14M、V10B 2M、V5 12M。这个设置有助于防止完全过拟合 base，但如果目标是单纯提高 vs `base_model` 胜率，历史 checkpoint 可能仍然会稀释优化信号。

V6A 14M 本身是通过 dense competitive PPO 形成的特殊策略点。V11 试图从这个点继续训练，但 opponent pool 中包含历史强策略后，PPO 的优势估计不再只针对 base_model，可能导致策略朝“平均更稳”的方向移动，而不是继续强化对 base_model 的 exploit。

## 7. 结论

V11 完成了从 V6A 14M 出发的四分支低学习率稀疏奖励微调，并完成了 16 个 checkpoint 的 100 seeds vs `base_model` 评估。

主要结论：

- V11 最佳模型为 `bc_v11d_v6a14_sparse005_15000000`，vs `base_model` 为 58.5% (117/200)。
- V11B 是最稳定分支，四个 checkpoint 平均 56.6%，但上限只有 57.0%。
- V11 没有超过 V6A 14M 的 64.0%，因此不应替换当前 base 专项 champion。
- 稀疏奖励能缓解 dense reward mismatch，但不能自动保护 V6A 14M 的已有 exploit。
- 从 V6A 14M 继续 PPO 本身风险较高，即使学习率很低，也会迅速造成策略分布漂移。

如果只在 V11 内部选择保留模型，建议保留：

| 用途 | 推荐 checkpoint | 理由 |
|---|---|---|
| V11 单点最佳 | `bc_v11d_v6a14_sparse005_15000000.zip` | 58.5%，正反手 59.0%/58.0% |
| V11 稳定对照 | `bc_v11b_v6a14_pure_sparse_mid_14250000.zip` | 57.0%，正反手完全均衡 |
| pure_sparse 保守对照 | `bc_v11a_v6a14_pure_sparse_14500000.zip` | 58.0%，但略低于 V11D 15M |

但从全版本 champion 选择看，仍应保留：

`models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip`

## 8. 后续改进方向

1. 不再直接从 V6A 14M 做普通 PPO 更新。V11 和 V7 都显示，V6A 14M 的 base exploit 很容易被破坏。

2. 如果继续围绕 V6A 14M 优化，建议加入 KL/BC regularization，让新策略不要偏离起点策略过多。目标不是重新探索，而是做 constrained policy improvement。

3. 对 `base_model` 做更细的 failure-seed 分析。V11 已经整理了 76 个 hard seeds，后续可以只在这些 seeds 上做诊断，判断失败来自开局建城、夜晚燃料、worker 扩张、research 节奏还是末局 city tile 数量。

4. 如果目标仍是单纯超越 vs base_model 的 64%，可以尝试 base-only 或 95% base 的极窄对手池，并只跑 very short update，例如 25k-100k PPO steps 后立即评估，避免 0.25M 粒度已经错过局部峰值。

5. 将 V6A 14M 作为 teacher，训练一个带 teacher KL 的 PPO：优势函数仍来自 sparse terminal reward，但策略损失加入 `KL(policy || teacher)` 或行为蒸馏项，防止策略在早期就离开 V6A 14M 的动作分布。

6. 对 V11D 15M 做 deterministic/stochastic 对照评估。该模型正反手较均衡，可能是 V11 中最值得进一步检查的候选，但必须先确认 deterministic action 是否能稳定提升胜率。

