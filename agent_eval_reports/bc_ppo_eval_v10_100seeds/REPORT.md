# BC+PPO V10 评估报告

生成时间：2026-06-02

## 1. 实验目的

V10 的目标是验证一个核心假设：当 V9C 的 BC-only 模型已经形成较强的 base-specialized 策略后，继续使用 dense competitive reward 可能会破坏已有行为；此时改用更接近真实胜负目标的稀疏奖励，可能更适合做短程 PPO 微调。

因此本轮从 V9C 的 BC-only 模型出发，分成两个短训分支：

- V10A：`sparse_mix`，奖励为 `0.1 * dense_reward + terminal_win_loss`。
- V10B：`pure_sparse`，奖励只使用终局胜负。

评估只对战 `base_model`，因为本轮目标不是综合泛化，而是检验稀疏胜负奖励是否能提升对 `base_model` 的胜率。

## 2. 起点模型

本轮起点为：

`models_imitation/bc_bail_v9c_base_top20.zip`

该模型是 V9C 的 BC-only 模型，来自 base-specialized BAIL top20 数据。此前 100 seeds 评估结果为：

| 模型 | vs base_model | agent0 | agent1 | 说明 |
|---|---:|---:|---:|---|
| V9C BC-only | 50.0% (100/200) | 49.0% | 51.0% | V9 中最强 BC-only |
| V9C dense PPO best | 51.5% (103/200) | 51.0% | 52.0% | V9C 2M，使用 competitive dense reward |

V9 的结论是：BC-only 已经有效，但 dense PPO 只带来很小提升，且 4M 后明显退化。因此 V10 重点测试 sparse reward 是否能减少 reward mismatch。

## 3. 训练流程与参数

临时脚本：

`run_bc_ppo_v10_temp.sh`

训练输出目录：

`models_imitation/finetuned_v10`

评估输出目录：

`agent_eval_reports/bc_ppo_eval_v10_100seeds`

### 3.1 分支设置

V10A 从 V9C BC-only 开始，使用 `sparse_mix`：

| Checkpoint | 起点 | 目标步数 | 学习率 | reward mode |
|---|---|---:|---:|---|
| `bc_v10a_sparse_mix_0500000` | V9C BC-only | 0.5M | 2.5e-6 | sparse_mix |
| `bc_v10a_sparse_mix_1000000` | V10A 0.5M | 1.0M | 2.5e-6 | sparse_mix |
| `bc_v10a_sparse_mix_1500000` | V10A 1.0M | 1.5M | 1e-6 | sparse_mix |
| `bc_v10a_sparse_mix_2000000` | V10A 1.5M | 2.0M | 1e-6 | sparse_mix |
| `bc_v10a_sparse_mix_2500000` | V10A 2.0M | 2.5M | 1e-6 | sparse_mix |
| `bc_v10a_sparse_mix_3000000` | V10A 2.5M | 3.0M | 1e-6 | sparse_mix |

V10B 从同一个 V9C BC-only 开始，使用 `pure_sparse`：

| Checkpoint | 起点 | 目标步数 | 学习率 | reward mode |
|---|---|---:|---:|---|
| `bc_v10b_pure_sparse_0500000` | V9C BC-only | 0.5M | 1e-6 | pure_sparse |
| `bc_v10b_pure_sparse_1000000` | V10B 0.5M | 1.0M | 1e-6 | pure_sparse |
| `bc_v10b_pure_sparse_1500000` | V10B 1.0M | 1.5M | 1e-6 | pure_sparse |
| `bc_v10b_pure_sparse_2000000` | V10B 1.5M | 2.0M | 1e-6 | pure_sparse |
| `bc_v10b_pure_sparse_2500000` | V10B 2.0M | 2.5M | 1e-6 | pure_sparse |
| `bc_v10b_pure_sparse_3000000` | V10B 2.5M | 3.0M | 1e-6 | pure_sparse |

### 3.2 PPO 超参数

两条分支使用相同 PPO 主参数：

| 参数 | 值 |
|---|---:|
| opponent | `model:models/base_model.zip` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.05 |
| ent_coef | 0.0005 |
| vf_coef | 0.5 |
| device | cpu |
| checkpoint_freq | 8192 |

### 3.3 奖励定义

V10A 的 `sparse_mix`：

```text
reward = 0.1 * dense_reward + terminal_win_loss
```

其中 `dense_reward` 保留资源、研究、单位、城市、city diff、fuel safety、损失惩罚等中间 shaping，但不包含终局胜负项，也不包含终局 city tile 数量项。`terminal_win_loss` 在终局根据最终局面分数给出 `+5/-5/0`。

V10B 的 `pure_sparse`：

```text
reward = terminal_win_loss
```

即只有终局胜负信号，中间过程不直接给 reward。这样做的目的是尽量让 PPO 的优化目标贴近评估指标，而不是继续优化 dense proxy。

## 4. 训练耗时与曲线

脚本执行时间：

| 阶段 | 开始 | 结束 | 耗时 |
|---|---|---|---:|
| V10A PPO 0-3M | 2026-06-01 22:57 | 2026-06-01 23:58 | 约 1.0 小时 |
| V10B PPO 0-3M | 2026-06-01 23:58 | 2026-06-02 00:56 | 约 1.0 小时 |
| V10A 100 seeds 评估 | 2026-06-02 00:56 | 2026-06-02 02:35 | 约 1.6 小时 |
| V10B 100 seeds 评估 | 2026-06-02 02:35 | 2026-06-02 04:13 | 约 1.6 小时 |

奖励曲线文件：

- `models_imitation/finetuned_v10/bc_v10a_sparse_mix_full_reward_curve.png`
- `models_imitation/finetuned_v10/bc_v10a_sparse_mix_full_reward_curve.svg`
- `models_imitation/finetuned_v10/bc_v10b_pure_sparse_full_reward_curve.png`
- `models_imitation/finetuned_v10/bc_v10b_pure_sparse_full_reward_curve.svg`

V10A 的训练 reward 在 1.2M-1.3M 附近出现较高点，最高 `ep_rew_mean` 约 3.91；后期到 3M 前有回落。V10B 的 reward 因为只有终局胜负，数值更稀疏、更噪声化，曲线本身不能直接和 V10A 比大小。两条曲线都再次说明：训练 reward 只能反映训练健康度，最终模型选择仍必须依赖 100-seed 对战评估。

## 5. 评估设置

评估脚本：

`eval_optimization_heuristic_models.py`

评估设置：

| 项目 | 设置 |
|---|---|
| 对手 | `base_model` |
| seeds | 0-99 |
| 每个 checkpoint 对局数 | 正反手各 100 局，共 200 局 |
| 评估策略 | 默认 stochastic action |
| 输出 | `summary.csv`、`summary.json`、`results.json` |

本轮没有评估 `heuristic`，因此报告中的所有胜率都只代表 vs `base_model` 的表现。

## 6. V10A 评估结果：sparse_mix

结果目录：

`agent_eval_reports/bc_ppo_eval_v10_100seeds/all_checkpoints/v10a_sparse_mix/base_model`

| Checkpoint | agent0 胜率 | agent1 胜率 | 总胜率 | 胜场 | 平局 | 平均城市格 agent0/agent1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.5M | 49.0% | 42.0% | 45.5% | 91/200 | 0 | 3.42 / 3.61 |
| 1.0M | 50.0% | 59.0% | 54.5% | 109/200 | 0 | 3.58 / 3.30 |
| 1.5M | 55.0% | 49.0% | 52.0% | 104/200 | 0 | 4.49 / 3.26 |
| 2.0M | 54.0% | 53.0% | 53.5% | 107/200 | 0 | 3.59 / 4.02 |
| 2.5M | 53.0% | 52.0% | 52.5% | 105/200 | 0 | 4.10 / 3.79 |
| 3.0M | 50.0% | 49.0% | 49.5% | 99/200 | 0 | 3.53 / 3.94 |

V10A 最好 checkpoint 是 `1.0M`，总胜率为 54.5%。如果更看重正反手均衡，`2.0M` 的 54.0%/53.0% 更稳，但总胜率略低，为 53.5%。

## 7. V10B 评估结果：pure_sparse

结果目录：

`agent_eval_reports/bc_ppo_eval_v10_100seeds/all_checkpoints/v10b_pure_sparse/base_model`

| Checkpoint | agent0 胜率 | agent1 胜率 | 总胜率 | 胜场 | 平局 | 平均城市格 agent0/agent1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.5M | 52.0% | 52.0% | 52.0% | 104/200 | 0 | 3.34 / 3.83 |
| 1.0M | 52.0% | 49.0% | 50.5% | 101/200 | 0 | 3.78 / 3.39 |
| 1.5M | 42.0% | 57.0% | 49.5% | 99/200 | 0 | 3.01 / 4.45 |
| 2.0M | 62.0% | 51.0% | 56.5% | 113/200 | 0 | 4.07 / 3.71 |
| 2.5M | 57.0% | 54.0% | 55.5% | 111/200 | 0 | 3.50 / 3.76 |
| 3.0M | 52.0% | 51.0% | 51.5% | 103/200 | 0 | 3.43 / 3.58 |

V10B 最好 checkpoint 是 `2.0M`，总胜率为 56.5%。这是 V10 中最强模型。`2.5M` 为 55.5%，略低但正反手更均衡一些。

## 8. 综合排名

| 排名 | 分支 | Checkpoint | vs base_model | agent0/agent1 | 说明 |
|---:|---|---|---:|---:|---|
| 1 | V10B pure_sparse | 2.0M | 56.5% (113/200) | 62.0% / 51.0% | V10 最强，对 base 有明显提升 |
| 2 | V10B pure_sparse | 2.5M | 55.5% (111/200) | 57.0% / 54.0% | 次优，正反手更均衡 |
| 3 | V10A sparse_mix | 1.0M | 54.5% (109/200) | 50.0% / 59.0% | V10A 最强 |
| 4 | V10A sparse_mix | 2.0M | 53.5% (107/200) | 54.0% / 53.0% | V10A 中最均衡 |
| 5 | V10A sparse_mix | 2.5M | 52.5% (105/200) | 53.0% / 52.0% | 稳定但不如 1M/2M |
| 6 | V10B pure_sparse | 0.5M | 52.0% (104/200) | 52.0% / 52.0% | very short PPO 已有小提升 |

与 V9C 起点相比：

| 模型 | vs base_model | 相对 V9C BC-only |
|---|---:|---:|
| V9C BC-only | 50.0% | 0 |
| V9C dense PPO best | 51.5% | +1.5 pp |
| V10A best | 54.5% | +4.5 pp |
| V10B best | 56.5% | +6.5 pp |

V10 的直接结论是：把 PPO reward 从 dense competitive 改为更稀疏、更接近胜负的目标，确实比 V9 的 dense PPO 更有效。尤其是 V10B 的 pure sparse，在短短 2M 步内达到 56.5%，明显超过 V9C dense PPO 的 51.5%。

但是，V10 仍未超过历史全局最强的 V6A 14M：V6A 14M 对 `base_model` 为 64.0%。因此 V10 证明了 sparse reward 方向有效，但还没有证明“从 V9C BC-only 出发”是当前最强路线。

## 9. 结果分析

### 9.1 pure_sparse 比 sparse_mix 更有效

V10B 的 best 为 56.5%，V10A 的 best 为 54.5%。这说明在 V9C BC-only 已经比较成型的前提下，直接用终局胜负信号做小步 PPO，比保留 0.1 倍 dense shaping 更贴合目标。

原因可能是：V9C BC-only 的基础行为已经足够稳定，中间 dense reward 不再是必要的探索引导，反而可能继续把策略推向资源、城市、燃料安全等 proxy 指标。pure sparse 虽然信号更稀疏，但它的梯度方向更接近最终评估目标。

### 9.2 V10B 的提升集中在短程窗口

V10B 在 2M 达到 56.5%，2.5M 降到 55.5%，3M 降到 51.5%。这说明 pure sparse PPO 不是越训越好，而是在 2M 左右出现了一个有效修正窗口。继续训练会带来策略漂移，逐渐损失对 `base_model` 的 exploit。

这和 V6/V7 的经验一致：当前任务中强 checkpoint 往往存在窄峰，checkpoint selection 比单纯延长训练更重要。

### 9.3 V10A 更稳定，但上限略低

V10A 的 1M、1.5M、2M、2.5M 都在 52%-54.5% 区间，整体比 V10B 更平滑。dense shaping 的 0.1 权重可能提供了一定稳定性，但也限制了对终局胜负的专门优化。V10A 3M 下降到 49.5%，说明 sparse_mix 同样不能长训。

如果只追求最高 base 胜率，V10B 2M 更好；如果追求正反手均衡，V10B 2.5M 或 V10A 2M 更稳。

### 9.4 胜率与训练 reward 仍不完全一致

V10A 的 reward 高点出现在 1.2M-1.3M 附近，但评估最好点是 1M。V10B 的 pure sparse reward 噪声更大，曲线值也不能与 V10A 直接比较。最终仍需要 100 seeds 对战评估来选择 checkpoint。

这进一步说明：reward 曲线适合监控训练是否崩溃，但不能替代实际胜率。

### 9.5 V10 没有达到历史最优，但验证了 V9 之后的改进方向

V9 的问题是 dense PPO 没能把强 BC-only 起点转化为更高胜率。V10 通过 sparse reward 把 V9C 起点从 50.0% 提升到 56.5%，说明问题不是 BC-only 路线完全失败，而是 PPO reward 与评估目标之间确实存在错配。

不过 V10 仍低于 V5 12M 的 58.0%，也低于 V6A 14M 的 64.0%。因此后续如果目标仍是冲击 75% vs `base_model`，不应只继续从 V9C BC-only 长训，而应把 sparse reward 与历史强 PPO checkpoint 结合。

## 10. 推荐保留模型

主推荐：

`models_imitation/finetuned_v10/bc_v10b_pure_sparse_2000000.zip`

理由：

- V10 最高 base 胜率：56.5%。
- 相比 V9C BC-only 提升 6.5 个百分点。
- 相比 V9C dense PPO best 提升 5.0 个百分点。
- 说明 pure sparse 在 V9C BC-only 起点上确实有效。

备选：

`models_imitation/finetuned_v10/bc_v10b_pure_sparse_2500000.zip`

理由：

- base 胜率 55.5%，略低于 2M。
- agent0/agent1 为 57.0%/54.0%，正反手更均衡。

## 11. 后续优化建议

1. 从 V10B 2M 做更细 checkpoint 搜索。

   建议围绕 1.75M-2.25M 做 0.25M 间隔短训，学习率降到 `5e-7` 到 `1e-6`。V10B 已经显示 2M 附近是有效窗口，不应直接继续训到很长。

2. 给 pure_sparse 加 BC/KL regularization。

   pure sparse 的优点是目标对齐，缺点是高方差、易漂移。可以在 PPO loss 中加入对 V9C BC-only 或 V10B 2M 的 teacher KL，或者周期性做少量 BC regularization，保留原始强行为。

3. 尝试更低 dense 权重的 sparse_mix。

   V10A 的 `0.1 * dense` 可能仍然偏大。可以尝试：

   - `0.02 * dense + terminal_win_loss`
   - `0.05 * dense + terminal_win_loss`
   - `terminal_win_loss` 权重提高到 `+10/-10`

   目标是保留少量训练稳定性，但避免 dense proxy 主导梯度。

4. 把 sparse reward 应用到历史强 PPO 起点。

   V10 从 V9C BC-only 出发已经能提升到 56.5%，但仍低于 V6A 14M 的 64.0%。后续更值得尝试的是从 V6A 14M 或 V5 12M 出发，使用 pure sparse 或低 dense sparse_mix 做 0.25M-1M 的短程微调。

5. 单独评估 deterministic action。

   当前评估默认使用 stochastic action。V9C/V10B 这类 BC 起点较强的模型，deterministic action 可能更接近专家主动作，值得对 V10B 2M、V10B 2.5M、V10A 2M 做一次 deterministic vs base_model 100 seeds 对比。

## 12. 总结

V10 完整执行了从 V9C BC-only 出发的两条 sparse reward PPO 短训分支，并完成所有 checkpoint 对 `base_model` 的 100 seeds 评估。

关键结果：

- V10A `sparse_mix` 最佳：1M，54.5%。
- V10B `pure_sparse` 最佳：2M，56.5%。
- V10B 2M 是本轮最佳模型。
- 相比 V9C BC-only 的 50.0%，V10B 2M 提升 6.5 个百分点。
- 相比 V9C dense PPO best 的 51.5%，V10B 2M 提升 5.0 个百分点。
- 但 V10 尚未超过历史最强 V6A 14M 的 64.0%。

结论：V10 不能说明 sparse reward 已经解决了整体问题，但它明确证明了此前 dense PPO reward 和 base_model 胜率之间存在错配。对于已经成型的 BC/base-specialized 策略，终局胜负奖励比 dense competitive reward 更适合做短程修正。后续最有价值的方向，是把 pure sparse 的目标对齐优势，与强 PPO checkpoint 起点、KL/BC regularization、密集 checkpoint selection 结合起来。
