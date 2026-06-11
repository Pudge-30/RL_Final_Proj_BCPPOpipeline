# BC+PPO v3 100-Seed 训练与评估报告

## 1. 实验目标

v3 的目标是在 v2 的基础上重新验证一个问题：如果专家池改为以 `heuristic_model` 为主，是否能通过更强的单一规则专家获得更好的 BC 初始化，并在 PPO 微调后超过 v2。

本轮实验包含三部分：

- 使用 `heuristic_model` 主导的专家池采集 imitation dataset。
- 训练 v3 BC-only 模型，并分别评估 `base_model` 与 `heuristic`。
- 从 v3 BC 模型继续 PPO 微调到 20M steps，每 2M 保存 checkpoint，并使用 100 seeds 评估所有 checkpoint。

主要目录：

- BC 数据：`datasets/imitation/heuristic_model_oriented_v3_seed3000.npz`
- BC 模型：`models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip`
- PPO 模型：`models_imitation/finetuned_v3/`
- 评估结果：`agent_eval_reports/bc_ppo_eval_v3_100seeds/`

## 2. BC 专家数据

v3 数据集报告：

`datasets/imitation/heuristic_model_oriented_v3_seed3000.report.json`

采集设置：

| 项目 | 数值 |
|---|---:|
| episodes | 3000 |
| opponent | `model:models/base_model.zip` |
| reward mode | `competitive` |
| seed | 3000 |
| 有效样本数 | 4,200,183 |
| 总决策数 | 4,200,183 |
| skipped illegal | 0 |
| skipped missing | 0 |
| action 采样方式 | `model_masked_predict` |

专家池设计为 `heuristic_model` 主导，并混入少量 long-horizon PPO 专家：

| 专家 | 设定权重 | episode 数 | 有效样本数 | 样本占比 | 作用 |
|---|---:|---:|---:|---:|---|
| `models/heuristic_model.zip` | 0.70 | 2090 | 2,549,304 | 60.7% | 主专家，提供对 `base_model` 约 63% 胜率的规则化策略 |
| `models/long_horizon_vs_base.zip` | 0.20 | 613 | 1,179,047 | 28.1% | 补充直接对 `base_model` 的长视野对抗行为 |
| `models/long_horizon_vs_heuristic.zip` | 0.10 | 297 | 471,832 | 11.2% | 补充对 heuristic 的对抗和扩张行为 |

和 v2 一样，v3 使用 masked legal action 采样，避免了 v1 数据中大量 illegal action 被跳过的问题。v1 的 `multi_expert_weighted_seed1000` 数据存在约 41.31% illegal/missing 决策被跳过；v2/v3 均为 0。

## 3. BC 预训练

BC 输出模型：

`models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip`

训练报告：

`models_imitation/bc_heuristic_model_oriented_v3_seed3000.report.json`

BC 参数：

| 参数 | 值 |
|---|---:|
| train samples | 3,990,173 |
| validation samples | 210,010 |
| epochs | 500 |
| batch size | 4096 |
| eval batch size | 16384 |
| learning rate | 1e-4 |
| validation fraction | 0.05 |
| early stop patience | 12 |
| restore best | true |
| max grad norm | 0.5 |
| seed | 4000 |
| device | auto |
| tensorboard dir | `lux_tensorboard/imitation_bc_v3` |

最终 BC 指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.2537 |
| train accuracy | 90.46% |
| validation loss | 0.2578 |
| validation accuracy | 90.25% |

从动作分类指标看，v3 BC 是三版中拟合最好的。但 BC-only 对局表现并不好，这一点在后面的结果中很关键。

## 4. PPO 微调流程

PPO 从以下 BC 模型 warm start：

`models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip`

输出目录：

`models_imitation/finetuned_v3/`

共同 PPO 参数：

| 参数 | 值 |
|---|---:|
| reward mode | `competitive` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.10 |
| ent_coef | 0.003 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

和 v2 相比，v3 的 PPO 更保守：

- `clip_range` 从 v2 的 0.15 降到 0.10，降低策略更新幅度。
- `ent_coef` 从 v2 的 0.01 降到 0.003，减少过多随机探索对 heuristic-style 行为的破坏。
- 学习率从 5e-5/2.5e-5 逐步下降到 1e-5/7.5e-6/5e-6。

### 4.1 BC 到 8M

| 阶段 | 输入 | 输出 | learning rate | opponent pool |
|---|---|---|---:|---|
| BC -> 2M | BC | `2M` | 5e-5 | `BASE_ONLY` |
| 2M -> 4M | 2M | `4M` | 2.5e-5 | `BASE90_HEUR10` |
| 4M -> 6M | 4M | `6M` | 2.5e-5 | `BASE90_HEUR10` |
| 6M -> 8M | 6M | `8M` | 1e-5 | `V3_SELFPLAY_LIGHT` |

`BASE_ONLY` 只包含 `base_model`。

`BASE90_HEUR10` 包含 9 份 `base_model` 和 1 份 `heuristic`。

`V3_SELFPLAY_LIGHT` 包含 8 份 `base_model`，以及 v3 的 2M、4M 自身 checkpoint。

这一阶段的目标是让非常弱的 BC-only 快速进入真实环境 rollout，通过低学习率修正状态分布偏移，同时优先恢复对 `base_model` 的胜率。

### 4.2 8M 到 20M

第二轮从 8M 继续训练到 20M，每 2M 保存 checkpoint：

| 阶段 | 输入 | 输出 | learning rate | opponent pool 设计 |
|---|---|---|---:|---|
| 8M -> 10M | 8M | `10M` | 1e-5 | base-heavy + 6M/8M self-play |
| 10M -> 12M | 10M | `12M` | 1e-5 | base-heavy + 8M/10M + `long_horizon_vs_base` |
| 12M -> 14M | 12M | `14M` | 7.5e-6 | base + self-play + long-horizon experts |
| 14M -> 16M | 14M | `16M` | 7.5e-6 | base + self-play + long-horizon experts |
| 16M -> 18M | 16M | `18M` | 5e-6 | lower LR, more expert/self-play mix |
| 18M -> 20M | 18M | `20M` | 5e-6 | lower LR, more expert/self-play mix |

这一阶段引入历史 checkpoint 与 `long_horizon_vs_base`、`long_horizon_vs_heuristic`，目的是在保留 base 对抗压力的同时，让策略学习更稳定的扩张和后期行为。

## 5. 训练奖励曲线

完整训练曲线已生成在：

- `models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_full_reward_curve.csv`
- `models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_full_reward_curve.png`
- `models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_full_reward_curve.svg`
- `models_imitation/finetuned_v3/bc_heuristic_model_oriented_v3_full_reward_curve_summary.csv`

分段 reward 均值：

| 训练区间 | 平均 reward | 区间最大 reward | 区间末尾 reward |
|---|---:|---:|---:|
| 0-2M | 23.21 | 27.0 | 25.6 |
| 2-4M | 27.23 | 30.5 | 27.3 |
| 4-6M | 28.40 | 32.2 | 29.0 |
| 6-8M | 30.78 | 34.2 | 30.4 |
| 8-10M | 31.27 | 34.8 | 30.9 |
| 10-12M | 31.89 | 34.6 | 33.1 |
| 12-14M | 31.32 | 35.8 | 32.0 |
| 14-16M | 31.73 | 34.5 | 31.3 |
| 16-18M | 31.63 | 34.7 | 31.5 |
| 18-20M | 32.17 | 35.7 | 32.6 |

最高 reward 为 35.8，出现在约 13.84M steps。训练 reward 在 12M 后没有明显塌陷，但 100-seed 对战评估显示最佳 checkpoint 是 12M，而不是 20M。这说明 reward 曲线只能作为训练健康度指标，最终选择仍应以对战评估为准。

## 6. 100-Seed 评估设置

评估入口：

`eval_optimization_heuristic_models.py`

评估设置：

| 项目 | 值 |
|---|---:|
| opponents | `base_model`, `heuristic` |
| seeds | 0 到 99 |
| 每个对手每个 checkpoint | 100 seeds x 正反手 = 200 局 |
| 每个 checkpoint 总局数 | 400 局 |
| sleep_between_matches | 1.0 秒 |
| submission root | `submission_imitation_eval_bc_ppo_v3_100seeds`, `submission_imitation_eval_bc_ppo_v3_new_checkpoints_100seeds` |

BC-only 评估目录：

`agent_eval_reports/bc_ppo_eval_v3_100seeds/bc_only/`

全 checkpoint 评估目录：

`agent_eval_reports/bc_ppo_eval_v3_100seeds/all_checkpoints/`

## 7. BC-only 对比：v1/v2/v3

| 版本 | BC 模型 | vs base_model | vs heuristic | base 平均城市格数 | 说明 |
|---|---|---:|---:|---:|---|
| v1 | `bc_multi_expert_weighted_seed1000` | 35.0% | 13.5% | 1.70 | 多专家混合，但数据有 41.31% illegal/skipped |
| v2 | `bc_base_oriented_seed1000` | 41.5% | 18.5% | 2.44 | masked 数据干净，long-horizon 专家占比高 |
| v3 | `bc_heuristic_model_oriented_v3_seed3000` | 22.0% | 10.5% | 1.18 | heuristic_model 主导，动作准确率最高但实战最差 |

v3 的 BC-only 最差，尽管它的 validation accuracy 达到 90.25%。原因是 BC 的动作分类准确率并不等于完整对局能力：

- `heuristic_model` 的强度来自一整套规则逻辑和长期状态控制，单步 BC 很难完整复制。
- 常见动作占比高，容易抬高 accuracy；但少数关键动作，如建城、扩张、夜晚燃料安全、研究节奏，错误一次就会造成整局状态分布偏移。
- v3 BC-only 的平均城市格数只有 1.18，说明早期扩张和城市存活直接失败。
- 混入 long-horizon 专家后，相似状态可能有不同专家标签，BC 容易学到“平均动作”，而平均动作在 Lux 中往往不是好策略。

## 8. PPO 评估结果

### 8.1 全 checkpoint 排名

| 排名 | Checkpoint | vs base_model | vs heuristic | 双对手平均 | 平均城市格数 |
|---:|---|---:|---:|---:|---:|
| 1 | `12M` | 60.0% (120/200) | 41.0% (82/200) | 50.5% | 4.56 |
| 2 | `20M` | 53.5% (107/200) | 39.5% (79/200) | 46.5% | 4.07 |
| 3 | `18M` | 55.5% (111/200) | 37.0% (74/200) | 46.2% | 4.04 |
| 4 | `14M` | 52.5% (105/200) | 38.0% (76/200) | 45.2% | 4.13 |
| 5 | `10M` | 54.5% (109/200) | 34.5% (69/200) | 44.5% | 3.82 |
| 6 | `16M` | 51.0% (102/200) | 34.5% (69/200) | 42.8% | 3.97 |
| 7 | `6M` | 52.5% (105/200) | 32.5% (65/200) | 42.5% | 3.79 |
| 8 | `8M` | 51.0% (102/200) | 33.5% (67/200) | 42.2% | 3.83 |
| 9 | `4M` | 49.5% (99/200) | 33.5% (67/200) | 41.5% | 3.47 |
| 10 | `2M` | 46.5% (93/200) | 30.0% (60/200) | 38.2% | 3.15 |

### 8.2 关键结果

最佳 checkpoint 是 `12M`：

- 对 `base_model`：120/200，胜率 60.0%。
- 对 `heuristic`：82/200，胜率 41.0%。
- 双对手平均：50.5%。

和 8M 相比，12M 的提升很明显：

- base：51.0% -> 60.0%。
- heuristic：33.5% -> 41.0%。
- 双对手平均：42.2% -> 50.5%。

14M 之后没有继续稳定提升。20M 对 heuristic 仍有 39.5%，但 base 下降到 53.5%。当前最值得保留的是 12M。

## 9. 为什么 BC-only 最差，但 PPO 微调最好？

v3 的现象表面上矛盾：BC-only 最差，但 PPO 后最佳 checkpoint 达到 v1/v2/v3 当前最高的综合表现。实际原因是 BC 在这里不是最终策略，而是 policy prior。

### 9.1 BC-only 差，说明它不能直接闭环控制

BC-only 在真实对局中会遭遇状态分布偏移。它从专家轨迹中学到单步动作，但一旦早期动作偏离专家，后续观察进入训练集中较少出现的状态，模型缺少恢复能力。因此 v3 BC-only 的城市格数很低，对 base 只有 22.0%。

### 9.2 BC accuracy 高，仍然可以提供有效的动作先验

v3 BC 的 validation accuracy 为 90.25%，说明它确实学到了大量合法、合理、规则化的局部动作。虽然这些动作不能单独组成强策略，但它们给 PPO 提供了一个比随机初始化更好的策略分布：

- 合法动作概率更集中。
- 基础采集和城市操作更接近专家。
- 策略不会从完全随机的 Lux 行为开始探索。

PPO 随后通过在线 rollout 修正长期目标和状态分布偏移。

### 9.3 PPO 对 v3 的修正幅度最大

从 BC-only 到 12M：

| 指标 | BC-only | 12M PPO | 提升 |
|---|---:|---:|---:|
| vs base_model | 22.0% | 60.0% | +38.0 pct |
| vs heuristic | 10.5% | 41.0% | +30.5 pct |

这说明 v3 BC 虽然不是好 closed-loop policy，但作为初始化，它的局部规则先验非常适合被 PPO 继续优化。保守的 PPO 超参数也降低了破坏专家先验的风险。

### 9.4 12M 优于 20M，说明 PPO 的有效窗口有限

训练 reward 到 20M 仍不差，但对战胜率在 12M 后回落。可能原因：

- 继续训练引入的对手池更复杂，策略开始在多目标之间折中。
- 低学习率仍会持续改变 policy，可能损伤对 base_model 的专门适应。
- reward shaping 和最终胜负不是完全一致，reward 高不必然等于 100-seed 胜率高。

因此 v3 的关键不是“训练越久越好”，而是找到了 12M 附近的有效 PPO 修正窗口。

## 10. v1/v2/v3 的优点与可组合优化方向

### 10.1 v1 的优点

v1 的优点是专家多样性高，包含 base、heuristic、stable、long-horizon 等不同策略来源。它的缺点是数据采集时未使用 masked legal action，导致 41.31% 决策被跳过，数据效率和一致性都受损。

可继承点：

- 保留多专家多样性。
- 使用更多不同训练对手来源，降低单一专家风格过拟合。

必须避免：

- 不再使用未 masked 的 expert action 数据。

### 10.2 v2 的优点

v2 的优点是数据干净，且 long-horizon expert 占比高，BC-only 最强：

- BC-only 对 base_model：41.5%。
- BC-only 对 heuristic：18.5%。

这说明 v2 的专家池更适合直接训练 closed-loop BC policy，尤其是扩张和建城行为比 v3 更稳定。

可继承点：

- 保持 `long_horizon_vs_base` 和 `long_horizon_vs_heuristic` 的较高占比。
- 保留 `long_horizon_vs_base_gamma9993_slow` 这种高 gamma、长视野策略。
- 使用 masked 数据采集。

### 10.3 v3 的优点

v3 的优点不是 BC-only，而是 PPO warm start 后的可塑性：

- BC-only 很弱，但 PPO 12M 达到 base 60.0%、heuristic 41.0%。
- 说明 heuristic_model 主导数据提供了有价值的局部动作先验。
- 更保守的 PPO 参数有助于稳定利用这个先验。

可继承点：

- 保留一定比例 `heuristic_model`，但不应占到 60% 以上。
- 采用较保守的 PPO 微调参数：`clip_range=0.10`、`ent_coef=0.003`。
- 在 10M-14M 附近做密集 checkpoint，而不是盲目长训到 20M+。

## 11. 下一版建议：v4 组合方案

建议 v4 不再让 `heuristic_model` 占主导，而是做“v2 的长视野主体 + v3 的 heuristic 规则先验 + v1 的多样性”的组合。

### 11.1 建议专家池

| 专家 | 建议权重 | 理由 |
|---|---:|---|
| `models/long_horizon_vs_base.zip` | 0.35 | 保留 v2 对 base 的核心能力 |
| `models/long_horizon_vs_heuristic.zip` | 0.20 | 保留对 heuristic 的泛化能力 |
| `models/heuristic_model.zip` | 0.25 | 引入 v3 的规则化先验，但不再压倒其他专家 |
| `models_optimization/long_horizon_vs_base_gamma9993_slow.zip` | 0.15 | 补充高 gamma、长视野 base 对抗 |
| 其他稳定模型或历史最佳 12M | 0.05 | 增加多样性，可选 |

如果要更激进地冲 base_model，可把 `long_horizon_vs_base` 提到 0.40，把 `heuristic_model` 降到 0.20。

### 11.2 建议训练流程

1. 重新采集 masked imitation dataset，目标样本数约 4M-5M。
2. BC 参数沿用 v2/v3：500 epochs，batch size 4096，learning rate 1e-4，validation fraction 0.05。
3. 必须评估 BC-only，但只作为诊断，不作为最终选择标准。
4. PPO 使用 v3 的保守参数：`clip_range=0.10`、`ent_coef=0.003`。
5. 训练到 14M 即可先评估，重点保存 10M、11M、12M、13M、14M 的密集 checkpoint。
6. 对最佳点周围追加 100-seed 或更多 seed 验证。

### 11.3 建议对手池

前期：

- 以 `base_model` 为主，少量 `heuristic`。
- 目标是快速修正 BC 的状态分布偏移。

中期：

- 加入历史自身 checkpoint。
- 加入 `long_horizon_vs_base` 和 `long_horizon_vs_heuristic`。

后期：

- 不建议继续大幅拉长到 20M+。
- 若要继续训练，应围绕 12M 最佳点小学习率微调，而不是从 12M 直接长训。

## 12. 总结

v3 的关键结论是：

- `heuristic_model` 主导的 BC 数据不能产生强 BC-only。
- 但它产生的局部动作先验非常适合 PPO 微调。
- PPO 12M 是当前 v3 最佳模型，对 base_model 60.0%，对 heuristic 41.0%，双对手平均 50.5%。
- 12M 后继续训练收益不稳定，20M 未超过 12M。

后续最有希望的方向不是简单增加训练步数，而是整合三版优点：

- v1 的专家多样性。
- v2 的 long-horizon 主体和干净 masked 数据。
- v3 的 heuristic 规则先验和保守 PPO 微调。

以此构建 v4，更可能继续接近或超过 `long_horizon_vs_base` 与 `heuristic_model` 对 `base_model` 的 62%-63% 基线。
