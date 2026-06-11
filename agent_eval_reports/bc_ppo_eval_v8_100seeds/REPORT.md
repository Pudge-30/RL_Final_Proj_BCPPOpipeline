# BC+PPO v8 100-Seed 训练与评估报告

## 1. 实验目标

v8 的目标是验证 BAIL-style 数据筛选是否能构造出更强的 BC 初始化，并进一步通过 PPO 微调提升对 `base_model` 的胜率。

和 v6/v7 的主要区别是：v8 不再直接从历史 PPO checkpoint 继续训练，而是先基于多个强策略采集轨迹，训练 upper-envelope value model，对样本做状态条件筛选，再用筛出的高质量动作重新 BC。

主要目录：

- BAIL raw dataset：`datasets/imitation/bail_v8_raw_seed8000.npz`
- BAIL value model：`models_imitation/bail_v8_upper_envelope_value.pt`
- top25 数据集：`datasets/imitation/bail_v8_selected_top25.npz`
- top35 数据集：`datasets/imitation/bail_v8_selected_top35.npz`
- BC 模型：`models_imitation/bc_bail_v8a_top25.zip`、`models_imitation/bc_bail_v8b_top35.zip`
- PPO 模型：`models_imitation/finetuned_v8/`
- 评估结果：`agent_eval_reports/bc_ppo_eval_v8_100seeds/`
- reward 曲线：`models_imitation/finetuned_v8/bc_v8a_bail_top25_full_reward_curve.png`

本轮流程已完成：

| 阶段 | 时间 |
|---|---:|
| V8A PPO 训练开始 | 2026-06-01 00:16 |
| V8A PPO 训练完成 | 2026-06-01 06:52 |
| 全 checkpoint 100-seed 评估完成 | 2026-06-01 09:18 |

## 2. BAIL-Style 数据构造

### 2.1 原始轨迹池

v8 采集了 5500 个 episode，共得到 4,830,388 个有效 imitation samples，非法或缺失动作数为 0。

专家池构成如下：

| 专家 | 样本数 | 占比 |
|---|---:|---:|
| `v6a_from_v3_14M` | 1,263,698 | 26.16% |
| `long_horizon_vs_base` | 1,118,960 | 23.16% |
| `v6a_from_v3_12.5M` | 885,954 | 18.34% |
| `v3 12M` | 745,336 | 15.43% |
| `heuristic_model` | 467,851 | 9.69% |
| `v4 14M` | 233,392 | 4.83% |
| `gamma9993_slow` | 115,197 | 2.38% |

对手池中 `base_model` 占主要部分：

| 对手 | episode 数 |
|---|---:|
| `base_model` | 3552 |
| `heuristic` | 557 |
| `v6a_from_v3_14M` | 553 |
| `v6a_from_v3_12.5M` | 459 |
| `v3 12M` | 379 |

原始 return 统计：

| 指标 | 值 |
|---|---:|
| mean | 10.37 |
| std | 9.38 |
| min | -18.84 |
| max | 59.64 |

### 2.2 Upper-Envelope 筛选

v8 训练了一个 BAIL upper-envelope value model，用 `G_i - V_upper(s_i)` 作为样本筛选依据，并按 `object_action` 做分层筛选，避免动作类型塌缩。

筛选结果如下：

| 分支 | 保留比例 | 样本数 | return mean | return max |
|---|---:|---:|---:|---:|
| V8A top25 | 25% | 1,207,601 | 19.06 | 59.64 |
| V8B top35 | 35% | 1,690,640 | 18.06 | 59.64 |
| Raw | 100% | 4,830,388 | 10.37 | 59.64 |

筛选本身是有效的：top25/top35 的平均 return 明显高于 raw dataset。V8A top25 更纯，V8B top35 保留更多状态覆盖。

## 3. BC-Only 结果

BC 参数沿用此前 v2/v3/v4 的设置：

| 参数 | 值 |
|---|---:|
| epochs | 500 |
| batch size | 4096 |
| learning rate | 1e-4 |
| validation fraction | 0.05 |
| early stop patience | 12 |
| restore best | true |

BC-only 100-seed 结果如下：

| 模型 | vs base_model | vs heuristic | 双对手平均 |
|---|---:|---:|---:|
| V8A top25 BC-only | 42.5% (85/200) | 23.0% (46/200) | 32.75% |
| V8B top35 BC-only | 41.5% (83/200) | 22.5% (45/200) | 32.00% |
| V2 BC-only | 41.5% | 18.5% | 30.00% |
| V4 BC-only | 29.5% | 18.0% | 23.75% |
| V3 BC-only | 22.0% | 10.5% | 16.25% |

结论：

- V8A top25 是当前最强 BC-only，对 `base_model` 达到 42.5%，略高于 V2 的 41.5%。
- V8A/V8B 对 `heuristic` 都高于 V2，说明 BAIL 筛选保留了一定泛化性。
- 但 V8 BC-only 没有达到预期的 45%-50% 区间，说明 BAIL-style 筛选带来的是小幅提升，而不是质变。

## 4. PPO 微调设置

本轮只对 V8A top25 进行 PPO 微调，因为它的 BC-only 结果略优于 V8B。

PPO 共同参数：

| 参数 | 值 |
|---|---:|
| reward mode | `competitive` |
| n_steps | 8192 |
| batch_size | 2048 |
| gamma | 0.999 |
| gae_lambda | 0.98 |
| clip_range | 0.08 |
| ent_coef | 0.0015 |
| vf_coef | 0.5 |
| checkpoint_freq | 8192 |
| device | cpu |

训练流程：

| 阶段 | 输入 | 输出 checkpoint | target steps | learning rate |
|---|---|---|---:|---:|
| BC -> 10M | V8A BC-only | `bc_v8a_bail_top25_10000000` | 10,000,000 | 1e-5 |
| 10M -> 11M | 10M | `bc_v8a_bail_top25_11000000` | 11,000,000 | 5e-6 |
| 11M -> 12M | 11M | `bc_v8a_bail_top25_12000000` | 12,000,000 | 5e-6 |
| 12M -> 13M | 12M | `bc_v8a_bail_top25_13000000` | 13,000,000 | 2.5e-6 |
| 13M -> 14M | 13M | `bc_v8a_bail_top25_14000000` | 14,000,000 | 2.5e-6 |

对手池约 66.7% 为 `base_model`，其余加入：

- `long_horizon_vs_base`
- `long_horizon_vs_base_gamma9993_slow`
- V6A 14M
- V6A 12.5M
- V3 12M / V4 14M
- 当前 V8A 自身历史 checkpoint

## 5. Reward 曲线

reward 曲线文件：

- `models_imitation/finetuned_v8/bc_v8a_bail_top25_full_reward_curve.csv`
- `models_imitation/finetuned_v8/bc_v8a_bail_top25_full_reward_curve_summary.csv`
- `models_imitation/finetuned_v8/bc_v8a_bail_top25_full_reward_curve.png`

分段统计如下：

| 区间 | 点数 | 平均 reward | 最大 reward | 末尾 reward |
|---|---:|---:|---:|---:|
| 0M-10M | 1220 | 28.22 | 31.9 | 31.3 |
| 10M-11M | 122 | 29.74 | 31.7 | 29.9 |
| 11M-12M | 122 | 30.16 | 32.5 | 29.0 |
| 12M-13M | 122 | 30.40 | 33.1 | 29.8 |
| 13M-14M | 122 | 30.64 | 33.3 | 31.6 |

reward 曲线整体持续上升，尤其 10M 后的分段均值从 29.74 上升到 30.64。但最终对战胜率并没有同步继续上升，说明 reward 仍然不能直接替代 100-seed 对战评估。

## 6. 100-Seed PPO 评估结果

评估设置：

| 项目 | 设置 |
|---|---|
| seeds | 0-99 |
| 每个对手每个 checkpoint | 正反手各 100 局，共 200 局 |
| 每个 checkpoint 总局数 | 400 局 |
| 对手 | `base_model`、`heuristic` |
| ties | PPO checkpoint 中均为 0 |

### 6.1 综合排名

| 排名 | Checkpoint | vs base_model | vs heuristic | 双对手平均 | 平均城市格数 |
|---:|---|---:|---:|---:|---:|
| 1 | `V8A 13M` | 52.5% (105/200) | 29.0% (58/200) | 40.75% | 3.09 |
| 2 | `V8A 11M` | 54.0% (108/200) | 27.0% (54/200) | 40.50% | 3.04 |
| 3 | `V8A 14M` | 52.0% (104/200) | 29.0% (58/200) | 40.50% | 3.00 |
| 4 | `V8A 12M` | 52.5% (105/200) | 26.0% (52/200) | 39.25% | 3.09 |
| 5 | `V8A 10M` | 49.5% (99/200) | 23.5% (47/200) | 36.50% | 2.96 |

### 6.2 按步数展开

| Checkpoint | vs base_model | vs heuristic | 双对手平均 | base agent0/agent1 | heuristic agent0/agent1 |
|---|---:|---:|---:|---:|---:|
| V8A 10M | 49.5% | 23.5% | 36.50% | 49.0%/50.0% | 25.0%/22.0% |
| V8A 11M | 54.0% | 27.0% | 40.50% | 55.0%/53.0% | 28.0%/26.0% |
| V8A 12M | 52.5% | 26.0% | 39.25% | 50.0%/55.0% | 25.0%/27.0% |
| V8A 13M | 52.5% | 29.0% | 40.75% | 50.0%/55.0% | 28.0%/30.0% |
| V8A 14M | 52.0% | 29.0% | 40.50% | 46.0%/58.0% | 30.0%/28.0% |

## 7. 关键结论

### 7.1 PPO 有效提升了 V8A BC-only，但上限不高

V8A 从 BC-only 到 PPO 的提升如下：

| 阶段 | vs base_model | vs heuristic | 双对手平均 |
|---|---:|---:|---:|
| V8A BC-only | 42.5% | 23.0% | 32.75% |
| V8A 10M | 49.5% | 23.5% | 36.50% |
| V8A 11M | 54.0% | 27.0% | 40.50% |
| V8A 13M | 52.5% | 29.0% | 40.75% |

PPO 确实带来了明显提升：对 `base_model` 最多提升 +11.5 pct，对 `heuristic` 最多提升 +6.0 pct。但这个提升幅度仍然低于 v3/v6 这类从 PPO checkpoint 继续发展的路线。

### 7.2 最强 base checkpoint 是 V8A 11M

`bc_v8a_bail_top25_11000000.zip` 对 `base_model` 达到 54.0%，是 V8 内部对 base 最强 checkpoint。

但它仍低于：

- V3 12M：60.0%
- V4 14M：60.0%
- V6A 14M：64.0%
- V7 最好 base：57.0%

因此如果目标是专门对战 `base_model`，V8A 11M 不能替代 V6A 14M。

### 7.3 综合最好是 V8A 13M，但仍不够强

V8A 13M 的双对手平均为 40.75%，是 V8 内部综合最好 checkpoint。但它明显低于：

- V6A 12.5M：52.00%
- V6A 14M：51.00%
- V3 12M：50.50%
- V7 15M：48.75%

这说明 BAIL-style BC 初始化虽然比普通 BC 更好，但接 PPO 后并没有形成新的强策略分布。

### 7.4 Reward 曲线上升不代表胜率继续上升

13M-14M 的 reward 分段均值最高，为 30.64；但对 `base_model` 的胜率没有继续提升，反而从 11M 的 54.0% 降到 14M 的 52.0%。这和此前 v6/v7 的经验一致：reward 曲线只能判断训练是否正常，不能作为 checkpoint 选择依据。

## 8. 为什么 V8 没有达到预期

### 8.1 BAIL 筛选提升了样本质量，但没有解决闭环分布问题

BAIL top25 的平均 return 从 raw 的 10.37 提升到 19.06，说明筛选确实挑出了更好的动作。但 BC 仍然是单步模仿，不能保证在自己生成的闭环状态分布中继续访问这些高质量状态。

这也是 V8 BC-only 只达到 42.5% 的主要原因：它学到了更干净的局部动作，但没有学到 V6A 14M 那种经过 PPO 对局形成的完整策略闭环。

### 8.2 Upper-envelope 的状态价值可能不够区分 Lux 中的长期优势

Lux 的胜负高度依赖长线城市扩张、夜晚生存、资源规划和局部冲突。当前 `G_i` 虽然加入了 terminal win/loss 和 city diff，但仍可能无法充分区分“短期看起来好”和“长期真正赢”的动作。

### 8.3 V8 的 PPO 起点更像 V2：BC 直接可用，但 PPO 可塑性有限

V8A BC-only 已经比 V3/V4 BC-only 强很多，但 PPO 后上限只有 54.0% base。这个现象接近 V2/V5：强 BC-only 不一定带来最高 PPO 上限。相比之下，V3 BC-only 很弱，但 PPO 后能到 60.0%，说明它的策略先验更容易被 PPO 修正到强对局策略。

## 9. 与历史版本对比

| 版本 | 最佳 checkpoint | vs base_model | vs heuristic | 双对手平均 | 说明 |
|---|---|---:|---:|---:|---|
| V2 BC-only | BC-only | 41.5% | 18.5% | 30.00% | 此前最强 BC-only |
| V8A BC-only | BC-only | 42.5% | 23.0% | 32.75% | 当前最强 BC-only，但提升有限 |
| V2 PPO | 24M 综合 / 6M base | 52.5% / 53.0% | 36.0% / 29.0% | 44.25% / 41.0% | 仍强于 V8 PPO 综合 |
| V3 PPO | 12M | 60.0% | 41.0% | 50.50% | PPO 可塑性最好 |
| V6A PPO | 12.5M 综合 / 14M base | 60.0% / 64.0% | 44.0% / 38.0% | 52.00% / 51.00% | 当前最佳 |
| V7 PPO | 15M 综合 / 14.25M base | 55.5% / 57.0% | 42.0% / 35.5% | 48.75% / 46.25% | 从 V6A 14M 继续微调失败 |
| V8A PPO | 13M 综合 / 11M base | 52.5% / 54.0% | 29.0% / 27.0% | 40.75% / 40.50% | BAIL 初始化有效但上限不足 |

## 10. 后续建议

1. 不建议沿 V8A 继续训练到 20M。

   V8A 在 11M 达到 base 峰值 54.0%，之后 12M-14M 没有继续提升。reward 虽然上升，但胜率不跟随，继续加长训练价值较低。

2. V8A 11M 可以作为诊断模型保留，但不是最终候选。

   推荐保留：

   `models_imitation/finetuned_v8/bc_v8a_bail_top25_11000000.zip`

   它是 V8 内部对 `base_model` 最强的 checkpoint。

3. 当前最终候选仍应使用 V6A。

   - base 专项：`models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip`
   - 综合最强：`models_imitation/finetuned_v6/bc_v6a_from_v3_12500000.zip`

4. 如果继续探索 BAIL，建议调整 return 设计，而不是直接继续 PPO。

   具体方向：

   - 增强 terminal win/loss 权重，让筛选更贴近胜负。
   - 按对手分别训练 value model，避免 base/heuristic/历史 checkpoint 的 return 混在一起。
   - 对 V6A 14M 的获胜轨迹单独做 BAIL 筛选，减少长尾专家混入。
   - 采集 action 前后的局面差分特征，把城市扩张、夜晚生存、单位存活等长期指标更明确写入 return。

## 11. 总结

V8 验证了一个有价值但不充分的结论：BAIL-style upper-envelope 筛选可以提升 BC-only 质量，V8A top25 成为当前最强 BC-only；但这个提升没有转化为更高 PPO 上限。

V8A PPO 最佳对 `base_model` 为 54.0%，综合最佳为 40.75%，均明显低于 V6A。当前要冲击更高 base 胜率，不应继续沿 V8A 加长训练，而应回到 V6A 强 checkpoint 或重新设计 BAIL return 与数据筛选策略。

