# V6A 14M 800 Seeds 评估报告

## 1. 评估目的

本次评估用于重新验证历史最强 checkpoint `bc_v6a_from_v3_14000000.zip` 对 `base_model` 的真实稳定胜率。

此前在 V6 的 100 seeds 评估中，该模型对 `base_model` 达到 64.0% 胜率，是当时所有 BC+PPO 版本中对 `base_model` 的最好结果。但 V13 的实验显示 20 seeds fast gate 容易产生明显假阳性，因此本次将评估规模扩大到 800 seeds，用更低方差的结果判断该模型是否真的稳定强于 `base_model`。

## 2. 评估配置

| 项目 | 设置 |
|---|---|
| 被评估模型 | `models_imitation/finetuned_v6/bc_v6a_from_v3_14000000.zip` |
| 对手 | `models/base_model.zip` |
| seeds | `0..799`，共 800 个 seeds |
| 正反手 | 每个 seed 正反手各 1 局 |
| 总对局数 | 1600 局 |
| 评估脚本 | `run_eval_v6a14_800seeds_temp.sh` |
| 输出目录 | `agent_eval_reports/bc_v6a14_eval_800seeds/base_model` |
| action 方式 | 沿用项目默认评估流程，即 stochastic policy sampling |

## 3. 评估结果

| 位置 | 胜场 | 对局数 | 胜率 | Wilson 95% CI |
|---|---:|---:|---:|---:|
| candidate 作为 agent0 | 409 | 800 | 51.125% | 47.664% - 54.575% |
| candidate 作为 agent1 | 438 | 800 | 54.750% | 51.286% - 58.168% |
| 正反手合计 | 847 | 1600 | 52.938% | 50.488% - 55.373% |

城市格数均值：

| 位置 | 平均 city tiles |
|---|---:|
| candidate 作为 agent0 | 3.525 |
| candidate 作为 agent1 | 3.936 |

本次 1600 局中没有平局。

## 4. 与此前 100 Seeds 结果对比

此前 V6 报告中，`bc_v6a_from_v3_14000000.zip` 在 100 seeds 正反手 200 局评估中达到：

| 评估规模 | 胜率 |
|---|---:|
| V6 原始 100 seeds | 64.0% |
| 本次 800 seeds | 52.94% |

差异非常明显，说明原始 100 seeds 结果很可能高估了该 checkpoint 的真实强度。该模型并非完全无效，它在 800 seeds 下仍然略高于 50%，并且 Wilson 下界也略高于 50%。但它不再支持“稳定 64% 胜率”的结论。

## 5. 结果分析

### 5.1 V6A 14M 仍略强于 base_model，但优势很小

800 seeds 下总胜率为 52.94%，Wilson 95% 下界约 50.49%。这说明该模型相对 `base_model` 有轻微优势，但优势幅度远小于此前 100 seeds 的 64.0%。

从统计上看，本次结果更接近“略强模型”，而不是“明显强模型”。

### 5.2 正反手存在轻微不对称

candidate 作为 agent0 时胜率为 51.13%，作为 agent1 时胜率为 54.75%。两侧都高于 50%，但 agent1 明显更好。这说明模型的优势不是完全来自单边位置，但存在一定位置敏感性。

### 5.3 100 seeds 对 Lux 这类高方差任务仍然偏小

V6A 14M 从 100 seeds 的 64.0% 回落到 800 seeds 的 52.94%，说明单次 100 seeds 评估仍可能受到 seed 分布影响。尤其当多个 checkpoint 中挑选最高值时，选择偏差会进一步放大。

这也解释了 V13 中 fast gate 出现 75% 但 promotion 只有 52% 的现象：小 seed 数适合做粗筛，但不能作为最终强度判断。

### 5.4 当前历史最强模型需要重新排序

如果只看旧的 100 seeds 报告，V6A 14M 是最强模型。但加入本次 800 seeds 后，它的可信胜率应修正为约 53%。因此后续如果要判断 V12/V13 等模型是否超过 V6A 14M，不能再只用旧的 64.0% 作为基准。

更稳妥的做法是：对候选模型统一使用相同的大 seed 集，例如 800 seeds 或至少 400 seeds，再比较胜率。

## 6. 结论

本次 800 seeds 评估表明：

- `bc_v6a_from_v3_14000000.zip` 对 `base_model` 的真实胜率约为 52.94%。
- 它仍略强于 `base_model`，但并没有稳定达到此前 100 seeds 显示的 64.0%。
- 原始 100 seeds 结果很可能包含明显的 seed 方差或 checkpoint selection bias。
- 后续 gate / promotion 机制需要更大的 seed 数，尤其不能用 20 seeds 或单次 100 seeds 直接确认“历史最强”。

建议后续将最终候选评估标准调整为：

1. fast gate 使用 40-50 seeds，仅用于淘汰明显较差模型。
2. promotion gate 至少使用 100 seeds，但如果候选之间差距小于 5 个百分点，应追加到 400 或 800 seeds。
3. 对所有最终候选使用同一组 seeds，避免不同版本之间因 seed 集不同导致不可比。
4. 对 V12A 1.25M、V13 conservative r01、V13 balanced r02 等候选也做 800 seeds 复评，重新确认当前真正最强模型。
