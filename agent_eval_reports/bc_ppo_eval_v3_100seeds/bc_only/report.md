# BC+PPO v3 BC-only 评估报告（100 seeds）

## 1. 评估概览

本报告基于 `agent_eval_reports/bc_ppo_eval_v3_100seeds/bc_only/` 下的评估结果撰写。

评估对象为 v3 版本的 BC-only 模型：

`models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip`

评估对手包括：

- `base_model`
- `heuristic`

每个对手使用 100 个随机 seed，正反手各一局，因此每个对手共 200 局，总计 400 局。评估结果分别输出到：

- `agent_eval_reports/bc_ppo_eval_v3_100seeds/bc_only/base_model/`
- `agent_eval_reports/bc_ppo_eval_v3_100seeds/bc_only/heuristic/`

## 2. 训练流程与参数

### 2.1 专家数据集

v3 的专家数据集为：

`datasets/imitation/heuristic_model_oriented_v3_seed3000.npz`

数据采集配置：

- 采集局数：3000 episodes
- 总样本数：4,200,183
- 对手：`model:models/base_model.zip`
- 奖励模式：`competitive`
- 采集 seed：3000
- 设备：CPU
- 动作来源：`model_masked_predict`
- 非法或缺失动作比例：0.0%

专家池配置：

| 专家 | episode 数 | 样本数 | 样本占比 |
|---|---:|---:|---:|
| `heuristic_model` | 2090 | 2,549,304 | 60.7% |
| `long_horizon_vs_base` | 613 | 1,179,047 | 28.1% |
| `long_horizon_vs_heuristic` | 297 | 471,832 | 11.2% |

设计目标是让 BC 主要模仿 `heuristic_model`，同时保留少量 long-horizon PPO 模型的扩张和后期策略。

### 2.2 BC 预训练

BC 模型输出：

`models_imitation/bc_heuristic_model_oriented_v3_seed3000.zip`

主要训练参数：

| 参数 | 值 |
|---|---:|
| 训练样本数 | 3,990,173 |
| 验证样本数 | 210,010 |
| epochs | 500 |
| batch size | 4096 |
| eval batch size | 16384 |
| learning rate | 0.0001 |
| validation fraction | 0.05 |
| early stop patience | 12 |
| restore best | true |
| max grad norm | 0.5 |
| seed | 4000 |
| device | auto |

最终 BC 指标：

| 指标 | 数值 |
|---|---:|
| train loss | 0.2537 |
| train accuracy | 90.46% |
| validation loss | 0.2578 |
| validation accuracy | 90.25% |

从监督学习指标看，v3 BC 的拟合效果明显好于 v2 BC；但胜负评估显示，较高的动作分类准确率并没有直接转化为对局胜率。

## 3. BC-only 评估结果

### 3.1 对战 base_model

| 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 |
|---|---:|---:|---:|---:|---:|
| `bc_heuristic_model_oriented_v3_bc_only` | 44/156/0 | 22.0% | 14.0% | 30.0% | 1.18 |

对 `base_model` 的表现较弱。BC-only 作为 agent0 时只赢 14/100 局，作为 agent1 时赢 30/100 局，存在明显先后手差异。

### 3.2 对战 heuristic

| 模型 | 胜/负/平 | 综合胜率 | agent0 胜率 | agent1 胜率 | 平均城市格数 |
|---|---:|---:|---:|---:|---:|
| `bc_heuristic_model_oriented_v3_bc_only` | 21/179/0 | 10.5% | 9.0% | 12.0% | 0.86 |

对 `heuristic` 的结果更弱，综合胜率只有 10.5%。平均城市格数不足 1，说明模型在大量局中没有稳定完成早期城市扩张或城市存活。

## 4. 与 PPO checkpoint 对比

v3 后续 PPO checkpoint 的 100-seed 结果如下：

| checkpoint | vs base_model | vs heuristic |
|---|---:|---:|
| BC-only | 22.0% | 10.5% |
| 2M | 46.5% | 30.0% |
| 4M | 49.5% | 33.5% |
| 6M | 52.5% | 32.5% |
| 8M | 51.0% | 33.5% |

PPO 微调带来的提升非常明显：

- 对 `base_model`：从 22.0% 提升到最高 52.5%。
- 对 `heuristic`：从 10.5% 提升到最高 33.5%。
- 平均城市格数也从 BC-only 的低水平提升到 PPO checkpoint 的 3-4 左右。

这说明 v3 的 BC 模型更适合作为 PPO 初始化，而不是直接作为最终策略使用。

## 5. 关键结论

1. v3 BC-only 不适合直接提交或作为最终模型。

   尽管 BC 训练集验证准确率达到 90.25%，但实际对局胜率只有 base 22.0%、heuristic 10.5%。动作级模仿准确率和长期胜负目标之间存在明显差距。

2. `heuristic_model` 主导的数据集提升了监督学习拟合度，但没有直接复制 heuristic 的胜率。

   主要原因可能是 Lux 中单步动作模仿对状态分布非常敏感。BC-only 一旦早期偏离专家轨迹，后续状态会进入训练集中较少出现的区域，错误会累积。

3. PPO 微调是必要步骤。

   从 BC-only 到 2M PPO，胜率已有大幅提升；继续到 6M/8M 后，对 base_model 达到 51%-52.5%。这表明 v3 BC 初始化本身有价值，但需要在线强化学习修正分布偏移和长期目标。

4. 当前 v3 的主要短板仍在对 heuristic 的鲁棒性。

   8M PPO 对 heuristic 最高约 33.5%，仍明显低于对 base_model 的 50% 以上水平。后续如果目标是双对手泛化，需要在 PPO 阶段增加 heuristic 或 strong checkpoint 的对战比例。

## 6. 后续建议

- 不建议单独保留 BC-only 作为候选提交模型。
- 后续报告和模型选择应优先比较 PPO 后的 6M、8M，以及继续训练到 10M-20M 后的新 checkpoint。
- 若继续优化 BC 阶段，可考虑加入 DAgger 或在线纠偏数据，而不是只增加专家数据量。
- 若目标是超过 `heuristic_model` 对 base 的 63% 胜率，应重点优化 PPO 对手池和胜负奖励，而不是期待 BC-only 直接达到该水平。
