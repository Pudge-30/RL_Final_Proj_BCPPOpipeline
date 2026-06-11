# base_model vs heuristic_model 评估报告（100 seeds）

## 1. 评估概览

本次评估使用 seed 0-99，共 100 个随机种子；每个种子进行两局，分别交换双方位置，因此总计 200 局。评估脚本为串行执行，一次只运行一局，结果来自 `results.json` 和 `summary.json`。

总体结果为：`base_model` 74 胜、`heuristic_model` 126 胜、平局 0 局。`base_model` 综合胜率为 37.0%，`heuristic_model` 综合胜率为 63.0%。

## 2. 总体结果

| 模型 | 总胜场 | 综合胜率 | 平均城市格数 | 平均单位数 |
|---|---:|---:|---:|---:|
| `base_model` | 74/200 | 37.0% | 3.22 | 3.45 |
| `heuristic_model` | 126/200 | 63.0% | 5.08 | 5.52 |

平均对局长度约为 277.18 步。整体看，`heuristic_model` 相比 `base_model` 有明显优势。

## 3. 正反手结果

| 对局方向 | base_model 胜场 | heuristic_model 胜场 | base_model 胜率 | heuristic_model 胜率 | 平均步数 |
|---|---:|---:|---:|---:|---:|
| `base_model` vs `heuristic_model` | 40/100 | 60/100 | 40.0% | 60.0% | 277.63 |
| `heuristic_model` vs `base_model` | 34/100 | 66/100 | 34.0% | 66.0% | 276.72 |

`base_model` 作为 agent0 时胜率为 40.0%，作为 agent1 时胜率为 34.0%；`heuristic_model` 作为 agent0 时胜率为 66.0%，作为 agent1 时胜率为 60.0%。这说明在 100-seed 统计下，`heuristic_model` 在两种位置上都更强。

## 4. 资源指标

| 对局方向 | base 平均城市格数 | heuristic 平均城市格数 | base 平均单位数 | heuristic 平均单位数 |
|---|---:|---:|---:|---:|
| `base_model` vs `heuristic_model` | 3.13 | 4.51 | 3.43 | 5.15 |
| `heuristic_model` vs `base_model` | 3.31 | 5.65 | 3.47 | 5.88 |
| 综合 | 3.22 | 5.08 | 3.45 | 5.52 |

## 5. 结论

在 100 个 seed 的正反手评估中，`heuristic_model` 以 63.0% 胜率显著强于 `base_model`（37.0%）。后续比较新模型时，建议以该结果作为 baseline：若候选模型对 `heuristic_model` 的胜率明显超过 37.0%，才说明其相对当前 `base_model` 有更明确的提升。

