# V6A 14M Deterministic Eval Compare

| Mode | vs base_model | agent0 | agent1 | city tiles agent0/agent1 |
|---|---:|---:|---:|---:|
| stochastic | 64.0% (128/200) | 64.0% | 64.0% | 4.29/3.56 |
| deterministic | 38.5% (77/200) | 32.0% | 45.0% | 1.88/2.35 |

Deterministic minus stochastic: -25.5 percentage points.

Deterministic report: `agent_eval_reports/bc_ppo_eval_v6_100seeds/deterministic_v6a14/base_model`
Comparison CSV: `agent_eval_reports/bc_ppo_eval_v6_100seeds/deterministic_v6a14/deterministic_vs_stochastic_compare.csv`
