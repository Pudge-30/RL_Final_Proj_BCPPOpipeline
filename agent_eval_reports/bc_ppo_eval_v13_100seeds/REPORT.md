# BC+PPO V13 Gated League PBT Report

## Configuration

- rounds: 6
- challengers per round: 4
- chunk steps: 100000
- fast gate: 20 seeds, win_rate >= 62.5%, min side >= 55.0%
- promotion gate: 100 seeds, win_rate >= 66.0%, min side >= 58.0%, Wilson lower >= 55.0%
- champion reference: V6A 14M, vs base_model = 64.0%

## Fast Gate Outputs

- `/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/agent_eval_reports/bc_ppo_eval_v13_100seeds/fast_round_01/gate/fast_ranked_summary.csv`
- `/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/agent_eval_reports/bc_ppo_eval_v13_100seeds/fast_round_02/gate/fast_ranked_summary.csv`
- `/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/agent_eval_reports/bc_ppo_eval_v13_100seeds/fast_round_03/gate/fast_ranked_summary.csv`
- `/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/agent_eval_reports/bc_ppo_eval_v13_100seeds/fast_round_04/gate/fast_ranked_summary.csv`
- `/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/agent_eval_reports/bc_ppo_eval_v13_100seeds/fast_round_05/gate/fast_ranked_summary.csv`
- `/home/kinova/qyh/tmp/Reinforcement_Learning/finalproj/proj2/agent_eval_reports/bc_ppo_eval_v13_100seeds/fast_round_06/gate/fast_ranked_summary.csv`

## Promotion Evaluation

| Rank | Candidate | Win Rate | agent0/agent1 | Wilson Low |
|---:|---|---:|---:|---:|
| 1 | `bc_v13_conservative_r01` | 62.5% (125/200) | 58.0%/67.0% | 55.6% |
| 2 | `bc_v13_balanced_r02` | 61.0% (122/200) | 54.0%/68.0% | 54.1% |
| 3 | `bc_v13_explore_r05` | 60.5% (121/200) | 59.0%/62.0% | 53.6% |
| 4 | `bc_v13_v9diverse_r01` | 53.0% (106/200) | 46.0%/60.0% | 46.1% |
| 5 | `bc_v13_explore_r06` | 52.0% (104/200) | 47.0%/57.0% | 45.1% |
| 6 | `bc_v13_balanced_r01` | 50.0% (100/200) | 45.0%/55.0% | 43.1% |
