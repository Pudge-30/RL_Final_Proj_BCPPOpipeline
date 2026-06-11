# V12 Temporary Training Manifest

V12 contains two branches:

- V12A: starts from V6A 12.5M, uses sparse_mix_002, teacher KL and BC replay.
- V12B: starts from V9C BC-only, uses pure_sparse, teacher KL and BC replay.

Hard seed union: `agent_eval_reports/bc_ppo_eval_v12_100seeds/hard_seeds/v6_v10_v11_failure_seed_union.txt`
Teacher replay report: `datasets/imitation/v12/v12_teacher_v6a14_hard_seed_replay.report.json`

Checkpoint candidates for 100-seed vs base_model evaluation:

- `bc_v12a_v6a125_kl_bc_sparse002_0250000`
- `bc_v12a_v6a125_kl_bc_sparse002_0500000`
- `bc_v12a_v6a125_kl_bc_sparse002_0750000`
- `bc_v12a_v6a125_kl_bc_sparse002_1000000`
- `bc_v12a_v6a125_kl_bc_sparse002_1250000`
- `bc_v12a_v6a125_kl_bc_sparse002_1500000`
- `bc_v12a_v6a125_kl_bc_sparse002_1750000`
- `bc_v12a_v6a125_kl_bc_sparse002_2000000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_0250000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_0500000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_0750000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_1000000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_1250000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_1500000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_1750000`
- `bc_v12b_v9c_bc_kl_bc_puresparse_2000000`
