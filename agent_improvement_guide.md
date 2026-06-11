# Proj2 Agent Improvement Guide

This guide documents the implemented evaluation tooling, the heuristic agent, and the next RL upgrade paths for beating the current PPO baseline.

## Files Added

- `heuristic_agent.py`: a Kaggle-compatible rule-based Lux AI agent.
- `evaluate_agents.py`: a multi-seed evaluator for comparing two agents.

The current PPO baseline is assumed to be available through:

```text
submission_build/main.py
```

The heuristic agent is available through:

```text
heuristic_agent.py
```

## Heuristic Agent Strategy

The heuristic agent is designed to exploit weaknesses of the current PPO baseline, especially the fact that the PPO model was trained against a weak default opponent.

### City Policy

Each city tile chooses among worker production and research:

- Build workers while the current unit count is below the city tile count.
- Research to unlock coal at 50 research points.
- Continue research toward uranium at 200 research points.
- Avoid overproducing units when city fuel is low.

The goal is to quickly increase worker count while still reaching key technology thresholds.

### Worker Policy

Workers use simple rule-based control:

- If carrying enough resources and standing on a valid empty tile, build a city when expansion is attractive.
- If nearly full, return to the nearest friendly city tile.
- If night is close and the worker is carrying fuel, return to safety.
- Otherwise move toward the best available resource.

Resource priority is:

1. Uranium, if researched.
2. Coal, if researched.
3. Wood.

The resource target score combines resource value, amount, and distance.

### Movement Policy

Movement is greedy:

- Select the direction that reduces Manhattan distance to the target.
- Avoid enemy city tiles.
- Avoid reserved destinations and most friendly-unit collisions.
- Friendly city tiles are treated as valid stackable destinations.

This is intentionally simple and fast; it should be easy to debug and improve.

## Evaluation

Run a quick comparison:

```bash
python evaluate_agents.py --agent0 heuristic --agent1 ppo --seeds 0 1 2 3 4
```

Run a broader evaluation:

```bash
python evaluate_agents.py --agent0 heuristic --agent1 ppo --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19
```

Run the recommended two-sided comparison in one command:

```bash
python compare_heuristic_vs_ppo.py --seeds 0 1 2 3 4 5 6 7 8 9
```

This creates:

```text
agent_eval_reports/heuristic_vs_ppo.json
agent_eval_reports/ppo_vs_heuristic.json
```

Save replays:

```bash
python evaluate_agents.py --agent0 heuristic --agent1 ppo --seeds 0 1 2 --render-html
```

Reverse player order to check first/second-player bias:

```bash
python evaluate_agents.py --agent0 ppo --agent1 heuristic --seeds 0 1 2 3 4
```

The evaluator writes detailed results to:

```text
evaluation_results.json
```

Metrics include:

- win counts and win rate;
- average city tile count;
- average unit count;
- average research points;
- average city fuel;
- average number of environment steps.

## Recommended Comparison Protocol

Use both player orders:

```bash
python evaluate_agents.py --agent0 heuristic --agent1 ppo --seeds 0 1 2 3 4 5 6 7 8 9 --json-out eval_heuristic_vs_ppo.json
python evaluate_agents.py --agent0 ppo --agent1 heuristic --seeds 0 1 2 3 4 5 6 7 8 9 --json-out eval_ppo_vs_heuristic.json
```

Consider the heuristic stronger only if it performs well in both orders.

## Next RL Upgrade Paths

### Observation Fixes

The current `AgentPolicy.get_observation` builds object nodes for friendly and opponent units. The loop over `t` currently still reads `game.state["teamStates"][team]["units"]`, which should be inspected before further PPO training. If opponent unit features are wrong, the policy cannot reliably react to opponents.

High-value observation additions:

- cargo split: wood, coal, uranium;
- current cooldown and road level;
- local 3x3 or 5x5 resource/city/unit map;
- turns until night and turns until day;
- friendly city fuel divided by light upkeep;
- whether current worker can build;
- whether nearby city is fuel-starved;
- nearest opponent city and unit distances.

### Stronger Opponents

The current training opponent is `Agent()`, effectively a weak default baseline. Better opponents:

- the heuristic agent;
- the current PPO checkpoint;
- a pool of old PPO checkpoints;
- randomized heuristic variants;
- self-play against previous policies.

Training against the target baseline is more direct than training against an empty opponent.

### Reward Improvements

Potential reward additions:

- terminal win/loss reward;
- city tile difference against opponent;
- survival reward around night transitions;
- penalty for city loss and worker death;
- penalty for building cities with insufficient nearby fuel;
- positive reward for maintaining fuel-to-upkeep ratio.

Reward changes should always be evaluated over many seeds.

### Action Space Improvements

Current transfer behavior is an action abstraction: PPO only chooses `smart_transfer_to_nearby`, while the target, resource type, and amount are hardcoded.

Future action-space options:

- split transfer direction from transfer type;
- choose resource type explicitly;
- choose transfer amount bucket;
- use action masking to prevent illegal moves;
- use `MaskablePPO` from `sb3-contrib` if dependency constraints allow it.

### Imitation Learning

A strong heuristic can generate trajectories:

1. Run the heuristic agent over many seeds.
2. Save `(observation, action)` pairs.
3. Train the neural policy with supervised learning.
4. Continue with PPO fine-tuning.

This is often more stable than starting PPO from random weights in sparse long-horizon environments.
