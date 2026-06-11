# MaskablePPO Action Mask Design

## Goal

The current PPO policy samples from a fixed 7-action discrete space. Many sampled actions are illegal for the current controllable object, so training wastes updates on actions that the Lux engine later rejects. `MaskablePPO` should use a per-decision boolean mask from `AgentPolicy.get_action_mask()`.

## Current Mask Interface

`AgentPolicy.get_action_mask(game, unit, city_tile, team)` returns a boolean vector with length `action_space.n`.

- Unit decisions use action codes `0-6`: center, north, west, south, east, smart transfer, build city.
- City tile decisions use action codes `0-2`: build worker, build cart, research.
- Unused city codes `3-6` stay masked out.

The mask currently delegates legality to each Lux action object's `is_valid()` method, so it covers:

- Move bounds and basic friendly collision checks.
- Cannot move into opponent city tiles.
- Cannot build city unless the worker can act, has enough cargo, is not on a resource, and is not already on a city tile.
- Cannot spawn worker/cart when the city tile cannot act or unit cap is reached.
- Cannot research when the city tile cannot act.
- Cannot transfer unless the chosen smart-transfer target is adjacent and valid.

## Recommended Integration

1. Install `sb3-contrib` in the training environment.
2. Wrap `LuxEnvironment` with an action-mask provider compatible with `MaskablePPO`.
3. In the mask callback, read `env.learning_agent.get_action_mask()` using `env.last_observation_object`.
4. Keep ordinary `PPO` as the default path until mask training is verified.

Pseudo-flow:

```python
unit, city_tile, team, _ = env.last_observation_object
mask = env.learning_agent.get_action_mask(env.game, unit=unit, city_tile=city_tile, team=team)
```

## Remaining Risks

- The collision check only knows already-validated actions, so simultaneous future moves are still approximate.
- `smart_transfer_to_nearby` hides target selection inside one action code; masking only decides whether any valid smart transfer exists.
- Masking improves sample efficiency but does not solve strategic errors such as poor night fuel planning.
