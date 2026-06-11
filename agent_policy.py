import copy
import random
import sys
import time
from functools import partial

import numpy as np
from gym import spaces
from luxai2021.env.agent import Agent
from luxai2021.game.actions import (
    Constants,
    MoveAction,
    ResearchAction,
    SpawnCartAction,
    SpawnCityAction,
    SpawnWorkerAction,
    TransferAction,
)
from luxai2021.game.game_constants import GAME_CONSTANTS
from luxai2021.game.position import Position


def closest_node(node, nodes):
    dist_2 = np.sum((nodes - node) ** 2, axis=1)
    return np.argmin(dist_2)


def furthest_node(node, nodes):
    dist_2 = np.sum((nodes - node) ** 2, axis=1)
    return np.argmax(dist_2)


def smart_transfer_to_nearby(game, team, unit_id, unit, target_type_restriction=None, **kwarg):
    resource_type = None
    resource_amount = 0
    target_unit = None

    if unit is not None:
        for resource, amount in unit.cargo.items():
            if amount > resource_amount:
                resource_type = resource
                resource_amount = amount

        unit_cell = game.map.get_cell_by_pos(unit.pos)
        adjacent_cells = game.map.get_adjacent_cells(unit_cell)

        for cell in adjacent_cells:
            for _, nearby_unit in cell.units.items():
                if target_type_restriction is None or nearby_unit.type == target_type_restriction:
                    if nearby_unit.team == team:
                        if target_unit is None:
                            target_unit = nearby_unit
                        else:
                            if target_unit.type == nearby_unit.type:
                                if (
                                    nearby_unit.get_cargo_space_left() >= resource_amount
                                    and target_unit.get_cargo_space_left() >= resource_amount
                                ):
                                    if nearby_unit.get_cargo_space_left() < target_unit.get_cargo_space_left():
                                        target_unit = nearby_unit
                                elif target_unit.get_cargo_space_left() >= resource_amount:
                                    pass
                                elif nearby_unit.get_cargo_space_left() > target_unit.get_cargo_space_left():
                                    target_unit = nearby_unit
                            elif nearby_unit.type == Constants.UNIT_TYPES.CART:
                                target_unit = nearby_unit

    target_unit_id = None
    if target_unit is not None:
        target_unit_id = target_unit.id
        if target_unit.get_cargo_space_left() < resource_amount:
            resource_amount = target_unit.get_cargo_space_left()

    return TransferAction(team, unit_id, target_unit_id, resource_type, resource_amount)


class AgentPolicy(Agent):
    EXTRA_OBSERVATION_FEATURES = 25

    def __init__(self, mode="train", model=None, reward_mode="default") -> None:
        super().__init__()
        self.model = model
        self.mode = mode
        self.reward_mode = reward_mode
        self.stats = None
        self.stats_last_game = None

        self.actionSpaceMapUnits = [
            partial(MoveAction, direction=Constants.DIRECTIONS.CENTER),
            partial(MoveAction, direction=Constants.DIRECTIONS.NORTH),
            partial(MoveAction, direction=Constants.DIRECTIONS.WEST),
            partial(MoveAction, direction=Constants.DIRECTIONS.SOUTH),
            partial(MoveAction, direction=Constants.DIRECTIONS.EAST),
            smart_transfer_to_nearby,
            SpawnCityAction,
        ]
        self.actionSpaceMapCities = [
            SpawnWorkerAction,
            SpawnCartAction,
            ResearchAction,
        ]
        self.action_space = spaces.Discrete(max(len(self.actionSpaceMapUnits), len(self.actionSpaceMapCities)))

        self.observation_shape = (3 + 7 * 5 * 2 + 1 + 1 + 1 + 2 + 2 + 2 + 3 + self.EXTRA_OBSERVATION_FEATURES,)
        self.observation_space = spaces.Box(low=0, high=1, shape=self.observation_shape, dtype=np.float16)
        self.object_nodes = {}

    def get_agent_type(self):
        if self.mode == "train":
            return Constants.AGENT_TYPE.LEARNING
        return Constants.AGENT_TYPE.AGENT

    def get_observation(self, game, unit, city_tile, team, is_new_turn):
        if is_new_turn:
            self.object_nodes = {}

            for cell in game.map.resources:
                if cell.resource.type not in self.object_nodes:
                    self.object_nodes[cell.resource.type] = np.array([[cell.pos.x, cell.pos.y]])
                else:
                    self.object_nodes[cell.resource.type] = np.concatenate(
                        (self.object_nodes[cell.resource.type], [[cell.pos.x, cell.pos.y]]), axis=0
                    )

            for t in [team, (team + 1) % 2]:
                for candidate in game.state["teamStates"][t]["units"].values():
                    key = str(candidate.type)
                    if t != team:
                        key = f"{candidate.type}_opponent"

                    if key not in self.object_nodes:
                        self.object_nodes[key] = np.array([[candidate.pos.x, candidate.pos.y]])
                    else:
                        self.object_nodes[key] = np.concatenate(
                            (self.object_nodes[key], [[candidate.pos.x, candidate.pos.y]]), axis=0
                        )

            for city in game.cities.values():
                for city_cell in city.city_cells:
                    key = "city"
                    if city.team != team:
                        key = "city_opponent"

                    if key not in self.object_nodes:
                        self.object_nodes[key] = np.array([[city_cell.pos.x, city_cell.pos.y]])
                    else:
                        self.object_nodes[key] = np.concatenate(
                            (self.object_nodes[key], [[city_cell.pos.x, city_cell.pos.y]]), axis=0
                        )

        obs = np.zeros(self.observation_shape)
        observation_index = 0
        if unit is not None:
            if unit.type == Constants.UNIT_TYPES.WORKER:
                obs[observation_index] = 1.0
            else:
                obs[observation_index + 1] = 1.0
        if city_tile is not None:
            obs[observation_index + 2] = 1.0
        observation_index += 3

        if unit is not None:
            pos = unit.pos
        else:
            pos = city_tile.pos

        if pos is None:
            observation_index += 7 * 5 * 2
        else:
            for distance_function in [closest_node, furthest_node]:
                for key in [
                    Constants.RESOURCE_TYPES.WOOD,
                    Constants.RESOURCE_TYPES.COAL,
                    Constants.RESOURCE_TYPES.URANIUM,
                    "city",
                    str(Constants.UNIT_TYPES.WORKER),
                ]:
                    if key in self.object_nodes:
                        if (
                            (key == "city" and city_tile is not None)
                            or (
                                unit is not None
                                and str(unit.type) == key
                                and len(game.map.get_cell_by_pos(unit.pos).units) <= 1
                            )
                        ):
                            closest_index = closest_node((pos.x, pos.y), self.object_nodes[key])
                            filtered_nodes = np.delete(self.object_nodes[key], closest_index, axis=0)
                        else:
                            filtered_nodes = self.object_nodes[key]

                        if len(filtered_nodes) == 0:
                            obs[observation_index + 5] = 1.0
                        else:
                            closest_index = distance_function((pos.x, pos.y), filtered_nodes)

                            if closest_index is not None and closest_index >= 0:
                                closest = filtered_nodes[closest_index]
                                closest_position = Position(closest[0], closest[1])
                                direction = pos.direction_to(closest_position)
                                mapping = {
                                    Constants.DIRECTIONS.CENTER: 0,
                                    Constants.DIRECTIONS.NORTH: 1,
                                    Constants.DIRECTIONS.WEST: 2,
                                    Constants.DIRECTIONS.SOUTH: 3,
                                    Constants.DIRECTIONS.EAST: 4,
                                }
                                obs[observation_index + mapping[direction]] = 1.0

                                distance = pos.distance_to(closest_position)
                                obs[observation_index + 5] = min(distance / 20.0, 1.0)

                                if key == "city":
                                    city_obj = game.cities[game.map.get_cell_by_pos(closest_position).city_tile.city_id]
                                    obs[observation_index + 6] = min(
                                        city_obj.fuel / (city_obj.get_light_upkeep() * 200.0), 1.0
                                    )
                                elif key in [
                                    Constants.RESOURCE_TYPES.WOOD,
                                    Constants.RESOURCE_TYPES.COAL,
                                    Constants.RESOURCE_TYPES.URANIUM,
                                ]:
                                    obs[observation_index + 6] = min(
                                        game.map.get_cell_by_pos(closest_position).resource.amount / 500, 1.0
                                    )
                                else:
                                    obs[observation_index + 6] = min(
                                        next(
                                            iter(
                                                game.map.get_cell_by_pos(
                                                    closest_position
                                                ).units.values()
                                            )
                                        ).get_cargo_space_left()
                                        / 100,
                                        1.0,
                                    )
                    observation_index += 7

        if unit is not None:
            obs[observation_index] = (
                unit.get_cargo_space_left() / GAME_CONSTANTS["PARAMETERS"]["RESOURCE_CAPACITY"]["WORKER"]
            )
            observation_index += 1
        else:
            observation_index += 1

        obs[observation_index] = game.is_night()
        observation_index += 1

        obs[observation_index] = game.state["turn"] / GAME_CONSTANTS["PARAMETERS"]["MAX_DAYS"]
        observation_index += 1

        max_count = 30
        for key in ["city", str(Constants.UNIT_TYPES.WORKER), str(Constants.UNIT_TYPES.CART)]:
            if key in self.object_nodes:
                obs[observation_index] = len(self.object_nodes[key]) / max_count
            if f"{key}_opponent" in self.object_nodes:
                obs[observation_index + 1] = len(self.object_nodes[f"{key}_opponent"]) / max_count
            observation_index += 2

        obs[observation_index] = game.state["teamStates"][team]["researchPoints"] / 200.0
        obs[observation_index + 1] = float(game.state["teamStates"][team]["researched"]["coal"])
        obs[observation_index + 2] = float(game.state["teamStates"][team]["researched"]["uranium"])
        observation_index += 3

        extra_features = self._get_extra_observation_features(game, unit, city_tile, team, pos)
        obs[observation_index : observation_index + self.EXTRA_OBSERVATION_FEATURES] = extra_features

        return obs

    def _get_extra_observation_features(self, game, unit, city_tile, team, pos):
        features = np.zeros(self.EXTRA_OBSERVATION_FEATURES, dtype=np.float16)
        index = 0
        params = game.configs["parameters"]
        day_length = params["DAY_LENGTH"]
        cycle_length = day_length + params["NIGHT_LENGTH"]
        cycle_turn = game.state["turn"] % cycle_length
        turns_until_night = 0 if cycle_turn >= day_length else day_length - cycle_turn
        turns_until_day = cycle_length - cycle_turn if cycle_turn >= day_length else 0

        features[index] = turns_until_night / day_length
        index += 1
        features[index] = turns_until_day / params["NIGHT_LENGTH"]
        index += 1
        features[index] = float(cycle_turn >= day_length)
        index += 1

        if unit is not None:
            capacity = params["RESOURCE_CAPACITY"]["WORKER"]
            if unit.type == Constants.UNIT_TYPES.CART:
                capacity = params["RESOURCE_CAPACITY"]["CART"]
            capacity = max(capacity, 1)
            cargo_total = unit.cargo["wood"] + unit.cargo["coal"] + unit.cargo["uranium"]
            features[index] = unit.cargo["wood"] / capacity
            features[index + 1] = unit.cargo["coal"] / capacity
            features[index + 2] = unit.cargo["uranium"] / capacity
            features[index + 3] = cargo_total / capacity
            features[index + 4] = float(cargo_total >= params["CITY_BUILD_COST"])
            features[index + 5] = min(unit.cooldown / 6.0, 1.0)
        index += 6

        nearest_city_distance, nearest_city_fuel_ratio = self._nearest_friendly_city_info(game, team, pos)
        features[index] = min(nearest_city_distance / 20.0, 1.0)
        index += 1
        features[index] = min(nearest_city_fuel_ratio / 20.0, 1.0)
        index += 1

        if city_tile is not None:
            city = game.cities.get(city_tile.city_id)
            if city is not None:
                upkeep = city.get_light_upkeep()
                features[index] = min(city.fuel / (upkeep * 20.0), 1.0) if upkeep > 0 else 1.0
        index += 1

        local_resources = self._local_resource_features(game, pos, team)
        features[index : index + len(local_resources)] = local_resources
        index += len(local_resources)

        if pos is not None:
            cell = game.map.get_cell_by_pos(pos)
            is_resource_cell = cell.has_resource()
            is_friendly_city_cell = cell.is_city_tile() and cell.city_tile.team == team
            can_build_city = (
                unit is not None
                and unit.type == Constants.UNIT_TYPES.WORKER
                and not is_resource_cell
                and not is_friendly_city_cell
                and unit.cargo["wood"] + unit.cargo["coal"] + unit.cargo["uranium"] >= params["CITY_BUILD_COST"]
            )
            features[index] = float(can_build_city)
            index += 1
            features[index] = float(is_friendly_city_cell)
            index += 1
            features[index] = min(cell.road / 6.0, 1.0)
            index += 1
        else:
            index += 3

        enemy_units = self.object_nodes.get(f"{Constants.UNIT_TYPES.WORKER}_opponent")
        if enemy_units is not None and pos is not None and len(enemy_units) > 0:
            nearest_enemy_idx = closest_node((pos.x, pos.y), enemy_units)
            nearest_enemy = Position(enemy_units[nearest_enemy_idx][0], enemy_units[nearest_enemy_idx][1])
            features[index] = min(pos.distance_to(nearest_enemy) / 20.0, 1.0)
        else:
            features[index] = 1.0
        index += 1

        cargo_total = 0 if unit is None else unit.cargo["wood"] + unit.cargo["coal"] + unit.cargo["uranium"]
        features[index] = float(unit is not None and cargo_total > 0 and turns_until_night <= nearest_city_distance + 2)
        index += 1

        return features

    def _nearest_friendly_city_info(self, game, team, pos):
        if pos is None:
            return 20.0, 0.0

        best_distance = 20.0
        best_ratio = 0.0
        for city in game.cities.values():
            if city.team != team:
                continue
            upkeep = city.get_light_upkeep()
            ratio = city.fuel / upkeep if upkeep > 0 else 20.0
            for city_cell in city.city_cells:
                distance = pos.distance_to(city_cell.pos)
                if distance < best_distance:
                    best_distance = distance
                    best_ratio = ratio
        return best_distance, best_ratio

    def _local_resource_features(self, game, pos, team):
        features = np.zeros(8, dtype=np.float16)
        if pos is None:
            return features

        researched = game.state["teamStates"][team]["researched"]
        cells = [game.map.get_cell_by_pos(pos)] + game.map.get_adjacent_cells(game.map.get_cell_by_pos(pos))
        resource_amount = {
            Constants.RESOURCE_TYPES.WOOD: 0,
            Constants.RESOURCE_TYPES.COAL: 0,
            Constants.RESOURCE_TYPES.URANIUM: 0,
        }
        adjacent_count = 0
        for cell in cells:
            if not cell.has_resource():
                continue
            resource_type = cell.resource.type
            resource_amount[resource_type] += cell.resource.amount
            adjacent_count += 1

        features[0] = min(resource_amount[Constants.RESOURCE_TYPES.WOOD] / 500.0, 1.0)
        features[1] = min(resource_amount[Constants.RESOURCE_TYPES.COAL] / 500.0, 1.0)
        features[2] = min(resource_amount[Constants.RESOURCE_TYPES.URANIUM] / 500.0, 1.0)
        features[3] = min(adjacent_count / 5.0, 1.0)
        features[4] = float(researched["coal"])
        features[5] = float(researched["uranium"])
        features[6] = float(resource_amount[Constants.RESOURCE_TYPES.COAL] > 0 and researched["coal"])
        features[7] = float(resource_amount[Constants.RESOURCE_TYPES.URANIUM] > 0 and researched["uranium"])
        return features

    def action_code_to_action(self, action_code, game, unit=None, city_tile=None, team=None):
        try:
            x = city_tile.pos.x if city_tile is not None else unit.pos.x if unit is not None else None
            y = city_tile.pos.y if city_tile is not None else unit.pos.y if unit is not None else None

            if city_tile is not None:
                action = self.actionSpaceMapCities[action_code % len(self.actionSpaceMapCities)](
                    game=game,
                    unit_id=unit.id if unit else None,
                    unit=unit,
                    city_id=city_tile.city_id if city_tile else None,
                    citytile=city_tile,
                    team=team,
                    x=x,
                    y=y,
                )
                if not action.is_valid(game, actions_validated=[]):
                    action = ResearchAction(
                        game=game,
                        unit_id=unit.id if unit else None,
                        unit=unit,
                        city_id=city_tile.city_id if city_tile else None,
                        citytile=city_tile,
                        team=team,
                        x=x,
                        y=y,
                    )
            else:
                action = self.actionSpaceMapUnits[action_code % len(self.actionSpaceMapUnits)](
                    game=game,
                    unit_id=unit.id if unit else None,
                    unit=unit,
                    city_id=city_tile.city_id if city_tile else None,
                    citytile=city_tile,
                    team=team,
                    x=x,
                    y=y,
                )
            return action
        except Exception as exc:
            print(exc)
            return None

    def get_action_mask(self, game, unit=None, city_tile=None, team=None):
        mask = np.zeros(self.action_space.n, dtype=bool)
        if city_tile is not None:
            actions = self.actionSpaceMapCities
        else:
            actions = self.actionSpaceMapUnits

        for action_code in range(len(actions)):
            action = self.action_code_to_action(action_code, game, unit=unit, city_tile=city_tile, team=team)
            mask[action_code] = self._is_action_valid_for_mask(action, game)
        return mask

    def _is_action_valid_for_mask(self, action, game):
        if action is None:
            return False
        try:
            return action.is_valid(game, [], self.match_controller.accumulated_stats)
        except Exception:
            return False

    def take_action(self, action_code, game, unit=None, city_tile=None, team=None):
        action = self.action_code_to_action(action_code, game, unit, city_tile, team)
        self.match_controller.take_action(action)

    def game_start(self, game):
        self.last_generated_fuel = game.stats["teamStats"][self.team]["fuelGenerated"]
        self.last_resources_collected = copy.deepcopy(game.stats["teamStats"][self.team]["resourcesCollected"])
        if self.stats is not None:
            self.stats_last_game = self.stats
        self.stats = {
            "rew/r_total": 0,
            "rew/r_wood": 0,
            "rew/r_coal": 0,
            "rew/r_uranium": 0,
            "rew/r_research": 0,
            "rew/r_city_tiles_end": 0,
            "rew/r_fuel_collected": 0,
            "rew/r_units": 0,
            "rew/r_city_tiles": 0,
            "rew/r_city_tiles_diff": 0,
            "rew/r_fuel_safety": 0,
            "rew/r_city_loss": 0,
            "rew/r_unit_loss": 0,
            "rew/r_win_loss": 0,
            "game/turns": 0,
            "game/research": 0,
            "game/unit_count": 0,
            "game/cart_count": 0,
            "game/city_count": 0,
            "game/city_tiles": 0,
            "game/wood_rate_mined": 0,
            "game/coal_rate_mined": 0,
            "game/uranium_rate_mined": 0,
        }
        self.is_last_turn = False

        type_map = {
            Constants.RESOURCE_TYPES.WOOD: "WOOD",
            Constants.RESOURCE_TYPES.COAL: "COAL",
            Constants.RESOURCE_TYPES.URANIUM: "URANIUM",
        }

        self.fuel_collected_last = 0
        self.fuel_start = {}
        self.fuel_last = {}
        for resource, resource_upper in type_map.items():
            self.fuel_start[resource] = 0
            self.fuel_last[resource] = 0
            for cell in game.map.resources_by_type[resource]:
                self.fuel_start[resource] += (
                    cell.resource.amount * game.configs["parameters"]["RESOURCE_TO_FUEL_RATE"][resource_upper]
                )

        self.research_last = 0
        self.units_last = 0
        self.city_tiles_last = 0
        self.opponent_units_last = 0
        self.opponent_city_tiles_last = 0

    def get_reward(self, game, is_game_finished, is_new_turn, is_game_error):
        if is_game_error:
            print("Game failed due to error")
            return -1.0

        if not is_new_turn and not is_game_finished:
            return 0

        unit_count = len(game.state["teamStates"][self.team % 2]["units"])
        opponent = (self.team + 1) % 2
        opponent_unit_count = len(game.state["teamStates"][opponent]["units"])
        cart_count = 0
        for _, unit in game.state["teamStates"][self.team % 2]["units"].items():
            if unit.type == Constants.UNIT_TYPES.CART:
                cart_count += 1

        research = min(game.state["teamStates"][self.team]["researchPoints"], 200.0)
        opponent_research = min(game.state["teamStates"][opponent]["researchPoints"], 200.0)
        city_count = 0
        city_tile_count = 0
        opponent_city_tile_count = 0
        city_fuel = 0.0
        city_upkeep = 0.0
        opponent_city_fuel = 0.0
        for city in game.cities.values():
            if city.team == self.team:
                city_count += 1
                city_fuel += city.fuel
                city_upkeep += city.get_light_upkeep()
            elif city.team == opponent:
                opponent_city_fuel += city.fuel
            for _ in city.city_cells:
                if city.team == self.team:
                    city_tile_count += 1
                elif city.team == opponent:
                    opponent_city_tile_count += 1

        self.stats["game/research"] = research
        self.stats["game/city_tiles"] = city_tile_count
        self.stats["game/city_count"] = city_count
        self.stats["game/unit_count"] = unit_count
        self.stats["game/cart_count"] = cart_count
        self.stats["game/turns"] = game.state["turn"]

        rewards = {}
        previous_units = self.units_last
        previous_city_tiles = self.city_tiles_last
        previous_opponent_city_tiles = self.opponent_city_tiles_last
        type_map = {
            Constants.RESOURCE_TYPES.WOOD: "WOOD",
            Constants.RESOURCE_TYPES.COAL: "COAL",
            Constants.RESOURCE_TYPES.URANIUM: "URANIUM",
        }

        for resource, resource_upper in type_map.items():
            fuel_now = (
                game.stats["teamStats"][self.team]["resourcesCollected"][resource]
                * game.configs["parameters"]["RESOURCE_TO_FUEL_RATE"][resource_upper]
            )
            rewards[f"rew/r_{resource}"] = (fuel_now - self.fuel_last[resource]) / self.fuel_start[resource]
            self.stats[f"game/{resource}_rate_mined"] = fuel_now / self.fuel_start[resource]
            self.fuel_last[resource] = fuel_now

        rewards[f"rew/r_{Constants.RESOURCE_TYPES.COAL}"] *= 2
        rewards[f"rew/r_{Constants.RESOURCE_TYPES.URANIUM}"] *= 4

        fuel_collected = game.stats["teamStats"][self.team]["fuelGenerated"]
        rewards["rew/r_fuel_collected"] = (fuel_collected - self.fuel_collected_last) / 20000
        self.fuel_collected_last = fuel_collected

        rewards["rew/r_units"] = (unit_count - previous_units) * 0.05
        self.units_last = unit_count

        rewards["rew/r_city_tiles"] = (city_tile_count - previous_city_tiles) * 0.1
        self.city_tiles_last = city_tile_count

        rewards["rew/r_research"] = (research - self.research_last) / (200 * 2)
        self.research_last = research

        sparse_mix_weights = {
            "sparse_mix": 0.1,
            "sparse_mix_002": 0.02,
            "sparse_mix_005": 0.05,
        }
        sparse_reward_modes = tuple(sparse_mix_weights) + ("pure_sparse",)

        if self.reward_mode in ("competitive",) + sparse_reward_modes:
            current_city_diff = city_tile_count - opponent_city_tile_count
            previous_city_diff = previous_city_tiles - previous_opponent_city_tiles
            rewards["rew/r_city_tiles_diff"] = (current_city_diff - previous_city_diff) * 0.05

            if city_upkeep > 0:
                fuel_ratio = min(city_fuel / city_upkeep, 20.0)
                rewards["rew/r_fuel_safety"] = fuel_ratio / 200.0
            else:
                rewards["rew/r_fuel_safety"] = 0

            rewards["rew/r_city_loss"] = min(city_tile_count - previous_city_tiles, 0) * 0.2
            rewards["rew/r_unit_loss"] = min(unit_count - previous_units, 0) * 0.05

        if self.reward_mode in ("competitive",) + sparse_reward_modes and is_game_finished:
            score = (
                (city_tile_count - opponent_city_tile_count) * 1000
                + (unit_count - opponent_unit_count)
                + (city_fuel - opponent_city_fuel) / 1000.0
                + (research - opponent_research) / 200.0
            )
            rewards["rew/r_win_loss"] = 5.0 if score > 0 else -5.0 if score < 0 else 0.0
        else:
            rewards["rew/r_win_loss"] = 0

        self.opponent_units_last = opponent_unit_count
        self.opponent_city_tiles_last = opponent_city_tile_count

        rewards["rew/r_city_tiles_end"] = 0
        if is_game_finished:
            self.is_last_turn = True
            if self.reward_mode not in sparse_reward_modes:
                rewards["rew/r_city_tiles_end"] = city_tile_count

        dense_reward = 0
        for name, value in rewards.items():
            self.stats[name] += value
            if name not in ("rew/r_win_loss", "rew/r_city_tiles_end"):
                dense_reward += value
        if self.reward_mode in sparse_mix_weights:
            reward = sparse_mix_weights[self.reward_mode] * dense_reward + rewards["rew/r_win_loss"]
        elif self.reward_mode == "pure_sparse":
            reward = rewards["rew/r_win_loss"]
        else:
            reward = sum(rewards.values())
        self.stats["rew/r_total"] += reward

        if is_game_finished and random.random() <= 0.15:
            stats_string = [f"{key}={value:.2f}" for key, value in self.stats.items()]
            print(",".join(stats_string))

        return reward

    def process_turn(self, game, team):
        start_time = time.time()
        actions = []
        new_turn = True

        units = game.state["teamStates"][team]["units"].values()
        for unit in units:
            if unit.can_act():
                obs = self.get_observation(game, unit, None, unit.team, new_turn)
                action_code, _states = self.model.predict(obs, deterministic=False)
                if action_code is not None:
                    actions.append(
                        self.action_code_to_action(action_code, game=game, unit=unit, city_tile=None, team=unit.team)
                    )
                new_turn = False

        for city in game.cities.values():
            if city.team == team:
                for cell in city.city_cells:
                    city_tile = cell.city_tile
                    if city_tile.can_act():
                        obs = self.get_observation(game, None, city_tile, city.team, new_turn)
                        action_code, _states = self.model.predict(obs, deterministic=False)
                        if action_code is not None:
                            actions.append(
                                self.action_code_to_action(
                                    action_code, game=game, unit=None, city_tile=city_tile, team=city.team
                                )
                            )
                        new_turn = False

        time_taken = time.time() - start_time
        if time_taken > 0.5:
            print(
                "WARNING: Inference took %.3f seconds for computing actions. Limit is 1 second." % time_taken,
                file=sys.stderr,
            )

        return actions
