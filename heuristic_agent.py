DIRECTIONS = {
    "n": (0, -1),
    "e": (1, 0),
    "s": (0, 1),
    "w": (-1, 0),
    "c": (0, 0),
}

def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _parse_state(observation, configuration):
    width = int(_get(observation, "width", _get(configuration, "width", 32)))
    height = int(_get(observation, "height", _get(configuration, "height", 32)))
    if width <= 0:
        width = 32
    if height <= 0:
        height = 32
    player = int(_get(observation, "player", 0))
    updates = _get(observation, "updates", [])
    step = int(_get(observation, "step", 0))

    state = {
        "width": width,
        "height": height,
        "player": player,
        "opponent": (player + 1) % 2,
        "step": step,
        "research": [0, 0],
        "researched": [
            {"wood": True, "coal": False, "uranium": False},
            {"wood": True, "coal": False, "uranium": False},
        ],
        "resources": [],
        "units": {0: [], 1: []},
        "cities": {},
        "city_tiles": {0: [], 1: []},
        "roads": {},
    }

    for update in updates:
        parts = update.split()
        if not parts:
            continue

        tag = parts[0]
        if tag == "rp":
            team = int(parts[1])
            points = int(parts[2])
            state["research"][team] = points
            state["researched"][team]["coal"] = points >= 50
            state["researched"][team]["uranium"] = points >= 200
        elif tag == "r":
            state["resources"].append(
                {
                    "type": parts[1],
                    "x": int(parts[2]),
                    "y": int(parts[3]),
                    "amount": int(float(parts[4])),
                }
            )
        elif tag == "u":
            unit_type = int(parts[1])
            team = int(parts[2])
            state["units"][team].append(
                {
                    "type": unit_type,
                    "team": team,
                    "id": parts[3],
                    "x": int(parts[4]),
                    "y": int(parts[5]),
                    "cooldown": float(parts[6]),
                    "wood": int(float(parts[7])),
                    "coal": int(float(parts[8])),
                    "uranium": int(float(parts[9])),
                }
            )
        elif tag == "c":
            team = int(parts[1])
            city_id = parts[2]
            state["cities"][city_id] = {
                "team": team,
                "id": city_id,
                "fuel": float(parts[3]),
                "light_upkeep": float(parts[4]),
            }
        elif tag == "ct":
            team = int(parts[1])
            state["city_tiles"][team].append(
                {
                    "team": team,
                    "city_id": parts[2],
                    "x": int(parts[3]),
                    "y": int(parts[4]),
                    "cooldown": float(parts[5]),
                }
            )
        elif tag == "ccd":
            state["roads"][(int(parts[1]), int(parts[2]))] = float(parts[3])

    return state


def _cargo(unit):
    return unit["wood"] + unit["coal"] + unit["uranium"]


def _resource_accessible(resource, researched):
    return resource["type"] == "wood" or researched.get(resource["type"], False)


def _resource_score(resource, pos, researched):
    if not _resource_accessible(resource, researched):
        return None

    distance = _manhattan(pos, (resource["x"], resource["y"]))
    value = {"wood": 1.0, "coal": 2.8, "uranium": 6.0}[resource["type"]]
    amount_bonus = min(resource["amount"] / 500.0, 1.0)
    return value + amount_bonus - 0.18 * distance


def _in_bounds(state, pos):
    x, y = pos
    return 0 <= x < state["width"] and 0 <= y < state["height"]


def _is_resource_cell(state, pos):
    return any((res["x"], res["y"]) == pos for res in state["resources"])


def _is_own_city_cell(state, pos):
    return pos in set(_own_city_positions(state))


def _is_buildable_cell(state, pos):
    if not _in_bounds(state, pos):
        return False
    if _is_resource_cell(state, pos):
        return False
    if _is_own_city_cell(state, pos):
        return False
    if pos in _enemy_city_positions(state):
        return False
    return True


def _own_city_positions(state):
    team = state["player"]
    return [(tile["x"], tile["y"]) for tile in state["city_tiles"][team]]


def _city_fuel_ratio(state, city_id):
    city = state["cities"].get(city_id)
    if city is None or city["light_upkeep"] <= 0:
        return 999.0
    return city["fuel"] / city["light_upkeep"]


def _turns_until_night(state):
    cycle_turn = state["step"] % 40
    return 30 - cycle_turn if cycle_turn < 30 else 0


def _occupied_by_own_unit(state, pos, ignore_unit_id=None):
    team = state["player"]
    for unit in state["units"][team]:
        if unit["id"] != ignore_unit_id and (unit["x"], unit["y"]) == pos:
            return True
    return False


def _enemy_city_positions(state):
    enemy = state["opponent"]
    return {(tile["x"], tile["y"]) for tile in state["city_tiles"][enemy]}


def _direction_towards(state, start, target, reserved, ignore_unit_id):
    if start == target:
        return "c"

    enemy_cities = _enemy_city_positions(state)
    city_positions = set(_own_city_positions(state))
    best_direction = "c"
    best_distance = _manhattan(start, target)
    best_score = -10**9

    for direction, (dx, dy) in DIRECTIONS.items():
        if direction == "c":
            continue
        nxt = (start[0] + dx, start[1] + dy)
        if not _in_bounds(state, nxt):
            continue
        if nxt in enemy_cities:
            continue
        if nxt in reserved:
            continue
        if nxt not in city_positions and _occupied_by_own_unit(state, nxt, ignore_unit_id):
            continue

        distance = _manhattan(nxt, target)
        road_bonus = state["roads"].get(nxt, 0.0) * 0.02
        leaves_city_bonus = 0.5 if start in city_positions and nxt not in city_positions else 0.0
        score = -distance + road_bonus + leaves_city_bonus
        if distance < best_distance or (distance == best_distance and score > best_score):
            best_direction = direction
            best_distance = distance
            best_score = score

    if best_direction != "c":
        dx, dy = DIRECTIONS[best_direction]
        reserved.add((start[0] + dx, start[1] + dy))
    return best_direction


def _nearest_city_tile(state, pos):
    city_positions = _own_city_positions(state)
    if not city_positions:
        return None
    return min(city_positions, key=lambda c: _manhattan(pos, c))


def _has_adjacent_wood(state, pos):
    for resource in state["resources"]:
        if resource["type"] == "wood" and _manhattan(pos, (resource["x"], resource["y"])) <= 1:
            return True
    return False


def _leave_city_to_harvest_direction(state, pos, reserved, unit_id):
    if not _is_own_city_cell(state, pos):
        return None
    woods = [resource for resource in state["resources"] if resource["type"] == "wood" and _manhattan(pos, (resource["x"], resource["y"])) <= 2]
    if not woods:
        return None

    options = []
    for direction, (dx, dy) in DIRECTIONS.items():
        if direction == "c":
            continue
        nxt = (pos[0] + dx, pos[1] + dy)
        if not _in_bounds(state, nxt):
            continue
        if _is_own_city_cell(state, nxt) or nxt in _enemy_city_positions(state):
            continue
        if _is_resource_cell(state, nxt):
            continue
        if nxt in reserved or _occupied_by_own_unit(state, nxt, unit_id):
            continue
        adjacent_wood_count = sum(1 for resource in woods if _manhattan(nxt, (resource["x"], resource["y"])) <= 1)
        if adjacent_wood_count == 0:
            continue
        options.append((adjacent_wood_count, direction, nxt))
    if not options:
        return None

    _, direction, nxt = max(options)
    reserved.add(nxt)
    return direction


def _resource_harvest_position(state, resource):
    resource_pos = (resource["x"], resource["y"])
    candidates = []
    for direction, (dx, dy) in DIRECTIONS.items():
        if direction == "c":
            continue
        candidate = (resource_pos[0] + dx, resource_pos[1] + dy)
        if not _in_bounds(state, candidate):
            continue
        if _is_resource_cell(state, candidate):
            continue
        if _is_own_city_cell(state, candidate):
            continue
        if candidate in _enemy_city_positions(state):
            continue
        candidates.append(candidate)
    if candidates:
        return min(candidates, key=lambda candidate: _manhattan(candidate, resource_pos))
    return resource_pos


def _nearest_build_site(state, pos, max_radius=2):
    own_city_positions = _own_city_positions(state)
    candidates = []
    for x in range(max(0, pos[0] - max_radius), min(state["width"], pos[0] + max_radius + 1)):
        for y in range(max(0, pos[1] - max_radius), min(state["height"], pos[1] + max_radius + 1)):
            candidate = (x, y)
            if _manhattan(pos, candidate) > max_radius:
                continue
            if not _is_buildable_cell(state, candidate):
                continue
            nearest_city_distance = min((_manhattan(candidate, city_pos) for city_pos in own_city_positions), default=99)
            if nearest_city_distance >= 2:
                resource_count = _nearby_resource_count(state, candidate, radius=3)
                distance_from_unit = _manhattan(pos, candidate)
                candidates.append((resource_count, nearest_city_distance, -distance_from_unit, candidate))
    if not candidates:
        return None
    return max(candidates)[3]


def _best_resource_target(state, pos):
    researched = state["researched"][state["player"]]
    if state["step"] < 120:
        woods = [resource for resource in state["resources"] if resource["type"] == "wood"]
        if woods:
            resource = min(woods, key=lambda res: (_manhattan(pos, (res["x"], res["y"])), -res["amount"]))
            return _resource_harvest_position(state, resource)

    candidates = []
    for resource in state["resources"]:
        score = _resource_score(resource, pos, researched)
        if score is not None:
            candidates.append((score, resource))
    if not candidates:
        return None
    _, resource = max(candidates, key=lambda item: item[0])
    return _resource_harvest_position(state, resource)


def _nearby_resource_count(state, pos, radius=3):
    researched = state["researched"][state["player"]]
    count = 0
    for resource in state["resources"]:
        if _resource_accessible(resource, researched) and _manhattan(pos, (resource["x"], resource["y"])) <= radius:
            count += 1
    return count


def _should_build_city(state, unit):
    team = state["player"]
    pos = (unit["x"], unit["y"])
    if unit["type"] != 0 or _cargo(unit) < 100:
        return False
    if _is_resource_cell(state, pos):
        return False
    if pos in set(_own_city_positions(state)):
        return False

    own_city_positions = _own_city_positions(state)
    if not own_city_positions:
        return True

    nearest_city_distance = min(_manhattan(pos, city_pos) for city_pos in own_city_positions)
    enough_nearby_resources = _nearby_resource_count(state, pos, radius=3) >= 1

    if state["step"] < 160:
        return nearest_city_distance >= 2
    return nearest_city_distance >= 2 and enough_nearby_resources


def _plan_city_actions(state):
    team = state["player"]
    actions = []
    unit_count = len(state["units"][team])
    city_tiles = state["city_tiles"][team]
    unit_cap = len(city_tiles)
    research = state["research"][team]

    for tile in city_tiles:
        if tile["cooldown"] >= 1:
            continue

        if unit_count < unit_cap:
            actions.append(f"bw {tile['x']} {tile['y']}")
            unit_count += 1
        elif research < 50:
            actions.append(f"r {tile['x']} {tile['y']}")
        elif research < 200:
            actions.append(f"r {tile['x']} {tile['y']}")
        elif unit_count < unit_cap:
            actions.append(f"bw {tile['x']} {tile['y']}")
            unit_count += 1
        else:
            actions.append(f"r {tile['x']} {tile['y']}")

    return actions


def _plan_worker_actions(state):
    team = state["player"]
    actions = []
    reserved = set()

    for unit in state["units"][team]:
        if unit["type"] != 0 or unit["cooldown"] >= 1:
            continue

        pos = (unit["x"], unit["y"])
        if _should_build_city(state, unit):
            actions.append(f"bcity {unit['id']}")
            continue

        cargo = _cargo(unit)
        nearest_city = _nearest_city_tile(state, pos)
        turns_until_night = _turns_until_night(state)

        city_exit_direction = _leave_city_to_harvest_direction(state, pos, reserved, unit["id"])
        if cargo < 100 and city_exit_direction is not None:
            actions.append(f"m {unit['id']} {city_exit_direction}")
            continue

        if cargo >= 100:
            target = _nearest_build_site(state, pos, max_radius=2) or nearest_city
        elif nearest_city is not None and cargo >= 90:
            target = nearest_city
        elif not _is_own_city_cell(state, pos) and cargo < 100 and _has_adjacent_wood(state, pos):
            target = pos
        elif nearest_city is not None and (cargo >= 90 or (turns_until_night <= _manhattan(pos, nearest_city) + 2 and cargo > 0)):
            target = nearest_city
        else:
            target = _best_resource_target(state, pos) or nearest_city

        if target is None:
            actions.append(f"m {unit['id']} c")
        else:
            direction = _direction_towards(state, pos, target, reserved, unit["id"])
            actions.append(f"m {unit['id']} {direction}")

    return actions


def agent(observation, configuration):
    state = _parse_state(observation, configuration)
    return _plan_city_actions(state) + _plan_worker_actions(state)
