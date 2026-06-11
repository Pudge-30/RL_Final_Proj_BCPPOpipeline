import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_replay(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    marker = "window.kaggle ="
    marker_index = text.index(marker)
    json_start = text.index("{", marker_index)
    replay, _ = json.JSONDecoder().raw_decode(text[json_start:])
    return replay


def parse_updates(updates: List[str]) -> Dict[str, Any]:
    state = {
        "research": {0: 0, 1: 0},
        "units": {0: {}, 1: {}},
        "cities": {0: {}, 1: {}},
        "city_tiles": {0: [], 1: []},
        "resources": [],
    }
    for update in updates:
        parts = update.split()
        if not parts:
            continue

        tag = parts[0]
        if tag == "rp":
            state["research"][int(parts[1])] = int(parts[2])
        elif tag == "u":
            unit = {
                "type": int(parts[1]),
                "team": int(parts[2]),
                "id": parts[3],
                "x": int(parts[4]),
                "y": int(parts[5]),
                "cooldown": float(parts[6]),
                "wood": int(float(parts[7])),
                "coal": int(float(parts[8])),
                "uranium": int(float(parts[9])),
            }
            state["units"][unit["team"]][unit["id"]] = unit
        elif tag == "c":
            team = int(parts[1])
            state["cities"][team][parts[2]] = {
                "id": parts[2],
                "fuel": float(parts[3]),
                "upkeep": float(parts[4]),
            }
        elif tag == "ct":
            team = int(parts[1])
            state["city_tiles"][team].append(
                {
                    "city_id": parts[2],
                    "x": int(parts[3]),
                    "y": int(parts[4]),
                    "cooldown": float(parts[5]),
                }
            )
        elif tag == "r":
            state["resources"].append(
                {
                    "type": parts[1],
                    "x": int(parts[2]),
                    "y": int(parts[3]),
                    "amount": int(float(parts[4])),
                }
            )
    return state


def get_updates(step: List[Dict[str, Any]]) -> List[str]:
    candidates = []
    for player_state in step:
        observation = player_state.get("observation", {})
        candidates.append(observation.get("updates", []) or [])
    return max(candidates, key=len)


def cargo(unit: Dict[str, Any]) -> int:
    return unit["wood"] + unit["coal"] + unit["uranium"]


def team_metrics(state: Dict[str, Any], team: int) -> Dict[str, Any]:
    city_fuel = sum(city["fuel"] for city in state["cities"][team].values())
    city_upkeep = sum(city["upkeep"] for city in state["cities"][team].values())
    workers = [unit for unit in state["units"][team].values() if unit["type"] == 0]
    carts = [unit for unit in state["units"][team].values() if unit["type"] == 1]
    max_cargo = max((cargo(unit) for unit in workers), default=0)
    return {
        "research": state["research"][team],
        "workers": len(workers),
        "carts": len(carts),
        "units": len(workers) + len(carts),
        "city_tiles": len(state["city_tiles"][team]),
        "city_fuel": city_fuel,
        "city_upkeep": city_upkeep,
        "fuel_ratio": city_fuel / city_upkeep if city_upkeep > 0 else 0.0,
        "max_worker_cargo": max_cargo,
    }


def action_counts(steps: List[List[Dict[str, Any]]], player: int) -> Counter:
    counts = Counter()
    for step in steps:
        for action in step[player].get("action", []) or []:
            command = action.split()[0] if action else ""
            counts[command] += 1
    return counts


def find_events(steps: List[List[Dict[str, Any]]], team: int) -> Dict[str, Any]:
    events: Dict[str, Any] = {
        "first_city_loss_turn": None,
        "first_unit_loss_turn": None,
        "first_cargo_70_turn": None,
        "first_cargo_90_turn": None,
        "first_cargo_100_turn": None,
        "first_build_city_action_turn": None,
        "low_fuel_turns": [],
        "max_city_tiles": 0,
        "max_units": 0,
        "max_research": 0,
        "max_worker_cargo": 0,
    }
    prev_city_tiles = None
    prev_units = None

    for turn, step in enumerate(steps):
        state = parse_updates(get_updates(step))
        metrics = team_metrics(state, team)
        events["max_city_tiles"] = max(events["max_city_tiles"], metrics["city_tiles"])
        events["max_units"] = max(events["max_units"], metrics["units"])
        events["max_research"] = max(events["max_research"], metrics["research"])
        events["max_worker_cargo"] = max(events["max_worker_cargo"], metrics["max_worker_cargo"])

        if prev_city_tiles is not None and metrics["city_tiles"] < prev_city_tiles and events["first_city_loss_turn"] is None:
            events["first_city_loss_turn"] = turn
        if prev_units is not None and metrics["units"] < prev_units and events["first_unit_loss_turn"] is None:
            events["first_unit_loss_turn"] = turn

        if metrics["max_worker_cargo"] >= 70 and events["first_cargo_70_turn"] is None:
            events["first_cargo_70_turn"] = turn
        if metrics["max_worker_cargo"] >= 90 and events["first_cargo_90_turn"] is None:
            events["first_cargo_90_turn"] = turn
        if metrics["max_worker_cargo"] >= 100 and events["first_cargo_100_turn"] is None:
            events["first_cargo_100_turn"] = turn

        for action in step[team].get("action", []) or []:
            if action.startswith("bcity") and events["first_build_city_action_turn"] is None:
                events["first_build_city_action_turn"] = turn

        if metrics["city_tiles"] > 0 and metrics["fuel_ratio"] < 2:
            events["low_fuel_turns"].append(
                {
                    "turn": turn,
                    "fuel": metrics["city_fuel"],
                    "upkeep": metrics["city_upkeep"],
                    "ratio": round(metrics["fuel_ratio"], 2),
                }
            )

        prev_city_tiles = metrics["city_tiles"]
        prev_units = metrics["units"]
    return events


def summarize_replay(path: Path, heuristic_team: int) -> str:
    replay = load_replay(path)
    steps = replay["environment"]["steps"]
    final_state = parse_updates(get_updates(steps[-1]))
    lines = [f"# {path.name}", ""]

    for team in [0, 1]:
        metrics = team_metrics(final_state, team)
        events = find_events(steps, team)
        counts = action_counts(steps, team)
        label = "heuristic" if team == heuristic_team else "opponent"
        lines.extend(
            [
                f"## Team {team} ({label})",
                f"- final city_tiles={metrics['city_tiles']}, units={metrics['units']}, research={metrics['research']}, fuel={metrics['city_fuel']:.1f}, upkeep={metrics['city_upkeep']:.1f}",
                f"- max city_tiles={events['max_city_tiles']}, max_units={events['max_units']}, max_research={events['max_research']}, max_worker_cargo={events['max_worker_cargo']}",
                f"- first cargo >=70/90/100: {events['first_cargo_70_turn']} / {events['first_cargo_90_turn']} / {events['first_cargo_100_turn']}",
                f"- first bcity action: {events['first_build_city_action_turn']}",
                f"- first city loss: {events['first_city_loss_turn']}, first unit loss: {events['first_unit_loss_turn']}",
                f"- action counts: {dict(counts)}",
            ]
        )
        if events["low_fuel_turns"][:5]:
            lines.append(f"- early low fuel turns: {events['low_fuel_turns'][:5]}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze embedded Kaggle Lux replay HTML files.")
    parser.add_argument("replays", nargs="+", type=Path)
    parser.add_argument("--heuristic-team", type=int, default=0)
    args = parser.parse_args()

    for path in args.replays:
        print(summarize_replay(path, args.heuristic_team))


if __name__ == "__main__":
    main()
