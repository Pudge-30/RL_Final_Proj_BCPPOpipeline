import argparse
import json
import subprocess
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from kaggle_environments import make


def _load_agent(spec: str) -> str:
    if spec == "ppo":
        return "./submission_build/main.py"
    if spec == "heuristic":
        return "./heuristic_agent.py"
    return spec


def _safe_get(mapping: Any, key: Any, default: Any = None) -> Any:
    if isinstance(mapping, dict):
        return mapping.get(key, default)
    return getattr(mapping, key, default)


def _extract_updates(step_state: Any) -> List[str]:
    observation = _safe_get(step_state, "observation", {})
    return _safe_get(observation, "updates", []) or []


def _team_snapshot_from_updates(updates: List[str], team: int, step_state: Any) -> Dict[str, float]:
    status = _safe_get(step_state, "status", "UNKNOWN")
    reward = _safe_get(step_state, "reward", None)
    research = 0
    workers = 0
    carts = 0
    city_tiles = 0
    city_fuel = 0.0
    city_light_upkeep = 0.0

    cities: Dict[str, Dict[str, float]] = {}
    for update in updates:
        parts = update.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "rp" and int(parts[1]) == team:
            research = int(parts[2])
        elif tag == "u" and int(parts[2]) == team:
            unit_type = int(parts[1])
            if unit_type == 0:
                workers += 1
            elif unit_type == 1:
                carts += 1
        elif tag == "c" and int(parts[1]) == team:
            cities[parts[2]] = {
                "fuel": float(parts[3]),
                "light_upkeep": float(parts[4]),
            }
        elif tag == "ct" and int(parts[1]) == team:
            city_tiles += 1

    for city in cities.values():
        city_fuel += city["fuel"]
        city_light_upkeep += city["light_upkeep"]

    return {
        "status": status,
        "reward": reward,
        "research": research,
        "workers": workers,
        "carts": carts,
        "units": workers + carts,
        "city_tiles": city_tiles,
        "city_fuel": city_fuel,
        "city_light_upkeep": city_light_upkeep,
    }


def _winner_from_snapshots(team0: Dict[str, float], team1: Dict[str, float], final_states: List[Any]) -> int:
    reward0 = _safe_get(final_states[0], "reward", None)
    reward1 = _safe_get(final_states[1], "reward", None)
    if reward0 is not None and reward1 is not None and reward0 != reward1:
        return 0 if reward0 > reward1 else 1

    if team0["status"] == "DONE" and team1["status"] != "DONE":
        return 0
    if team1["status"] == "DONE" and team0["status"] != "DONE":
        return 1

    tie_breakers = [
        "city_tiles",
        "units",
        "city_fuel",
        "research",
    ]
    for key in tie_breakers:
        if team0[key] > team1[key]:
            return 0
        if team1[key] > team0[key]:
            return 1
    return -1


def _agent_process_pids() -> set[int]:
    command = ["pgrep", "-f", "main_lux-ai-2021.py"]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if result.returncode not in (0, 1):
        return set()
    return {int(pid) for pid in result.stdout.split() if pid.strip().isdigit()}


def _terminate_processes(pids: set[int]) -> None:
    if not pids:
        return
    for pid in pids:
        try:
            subprocess.run(["kill", "-TERM", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
    time.sleep(0.2)
    for pid in pids:
        try:
            subprocess.run(["kill", "-KILL", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass


def run_match(agent0: str, agent1: str, seed: int, render_html: bool = False, render_dir: Path = Path(".")) -> Dict[str, Any]:
    existing_agent_pids = _agent_process_pids()
    env = make(
        "lux_ai_2021",
        configuration={"seed": seed, "loglevel": 0, "annotations": True},
        debug=True,
    )
    try:
        steps = env.run([agent0, agent1])
        final = steps[-1]
        updates_by_player = [_extract_updates(final_state) for final_state in final]
        shared_updates = max(updates_by_player, key=len)
        team0 = _team_snapshot_from_updates(shared_updates, 0, final[0])
        team1 = _team_snapshot_from_updates(shared_updates, 1, final[1])
        winner = _winner_from_snapshots(team0, team1, final)

        if render_html:
            render_dir.mkdir(parents=True, exist_ok=True)
            html = env.render(mode="html", width=1200, height=800)
            (render_dir / f"replay_seed_{seed}.html").write_text(html, encoding="utf-8")

        return {
            "seed": seed,
            "winner": winner,
            "steps": len(steps),
            "updates_by_player": [len(updates) for updates in updates_by_player],
            "team0": team0,
            "team1": team1,
        }
    finally:
        _terminate_processes(_agent_process_pids() - existing_agent_pids)


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    wins0 = sum(1 for result in results if result["winner"] == 0)
    wins1 = sum(1 for result in results if result["winner"] == 1)
    ties = total - wins0 - wins1

    def avg(team: str, key: str) -> float:
        return mean(result[team][key] for result in results) if results else 0.0

    return {
        "matches": total,
        "agent0_wins": wins0,
        "agent1_wins": wins1,
        "ties": ties,
        "agent0_win_rate": wins0 / total if total else 0.0,
        "agent1_win_rate": wins1 / total if total else 0.0,
        "avg_steps": mean(result["steps"] for result in results) if results else 0.0,
        "agent0_avg_city_tiles": avg("team0", "city_tiles"),
        "agent1_avg_city_tiles": avg("team1", "city_tiles"),
        "agent0_avg_units": avg("team0", "units"),
        "agent1_avg_units": avg("team1", "units"),
        "agent0_avg_research": avg("team0", "research"),
        "agent1_avg_research": avg("team1", "research"),
        "agent0_avg_city_fuel": avg("team0", "city_fuel"),
        "agent1_avg_city_fuel": avg("team1", "city_fuel"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Lux agents over multiple seeds.")
    parser.add_argument("--agent0", default="heuristic", help="heuristic, ppo, or a Kaggle agent path")
    parser.add_argument("--agent1", default="ppo", help="heuristic, ppo, or a Kaggle agent path")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(20)))
    parser.add_argument("--json-out", type=Path, default=Path("evaluation_results.json"))
    parser.add_argument("--render-html", action="store_true")
    parser.add_argument("--render-dir", type=Path, default=Path("evaluation_replays"))
    args = parser.parse_args()

    agent0 = _load_agent(args.agent0)
    agent1 = _load_agent(args.agent1)
    results = []

    for seed in args.seeds:
        print(f"[eval] seed={seed} agent0={agent0} agent1={agent1}")
        result = run_match(agent0, agent1, seed, args.render_html, args.render_dir)
        results.append(result)
        print(
            "[eval] winner={winner} city_tiles=({c0}, {c1}) units=({u0}, {u1}) research=({r0}, {r1})".format(
                winner=result["winner"],
                c0=result["team0"]["city_tiles"],
                c1=result["team1"]["city_tiles"],
                u0=result["team0"]["units"],
                u1=result["team1"]["units"],
                r0=result["team0"]["research"],
                r1=result["team1"]["research"],
            )
        )

    payload = {
        "agent0": args.agent0,
        "agent1": args.agent1,
        "seeds": args.seeds,
        "summary": summarize(results),
        "results": results,
    }
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    print(f"Saved detailed results to {args.json_out}")


if __name__ == "__main__":
    main()
