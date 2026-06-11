from __future__ import annotations

import argparse
import json
from pathlib import Path

from imitation_pipeline.common import resolve_project_path, write_json


def collect_failure_seeds(results_path: Path) -> tuple[set[int], dict[str, int | str]]:
    if not results_path.exists():
        return set(), {"missing": str(results_path)}

    seeds: set[int] = set()
    records = 0
    data = json.loads(results_path.read_text(encoding="utf-8"))
    for item in data:
        for side, expected_winner in (("candidate_as_agent0", 0), ("candidate_as_agent1", 1)):
            for result in item.get(side, {}).get("results", []):
                if result.get("winner") != expected_winner:
                    seeds.add(int(result["seed"]))
                    records += 1
    return seeds, {"failure_records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V12 hard-seed union from prior failed evaluations.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    output = resolve_project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    union: set[int] = set()
    details = {}
    for raw_path in args.results:
        path = resolve_project_path(raw_path)
        seeds, detail = collect_failure_seeds(path)
        union.update(seeds)
        details[str(path)] = detail

    sorted_seeds = sorted(union)
    output.write_text("\n".join(str(seed) for seed in sorted_seeds) + ("\n" if sorted_seeds else ""), encoding="utf-8")
    write_json(output.with_suffix(".json"), {"sources": details, "seed_count": len(sorted_seeds), "seeds": sorted_seeds})
    print(f"[hard-seeds] wrote {output} count={len(sorted_seeds)}", flush=True)


if __name__ == "__main__":
    main()
