"""Compare two sets of HUGSIM runs scenario by scenario.

python compare.py <reference folder> <new folder> [--replay]

Prints the HD-Score per scenario and the mean difference with its standard error. With `--replay`, also
whether the first observation has the same text, and the median distance between the driven plans.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def decisions(run: Path) -> list[dict[str, object]]:
    """Read the logged decisions of a run."""
    return [json.loads(path.read_text()) for path in sorted((run / "planner_mcp" / "decisions").glob("[0-9]*.json"))]


def plans(run: Path) -> list[list[list[float]]]:
    """Read the driven trajectory of every simulator step."""
    lines = (run / "planner_mcp" / "frames.jsonl").read_text().splitlines()
    return [json.loads(line)["plan"] for line in lines]


def plan_distance(a: list[list[float]], b: list[list[float]]) -> float:
    """Return the largest distance between matching waypoints in metres."""
    return max(math.dist(p, q) for p, q in zip(a, b))


def main() -> None:
    """Print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    differences, scores = [], []
    for path in sorted(args.new.glob("*_uniad/*/eval.json")):
        name = path.parent.relative_to(args.new)
        reference = args.reference / name
        if not (reference / "eval.json").exists():
            continue
        old, new = (100 * json.loads((run / "eval.json").read_text())["hdscore"] for run in (reference, path.parent))
        scores.append((old, new))
        differences.append(new - old)
        line = f"{str(name)[:52]:52s} {old:6.1f} {new:6.1f} {new - old:+6.1f}"
        if args.replay:
            same = decisions(reference)[0]["prompt"] == decisions(path.parent)[0]["prompt"]
            a, b = plans(reference), plans(path.parent)
            distance = statistics.median(plan_distance(p, q) for p, q in zip(a, b))
            line += f"  first text equal: {same}, median plan distance {distance:.3f} m, steps {len(a)}/{len(b)}"
        print(line)
    if len(scores) > 1:
        old_mean, new_mean = (statistics.mean(column) for column in zip(*scores))
        error = statistics.stdev(differences) / len(differences) ** 0.5
        difference = f"{new_mean - old_mean:+.1f} +- {error:.1f}"
        print(f"{len(scores)} scenarios: {old_mean:.1f} -> {new_mean:.1f}, difference {difference}")


if __name__ == "__main__":
    main()
