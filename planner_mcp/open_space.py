"""Paths from A to B around standing obstacles on an open plane, without a simulator.

Uses the path searches of the driving planners, with the same parameters.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from cplan.collision import CollisionChecker
from cplan.compose import Goal
from cplan.interface import CLASSES, Agents, PerceptionFrame
from cplan.planners import get_planner

from .planning import PRESETS

SearchName = Literal["hybrid_astar", "rrt_star"]
MIN_DISTANCE, MAX_DISTANCE = 5.0, 45.0  # m, the searches work on a map of about 50 m around the car
GOAL_REGION = 2.5  # m, the searches stop this close to the goal
FORWARD = np.pi / 2  # the car's heading in its own frame


@dataclass(frozen=True)
class Obstacle:
    """A standing round obstacle.

    Attributes:
        x: Centre in metres.
        y: Centre in metres.
        radius: Radius in metres.
    """

    x: float
    y: float
    radius: float = 1.0


@dataclass(frozen=True)
class Path:
    """A path for a car of 4.1 m x 1.85 m.

    Attributes:
        points: Positions of the car's centre from the start, evenly spaced, in metres.
        length: Length in metres.
        reached: Whether the path leads to the goal. If not, it ends where the search got stuck.
        min_gap: Smallest gap between the car's body and an obstacle in metres. Negative: the path hits it.
            None: there is no obstacle near the path.
    """

    points: list[tuple[float, float]]
    length: float
    reached: bool
    min_gap: float | None


def plan_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    planner: str = "hybrid_astar",
    obstacles: Sequence[Obstacle] = (),
    steps: int = 10,
) -> Path:
    """Search a path that a car can follow. At the start the car faces the goal.

    Args:
        start: Start position in metres.
        goal: Goal position in metres, 5 to 45 m away.
        planner: `hybrid_astar` or `rrt_star`.
        obstacles: Obstacles to drive around.
        steps: Number of path segments; the path has one point more.

    Raises:
        ValueError: If an argument is out of range.
    """
    if planner not in get_args(SearchName):
        raise ValueError(f"planner {planner!r} is not one of {', '.join(get_args(SearchName))}")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    origin = np.asarray(start, float)
    offset = np.asarray(goal, float) - origin
    distance = float(np.linalg.norm(offset))
    if not MIN_DISTANCE <= distance <= MAX_DISTANCE:
        raise ValueError(f"the goal is {distance:.1f} m away, it must be {MIN_DISTANCE:.0f} to {MAX_DISTANCE:.0f} m")

    # rows: the car's right and forward direction, so that the goal lies straight ahead
    forward = offset / distance
    axes = np.array([[forward[1], -forward[0]], forward])
    frame = _frame(np.array([[o.x, o.y] for o in obstacles]).reshape(-1, 2), axes, origin, obstacles)
    target = np.array([0.0, distance])
    line = np.linspace(np.zeros(2), target, int(distance) + 1)
    preset = json.loads(PRESETS.read_text())[f"{planner}_optim"]
    search = get_planner(preset["planner"], **preset["params"]).source
    result = search.plan_path(frame, Goal(target, FORWARD, line))

    path = np.asarray(result.path, float)
    to_goal = np.linalg.norm(path - target, axis=1)
    nearest = int(np.argmin(to_goal))
    reached = bool(result.ok) and bool(to_goal[nearest] <= GOAL_REGION)
    if reached:
        path = np.vstack([path[:nearest], target])  # the last metres are straight
    dense, _ = _resample(path, max(steps, int(4 * len(line))))
    gap = _smallest_gap(frame, dense)
    points, length = _resample(path, steps)
    return Path(
        points=[(round(float(x), 2), round(float(y), 2)) for x, y in points @ axes + origin],
        length=round(length, 2),
        reached=reached,
        min_gap=gap,
    )


def _resample(path: np.ndarray, steps: int) -> tuple[np.ndarray, float]:
    """Return `steps + 1` evenly spaced points and the path's length."""
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = np.linspace(0.0, along[-1], steps + 1)
    return np.stack([np.interp(at, along, path[:, i]) for i in (0, 1)], axis=1), float(along[-1])


def _smallest_gap(frame: PerceptionFrame, path: np.ndarray) -> float | None:
    step = np.gradient(path, axis=0)
    heading = np.arctan2(step[:, 1], step[:, 0])
    gap = float(np.min(CollisionChecker(frame).clearance(path, t=np.zeros(len(path)), yaw=heading)))
    return round(gap, 2) if np.isfinite(gap) else None


def _frame(centres: np.ndarray, axes: np.ndarray, origin: np.ndarray, obstacles: Sequence[Obstacle]) -> PerceptionFrame:
    """Describe the plane as perception: everything is drivable, obstacles are square barriers."""
    n = len(obstacles)
    xy = (centres - origin) @ axes.T
    agents = Agents(
        xy=xy,
        size=np.array([[2 * o.radius, 2 * o.radius] for o in obstacles]).reshape(-1, 2),
        yaw=np.full(n, FORWARD),
        vel=np.zeros((n, 2)),
        # not a vehicle: the searches follow a vehicle ahead instead of driving around it
        labels=np.full(n, CLASSES.index("barrier")),
        scores=np.ones(n),
        forecasts=np.tile(xy[:, None, None, :], (1, 1, 12, 1)),
        mode_probs=np.ones((n, 1)),
    )
    return PerceptionFrame(
        token="open-space",
        scene="open-space",
        index=0,
        command=2,
        ego_speed=5.0,
        ego_accel=0.0,
        ego_yaw_rate=0.0,
        agents=agents,
        occupancy=np.zeros((5, 200, 200), bool),
        drivable=np.ones((200, 200), bool),
        lanes=np.zeros((3, 200, 200), bool),
        uniad_plan=np.zeros((6, 2)),
        uniad_plan_pre_optim=np.zeros((6, 2)),
    )
