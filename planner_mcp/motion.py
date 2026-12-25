"""Collision warnings that assume other objects keep their current speed and direction.

Learned forecasts often miss vehicles that drive towards the ego. These warnings extend the measured
velocity instead and are shown next to the forecast-based gap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np
from cplan.collision import CollisionChecker
from cplan.interface import DT, PerceptionFrame

MIN_SPEED = 0.7  # m/s; slower objects count as standing
MAX_SPEED = 25.0  # m/s
STANDING_SPEED = 0.5  # m/s; a plan that ends slower leaves the car standing
OUTLOOK = 8.0  # s
FORECAST_STEPS = 12


class MotionGap(NamedTuple):
    """Smallest gap to an object along a plan: metres (None if no object is near) and time in seconds."""

    gap: float | None
    time: float


class Outlook(NamedTuple):
    """What happens after a plan: time of the first overlap (or None), and whether the car stands by then."""

    overlap_time: float | None
    standing: bool


def object_velocities(frame: PerceptionFrame) -> np.ndarray:
    """Return the measured velocities (n, 2), with slow objects at rest and implausible speeds limited."""
    velocity = np.asarray(frame.agents.vel, float).reshape(-1, 2).copy()
    speed = np.linalg.norm(velocity, axis=1)
    velocity[~np.isfinite(speed) | (speed < MIN_SPEED)] = 0.0
    fast = np.isfinite(speed) & (speed > MAX_SPEED)
    velocity[fast] *= (MAX_SPEED / speed[fast])[:, None]
    return velocity


def _with_constant_velocity(frame: PerceptionFrame, velocity: np.ndarray, steps: int) -> PerceptionFrame:
    agents = frame.agents
    t = np.arange(1, steps + 1) * DT
    xy = np.asarray(agents.xy, float).reshape(-1, 1, 1, 2)
    forecasts = xy + velocity.reshape(-1, 1, 1, 2) * t[None, None, :, None]
    return replace(frame, agents=replace(agents, forecasts=forecasts, mode_probs=np.ones((len(agents), 1))))


def motion_gaps(frame: PerceptionFrame, velocity: np.ndarray, plans: Sequence[np.ndarray]) -> list[MotionGap]:
    """Return the smallest gap of each plan (6, 2) if all objects keep their velocity (n, 2)."""
    checker = CollisionChecker(_with_constant_velocity(frame, velocity, FORECAST_STEPS))
    gaps = []
    for plan in plans:
        clearance = checker.clearance(np.asarray(plan, float))
        i = int(np.argmin(clearance))
        gap = round(float(clearance[i]), 2) if np.isfinite(clearance[i]) else None
        gaps.append(MotionGap(gap, (i + 1) * DT))
    return gaps


def outlooks(frame: PerceptionFrame, velocity: np.ndarray, plans: Sequence[np.ndarray]) -> list[Outlook]:
    """Look past the end of each plan, up to `OUTLOOK` seconds.

    The car is assumed to stay standing (if the plan ends slower than `STANDING_SPEED`) or to drive straight
    on. Standing objects are left out, because a moving car gets new plans before it reaches them.
    """
    n = round(OUTLOOK / DT)
    t = np.arange(1, n + 1) * DT
    moving = np.hypot(*velocity.reshape(-1, 2).T) > 0
    checker = CollisionChecker(_with_constant_velocity(frame, velocity, n), keep=moving)
    result = []
    for plan in plans:
        plan = np.asarray(plan, float)
        last_step = plan[-1] - plan[-2]
        standing = float(np.linalg.norm(last_step)) / DT < STANDING_SPEED
        k = np.arange(1, n - len(plan) + 1)[:, None]
        extended = np.vstack([plan, plan[-1] + (0.0 if standing else 1.0) * last_step * k])
        clearance = checker.clearance(extended, t=t, yaw=_headings(extended))
        hits = np.flatnonzero(clearance < 0)
        late = len(hits) > 0 and hits[0] >= len(plan)
        result.append(Outlook(float(t[hits[0]]) if late else None, bool(standing)))
    return result


def _headings(path: np.ndarray) -> np.ndarray:
    """Heading at each point: that of the last real movement."""
    steps = np.diff(np.vstack([[0.0, 0.0], path]), axis=0)
    yaw, last = np.empty(len(path)), np.pi / 2
    for i, step in enumerate(steps):
        if np.linalg.norm(step) > 0.1:
            last = np.arctan2(step[1], step[0])
        yaw[i] = last
    return yaw
