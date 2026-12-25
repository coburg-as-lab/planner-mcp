"""Lane changes: the road's reference line, shifted sideways by a smooth step.

The path is built once, when the change starts, and is then fixed to the road. `LaneKeeper` moves it into
the new ego frame at every simulator step by dead reckoning. The manoeuvre does not avoid obstacles.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from cplan.interface import PerceptionFrame
from cplan.refline import Frenet

from .actions import LANES
from .brake import CREEP_STEP, DECELERATION

MAX_CURVATURE = 0.18  # 1/m, of the sideways step
MAX_LATERAL_ACCELERATION = 2.5  # m/s^2
ACCELERATION = 2.0  # m/s^2
AUTO_SPEED = (4.0, 7.0)  # m/s; speed "auto" is the current speed within these limits
PATH_LENGTH = 70.0  # m
PATH_STEP = 0.25  # m
FINISHED_OFFSET = 0.3  # m
FINISHED_HEADING = np.deg2rad(4.0)
FINISHED_LATEST = 25.0  # m after the sideways step
SMOOTHSTEP_PEAK = 5.7735  # largest second derivative of the quintic smooth step


def smoothstep(u: np.ndarray) -> np.ndarray:
    """Return the quintic smooth step from 0 to 1 for `u` in [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u**2)


def shifted_path(line: np.ndarray, shift: float, speed: float) -> tuple[np.ndarray, float]:
    """Shift a reference line sideways.

    Args:
        line: Reference line (n, 2) that starts at the ego.
        shift: Sideways shift in metres, positive to the left.
        speed: Ego speed in m/s, which limits the curvature.

    Returns:
        The path with one point every `PATH_STEP` metres, and the length of the sideways step.
    """
    frenet = Frenet(np.asarray(line, float))
    curvature = min(MAX_CURVATURE, MAX_LATERAL_ACCELERATION / max(speed, 1.0) ** 2)
    length = max(np.sqrt(SMOOTHSTEP_PEAK * abs(shift) / curvature), 4.0)
    s = np.arange(0.0, PATH_LENGTH, PATH_STEP)
    inside = s <= frenet.length
    path = frenet.to_xy(s[inside], shift * smoothstep(s[inside] / length))
    missing = int((~inside).sum())
    if missing:  # the line is shorter than the path: go on straight
        direction = path[-1] - path[-3]
        unit = direction / np.linalg.norm(direction)
        path = np.vstack([path, path[-1] + unit * PATH_STEP * np.arange(1, missing + 1)[:, None]])
    return path, float(length)


def travelled_distance(speed: float, target: float, t: np.ndarray) -> np.ndarray:
    """Return the distance at times `t` for a constant acceleration to `target`, then constant speed."""
    acceleration = ACCELERATION if target > speed else -DECELERATION
    ramp = abs(target - speed) / abs(acceleration)
    ramp_time = np.minimum(t, ramp)
    return speed * ramp_time + 0.5 * acceleration * ramp_time**2 + target * np.maximum(t - ramp, 0.0)


class LaneKeeper:
    """State of the running lane change.

    Args:
        dt: Seconds between simulator steps.
    """

    def __init__(self, dt: float = 0.25) -> None:
        self.dt = dt
        self.reset()

    def reset(self) -> None:
        """Forget the running change."""
        self.lane = "keep"
        self._path: np.ndarray | None = None
        self._ego: tuple[float, float] | None = None
        self._length = 0.0
        self._done = False

    def step(self, frame: PerceptionFrame) -> None:
        """Move the stored path into the new ego frame. Call once per simulator step, before planning."""
        speed, yaw_rate = float(frame.ego_speed), float(frame.ego_yaw_rate)
        if self._path is not None and self._ego is not None:
            mean_speed, mean_rate = (speed + self._ego[0]) / 2, (yaw_rate + self._ego[1]) / 2
            angle = mean_rate * self.dt
            shift = np.array([-np.sin(angle / 2), np.cos(angle / 2)]) * mean_speed * self.dt
            c, s = np.cos(angle), np.sin(angle)
            self._path = (self._path - shift) @ np.array([[c, s], [-s, c]]).T
        self._ego = (speed, yaw_rate)

    def finished(self, lane: str) -> bool:
        """Return whether the running change is `lane` and has reached its target."""
        if lane != self.lane or self._path is None:
            return False
        if self._done:
            return True
        distance = np.linalg.norm(self._path, axis=1)
        nearest = min(int(np.argmin(distance)), len(distance) - 2)
        direction = self._path[nearest + 1] - self._path[nearest]
        heading = abs(np.arctan2(direction[0], direction[1]))
        past = nearest * PATH_STEP - self._length
        aligned = distance[nearest] < FINISHED_OFFSET and heading < FINISHED_HEADING
        self._done = bool(past >= FINISHED_LATEST or (past >= 0 and aligned))
        return self._done

    def trajectory(
        self,
        frame: PerceptionFrame,
        lane: str,
        target_speed: float | None,
        line: Callable[[], np.ndarray],
        commit: bool,
        steps: int = 6,
        dt: float = 0.5,
    ) -> tuple[np.ndarray, bool]:
        """Plan the next waypoints of a lane change.

        Args:
            frame: Current perception.
            lane: Requested shift, a key of `LANES`.
            target_speed: Desired speed in m/s, or None for the current speed within `AUTO_SPEED`.
            line: Returns the reference line; called only when a new change starts.
            commit: True if the action is driven. Previews leave the state alone.
            steps: Number of waypoints.
            dt: Seconds between waypoints.

        Returns:
            Waypoints (steps, 2) and whether they continue the running change.
        """
        speed = max(float(frame.ego_speed), 0.0)
        continued = lane == self.lane and self._path is not None
        if continued and self._path is not None:
            path, length = self._path, self._length
        else:
            path, length = shifted_path(line(), LANES[lane], speed)
        if commit:
            self.lane, self._path, self._length = lane, path, length
            self._done = self._done and continued
        if target_speed is None:
            target_speed = float(np.clip(speed, *AUTO_SPEED))
        index = np.arange(1, steps + 1)
        distance = travelled_distance(speed, target_speed, index * dt) + CREEP_STEP * index
        if target_speed == 0 and speed < 1.0:  # hold still instead of creeping on to correct the heading
            return np.stack([np.zeros(steps), distance], 1), continued
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        q = s[int(np.argmin(np.linalg.norm(path, axis=1)))] + distance
        points = np.stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], 1)
        beyond = np.maximum(q - s[-1], 0.0)  # past the end of the path: go on straight
        unit = (path[-1] - path[-3]) / np.linalg.norm(path[-1] - path[-3])
        return points + beyond[:, None] * unit, continued

    def commit_keep(self) -> None:
        """End the running change because the agent went back to normal driving."""
        self.lane, self._path, self._done = "keep", None, False
