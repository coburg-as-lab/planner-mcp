"""The `brake` speed: keep the planner's path, slow down firmly to standstill."""

from __future__ import annotations

import numpy as np

DECELERATION = 3.0  # m/s^2
CREEP_STEP = 0.005  # m per waypoint after standstill, so that every waypoint keeps a defined heading
HOLD_SPEED = 1.0  # m/s; below it the car brakes straight ahead instead of correcting its heading
MIN_PATH_LENGTH = 1.0  # m; a shorter path has no reliable direction
MIN_WAYPOINT_STEP = 0.2  # m; closer waypoints are treated as standing still


def brake_trajectory(
    trajectory: np.ndarray, speed: float, deceleration: float = DECELERATION, dt: float = 0.5
) -> np.ndarray:
    """Re-time a trajectory so that the car brakes to standstill on the same path.

    Args:
        trajectory: Waypoints (n, 2), x right and y forward, with the ego at the origin.
        speed: Current ego speed in m/s.
        deceleration: Constant deceleration in m/s^2.
        dt: Seconds between waypoints.

    Returns:
        Waypoints (n, 2) at the same times.
    """
    trajectory = np.asarray(trajectory, float)
    n = len(trajectory)
    speed = max(float(speed), 0.0)
    steps = np.arange(1, n + 1)
    braking_time = np.minimum(steps * dt, speed / deceleration)
    distance = speed * braking_time - 0.5 * deceleration * braking_time**2 + CREEP_STEP * steps

    kept = [np.zeros(2)]
    for point in trajectory:
        if np.linalg.norm(point - kept[-1]) > MIN_WAYPOINT_STEP:
            kept.append(point)
    path = np.array(kept)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if speed < HOLD_SPEED or lengths.sum() < MIN_PATH_LENGTH or path[-1][1] <= 0 or not np.isfinite(path).all():
        path, lengths = np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([1.0])
    if distance[-1] > lengths.sum():  # the path is shorter than the braking distance: go on straight
        direction = (path[-1] - path[-2]) / lengths[-1]
        path = np.vstack([path, path[-1] + direction * (distance[-1] - lengths.sum() + 1.0)])
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(lengths)])
    return np.stack([np.interp(distance, along, path[:, 0]), np.interp(distance, along, path[:, 1])], 1)
