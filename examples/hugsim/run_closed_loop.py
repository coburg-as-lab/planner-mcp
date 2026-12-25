"""HUGSIM's closed loop with two corrections, applied in memory; HUGSIM's files stay unchanged.

1. HUGSIM computes the heading of each planned position with x and y swapped, which gives 90 degrees minus the
   true heading (https://github.com/hyzhou404/HUGSIM/pull/57).
2. HUGSIM stores one navigation command fewer than camera poses, so a car that reaches the last pose stops
   the simulator with an IndexError. The last command is repeated.

Run it from HUGSIM's repository, in its environment, with the arguments of HUGSIM's `closed_loop.py`.
"""

from __future__ import annotations

import functools
import os
import runpy
import sys
from typing import Any, Callable

import numpy as np


def traj2control(plan_traj: np.ndarray, info: dict[str, Any]) -> tuple[Any, Any]:
    """Return acceleration and steering rate for a plan; replaces the function in HUGSIM's `sim_utils`."""
    from sim.utils.sim_utils import plan2control

    states = np.zeros((len(plan_traj) + 1, 5))  # forward, right, heading, speed, steering angle
    states[1:, :2] = plan_traj[:, [1, 0]]
    last_forward = last_right = 0.0
    for i, (right, forward) in enumerate(plan_traj):
        heading = np.arctan2(right - last_right, forward - last_forward)
        if heading > np.pi / 2:  # backwards
            heading -= np.pi
        if heading < -np.pi / 2:
            heading += np.pi
        states[i + 1, 2] = heading
        last_forward, last_right = forward, right
    current = np.array([0.0, 0.0, 0.0, info["ego_velo"], info["ego_steer"]])
    acceleration, steering_rate = plan2control(states, current)
    return acceleration, steering_rate


def pad_commands(dense_cam_poses: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap HUGSIM's `dense_cam_poses` so that every pose has a command."""

    @functools.wraps(dense_cam_poses)
    def fixed(cam_poses: Any, cmds: Any) -> tuple[Any, list[Any]]:
        poses, commands = dense_cam_poses(cam_poses, cmds)
        commands = list(commands)
        return poses, commands + commands[-1:] * (len(poses) - len(commands))

    return fixed


def main() -> None:
    """Patch HUGSIM and start its closed loop."""
    sys.path.insert(0, os.getcwd())  # HUGSIM's repository
    from sim.utils import sim_utils

    sim_utils.traj2control = traj2control
    sim_utils.dense_cam_poses = pad_commands(sim_utils.dense_cam_poses)
    sys.argv[0] = "closed_loop.py"
    runpy.run_path("closed_loop.py", run_name="__main__")


if __name__ == "__main__":
    main()
