"""A small synthetic world, so that the MCP server can be tried without a simulator.

A straight road with a car parked in the ego's lane and an oncoming car. The ego follows its plan exactly.
There are no camera images.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from cplan.collision import CollisionChecker
from cplan.interface import DT, LANE_GRID, MAP_GRID, Agents, PerceptionFrame

from .messages import DriveAbortedError
from .session import DrivingSession

ROAD_LEFT, ROAD_RIGHT = -5.25, 1.75  # m, the ego's lane centre is x = 0
CAR_SIZE = (4.5, 1.9)  # m, length and width
FORECAST_STEPS = 12


@dataclass
class DemoWorld:
    """State of the synthetic world; positions in metres, x to the right and y along the road.

    Attributes:
        route_length: Distance to drive in metres.
        time_limit: Longest drive in seconds.
        dt: Seconds per step.
    """

    route_length: float = 100.0
    time_limit: float = 60.0
    dt: float = 0.25
    time: float = 0.0
    ego: np.ndarray = field(default_factory=lambda: np.zeros(2))
    ego_yaw: float = float(np.pi / 2)
    ego_speed: float = 6.0
    ego_acceleration: float = 0.0
    ego_yaw_rate: float = 0.0
    cars: np.ndarray = field(default_factory=lambda: np.array([[0.0, 35.0], [-3.5, 75.0]]))
    velocities: np.ndarray = field(default_factory=lambda: np.array([[0.0, 0.0], [0.0, -5.0]]))

    def frame(self) -> PerceptionFrame:
        """Return a perfect perception frame."""
        xy = self._to_ego(self.cars)
        velocity = self.velocities @ self._rotation().T
        t = np.arange(1, FORECAST_STEPS + 1) * DT
        n = len(xy)
        agents = Agents(
            xy=xy,
            size=np.tile(CAR_SIZE, (n, 1)),
            yaw=np.full(n, np.pi / 2) + np.pi / 2 - self.ego_yaw,
            vel=velocity,
            labels=np.zeros(n, int),
            scores=np.full(n, 0.9),
            forecasts=xy[:, None, None, :] + velocity[:, None, None, :] * t[None, None, :, None],
            mode_probs=np.ones((n, 1)),
        )
        rows, columns = np.mgrid[0:200, 0:200]
        road_x = self._to_world(MAP_GRID.cell_centres(rows, columns))[..., 0]
        border_x = self._to_world(LANE_GRID.cell_centres(rows, columns))[..., 0]
        lanes = np.zeros((3, 200, 200), bool)
        lanes[2] = (np.abs(border_x - ROAD_LEFT) < 0.3) | (np.abs(border_x - ROAD_RIGHT) < 0.3)
        return PerceptionFrame(
            token=f"demo/{self.time:.2f}",
            scene="demo",
            index=round(self.time / DT),
            command=2,
            ego_speed=self.ego_speed,
            ego_accel=self.ego_acceleration,
            ego_yaw_rate=self.ego_yaw_rate,
            agents=agents,
            occupancy=np.zeros((5, 200, 200), bool),
            drivable=(road_x > ROAD_LEFT) & (road_x < ROAD_RIGHT),
            lanes=lanes,
            uniad_plan=np.zeros((6, 2)),
            uniad_plan_pre_optim=np.zeros((6, 2)),
        )

    def step(self, plan: np.ndarray) -> None:
        """Move the ego along its plan (6, 2) and the cars with constant velocity."""
        plan = np.asarray(plan, float)
        path = np.vstack([[0.0, 0.0], plan])
        t = np.arange(len(path)) * DT
        target = np.array([np.interp(self.dt, t, path[:, 0]), np.interp(self.dt, t, path[:, 1])])
        distance = float(np.linalg.norm(target))
        turn = float(np.arctan2(-target[0], target[1])) if distance > 0.05 else 0.0
        self.ego = self._to_world(target)
        self.ego_yaw += turn
        speed = distance / self.dt
        self.ego_acceleration = (speed - self.ego_speed) / self.dt
        self.ego_yaw_rate = turn / self.dt
        self.ego_speed = speed
        self.cars = self.cars + self.velocities * self.dt
        self.time += self.dt

    def outcome(self) -> str:
        """Return why the drive is over, or an empty string while it goes on."""
        if self.ego[1] >= self.route_length:
            return f"The drive has ended: route completed after {self.time:.1f} s."
        if CollisionChecker(self.frame()).clearance(np.zeros((1, 2)), t=np.zeros(1), yaw=np.full(1, np.pi / 2))[0] < 0:
            return f"The drive has ended: collision after {self.time:.1f} s, {self.ego[1]:.0f} m along the route."
        if not ROAD_LEFT < self.ego[0] < ROAD_RIGHT:
            return f"The drive has ended: off the road after {self.time:.1f} s."
        if self.time >= self.time_limit:
            return f"The drive has ended: time limit, {self.ego[1]:.0f} m along the route."
        return ""

    def _rotation(self) -> np.ndarray:
        """World to ego: the ego's heading becomes +y."""
        angle = np.pi / 2 - self.ego_yaw
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]])

    def _to_ego(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, float) - self.ego) @ self._rotation().T

    def _to_world(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points, float) @ self._rotation() + self.ego


def run_demo(session: DrivingSession, world: DemoWorld) -> list[np.ndarray]:
    """Drive the demo world until it ends.

    Args:
        session: Session whose agent decides.
        world: World to drive in.

    Returns:
        The ego's positions, one per step.
    """
    positions = [world.ego]
    try:
        while not (outcome := world.outcome()):
            world.step(session.plan(world.frame()).traj)
            positions.append(world.ego)
        session.finish(outcome)
    except DriveAbortedError:
        pass  # the agent has already seen why
    except Exception as e:
        session.abort(f"{type(e).__name__}: {e}")
        raise
    return positions
