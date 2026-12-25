"""Turns an `Action` into a 3-second trajectory with cplan's planners."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from cplan.collision import CollisionChecker
from cplan.compose import Goal, GoalParams, lookahead, shared_goal
from cplan.interface import DT, MAP_GRID, PerceptionFrame, PlanOutput
from cplan.planners import get_planner
from cplan.planners.base import ConfigurationError
from cplan.planners.constant_velocity import ConstantVelocity
from cplan.refline import Frenet

from .actions import BRAKE, SPEEDS, Action, clamp_turn
from .brake import brake_trajectory
from .lane import LaneKeeper
from .motion import MotionGap, Outlook
from .turn import reference_line

PRESETS = Path(__file__).with_name("presets.json")


@dataclass(frozen=True)
class PlanFacts:
    """Text-friendly facts about a plan.

    Attributes:
        end_xy: Last waypoint in metres (x right, y forward).
        mean_speed: Mean speed in m/s.
        end_speed: Final speed in m/s.
        gap: Smallest gap to the forecast of another object in metres, None if no object is near.
        gap_time: Time of that gap in seconds.
        overlap: Whether the plan overlaps a forecast.
        on_drivable: Share of the plan on the drivable area, 0 to 1.
        turn_used: Turn bin after matching it to the navigation command.
        turn_clamped: Whether the requested turn was replaced.
        turn_honoured: Whether a reference line was found in the turn bin; None if no bin was requested.
        fallback: Reason if the planner fell back to a simple plan.
        lane_continued: Whether a lane change goes on.
        lane_finished: Whether the requested lane change is complete, so that the planner drives.
        motion: Smallest gap if objects keep their measured motion.
        outlook: What happens after the plan.
    """

    end_xy: tuple[float, float]
    mean_speed: float
    end_speed: float
    gap: float | None
    gap_time: float
    overlap: bool
    on_drivable: float
    turn_used: str = "auto"
    turn_clamped: bool = False
    turn_honoured: bool | None = None
    fallback: str | None = None
    lane_continued: bool = False
    lane_finished: bool = False
    motion: MotionGap | None = None
    outlook: Outlook | None = None


@dataclass(frozen=True)
class Plan:
    """A planned action: waypoints (6, 2) every 0.5 s, facts, and cplan's own output."""

    action: Action
    trajectory: np.ndarray
    facts: PlanFacts
    output: PlanOutput


class ActionPlanner:
    """One instance of every planner behind the discrete action space.

    Args:
        lane_keeper: State of the running lane change. Share one instance between all planners of a drive.
    """

    def __init__(self, lane_keeper: LaneKeeper) -> None:
        self._lane = lane_keeper
        presets: dict[str, dict[str, Any]] = json.loads(PRESETS.read_text())
        self._planners = {name: get_planner(p["planner"], **p["params"]) for name, p in presets.items()}
        self._default_params = {name: planner.traj.p for name, planner in self._planners.items()}
        for name, planner in self._planners.items():
            if planner.p.goal_mode != "shared" or planner.goal_params.source != "refline":
                raise ConfigurationError(f"{name}: turn bins need a shared goal on the reference line")

    def reset(self) -> None:
        """Forget the planners' state, such as warm starts."""
        for planner in self._planners.values():
            planner.reset()

    def plan(self, frame: PerceptionFrame, action: Action, commit: bool = False) -> Plan:
        """Plan an action.

        Args:
            frame: Current perception.
            action: What to do.
            commit: True if the plan is driven, False for a preview. Only driven plans start, continue or
                end a lane change.

        Returns:
            The plan with its facts.
        """
        turn, clamped = clamp_turn(action.turn, int(frame.command))
        lane_finished = action.lane != "keep" and self._lane.finished(action.lane)
        if action.lane != "keep" and not lane_finished:
            return self._plan_lane_change(frame, action, turn, clamped, commit)
        if commit and not lane_finished:
            self._lane.commit_keep()
        output = self._run_planner(frame, action, turn)
        if action.speed == BRAKE:
            output.traj = brake_trajectory(output.traj, frame.ego_speed)
        facts = replace(
            _facts(frame, output),
            turn_used=turn,
            turn_clamped=clamped,
            lane_finished=lane_finished,
        )
        return Plan(action, np.asarray(output.traj, float), facts, output)

    def _run_planner(self, frame: PerceptionFrame, action: Action, turn: str) -> PlanOutput:
        planner = self._planners[action.planner]
        default = self._default_params[action.planner]
        if action.speed in SPEEDS:
            planner.traj.p = replace(default, v_des_mode="speed_limit")
            frame = replace(frame, extra=dict(frame.extra, speed_limit=SPEEDS[action.speed]))
        try:
            return planner.plan(frame) if turn == "auto" else _plan_with_turn(planner, frame, turn)
        finally:
            planner.traj.p = default

    def _plan_lane_change(self, frame: PerceptionFrame, action: Action, turn: str, clamped: bool, commit: bool) -> Plan:
        goal_params = self._planners[action.planner].goal_params
        goal_info: dict[str, Any] = {}

        def line() -> np.ndarray:
            goal = shared_goal(frame, goal_params) if turn == "auto" else goal_for_turn(frame, goal_params, turn)
            goal_info.update(goal.info)
            return goal.reference

        speeds: dict[str, float | None] = {"auto": None, BRAKE: 0.0, **SPEEDS}
        target = speeds[action.speed]
        trajectory, continued = self._lane.trajectory(frame, action.lane, target, line, commit)
        output = PlanOutput(traj=trajectory, info={"goal_info": goal_info})
        facts = replace(
            _facts(frame, output),
            on_drivable=_share_on_drivable(frame, trajectory, half_width=1.0),
            turn_used=turn,
            turn_clamped=clamped,
            lane_continued=continued,
        )
        return Plan(action, np.asarray(output.traj, float), facts, output)


def goal_for_turn(frame: PerceptionFrame, params: GoalParams, turn: str) -> Goal:
    """Return cplan's shared goal, placed on the reference line of a turn bin."""
    line, info = reference_line(frame, turn)
    frenet = Frenet(line)
    distance = min(lookahead(frame, params), frenet.length - 1e-3)
    xy = np.asarray(frenet.point(distance), float).reshape(2)
    yaw = float(np.asarray(frenet.heading(distance)).reshape(()))
    return Goal(xy=xy, yaw=yaw, reference=np.asarray(line, float), info=dict(info, lookahead=distance))


def _plan_with_turn(planner: Any, frame: PerceptionFrame, turn: str) -> PlanOutput:
    """Run a cplan composite planner on the reference line of a turn bin."""
    info: dict[str, Any] = {}
    try:
        goal = goal_for_turn(frame, planner.goal_params, turn)
        info["goal_info"] = goal.info
        path = planner.source.plan_path(frame, goal)
        info.update(src_ok=path.ok, src_info=path.info)
        output = planner.traj.plan_traj(frame, path)
        output.info = dict(info, traj_info=output.info)
        return output
    except ConfigurationError:
        raise
    except Exception as e:  # as cplan: a planner failure must not end the drive
        output = ConstantVelocity().plan(frame)
        output.info = dict(info, fallback=f"composite exception: {type(e).__name__}: {e}")
        return output


def _facts(frame: PerceptionFrame, output: PlanOutput) -> PlanFacts:
    trajectory = np.asarray(output.traj, float)
    speed = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], trajectory]), axis=0), axis=1) / DT
    clearance = CollisionChecker(frame).clearance(trajectory)
    i = int(np.argmin(clearance))
    near = bool(np.isfinite(clearance[i]))
    goal_info = output.info.get("goal_info") or {}
    x, y = np.round(trajectory[-1], 2).tolist()
    return PlanFacts(
        end_xy=(x, y),
        mean_speed=round(float(speed.mean()), 2),
        end_speed=round(float(speed[-1]), 2),
        gap=round(float(clearance[i]), 2) if near else None,
        gap_time=round((i + 1) * DT, 2),
        overlap=near and bool(clearance[i] < 0),
        on_drivable=_share_on_drivable(frame, trajectory),
        turn_honoured=goal_info.get("turn_honoured"),
        fallback=output.info.get("fallback"),
    )


def _share_on_drivable(frame: PerceptionFrame, trajectory: np.ndarray, half_width: float = 0.0) -> float:
    """Share of waypoints on the drivable area; with a half width, the car's sides must be on it too."""
    points = trajectory[None]
    if half_width > 0:
        step = np.diff(np.vstack([[0.0, 0.0], trajectory]), axis=0)
        heading = np.arctan2(step[:, 1], step[:, 0])
        side = half_width * np.stack([-np.sin(heading), np.cos(heading)], 1)
        points = np.stack([trajectory - side, trajectory, trajectory + side])
    on = MAP_GRID.lookup(np.asarray(frame.drivable, bool), points, outside=False).all(0)
    return round(float(on.mean()), 2)
