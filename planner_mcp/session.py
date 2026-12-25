"""One drive: the meeting point of the simulator loop and the agent.

The simulator thread calls `DrivingSession.plan` at every step. At every
decision step it blocks there until the agent, in another thread, has called
`DrivingSession.drive`. Between decisions the last action is driven on.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from cplan.interface import PerceptionFrame, PlanOutput

from .actions import BRAKE, LANES, PLANNERS, SPEEDS, TURNS, Action, allowed_turns, clamp_turn
from .describe import Situation, observation_text, plan_line
from .lane import LaneKeeper
from .messages import DriveAbortedError, NotReadyError, Reply
from .motion import motion_gaps, object_velocities, outlooks
from .planning import ActionPlanner, Plan
from .render import CameraImages, birds_eye_view, camera_composite

logger = logging.getLogger(__name__)

MAX_REASON_LENGTH = 300
DEFAULT_ACTION = Action(PLANNERS[0])


@dataclass(frozen=True)
class SessionConfig:
    """Settings of a drive.

    Attributes:
        default: Action until the first decision.
        decide_every: Simulator steps per decision.
        step_seconds: Simulated seconds per simulator step.
        chains: Number of planner instances used in turn. With 0.25 s steps, two chains let each instance
            see frames 0.5 s apart, as the planners' warm starts expect.
        perception_name: Name of the perception system in the bird's-eye view.
        decision_timeout: Seconds to wait for a decision before the drive is aborted; None waits forever.
    """

    default: Action = DEFAULT_ACTION
    decide_every: int = 4
    step_seconds: float = 0.25
    chains: int = 2
    perception_name: str = "Perception"
    decision_timeout: float | None = None


class DrivingSession:
    """Holds the planners, builds observations and hands decisions to the simulator.

    Args:
        config: Settings of the drive.
        log_dir: Folder for one JSON file and the images per decision. None writes no logs.
    """

    def __init__(self, config: SessionConfig | None = None, log_dir: Path | None = None) -> None:
        self.config = config = config or SessionConfig()
        self.agent_model: str | None = None
        """Model that drives, for the logs. Set by the agent's launcher."""
        self._log_dir = log_dir
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
        self._lane = LaneKeeper(config.step_seconds)
        self._chains = [ActionPlanner(self._lane) for _ in range(config.chains)]
        self._probe = ActionPlanner(self._lane)  # previews must not touch the driving planners' state
        self._probe_lock = threading.Lock()
        self._step = 0
        self._decisions = 0
        self._action = config.default
        self._reason = ""
        self._frame: PerceptionFrame | None = None
        self._velocity = np.zeros((0, 2))
        self._extra_previews: list[dict[str, Any]] = []
        # shared between the threads, guarded by _changed
        self._changed = threading.Condition()
        self._pending: Reply | None = None
        self._delivered = False
        self._answer: tuple[Action, str] | None = None
        self._end: str | None = None
        self._abort: str | None = None

    @property
    def decisions(self) -> int:
        """Number of decisions taken so far."""
        return self._decisions

    @property
    def ended(self) -> bool:
        """Whether the drive is over."""
        return self._end is not None

    # ------------------------------------------------------------------ simulator side

    def plan(self, frame: PerceptionFrame, cameras: CameraImages | None = None) -> PlanOutput:
        """Return the trajectory for the next simulator step. Blocks at decision steps.

        Args:
            frame: Current perception.
            cameras: Current camera images, if the simulator has any.

        Returns:
            cplan's plan, with the action and its facts in `info["planner_mcp"]`.

        Raises:
            DriveAbortedError: If the drive was aborted or the agent did not decide in time.
        """
        self._frame = frame
        self._lane.step(frame)
        self._velocity = object_velocities(frame)
        if self._step % self.config.decide_every == 0:
            self._decide(frame, cameras)
        plan = self._chains[self._step % len(self._chains)].plan(frame, self._action, commit=True)
        self._step += 1
        info = {"action": self._action.to_dict(), "facts": asdict(plan.facts)}
        plan.output.info = dict(plan.output.info, planner_mcp=info)
        return plan.output

    def finish(self, message: str = "The drive has ended.") -> None:
        """Tell the agent that the drive is over. Later calls change nothing."""
        with self._changed:
            if self._end is None:
                self._end = message
                self._changed.notify_all()

    def abort(self, reason: str) -> None:
        """Give up the drive: `plan` raises `DriveAbortedError` and the agent sees the end."""
        with self._changed:
            self._abort = self._abort or reason
        self.finish(f"The drive was aborted: {reason}")

    def _decide(self, frame: PerceptionFrame, cameras: CameraImages | None) -> None:
        started = time.monotonic()
        candidates = self._label(self._preview(frame, self._standard_actions(int(frame.command))))
        situation = Situation(frame, self._step * self.config.step_seconds, self._decisions, self._action, self._reason)
        text = observation_text(situation, candidates)
        images = [
            birds_eye_view(
                frame,
                [(label, plan.trajectory) for label, plan in candidates],
                self._velocity,
                self.config.perception_name,
            )
        ]
        if cameras is None:
            text += "\n(Camera images are not available for this decision.)"
        else:
            images.insert(0, camera_composite(cameras))
        observation = Reply(text, images)
        ready = time.monotonic()
        self._extra_previews = []
        action, reason = self._wait_for_decision(observation)
        record = {
            "decision": self._decisions,
            "step": self._step,
            "t_sim": round(situation.time, 2),
            "command": int(frame.command),
            "v": round(float(frame.ego_speed), 3),
            "prev_action": self._action.to_dict(),
            "prompt": text,
            "previews": {
                label: {"action": plan.action.to_dict(), "summary": asdict(plan.facts)} for label, plan in candidates
            },
            "extra_previews": self._extra_previews,
            "prep_s": round(ready - started, 2),
            "claude_s": round(time.monotonic() - ready, 2),
            "model": self.agent_model,
            "action": action.to_dict(),
            "reason": reason,
            "ok": True,
        }
        self._action, self._reason = action, reason
        self._log(record, observation)
        self._decisions += 1

    def _wait_for_decision(self, observation: Reply) -> tuple[Action, str]:
        with self._changed:
            self._pending, self._delivered, self._answer = observation, False, None
            self._changed.notify_all()
            in_time = self._changed.wait_for(
                lambda: self._answer is not None or self._end is not None, self.config.decision_timeout
            )
            answer, self._pending = self._answer, None
        if answer is None:
            if not in_time:
                self.abort(f"no decision within {self.config.decision_timeout} s")
            raise DriveAbortedError(self._abort or self._end or "no decision")
        return answer

    # ------------------------------------------------------------------ agent side

    def observe(self, timeout: float | None = None) -> Reply:
        """Return the current situation; wait for the next decision step if necessary.

        Args:
            timeout: Longest time to wait in seconds; None waits forever.

        Raises:
            NotReadyError: If no decision is due within the timeout.
        """
        with self._changed:
            if not self._changed.wait_for(lambda: self._pending is not None or self._end is not None, timeout):
                raise NotReadyError(f"no decision is due within {timeout} s")
            if self._end is not None:
                return Reply(self._end, finished=True)
            assert self._pending is not None
            self._delivered = True
            return self._pending

    def preview(self, action: Action, show_view: bool = False) -> Reply:
        """Plan an action without driving it.

        Args:
            action: Action to try.
            show_view: Also draw the plan in a bird's-eye view.

        Raises:
            NotReadyError: If the agent has not seen the current situation.
        """
        with self._probe_lock:
            with self._changed:
                if self._end is not None:
                    return Reply(self._end, finished=True)
                self._check_delivered()
                frame, velocity = self._frame, self._velocity
            assert frame is not None
            plan = self._preview(frame, [action])[0]
            self._extra_previews.append({"action": action.to_dict(), "summary": asdict(plan.facts)})
            images = []
            if show_view:
                images = [birds_eye_view(frame, [("X", plan.trajectory)], velocity, self.config.perception_name)]
            return Reply(plan_line("X", plan), images)

    def drive(self, action: Action, reason: str = "", timeout: float | None = None) -> Reply:
        """Drive an action until the next decision step and return the new situation.

        Args:
            action: Action to drive.
            reason: Short explanation; the agent sees it again in the next observation.
            timeout: Longest time to wait for the next situation in seconds.

        Raises:
            NotReadyError: If the agent has not seen the current situation.
        """
        with self._probe_lock, self._changed:  # the probe lock lets running previews finish first
            if self._end is not None:
                return Reply(self._end, finished=True)
            self._check_delivered()
            self._answer = (action, reason[:MAX_REASON_LENGTH])
            self._pending = None
            self._changed.notify_all()
        return self.observe(timeout)

    def _check_delivered(self) -> None:
        if self._pending is None or not self._delivered:
            raise NotReadyError("call observe first: you have not seen the current situation")

    # ------------------------------------------------------------------ previews and logs

    def _standard_actions(self, command: int) -> list[Action]:
        """Previews for every observation, without duplicates.

        Every planner on its own, then the current planner with each allowed turn, each speed and each lane.
        """
        planner, turn = self._action.planner, self._action.turn
        actions = [Action(name) for name in PLANNERS]
        actions += [Action(planner, t) for t in TURNS if t in allowed_turns(command)]
        actions += [Action(planner, turn, speed) for speed in (*SPEEDS, BRAKE)]
        actions += [Action(planner, turn, "auto", lane) for lane in LANES if lane != "keep"]
        unique: dict[tuple[str, str, str, str], Action] = {}
        for action in actions:
            key = (action.planner, clamp_turn(action.turn, command)[0], action.speed, action.lane)
            unique.setdefault(key, action)
        return list(unique.values())

    def _preview(self, frame: PerceptionFrame, actions: Sequence[Action]) -> list[Plan]:
        plans = [self._probe.plan(frame, action) for action in actions]
        trajectories = [plan.trajectory for plan in plans]
        gaps = motion_gaps(frame, self._velocity, trajectories)
        later = outlooks(frame, self._velocity, trajectories)
        return [
            replace(plan, facts=replace(plan.facts, motion=gap, outlook=outlook))
            for plan, gap, outlook in zip(plans, gaps, later)
        ]

    @staticmethod
    def _label(plans: Sequence[Plan]) -> list[tuple[str, Plan]]:
        return [(chr(ord("A") + i), plan) for i, plan in enumerate(plans)]

    def _log(self, record: dict[str, Any], observation: Reply) -> None:
        logger.info("decision %d: %s", record["decision"], record["action"])
        if self._log_dir is None:
            return
        stem = f"{record['decision']:04d}"
        for image in observation.images:
            name = "_bev.png" if image.format == "png" else "_cams.jpg"
            (self._log_dir / f"{stem}{name}").write_bytes(image.data)
        (self._log_dir / f"{stem}.json").write_text(json.dumps(record, indent=1))
