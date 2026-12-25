"""The text that the agent reads: the situation and one line per candidate plan."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from cplan.interface import PerceptionFrame

from .actions import COMMAND_NAMES, Action, allowed_turns
from .planning import Plan, PlanFacts


@dataclass(frozen=True)
class Situation:
    """What the observation text needs besides the plans.

    Attributes:
        frame: Current perception.
        time: Simulated time in seconds.
        decision: Number of the decision, from 0.
        previous: Action that is driven until the agent decides.
        previous_reason: The agent's reason for it.
    """

    frame: PerceptionFrame
    time: float
    decision: int
    previous: Action
    previous_reason: str


def observation_text(situation: Situation, candidates: Sequence[tuple[str, Plan]]) -> str:
    """Describe the situation and the labelled candidate plans."""
    frame = situation.frame
    command = int(frame.command)
    reason = f" (reason: {situation.previous_reason})" if situation.previous_reason else ""
    lines = [
        f"Time {situation.time:.1f} s (decision {situation.decision}). Ego speed {frame.ego_speed:.1f} m/s, "
        f"acceleration {frame.ego_accel:+.1f} m/s^2, yaw rate {np.rad2deg(frame.ego_yaw_rate):+.0f} deg/s.",
        f"Navigation command: {COMMAND_NAMES.get(command, command)}. "
        f"Turns allowed: {', '.join(allowed_turns(command))} (or auto).",
        f"Your previous action: {json.dumps(situation.previous.to_dict())}{reason}.",
        "",
        "Drawn candidates (previews; any other combination is allowed too):",
    ]
    lines += [plan_line(label, plan) for label, plan in candidates]
    lines += ["", "Call `drive` with your action."]
    return "\n".join(lines)


def plan_line(label: str, plan: Plan) -> str:
    """Describe one plan in one line."""
    action = plan.action
    lane = "" if action.lane == "keep" else f" / {action.lane}{_lane_state(plan.facts)}"
    name = f"{label}: {action.planner} / {action.turn} / {action.speed}{lane}"
    return f"{name}: {', '.join(_fact_texts(plan.facts))}"


def _lane_state(facts: PlanFacts) -> str:
    if facts.lane_continued:
        return " (continues the running change)"
    if facts.lane_finished:
        return " (this change is finished: normal driving)"
    return ""


def _fact_texts(facts: PlanFacts) -> list[str]:
    texts = [
        f"end ({facts.end_xy[0]:+.1f}, {facts.end_xy[1]:.1f}) m",
        f"v mean {facts.mean_speed} / end {facts.end_speed} m/s",
        "no object predicted nearby" if facts.gap is None else f"min gap {facts.gap:.1f} m at {facts.gap_time} s",
        f"on drivable {100 * facts.on_drivable:.0f}%",
    ]
    if facts.turn_used != "auto":
        clamped = " (clamped)" if facts.turn_clamped else ""
        missing = ", not found on the drivable area" if facts.turn_honoured is False else ""
        texts.append(f"turn {facts.turn_used}{clamped}{missing}")
    if facts.overlap:
        texts.append("PREDICTED OVERLAP")
    texts += _motion_texts(facts)
    if facts.fallback:
        texts.append("planner fallback")
    return texts


def _motion_texts(facts: PlanFacts) -> list[str]:
    texts = []
    overlap = False
    if facts.motion is not None:
        gap, time = facts.motion
        overlap = gap is not None and gap < 0
        if gap is None:
            motion = "no object nearby"
        else:
            motion = f"OVERLAP at {time} s" if overlap else f"min gap {gap:.1f} m at {time} s"
        texts.append(f"measured motion: {motion}")
    if facts.outlook is not None and facts.outlook.overlap_time is not None and not overlap:
        after = "stays standing" if facts.outlook.standing else "drives straight on"
        texts.append(f"if the car then {after}: OVERLAP at {facts.outlook.overlap_time} s")
    return texts
