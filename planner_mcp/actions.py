"""The discrete action space of the driving agent: planner x turn x speed x lane.

This module is pure Python, so the MCP server can import it without the planning stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

PlannerName = Literal["hybrid_astar_optim", "rrt_star_optim", "lattice"]
Turn = Literal["auto", "hard_left", "light_left", "straight", "light_right", "hard_right"]
Speed = Literal["auto", "stop", "creep", "slow", "medium", "fast", "brake"]
Lane = Literal["keep", "half_left", "change_left", "half_right", "change_right"]

PLANNERS: tuple[str, ...] = get_args(PlannerName)
TURNS: tuple[str, ...] = tuple(t for t in get_args(Turn) if t != "auto")
"""Turn bins from left to right, without `auto`."""

SPEEDS: dict[str, float] = {"stop": 0.0, "creep": 2.0, "slow": 4.0, "medium": 7.0, "fast": 10.0}
"""Desired speed in m/s. The planner aims for it, never exceeds it, and still brakes for obstacles."""

BRAKE = "brake"
"""Speed value that keeps the planner's path but brakes firmly to standstill."""

LANES: dict[str, float] = {
    "keep": 0.0,
    "half_left": 2.0,
    "change_left": 3.5,
    "half_right": -2.0,
    "change_right": -3.5,
}
"""Sideways shift in metres, positive to the left."""

STRAIGHT_MAX_DEG = 10.0
LIGHT_MAX_DEG = 45.0

RIGHT, LEFT, STRAIGHT = 0, 1, 2
"""Navigation commands, numbered as in cplan's `PerceptionFrame.command`."""

COMMAND_NAMES: dict[int, str] = {RIGHT: "RIGHT", LEFT: "LEFT", STRAIGHT: "STRAIGHT"}

_ALLOWED: dict[int, tuple[str, ...]] = {
    LEFT: ("hard_left", "light_left", "straight"),
    RIGHT: ("hard_right", "light_right", "straight"),
    STRAIGHT: ("light_left", "straight", "light_right"),
}


@dataclass(frozen=True)
class Action:
    """One driving decision.

    Attributes:
        planner: Which planner drives.
        turn: Turn bin of the reference line, or `auto` for the planner's own choice.
        speed: Desired speed, `auto`, or `brake`.
        lane: `keep`, or a sideways shift. The planner is not used while a shift is running.
    """

    planner: str
    turn: str = "auto"
    speed: str = "auto"
    lane: str = "keep"

    def __post_init__(self) -> None:
        """Reject values outside the action space.

        Raises:
            ValueError: If a part is unknown.
        """
        for name, value, known in (
            ("planner", self.planner, PLANNERS),
            ("turn", self.turn, get_args(Turn)),
            ("speed", self.speed, get_args(Speed)),
            ("lane", self.lane, get_args(Lane)),
        ):
            if value not in known:
                raise ValueError(f"{name} {value!r} is not one of {', '.join(known)}")

    def to_dict(self) -> dict[str, str]:
        """Return the action as a dictionary; `lane` is left out when it is `keep`."""
        parts = {"planner": self.planner, "turn": self.turn, "speed": self.speed}
        if self.lane != "keep":
            parts["lane"] = self.lane
        return parts


def allowed_turns(command: int) -> tuple[str, ...]:
    """Return the turn bins that fit a navigation command."""
    return _ALLOWED.get(command, TURNS)


def clamp_turn(turn: str, command: int) -> tuple[str, bool]:
    """Replace a turn that contradicts the navigation command by the nearest allowed one.

    Args:
        turn: Requested turn bin or `auto`.
        command: Navigation command.

    Returns:
        The turn to use and whether it was replaced.
    """
    allowed = allowed_turns(command)
    if turn == "auto" or turn in allowed:
        return turn, False
    wanted = TURNS.index(turn)
    return min(allowed, key=lambda t: abs(TURNS.index(t) - wanted)), True
