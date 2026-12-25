import subprocess
import sys

import pytest

from planner_mcp.actions import LEFT, RIGHT, STRAIGHT, TURNS, Action, allowed_turns, clamp_turn


@pytest.mark.parametrize(
    "parts",
    [
        {"planner": "teleport"},
        {"planner": "lattice", "turn": "u_turn"},
        {"planner": "lattice", "speed": "warp"},
        {"planner": "lattice", "lane": "sideways"},
    ],
)
def test_unknown_parts_are_rejected(parts):
    with pytest.raises(ValueError, match="is not one of"):
        Action(**parts)


def test_lane_is_left_out_when_it_is_keep():
    assert Action("lattice").to_dict() == {"planner": "lattice", "turn": "auto", "speed": "auto"}
    assert Action("lattice", lane="half_left").to_dict()["lane"] == "half_left"


@pytest.mark.parametrize(
    ("turn", "command", "expected"),
    [
        ("auto", LEFT, ("auto", False)),
        ("hard_left", LEFT, ("hard_left", False)),
        ("hard_right", LEFT, ("straight", True)),
        ("hard_left", STRAIGHT, ("light_left", True)),
        ("light_left", RIGHT, ("straight", True)),
    ],
)
def test_turn_is_clamped_to_the_command(turn, command, expected):
    assert clamp_turn(turn, command) == expected


def test_unknown_command_allows_every_turn():
    assert allowed_turns(7) == TURNS


def test_server_side_does_not_need_the_planning_stack():
    code = (
        "import sys, planner_mcp.actions, planner_mcp.messages, planner_mcp.bridge; assert 'numpy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
