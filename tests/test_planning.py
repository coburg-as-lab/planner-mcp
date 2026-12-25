import numpy as np
import pytest

from planner_mcp.actions import LANES, PLANNERS, SPEEDS, Action
from planner_mcp.lane import LaneKeeper
from planner_mcp.planning import ActionPlanner


@pytest.fixture(scope="module")
def planner():
    return ActionPlanner(LaneKeeper())


@pytest.mark.parametrize("name", PLANNERS)
def test_every_planner_plans(planner, frame, name):
    plan = planner.plan(frame, Action(name))
    assert plan.trajectory.shape == (6, 2)
    assert plan.facts.fallback is None
    assert plan.facts.on_drivable == 1.0


def test_speed_is_not_exceeded(planner, frame):
    ends = [planner.plan(frame, Action("lattice", speed=s)).facts.end_speed for s in SPEEDS]
    assert ends[0] < ends[2] < ends[4]
    assert all(end <= max(limit, frame.ego_speed) + 0.1 for end, limit in zip(ends, SPEEDS.values()))


def test_brake_stops_sooner_than_stop(planner, frame):
    brake = planner.plan(frame, Action("hybrid_astar_optim", speed="brake")).facts
    stop = planner.plan(frame, Action("hybrid_astar_optim", speed="stop")).facts
    assert brake.end_speed < 0.1
    assert brake.end_xy[1] <= stop.end_xy[1]


@pytest.mark.parametrize("lane", [name for name in LANES if name != "keep"])
def test_lane_change_goes_to_the_requested_side(planner, frame, lane):
    plan = planner.plan(frame, Action("lattice", lane=lane))
    assert np.sign(-plan.trajectory[-1, 0]) == np.sign(LANES[lane])


def test_contradicting_turn_is_reported(planner, frame):
    facts = planner.plan(frame, Action("lattice", turn="hard_left")).facts
    assert (facts.turn_used, facts.turn_clamped) == ("light_left", True)


def test_plans_do_not_depend_on_earlier_previews(planner, frame):
    first = planner.plan(frame, Action("lattice", speed="slow")).trajectory
    planner.plan(frame, Action("lattice", speed="fast"))
    np.testing.assert_array_equal(planner.plan(frame, Action("lattice", speed="slow")).trajectory, first)
