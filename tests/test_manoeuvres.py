from dataclasses import replace

import numpy as np
import pytest

from planner_mcp.brake import DECELERATION, brake_trajectory
from planner_mcp.lane import LaneKeeper, shifted_path, travelled_distance
from planner_mcp.motion import motion_gaps, object_velocities, outlooks

STRAIGHT_PATH = np.stack([np.zeros(6), np.arange(1, 7) * 5.0], 1)
ROAD = np.array([[0.0, 0.0], [0.0, 60.0]])


@pytest.mark.parametrize("speed", [0.0, 3.0, 7.0, 10.0])
def test_brake_distance(speed):
    plan = brake_trajectory(STRAIGHT_PATH, speed)
    t = min(3.0, speed / DECELERATION)
    expected = speed * t - 0.5 * DECELERATION * t**2
    assert plan[-1, 1] == pytest.approx(expected, abs=0.05)
    assert np.all(np.diff(plan[:, 1]) > 0), "every waypoint needs a defined heading"


def test_brake_keeps_the_path():
    curve = np.stack([-(np.arange(1, 7) ** 2) * 0.2, np.arange(1, 7) * 4.0], 1)
    plan = brake_trajectory(curve, 8.0)
    dense = np.linspace(0, 1, 50)[:, None]
    points = np.vstack([a + dense * (b - a) for a, b in zip(np.vstack([[[0, 0]], curve])[:-1], curve)])
    assert np.linalg.norm(plan[:, None] - points[None], axis=-1).min(1).max() < 0.1


def test_brake_beyond_a_short_path_goes_on_straight():
    plan = brake_trajectory(STRAIGHT_PATH * 0.1, 10.0)
    assert plan[-1, 1] == pytest.approx(10.0 * 3 - 0.5 * 3.0 * 9, abs=0.05)


@pytest.mark.parametrize("shift", [2.0, -3.5])
def test_shifted_path_reaches_the_target(shift):
    path, length = shifted_path(ROAD, shift, 5.0)
    assert path[0] == pytest.approx([0, 0], abs=1e-6)
    assert path[int(length / 0.25) + 2, 0] == pytest.approx(-shift, abs=0.05)  # x points right, shift left


def test_travelled_distance_reaches_the_target_speed():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    assert travelled_distance(3.0, 5.0, t) == pytest.approx([0, 4, 9, 14])


def test_lane_change_state(frame):
    keeper = LaneKeeper()
    slow = replace(frame, ego_speed=5.0)
    keeper.step(slow)
    _, continued = keeper.trajectory(slow, "half_left", None, lambda: ROAD, commit=False)
    assert not continued
    assert keeper.lane == "keep", "a preview must not start a change"
    keeper.trajectory(slow, "half_left", None, lambda: ROAD, commit=True)
    _, continued = keeper.trajectory(slow, "half_left", None, lambda: ROAD, commit=True)
    assert continued
    assert not keeper.finished("half_left")
    for _ in range(80):  # the car drives straight on: finished at the latest 25 m after the step
        keeper.step(slow)
    assert keeper.finished("half_left")
    keeper.commit_keep()
    assert not keeper.finished("half_left")


def test_motion_warning_sees_an_oncoming_car_that_the_forecast_misses(frame):
    agents = frame.agents
    oncoming = replace(
        agents,
        xy=np.array([[0.0, 32.0], [-20.0, 75.0]]),  # reaches a standing car after 3 s
        vel=np.array([[0.0, -8.0], [0.0, 0.0]]),
        forecasts=np.tile(np.array([[30.0, 30.0]]), (2, 1, 12, 1)),
    )
    frame = replace(frame, agents=oncoming)
    velocity = object_velocities(frame)
    standing, driving = np.zeros((6, 2)), STRAIGHT_PATH * 0.8
    gaps = motion_gaps(frame, velocity, [standing, driving])
    assert gaps[0].gap is None or gaps[0].gap > 0
    assert gaps[1].gap < 0
    later = outlooks(frame, velocity, [standing])[0]
    assert later.standing
    assert 3.0 < later.overlap_time < 4.0


def test_slow_objects_count_as_standing(frame):
    frame = replace(frame, agents=replace(frame.agents, vel=np.array([[0.3, 0.3], [0.0, -60.0]])))
    assert object_velocities(frame).tolist() == [[0.0, 0.0], [0.0, -25.0]]
