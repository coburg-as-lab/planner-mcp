import asyncio
import json
import sys

import numpy as np
import pytest

from planner_mcp.open_space import Obstacle, plan_path

PLANNERS = ("hybrid_astar", "rrt_star")


@pytest.mark.parametrize("planner", PLANNERS)
def test_free_path_ends_at_the_goal(planner):
    path = plan_path((0, 0), (10, 2), planner)
    assert path.reached
    assert path.min_gap is None
    assert len(path.points) == 11
    assert path.points[0] == (0, 0)
    assert path.points[-1] == (10, 2)
    assert path.length == pytest.approx(np.hypot(10, 2), rel=0.05)


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("goal", [(40, 0), (0, 40), (-28, -28)])
def test_drives_around_an_obstacle_in_any_direction(planner, goal):
    middle = np.array(goal) / 2
    path = plan_path((0, 0), goal, planner, [Obstacle(*middle, 1.5)], steps=40)
    assert path.reached
    assert path.min_gap > 0
    distances = np.linalg.norm(np.array(path.points) - middle, axis=1)
    assert distances.min() > 1.5 + 0.9, "the car's half width must fit"


def test_the_start_is_only_an_offset():
    near = plan_path((0, 0), (30, 10), obstacles=[Obstacle(15, 5)])
    far = plan_path((100, -50), (130, -40), obstacles=[Obstacle(115, -45)])
    assert np.array(far.points) - (100, -50) == pytest.approx(np.array(near.points), abs=0.02)


def test_a_blocked_path_is_reported():
    ring = [Obstacle(20 + 8 * np.cos(a), 8 * np.sin(a), 2.0) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    path = plan_path((0, 0), (20, 0), "rrt_star", ring)
    assert not path.reached or path.min_gap < 0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"goal": (2, 0)}, "2.0 m away"),
        ({"goal": (80, 0)}, "80.0 m away"),
        ({"goal": (20, 0), "planner": "teleport"}, "not one of"),
        ({"goal": (20, 0), "steps": 0}, "steps"),
    ],
)
def test_bad_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        plan_path((0, 0), **arguments)


def test_server_on_stdio():
    mcp = pytest.importorskip("mcp")

    async def check():
        server = mcp.StdioServerParameters(command=sys.executable, args=["-m", "planner_mcp", "plan"])
        async with mcp.Client(server) as client:
            assert [tool.name for tool in (await client.list_tools()).tools] == ["plan_path"]
            obstacle = {"x": 20, "y": 0, "radius": 1.5}
            result = await client.call_tool("plan_path", {"start": [0, 0], "goal": [40, 0], "obstacles": [obstacle]})
            assert not result.is_error, result.content
            path = json.loads(result.content[0].text)
            assert path["reached"]
            assert path["min_gap"] > 0
            wrong = await client.call_tool("plan_path", {"start": [0, 0], "goal": [1, 0]})
            assert wrong.is_error
            assert "away" in wrong.content[0].text

    asyncio.run(check())
