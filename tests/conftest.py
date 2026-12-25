import sys

import numpy as np
import pytest

if sys.version_info < (3, 10):
    collect_ignore = ["test_server.py"]  # the MCP SDK needs Python 3.10


@pytest.fixture
def frame():
    """Straight road, a car parked 35 m ahead and an oncoming car in the other lane."""
    from planner_mcp.demo import DemoWorld

    return DemoWorld().frame()


@pytest.fixture
def cameras():
    from planner_mcp.render import CameraImages

    front, left, right = (np.full((90, 160, 3), value, np.uint8) for value in (40, 120, 200))
    return CameraImages(front=front, front_left=left, front_right=right)
