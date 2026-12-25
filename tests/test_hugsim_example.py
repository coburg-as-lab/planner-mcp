"""Parts of the HUGSIM example that need neither HUGSIM nor UniAD."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "hugsim"))
import run_closed_loop
from uniad_adapter.history import STATE, HistoryChains


class FakeUniad:
    """Changes its state in place, as UniAD does, and returns the time since its previous call."""

    def __init__(self):
        self.prev_frame_info = {"prev_pos": 0, "prev_angle": 0}
        for name in STATE[1:]:
            setattr(self, name, None)

    def __call__(self, img_metas, timestamp):
        can_bus = img_metas[0][0]["can_bus"]
        moved = can_bus[0] - self.prev_frame_info["prev_pos"][0]
        self.prev_frame_info["prev_pos"] = can_bus[:3].copy()
        age = None if self.timestamp is None else timestamp - self.timestamp
        self.timestamp = timestamp
        return age, moved


def test_histories_are_half_a_second_old():
    model = HistoryChains(FakeUniad(), count=2)
    results = []
    for k in range(6):
        can_bus = np.zeros(18)
        can_bus[0] = 100 + k  # 1 m per step
        results.append(model(img_metas=[[{"can_bus": can_bus}]], timestamp=0.25 * k))
    ages, moved = zip(*results)
    assert ages == (None, 0.25, 0.5, 0.5, 0.5, 0.5)
    assert moved == (0, 1, 2, 2, 2, 2)  # the first pose is not a movement of 100 m


def test_last_command_is_repeated():
    fixed = run_closed_loop.pad_commands(lambda poses, commands: (poses, commands))
    assert fixed([1, 2, 3], [2, 0]) == ([1, 2, 3], [2, 0, 0])
    assert fixed([1, 2], [2, 0]) == ([1, 2], [2, 0])


@pytest.mark.parametrize("angle", [-0.6, 0.0, 0.3])
def test_heading_follows_the_plan(monkeypatch, angle):
    received = []
    sim_utils = ModuleType("sim.utils.sim_utils")
    sim_utils.plan2control = lambda states, current: received.append(states) or (0.0, 0.0)
    utils = SimpleNamespace(sim_utils=sim_utils)
    for name, module in (
        ("sim", SimpleNamespace(utils=utils)),
        ("sim.utils", utils),
        ("sim.utils.sim_utils", sim_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    distances = np.arange(1, 7)
    plan = np.stack([np.sin(angle) * distances, np.cos(angle) * distances], axis=1)  # right, forward
    run_closed_loop.traj2control(plan, {"ego_velo": 5.0, "ego_steer": 0.0})
    np.testing.assert_allclose(received[0][1:, 2], angle)
    np.testing.assert_allclose(received[0][1:, 0], np.cos(angle) * distances)
