"""Give UniAD the 0.5 s time step it was trained with.

UniAD carries a history from call to call: the previous bird's-eye view, the tracked objects and the last pose.
It was trained on nuScenes key frames, 0.5 s apart, but HUGSIM asks for a plan every 0.25 s. `HistoryChains`
keeps two histories and uses them in turn, so that each one advances by 0.5 s.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

STATE = ("prev_frame_info", "test_track_instances", "timestamp", "scene_token", "prev_bev", "l2g_t", "l2g_r_mat")
"""Attributes in which UniAD keeps its history."""


class HistoryChains:
    """Calls UniAD with one of several saved histories, in turn.

    Args:
        model: UniAD.
        count: Number of histories.
    """

    def __init__(self, model: Any, count: int = 2) -> None:
        self._model = model
        self._histories: list[dict[str, Any]] = [{}] * count
        self._step = 0

    def __call__(self, **inputs: Any) -> Any:
        """Run UniAD on the next observation."""
        chain = self._step % len(self._histories)
        if self._step == 0:
            self._start_at(inputs["img_metas"][0][0]["can_bus"])
        else:
            # a history used for the first time continues from the previous step
            history = self._histories[chain] or self._histories[chain - 1]
            for name, value in copy.deepcopy(history).items():  # UniAD changes its state in place
                setattr(self._model, name, value)
        result = self._model(**inputs)
        self._histories[chain] = {name: getattr(self._model, name) for name in STATE}
        self._step += 1
        return result

    def _start_at(self, can_bus: np.ndarray) -> None:
        """Set the previous pose to the first one: UniAD would take the absolute pose as the first movement."""
        self._model.prev_frame_info["prev_pos"] = can_bus[:3].copy()
        self._model.prev_frame_info["prev_angle"] = float(can_bus[-1])
