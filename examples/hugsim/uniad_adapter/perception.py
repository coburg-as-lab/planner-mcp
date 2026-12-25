"""UniAD outputs -> cplan's `PerceptionFrame`.

The frame is UniAD's lidar frame, x right and y forward. HUGSIM reads plans in the same frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from cplan.interface import Agents, PerceptionFrame

from .history import HistoryChains
from .model import build_uniad
from .observation import ObservationParser


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Return a tensor as a float32 array."""
    return tensor.detach().float().cpu().numpy()


def softmax(scores: np.ndarray) -> np.ndarray:
    """Return the softmax over the last axis."""
    exponentials = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


class HeadOutputs:
    """Keeps outputs of UniAD's heads that its result does not contain.

    Args:
        model: UniAD. Three methods of this instance are wrapped; their results do not change.
    """

    def __init__(self, model: Any) -> None:
        self.map: dict[str, Any] = {}
        self.occupancy: dict[str, torch.Tensor] = {}
        self.raw_plan: np.ndarray | None = None

        def keep_map(output: Any) -> None:
            self.map = output[0]["pts_bbox"]

        def keep_occupancy(output: Any) -> None:
            self.occupancy = dict(output)

        self._wrap(model.seg_head, "forward_test", keep_map)
        self._wrap(model.occ_head, "forward_test", keep_occupancy)
        optimize = model.planning_head.collision_optimization

        def keep_raw_plan(plan: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
            self.raw_plan = plan[0, :, :2].detach().cpu().numpy().copy()
            return optimize(plan, occupancy)

        model.planning_head.collision_optimization = keep_raw_plan

    @staticmethod
    def _wrap(head: Any, name: str, keep: Callable[[Any], None]) -> None:
        original = getattr(head, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            output = original(*args, **kwargs)
            keep(output)
            return output

        setattr(head, name, wrapped)


def perception_frame(
    result: dict[str, Any], heads: HeadOutputs, can_bus: np.ndarray, command: int, scene: str, step: int, chains: int
) -> PerceptionFrame:
    """Convert one UniAD result.

    Args:
        result: UniAD's result for one observation.
        heads: Head outputs of the same call.
        can_bus: CAN bus values before the call; UniAD overwrites the pose with the movement.
        command: 0 right, 1 left, 2 straight.
        scene: Name of the drive.
        step: Simulator step.
        chains: Number of planner instances used in turn; each one counts its own frames.
    """
    boxes = to_numpy(result["boxes_3d"].tensor)
    forecasts = to_numpy(result["traj"])[..., :2]  # objects, then the car itself; offsets from the box centre
    scores = to_numpy(result["traj_scores"]).astype(np.float64)
    count = len(boxes)
    centres = boxes[:, :2]
    plan = result["planning"]["result_planning"]["sdc_traj"][0, :, :2].detach().cpu().numpy()
    raw_plan = plan if heads.raw_plan is None else heads.raw_plan
    return PerceptionFrame(
        token=f"hugsim/{scene}/{step:04d}",
        scene=scene,
        index=step // chains,
        command=command,
        ego_speed=float(can_bus[13]),
        ego_accel=float(can_bus[7]),
        ego_yaw_rate=float(can_bus[12]),
        agents=Agents(
            xy=centres.astype(np.float64),
            size=boxes[:, 3:5].astype(np.float64),
            yaw=boxes[:, 6].astype(np.float64),
            vel=boxes[:, 7:9].astype(np.float64),
            labels=result["labels_3d"].cpu().numpy().astype(int),
            scores=to_numpy(result["track_scores"]).astype(np.float64),
            forecasts=(forecasts[:count] + centres[:, None, None]).astype(np.float64),
            mode_probs=softmax(scores[:count]),
        ),
        occupancy=heads.occupancy["seg_out"][0, :, 0].bool().cpu().numpy(),
        drivable=heads.map["drivable"].bool().cpu().numpy(),
        lanes=heads.map["lane"].bool().cpu().numpy(),
        uniad_plan=plan.astype(np.float64),
        uniad_plan_pre_optim=raw_plan.astype(np.float64),
        extra={
            "ego_forecast": forecasts[count].astype(np.float64),
            "ego_forecast_probs": softmax(scores[count]),
            "first_frame": step == 0,
        },
    )


class UniadPerception:
    """Perceives the consecutive observations of one HUGSIM drive.

    Args:
        repo: UniAD checkout.
        checkpoint: Weights of UniAD's stage-2 model.
        scene: Name of the drive.
        chains: Number of histories; the planners should use as many instances.
    """

    def __init__(self, repo: Path, checkpoint: Path, scene: str, chains: int = 2) -> None:
        model = build_uniad(repo, checkpoint)
        self._heads = HeadOutputs(model)
        self._model = HistoryChains(model, chains)
        self._parser = ObservationParser()
        self._scene = scene
        self._chains = chains
        self._step = 0

    def perceive(
        self, observation: dict[str, Any], info: dict[str, Any]
    ) -> tuple[PerceptionFrame, dict[str, np.ndarray]]:
        """Return the perception frame and the RGB camera images by name."""
        inputs, images = self._parser.parse(observation, info)
        can_bus = inputs["img_metas"][0][0]["can_bus"].copy()
        self._heads.raw_plan = None
        with torch.no_grad():
            result = self._model(return_loss=False, rescale=True, **inputs)[0]
        command = int(info["command"])
        frame = perception_frame(result, self._heads, can_bus, command, self._scene, self._step, self._chains)
        self._step += 1
        return frame, images
