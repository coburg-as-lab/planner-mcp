"""HUGSIM observation -> UniAD v2.0 test input.

Adapted from `tools/closeloop/dataparser.py` of UniAD_SIM (Apache License 2.0), which feeds UniAD v1. Changed so
that the input looks like the nuScenes data UniAD v2.0 was trained on:

- images are converted to BGR and padded to a multiple of 32;
- `l2g_r_mat` has the form of UniAD v2.0's dataset, which also uses it to shift the previous bird's-eye view;
- the yaw comes from the rotation matrix. HUGSIM reports Euler angles whose middle one, the yaw, is limited to
  +-90 degrees, so reading it directly is wrong once the car has turned further;
- the CAN bus vector holds acceleration, turning rate and speed where nuScenes has them.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import mmcv
import numpy as np
import torch
from scipy.spatial.transform import Rotation

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
"""Camera order UniAD expects."""

WIDTH, HEIGHT = 1600, 900
PADDING = 32
MEAN_BGR = np.array([103.530, 116.280, 123.675])
STD_BGR = np.array([1.0, 1.0, 1.0])
GRAVITY = 9.8

# HUGSIM's world: x right, y down, z forward. Here: x forward, y left, z up.
WORLD_AXES = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
# The lidar as mounted on the nuScenes car: x right, y forward.
LIDAR_TO_EGO = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float64)


def heading(info: dict[str, Any]) -> float:
    """Return the car's yaw in radians, counter-clockwise, from its full rotation."""
    rotation = Rotation.from_euler("XYZ", info["ego_rot"]).as_matrix()
    return -float(np.arctan2(rotation[0, 2], rotation[2, 2]))


def wrap(angle: float) -> float:
    """Return the angle in [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def intrinsic_matrix(camera: dict[str, Any], scale: float = 1.0) -> np.ndarray:
    """Return a camera's 4 x 4 intrinsic matrix for images scaled by `scale`."""
    matrix = np.eye(4)
    matrix[0, 0] = camera["W"] / (2 * math.tan(camera["fovx"] / 2)) * scale
    matrix[1, 1] = camera["H"] / (2 * math.tan(camera["fovy"] / 2)) * scale
    matrix[0, 2] = camera["cx"] * scale
    matrix[1, 2] = camera["cy"] * scale
    return matrix


class ObservationParser:
    """Builds UniAD's inputs for the consecutive observations of one drive.

    It remembers the previous step, from which the acceleration and the turning rate are computed.
    """

    def __init__(self) -> None:
        self._previous: tuple[float, float, float] | None = None  # time, yaw, speed

    def _can_bus(self, info: dict[str, Any], position: np.ndarray, yaw: float) -> np.ndarray:
        """Return the 18 CAN bus values in nuScenes' order."""
        time, turn, speed = float(info["timestamp"]), heading(info), float(info["ego_velo"])
        yaw_rate = acceleration = 0.0
        if self._previous is not None and time > self._previous[0]:
            duration = time - self._previous[0]
            yaw_rate = wrap(turn - self._previous[1]) / duration
            acceleration = (speed - self._previous[2]) / duration
        self._previous = (time, turn, speed)
        positive_yaw = yaw + 2 * np.pi if yaw < 0 else yaw
        can_bus = np.zeros(18)
        can_bus[:3] = position
        can_bus[3:7] = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]  # w, x, y, z
        can_bus[7:10] = acceleration, speed * yaw_rate, GRAVITY
        can_bus[12] = yaw_rate
        can_bus[13] = speed
        can_bus[16:] = positive_yaw, positive_yaw / np.pi * 180
        return can_bus

    def parse(self, observation: dict[str, Any], info: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Return the model's keyword arguments and the RGB camera images by name."""
        from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes

        position = WORLD_AXES @ np.asarray(info["ego_pos"], dtype=np.float64)
        position[2] = 0.0
        yaw = wrap(heading(info))
        ego_to_global = Rotation.from_euler("z", yaw).as_matrix()
        lidar_to_global = (LIDAR_TO_EGO.T @ ego_to_global.T).astype(np.float32)  # row-vector form

        images, inputs, shapes, projections, intrinsics = {}, [], [], [], []
        for name in CAMERAS:
            image = images[name] = cv2.resize(observation["rgb"][name], (WIDTH, HEIGHT))
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR).astype(np.float32)
            padded = mmcv.impad_to_multiple(mmcv.imnormalize(bgr, MEAN_BGR, STD_BGR, False), PADDING, pad_val=0)
            shapes.append(padded.shape)
            inputs.append(torch.from_numpy(padded).permute(2, 0, 1))
            camera = info["cam_params"][name]
            # HUGSIM renders at half the resolution its scenes were trained with
            projections.append(intrinsic_matrix(camera["intrinsic"], scale=2) @ camera["l2c"])
            intrinsics.append(intrinsic_matrix(camera["intrinsic"]))
        meta = {
            "scene_token": "hugsim",  # one scene per process
            "sample_idx": "hugsim",
            "pts_filename": "hugsim.bin",
            "can_bus": self._can_bus(info, position, yaw),
            "l2g_r_mat": lidar_to_global,
            "lidar2img": projections,
            "intrinsics": intrinsics,
            "img_shape": shapes,
            "ori_shape": [(HEIGHT, WIDTH, 3)] * len(CAMERAS),
            "pad_shape": shapes,
            "box_type_3d": LiDARInstance3DBoxes,
        }
        data = {
            "img": [torch.stack(inputs)[None].cuda()],
            "img_metas": [[meta]],
            "l2g_t": torch.from_numpy(position.astype(np.float32))[None].cuda(),
            "l2g_r_mat": torch.from_numpy(lidar_to_global)[None].cuda(),
            "timestamp": [torch.tensor([float(info["timestamp"])], dtype=torch.float64).cuda()],
            "command": [torch.tensor([int(info["command"])]).cuda()],  # 0 right, 1 left, 2 straight
        }
        return data, images
