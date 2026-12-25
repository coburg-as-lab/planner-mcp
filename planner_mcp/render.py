"""Images for the agent: the cameras and a bird's-eye view of the perception."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import matplotlib
import numpy as np
from cplan.interface import EGO_LENGTH, EGO_WIDTH, MAP_GRID, VEHICLE_IDS, PerceptionFrame
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from .messages import ImageData

MIN_SCORE = 0.3  # detections below this score are not drawn
VIEW_X = (-25, 25)  # m
VIEW_Y = (-15, 40)  # m
ARROW_SECONDS = 3.0


@dataclass(frozen=True)
class CameraImages:
    """The three forward-facing camera images, RGB arrays (height, width, 3)."""

    front: np.ndarray
    front_left: np.ndarray
    front_right: np.ndarray


def camera_composite(cameras: CameraImages, width: int = 1024, quality: int = 88) -> ImageData:
    """Combine the cameras into one JPEG: front on top, front-left and front-right below."""
    height = round(width * 9 / 16)
    half, half_height = width // 2, round(width / 2 * 9 / 16)
    top = cv2.resize(cameras.front, (width, height))
    bottom = np.concatenate(
        [
            cv2.resize(cameras.front_left, (half, half_height)),
            cv2.resize(cameras.front_right, (width - half, half_height)),
        ],
        axis=1,
    )
    image = np.ascontiguousarray(np.concatenate([top, bottom], axis=0))
    for text, origin in (
        ("FRONT", (8, 28)),
        ("FRONT-LEFT", (8, height + 28)),
        ("FRONT-RIGHT", (half + 8, height + 28)),
    ):
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return ImageData(buffer.getvalue(), "jpeg")


def birds_eye_view(
    frame: PerceptionFrame,
    candidates: Sequence[tuple[str, np.ndarray]],
    velocity: np.ndarray | None = None,
    source: str = "Perception",
    width: int = 640,
) -> ImageData:
    """Draw the perception and labelled candidate plans.

    Args:
        frame: Current perception.
        candidates: Labels and waypoints (6, 2) of the plans to draw.
        velocity: Object velocities (n, 2), drawn as arrows of `ARROW_SECONDS` seconds.
        source: Name of the perception system for the title.
        width: Image width in pixels.

    Returns:
        A PNG image, x to the right and y (forward) up.
    """
    figure = Figure(figsize=(width / 100, width / 100 * 1.1), dpi=100)
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0.08, 0.06, 0.9, 0.9))
    extent = (-MAP_GRID.half, MAP_GRID.half, -MAP_GRID.half, MAP_GRID.half)
    drivable = np.asarray(frame.drivable, bool)
    ax.imshow(drivable, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=2.2, alpha=0.9)
    _draw_objects(ax, frame, velocity)
    ego = _box(np.zeros(2), EGO_LENGTH, EGO_WIDTH, np.pi / 2)
    ax.fill(ego[:, 0], ego[:, 1], color="tab:blue")
    colors = matplotlib.colormaps["tab10"](np.linspace(0, 1, 10))
    for k, (label, trajectory) in enumerate(candidates):
        points = np.vstack([[0.0, 0.0], np.asarray(trajectory, float)])
        color = colors[k % 10]
        ax.plot(points[:, 0], points[:, 1], color=color, lw=1.5, marker="o", ms=2.5)
        ax.annotate(
            label,
            points[-1],
            textcoords="offset points",
            xytext=(4, 2),
            fontsize=9,
            color=color,
            weight="bold",
        )
    ax.set_xlim(*VIEW_X)
    ax.set_ylim(*VIEW_Y)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m] (right)")
    ax.set_ylabel("y [m] (forward)")
    title = f"{source} (BEV): drivable grey, vehicles red, others orange, dashed = predicted 3 s; ego blue"
    if velocity is not None:
        title += f"\nblack arrow = measured motion x {ARROW_SECONDS:.0f} s"
    ax.set_title(title, fontsize=7 if velocity is None else 6.5, pad=6 if velocity is None else 2)
    ax.grid(alpha=0.3)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return ImageData(buffer.getvalue(), "png")


def _draw_objects(ax: matplotlib.axes.Axes, frame: PerceptionFrame, velocity: np.ndarray | None) -> None:
    agents = frame.agents
    for i in range(len(agents)):
        if agents.scores[i] < MIN_SCORE:
            continue
        color = "tab:red" if int(agents.labels[i]) in VEHICLE_IDS else "tab:orange"
        box = _box(agents.xy[i], agents.size[i, 0], agents.size[i, 1], agents.yaw[i])
        ax.plot(box[:, 0], box[:, 1], color=color, lw=1.2)
        if agents.forecasts.shape[0] > i and agents.mode_probs.shape[0] > i:
            mode = int(np.argmax(agents.mode_probs[i]))
            path = np.vstack([agents.xy[i], agents.forecasts[i, mode, :6]])
            ax.plot(path[:, 0], path[:, 1], color=color, lw=0.8, ls="--")
        if velocity is not None and np.hypot(*velocity[i]) > 0:
            ax.annotate(
                "",
                agents.xy[i] + ARROW_SECONDS * velocity[i],
                agents.xy[i],
                annotation_clip=True,
                arrowprops={"arrowstyle": "->", "color": "k", "lw": 1.3},
            )


def _box(centre: np.ndarray, length: float, width: float, yaw: float) -> np.ndarray:
    """Closed outline (5, 2) of a box whose length points along `yaw`."""
    a, b = length / 2, width / 2
    corners = np.array([[a, b], [a, -b], [-a, -b], [-a, b], [a, b]])
    c, s = np.cos(yaw), np.sin(yaw)
    return corners @ np.array([[c, s], [-s, c]]) + centre
