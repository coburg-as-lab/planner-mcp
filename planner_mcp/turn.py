"""Reference lines restricted to a turn bin.

The candidates and their scores are those of `cplan.refline.reference_line`; only the filter differs. A
candidate belongs to a bin by its heading change over the look-ahead. If no candidate of the bin fits the
drivable area, the best candidate overall is used and reported as `turn_honoured = False`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from cplan import refline as cplan_refline
from cplan.interface import LANE_GRID, MAP_GRID, PerceptionFrame
from scipy.ndimage import distance_transform_edt

from .actions import LIGHT_MAX_DEG, STRAIGHT_MAX_DEG, TURNS

Info = dict[str, Any]


def in_turn_bin(turn_deg: np.ndarray, turn: str) -> np.ndarray:
    """Return which heading changes (degrees, positive to the left) lie in a turn bin.

    Raises:
        ValueError: If `turn` is not a turn bin.
    """
    if turn not in TURNS:
        raise ValueError(f"turn {turn!r} is not one of {', '.join(TURNS)}")
    size = np.abs(turn_deg)
    if turn == "straight":
        return size < STRAIGHT_MAX_DEG
    kind, side = turn.split("_")
    low, high = (STRAIGHT_MAX_DEG, LIGHT_MAX_DEG) if kind == "light" else (LIGHT_MAX_DEG, 1e9)
    return (turn_deg > 0 if side == "left" else turn_deg < 0) & (size >= low) & (size < high)


def reference_line(frame: PerceptionFrame, turn: str) -> tuple[np.ndarray, Info]:
    """Return the best reference line (n, 2) for a turn bin, and details about the choice.

    Like cplan's own reference line this never fails: with poor map data it follows the current yaw rate.
    """
    params = cplan_refline.RefLineParams()
    info: Info = {"method": "mask", "turn_bin": turn}
    try:
        return _from_masks(frame, turn, params, info)
    except Exception as e:
        info.update(method="fallback", reason=f"error: {type(e).__name__}: {e}")
        return cplan_refline.yaw_rate_line(frame, params), info


def _from_masks(
    frame: PerceptionFrame, turn: str, p: cplan_refline.RefLineParams, info: Info
) -> tuple[np.ndarray, Info]:
    drivable = np.asarray(frame.drivable, bool)
    contour = np.asarray(frame.lanes[2], bool)
    near = np.linalg.norm(cplan_refline._cell_centres(), axis=-1) <= p.near_radius
    near_cells = int((drivable & near).sum())
    ego_on_road = bool(MAP_GRID.lookup(drivable, np.array([[0.0, 0.0], [0.0, 2.0]]), outside=False).any())
    if near_cells < p.min_drivable_cells or not ego_on_road:
        info.update(method="fallback", reason=f"poor mask near ego (cells {near_cells}, ego_on {ego_on_road})")
        return cplan_refline.yaw_rate_line(frame, p), info

    # candidate fan
    ego_curvature = cplan_refline._ego_curvature(frame, p)
    curvatures, meta = cplan_refline._fan(p, ego_curvature)
    xy, yaw = cplan_refline._integrate(curvatures, p.step)
    turn_deg = np.rad2deg(yaw[:, -1] - yaw[:, 0])

    # how far each candidate stays on the drivable area, over the width of a corridor
    normal = np.stack([-np.sin(yaw), np.cos(yaw)], -1)
    offsets = np.array([-p.corridor_half, 0.0, p.corridor_half])
    corridor = xy[:, :, None, :] + offsets[None, None, :, None] * normal[:, :, None, :]
    on_road = MAP_GRID.lookup(drivable, corridor, outside=False).all(-1)
    window = max(round(p.exit_window / p.step), 1)
    off = (~on_road).astype(int)
    count = np.concatenate([np.zeros((len(off), 1), int), np.cumsum(off, axis=1)], axis=1)
    left_road = (count[:, window:] - count[:, :-window]) >= window
    first_exit = np.where(left_road.any(1), left_road.argmax(1), xy.shape[1])
    valid_share = first_exit * p.step / p.lookahead

    # score: length on the road, distance to its edge, few lane borders, low curvature
    edge_distance = distance_transform_edt(drivable) * MAP_GRID.res
    edge = np.minimum(MAP_GRID.lookup(edge_distance, xy, outside=0.0), p.dt_cap) / p.dt_cap
    on_contour = LANE_GRID.lookup(contour, xy, outside=False).astype(float)
    valid = np.arange(xy.shape[1])[None] < np.maximum(first_exit, 1)[:, None]
    n_valid = valid.sum(1)
    score = (
        valid_share
        + p.w_dt * (edge * valid).sum(1) / n_valid
        - p.w_contour * (on_contour * valid).sum(1) / n_valid
        - p.w_kappa * np.abs(meta[:, 1])
    )

    in_bin = in_turn_bin(turn_deg, turn)
    honoured = bool(in_bin.any() and score[in_bin].max() >= p.min_cmd_score)
    best = int(np.flatnonzero(in_bin)[np.argmax(score[in_bin])]) if honoured else int(np.argmax(score))
    info.update(score=float(score[best]), turn_deg=float(turn_deg[best]), turn_honoured=honoured)
    if valid_share[best] < p.min_score:
        info.update(
            method="fallback",
            reason=f"best candidate leaves drivable after {first_exit[best] * p.step:.1f} m",
            turn_honoured=False,
        )
        return cplan_refline.yaw_rate_line(frame, p), info

    line = xy[best]
    if p.follow_road in ("near_edge", "centre"):
        line, _, _ = cplan_refline._follow_road(line, yaw[best], drivable, p, int(first_exit[best]))
    return cplan_refline._extend(line, p.total_length), info
