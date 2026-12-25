"""Build UniAD v2.0 for the simulator from an unchanged checkout."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

CONFIG = Path("projects/configs/stage2_e2e/base_e2e.py")
OVERRIDES = {
    "model.seg_head.type": "PansegformerHeadSim",
    "model.occ_head.type": "OccHeadSim",
    # UniAD v2.0's own vehicle classes; UniAD_SIM passes all ten classes to the occupancy head
    "model.motion_head.vehicle_id_list": [0, 1, 2, 3, 4, 6, 7],
    "model.pts_bbox_head.transformer.use_can_bus": True,
}
SEED = 0


def load_config(repo: Path) -> Any:
    """Return UniAD's stage-2 configuration with the settings for the simulator."""
    from mmcv import Config

    config = Config.fromfile(str(repo / CONFIG))
    config.merge_from_dict(OVERRIDES)
    config.model.pretrained = None
    config.model.train_cfg = None
    return config


def build_uniad(repo: Path, checkpoint: Path) -> Any:
    """Return UniAD on the GPU in evaluation mode.

    UniAD's configuration has paths relative to its repository, so this changes the working directory to it.
    """
    repo, checkpoint = repo.resolve(), checkpoint.resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from mmcv.runner import load_checkpoint
    from mmdet.apis import set_random_seed

    config = load_config(repo)
    importlib.import_module("projects.mmdet3d_plugin")
    importlib.import_module(f"{__package__}.heads")  # registers the two heads
    from mmdet3d.models import build_model

    set_random_seed(SEED, deterministic=False)
    model = build_model(config.model, test_cfg=config.get("test_cfg"))
    loaded = load_checkpoint(model, str(checkpoint), map_location="cpu")
    if "CLASSES" in loaded.get("meta", {}):
        model.CLASSES = loaded["meta"]["CLASSES"]
    return model.cuda().eval()
