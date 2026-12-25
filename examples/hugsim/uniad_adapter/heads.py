"""UniAD v2.0 test heads that need no ground truth.

UniAD's map and occupancy heads compute evaluation scores inside `forward_test`, for which a simulator has no
labels. Both methods are copied from UniAD v2.0 (Apache License 2.0) without that part, as UniAD_SIM does for
UniAD v1. Everything the plan depends on is unchanged. Import this module only with UniAD on `sys.path`.
"""

from __future__ import annotations

from typing import Any

import torch
from mmdet.models.builder import HEADS
from projects.mmdet3d_plugin.uniad.dense_heads.occ_head import OccHead
from projects.mmdet3d_plugin.uniad.dense_heads.panseg_head import PansegformerHead


@HEADS.register_module()
class PansegformerHeadSim(PansegformerHead):
    """UniAD's map head without the scores against ground truth."""

    def forward_test(
        self,
        pts_feats: Any = None,
        gt_lane_labels: Any = None,
        gt_lane_masks: Any = None,
        img_metas: Any = None,
        rescale: bool = False,
    ) -> list[dict[str, Any]]:
        """Return the map of every sample."""
        prediction = self(pts_feats)
        keys = (
            "outputs_classes",
            "outputs_coords",
            "enc_outputs_class",
            "enc_outputs_coord",
            "args_tuple",
            "reference",
        )
        boxes = self.get_bboxes(*(prediction[key] for key in keys), img_metas, rescale=rescale)
        return [{"pts_bbox": box, "args_tuple": prediction["args_tuple"]} for box in boxes]


@HEADS.register_module()
class OccHeadSim(OccHead):
    """UniAD's occupancy head without ground truth."""

    def forward_test(
        self,
        bev_feat: torch.Tensor,
        outs_dict: dict[str, Any],
        no_query: bool = False,
        gt_segmentation: Any = None,
        gt_instance: Any = None,
        gt_img_is_valid: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Return the occupancy of the next steps; all zero if nothing is tracked."""
        steps = 1 + self.n_future
        if no_query:
            height, width = self.bev_size
            empty = torch.zeros((1, steps, height, width), dtype=torch.long, device=bev_feat.device)
            return {"seg_out": empty[:, :, None], "ins_seg_out": empty}
        queries = self.merge_queries(outs_dict, self.detach_query_pos)
        _, logits = self(bev_feat, ins_query=queries)
        probabilities = logits[:, :, :steps].sigmoid()
        if self.test_with_track_score:
            scores = outs_dict["track_scores"].to(probabilities)
            probabilities = probabilities * scores[:, :, None, None, None]
        occupied = (probabilities.max(1)[0] > self.test_seg_thresh).long().unsqueeze(2)
        return {"pred_ins_logits": logits, "pred_ins_sigmoid": probabilities, "seg_out": occupied}
