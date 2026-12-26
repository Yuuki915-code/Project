# -*- coding: utf-8 -*-
"""Boundary loss for BALSNet segmentation.

Implements a boundary-distance supervision term following the boundary-loss
formulation of Kervadec et al. (MIDL 2019 / Medical Image Analysis 2021), with
two adaptations for multi-class infrared component segmentation:

    dist(q) = edt(background) * background
              - (edt(foreground) - 1) * foreground      # negative inside, positive outside
    L_b     = mean(prob(q) * dist(q))

Adaptations
-----------
1. Scale-normalized distance: divide distance by sqrt(area) / 2 and clip to a
   [-2, 2] pixel boundary band, so small and large components receive comparable
   boundary supervision.
2. Per-instance normalization: normalize each instance by its mean(|dist|)
   before averaging, preventing large objects from dominating the loss.

Distance maps are computed for a batch before being moved to the GPU, and OpenCV
distanceTransform is used when available.
"""
import os

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from ultralytics.utils.loss import v8SegmentationLoss

LAM = float(os.environ.get("BL_LAM", "0.5"))
BAND = float(os.environ.get("BL_BAND", "2.0"))


def boundary_dist(mask: np.ndarray) -> np.ndarray:
    """Per-instance distance map with scale normalization and band clipping."""
    pos = mask.astype(bool)
    if not pos.any():
        return np.zeros(mask.shape, dtype=np.float32)
    if cv2 is not None:
        u = pos.astype(np.uint8)
        d_out = cv2.distanceTransform(1 - u, cv2.DIST_L2, 5).astype(np.float32)
        d_in = cv2.distanceTransform(u, cv2.DIST_L2, 5).astype(np.float32) - 1.0
    else:
        d_out = distance_transform_edt(~pos).astype(np.float32)
        d_in = distance_transform_edt(pos).astype(np.float32) - 1.0
    dm = d_out * (~pos) - d_in * pos
    s = max(float(np.sqrt(pos.sum())) / 2.0, 1.0)
    return np.clip(dm / s, -BAND, BAND).astype(np.float32)


class BLsegLoss(v8SegmentationLoss):
    """Adds a boundary-loss term to the mask branch without changing inference."""

    def __init__(self, model):
        super().__init__(model)
        self.lam = float(os.environ.get("BL_LAM", LAM))
        self.last_bnd = 0.0
        self.call_cnt = 0
        self.none_cnt = 0

    def calculate_segmentation_loss(self, fg_mask, masks, target_gt_idx, target_bboxes,
                                    batch_idx, proto, pred_masks, imgsz, overlap):
        base = super().calculate_segmentation_loss(
            fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, overlap
        )
        self.call_cnt += 1
        bnd = self.boundary_term(fg_mask, masks, target_gt_idx, pred_masks, proto, overlap)
        if bnd is None:
            self.none_cnt += 1
            return base
        if float(bnd) > 0.05:
            self.last_bnd = float(bnd)
        return base + self.lam * bnd

    def boundary_term(self, fg_mask, masks, target_gt_idx, pred_masks, proto, overlap):
        device, dtype = pred_masks.device, torch.float32
        bs = masks.shape[0]
        keys, dms = [], []
        for i in range(bs):
            if not bool(fg_mask[i].any()):
                continue
            idx_i = target_gt_idx[i][fg_mask[i]]
            ids = masks[i].detach().cpu().numpy().astype(np.int32)
            for g in torch.unique(idx_i).tolist():
                g = int(g)
                binm = ids == (g + 1) if overlap else None
                if binm is None or binm.sum() < 4:
                    continue
                dms.append(boundary_dist(binm))
                keys.append((i, g))
        if not dms:
            return None
        dm_all = torch.from_numpy(np.stack(dms)).to(device, dtype)
        lut = {k: n for n, k in enumerate(keys)}

        total, count = 0.0, 0
        for i in range(bs):
            if not bool(fg_mask[i].any()):
                continue
            idx_i = target_gt_idx[i][fg_mask[i]]
            pred = None
            for g in torch.unique(idx_i).tolist():
                g = int(g)
                if (i, g) not in lut:
                    continue
                if pred is None:
                    pred = torch.einsum("in,nhw->ihw", pred_masks[i][fg_mask[i]], proto[i]).sigmoid()
                sel = idx_i == g
                dm = dm_all[lut[(i, g)]]
                denom = dm.abs().mean() + 1e-6
                total = total + ((pred[sel] * dm).mean(dim=(1, 2)) / denom).mean()
                count += 1
        return total / count if count else None


def patch():
    """Replace both imported references to v8SegmentationLoss with BLsegLoss."""
    import ultralytics.nn.tasks as tasks
    import ultralytics.utils.loss as uloss
    tasks.v8SegmentationLoss = BLsegLoss
    uloss.v8SegmentationLoss = BLsegLoss