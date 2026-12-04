"""Segmentation metrics and losses.

* Dice and 95th-percentile Hausdorff distance (HD95, in mm) per structure, computed on 3-D volumes
  at native resolution, as in the ACDC challenge.
* A Dice + cross-entropy training loss.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn

STRUCTURES = {1: "RV", 2: "MYO", 3: "LV"}


class DiceCELoss(nn.Module):
    """Soft multi-class Dice (foreground classes) + pixel-wise cross-entropy."""

    def __init__(self, dice_weight: float = 1.0, ce_weight: float = 1.0, smooth: float = 1e-5) -> None:
        super().__init__()
        self.dice_weight, self.ce_weight, self.smooth = dice_weight, ce_weight, smooth

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = logits.softmax(1)
        onehot = F.one_hot(labels, logits.size(1)).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)  # batch-level Dice: stable on slices where a structure is absent
        inter = (probs * onehot).sum(dims)
        dice = (2 * inter + self.smooth) / (probs.sum(dims) + onehot.sum(dims) + self.smooth)
        return self.dice_weight * (1 - dice[1:].mean()) + self.ce_weight * F.cross_entropy(logits, labels)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    denom = p.sum() + g.sum()
    return 1.0 if denom == 0 else float(2 * (p & g).sum() / denom)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, ...]) -> float:
    """95th-percentile symmetric surface distance in mm (nan if one of the masks is empty)."""
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() or not g.any():
        return float("nan")
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    distances = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(distances, 95))


def volume_scores(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, ...]) -> dict[str, float]:
    """Dice and HD95 for RV, MYO and LV on one 3-D label volume."""
    out = {}
    for label, name in STRUCTURES.items():
        out[f"dice_{name}"] = dice(pred == label, gt == label)
        out[f"hd95_{name}"] = hd95(pred == label, gt == label, spacing)
    return out


@torch.no_grad()
def batch_dice(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-structure Dice [3] from hard predictions over a batch of 2-D slices (for monitoring)."""
    pred = logits.argmax(1)
    scores = []
    for c in STRUCTURES:
        p, g = pred == c, labels == c
        denom = p.sum() + g.sum()
        scores.append(torch.where(denom > 0, 2 * (p & g).sum() / denom.clamp(min=1), torch.ones((), device=p.device)))
    return torch.stack(scores).float()
