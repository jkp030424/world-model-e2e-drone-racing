"""Multi-scale Dice + BCE loss and segmentation metrics."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def downscale_gt(y: torch.Tensor, size: tuple[int, int], mode: str = "max") -> torch.Tensor:
    """Resize the GT mask to (H, W) for a coarser supervision level.

    'max' (default) uses adaptive max pooling. Area averaging would make the
    15 cm border fade to near-zero at 1/16 scale and the coarse heads would get
    almost no signal, so max pooling is the default; it keeps the border present
    at the cost of thickening it relatively.
    """
    if y.shape[-2:] == tuple(size):
        return y
    if mode == "max":
        return F.adaptive_max_pool2d(y, size)
    if mode == "area":
        return F.adaptive_avg_pool2d(y, size)
    raise ValueError(f"unknown downscale mode {mode}")


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice on sigmoid probabilities, averaged over the batch."""
    p = torch.sigmoid(logits)
    p = p.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    denom = p.sum(1) + t.sum(1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def bce_loss(logits: torch.Tensor, target: torch.Tensor,
             pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


class MultiScaleDiceBCE(torch.nn.Module):
    """Sum of (Dice + BCE) over all 5 heads, each against the GT at its own scale.

    All heads are weighted equally (`weights=None`); the full-resolution head is
    the one used at inference time.
    """

    def __init__(self, weights: list[float] | None = None, bce_weight: float = 1.0,
                 dice_weight: float = 1.0, downscale: str = "max",
                 pos_weight: float | None = None):
        super().__init__()
        self.weights = weights
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.downscale = downscale
        self.pos_weight = pos_weight

    def forward(self, logits_list: list[torch.Tensor], target: torch.Tensor
                ) -> tuple[torch.Tensor, dict[str, float]]:
        n = len(logits_list)
        w = self.weights if self.weights is not None else [1.0] * n
        pw = (torch.tensor(self.pos_weight, device=target.device, dtype=target.dtype)
              if self.pos_weight else None)
        total = target.new_zeros(())
        parts: dict[str, float] = {}
        for i, logits in enumerate(logits_list):
            t = downscale_gt(target, logits.shape[-2:], self.downscale)
            d = dice_loss(logits, t)
            b = bce_loss(logits, t, pw)
            li = self.dice_weight * d + self.bce_weight * b
            total = total + w[i] * li
            parts[f"dice{i}"] = float(d.detach())
            parts[f"bce{i}"] = float(b.detach())
        total = total / sum(w)
        parts["loss"] = float(total.detach())
        return total, parts


@torch.no_grad()
def iou_dice(prob: torch.Tensor, target: torch.Tensor, threshold: float = 0.5,
             eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample IoU and Dice on binarised masks. Returns (N,), (N,) tensors.

    Frames with no GT border AND no prediction score 1.0 (a correct empty
    prediction), which keeps empty frames from dragging the mean to 0.
    """
    p = (prob > threshold).flatten(1).float()
    t = (target > threshold).flatten(1).float()
    inter = (p * t).sum(1)
    union = p.sum(1) + t.sum(1) - inter
    both_empty = (p.sum(1) + t.sum(1)) == 0
    iou = torch.where(both_empty, torch.ones_like(inter), inter / (union + eps))
    dice = torch.where(both_empty, torch.ones_like(inter),
                       2 * inter / (p.sum(1) + t.sum(1) + eps))
    return iou, dice
