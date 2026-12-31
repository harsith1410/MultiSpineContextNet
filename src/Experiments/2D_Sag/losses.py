"""Losses for the sagittal 2D pipeline.

This is losses.py unchanged except for this header, because every function in
it is dimension-agnostic and already works on 2D tensors:

  * per_class_dice indexes probs[:, c] and compares against (target == c), both
    of which broadcast over (B, C, H, W) exactly as over (B, C, D, H, W).
  * downsample_target calls F.interpolate with an explicit size, which takes a
    2-tuple as happily as a 3-tuple.
  * foreground_dice and hard_dice_stats do the same.

It is duplicated rather than imported so this folder stays isolated from the 3D
pipeline. If you change one, change both.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 29


# ---------------- Dice ----------------
def per_class_dice(logits, target, num_classes=NUM_CLASSES, eps=1.0, soft=True):

    if soft:
        probs = F.softmax(logits, dim=1)
    else:
        pred = logits.argmax(dim=1)

    dice = torch.zeros(num_classes, device=logits.device)
    present = torch.zeros(num_classes, dtype=torch.bool, device=logits.device)

    for c in range(num_classes):
        tgt_c = (target == c).float()
        tgt_sum = tgt_c.sum()
        if tgt_sum == 0:
            continue
        present[c] = True

        p_c = probs[:, c] if soft else (pred == c).float()
        inter = (p_c * tgt_c).sum()
        dice[c] = (2 * inter + eps) / (p_c.sum() + tgt_sum + eps)

    return dice, present


def dice_loss(logits, target, num_classes=NUM_CLASSES, eps=1.0, include_bg=False):

    dice, present = per_class_dice(logits, target, num_classes, eps, soft=True)

    if not include_bg:
        present[0] = False

    if not present.any():
        return logits.sum() * 0.0

    return 1 - dice[present].mean()


# ---------------- Combined loss ----------------
class CEDiceLoss(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES, include_bg=False, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.include_bg = include_bg
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits, target):
        loss_ce = self.ce(logits, target)
        loss_dice = dice_loss(logits, target, self.num_classes,
                              include_bg=self.include_bg)
        return loss_ce + loss_dice, loss_ce.detach(), loss_dice.detach()


# ---------------- Deep supervision ----------------
def downsample_target(target, size):
    """Nearest-neighbour shrink of a label map to a decoder level's size.

    Nearest, never interpolate. Averaging label INDICES is meaningless: the
    midpoint of T5 (12) and L1 (20) is T9 (16), which is a different bone in a
    different part of the spine.
    """
    if tuple(target.shape[1:]) == tuple(size):
        return target
    t = target.unsqueeze(1).float()
    t = F.interpolate(t, size=size, mode="nearest")
    return t.squeeze(1).long()


class DeepSupervisionLoss(nn.Module):
    """Wraps CEDiceLoss and also applies it at the 1/2 and 1/4 decoder levels.

    SagResUNet builds the auxiliary heads when deep_supervision=True and returns
    (out, ds2, ds3) in training mode. Gradient reaching the middle of the
    decoder directly, rather than only through the final 1x1, costs essentially
    nothing and reliably speeds up convergence.

    Only the full-resolution term is reported as the headline loss, so the
    numbers stay comparable with runs made before this existed.
    """

    def __init__(self, num_classes=NUM_CLASSES, include_bg=False,
                 class_weights=None, weights=(1.0, 0.5, 0.25)):
        super().__init__()
        self.base = CEDiceLoss(num_classes, include_bg, class_weights)
        self.weights = weights

    def forward(self, outputs, target):
        if not isinstance(outputs, (tuple, list)):
            return self.base(outputs, target)

        total = None
        head_ce = head_dice = None
        norm = 0.0
        for w, logits in zip(self.weights, outputs):
            tgt = downsample_target(target, logits.shape[2:])
            loss, ce, dice = self.base(logits, tgt)
            total = loss * w if total is None else total + loss * w
            norm += w
            if head_ce is None:
                head_ce, head_dice = ce, dice
        return total / norm, head_ce, head_dice


# ---------------- Reporting metrics ----------------
@torch.no_grad()
def hard_dice_stats(logits, target, num_classes=NUM_CLASSES):

    return per_class_dice(logits, target, num_classes, soft=False)


@torch.no_grad()
def foreground_dice(logits, target, num_classes=NUM_CLASSES):

    pred_fg = (logits.argmax(dim=1) > 0).float()
    tgt_fg = (target > 0).float()
    inter = (pred_fg * tgt_fg).sum()
    return ((2 * inter + 1.0) / (pred_fg.sum() + tgt_fg.sum() + 1.0)).item()