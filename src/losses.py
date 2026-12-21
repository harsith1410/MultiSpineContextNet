import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Stage 1 is class-agnostic: background vs vertebra. The 29-way naming moved to
# stage 2, which runs over pooled per-instance features rather than voxels.
NUM_CLASSES = 2

# Centroid heatmap settings. Must match multi_dataset.SIGMA and the value
# recorded in dataset_meta.json, otherwise targets and metrics disagree.
SIGMA = 4.0          # mm, and the volume is resampled to 1 mm
PEAK_THRESH = 0.3    # minimum heatmap value for a peak to count
MATCH_MM = 10.0      # a predicted peak within this distance counts as a hit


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


# ---------------- Centroid heatmap ----------------
def centroid_loss(pred_logits, target, alpha=100.0):
    """Weighted MSE on a sigmoid heatmap.

    A 96x96x160 patch is 1.47M voxels and six Gaussians at sigma 4 cover roughly
    6000 of them, so 0.4 percent. Unweighted MSE collapses to predicting zero
    everywhere. At alpha=100 the positives carry about 29 percent of the loss.
    """
    pred = torch.sigmoid(pred_logits.squeeze(1))
    w = 1.0 + alpha * target
    return (w * (pred - target) ** 2).sum() / w.sum()


# ---------------- Combined loss ----------------
class Stage1Loss(nn.Module):
    """CE + Dice on the binary mask, plus weighted MSE on the centroid heatmap."""

    def __init__(self, num_classes=NUM_CLASSES, include_bg=False,
                 class_weights=None, lambda_ctr=1.0, alpha=100.0):
        super().__init__()
        self.num_classes = num_classes
        self.include_bg = include_bg
        self.lambda_ctr = lambda_ctr
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, seg_logits, ctr_logits, target_mask, target_hm):
        loss_ce = self.ce(seg_logits, target_mask)
        loss_dice = dice_loss(seg_logits, target_mask, self.num_classes,
                              include_bg=self.include_bg)
        loss_ctr = centroid_loss(ctr_logits, target_hm, self.alpha)
        total = loss_ce + loss_dice + self.lambda_ctr * loss_ctr
        return total, loss_ce.detach(), loss_dice.detach(), loss_ctr.detach()


# Kept so older scripts that import CEDiceLoss still run. Segmentation only.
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


# ---------------- Reporting metrics ----------------
@torch.no_grad()
def hard_dice_stats(logits, target, num_classes=NUM_CLASSES):
    return per_class_dice(logits, target, num_classes, soft=False)


@torch.no_grad()
def foreground_dice(logits, target):
    """Whole-mask Dice. With a binary head this IS the headline number,
    directly comparable to the 0.9262 the 29-class model reached."""
    pred_fg = (logits.argmax(dim=1) > 0).float()
    tgt_fg = (target > 0).float()
    inter = (pred_fg * tgt_fg).sum()
    return ((2 * inter + 1.0) / (pred_fg.sum() + tgt_fg.sum() + 1.0)).item()


def extract_peaks(hm, thresh=PEAK_THRESH, sigma=SIGMA):
    """Local maxima of a 3D heatmap. Returns (N, 3) float coords.

    Uses a maximum filter at roughly 2 sigma, which is the smallest footprint
    that cannot return two peaks for one vertebra.
    """
    from scipy import ndimage as ndi
    hm = np.asarray(hm, dtype=np.float32)
    size = max(3, int(round(2 * sigma)) | 1)
    mx = ndi.maximum_filter(hm, size=size, mode="constant")
    peaks = (hm == mx) & (hm >= thresh)
    if not peaks.any():
        return np.zeros((0, 3), np.float32)
    lab, n = ndi.label(peaks)
    coms = ndi.center_of_mass(peaks, lab, list(range(1, n + 1)))
    return np.asarray(coms, dtype=np.float32).reshape(-1, 3)


@torch.no_grad()
def centroid_stats(ctr_logits, target_hm, thresh=PEAK_THRESH, match_mm=MATCH_MM):
    """Detection quality of the centroid head.

    Ground-truth peaks are read back out of the target heatmap with the same
    extractor, so there is no variable-length tensor to collate in the loader.
    Returns (n_gt, n_hit, n_pred, sum_of_matched_distances).
    """
    pred = torch.sigmoid(ctr_logits.squeeze(1)).float().cpu().numpy()
    tgt = target_hm.float().cpu().numpy()

    n_gt = n_hit = n_pred = 0
    dist_sum = 0.0
    for b in range(pred.shape[0]):
        g = extract_peaks(tgt[b], thresh=0.9)   # GT peaks sit at exactly 1.0
        p = extract_peaks(pred[b], thresh=thresh)
        n_gt += len(g)
        n_pred += len(p)
        if len(g) == 0 or len(p) == 0:
            continue
        d = np.linalg.norm(g[:, None, :] - p[None, :, :], axis=2)
        nearest = d.min(axis=1)
        hit = nearest <= match_mm
        n_hit += int(hit.sum())
        dist_sum += float(nearest[hit].sum())
    return n_gt, n_hit, n_pred, dist_sum