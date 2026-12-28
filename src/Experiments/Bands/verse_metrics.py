"""Port of the VerSe challenge eval_utilities.py (Sekuboyina), plus extras.

The two functions VerSe'20 actually ranked on are compute_dice and get_hits.
They are reproduced here line for line from github.com/anjany/verse, with one
deliberate change, marked DEVIATION.

The official notebook also makes clear two things that are easy to get wrong:

  1. Scoring happens at 1 mm isotropic, not on the scan's native grid, because
     the annotations were made at 1 mm.
  2. compute_dice is a plain binary Dice. In the official walkthrough it is
     called on the two whole label maps cast to bool, which makes it a
     foreground Dice over the entire spine, not a per-vertebra average. Both
     readings exist in the literature, so this module computes both and the
     caller reports both.
"""

import numpy as np
import scipy.ndimage as ndi

from verse_data_utilities import MAX_VERT_IDX

ID_THRESHOLD_MM = 20.0


# ---------------------------------------------------------------------- dice
def compute_dice(im1, im2, empty_score=1.0):
    """Official binary Dice. No epsilon smoothing.

    DEVIATION: np.bool instead of bool. The original used np.bool, which numpy
    removed in 1.24 and only reintroduced in 2.0, so the original line raises
    AttributeError on most current installs.
    """
    im1 = np.asarray(im1).astype(bool)
    im2 = np.asarray(im2).astype(bool)

    if im1.shape != im2.shape:
        raise ValueError("Shape mismatch: im1 and im2 must have the same shape.")

    im_sum = im1.sum() + im2.sum()
    if im_sum == 0:
        return empty_score

    intersection = np.logical_and(im1, im2)
    return 2.0 * intersection.sum() / im_sum


def dice_whole_mask(pred_arr, true_arr):
    """Dice exactly as the official evaluate.ipynb calls it.

    Both whole label maps cast to bool, so this measures how well the spine as
    a whole was found and says nothing about whether the labels are right.
    """
    return float(compute_dice(pred_arr, true_arr))


def per_vertebra_dice(pred_arr, true_arr, labels=None):
    """Binary Dice per ground-truth label, using the official compute_dice.

    A ground-truth vertebra the model never predicted scores 0, not eps/eps.
    """
    if labels is None:
        labels = sorted(int(c) for c in np.unique(true_arr) if c > 0)
    return {
        int(c): float(compute_dice(pred_arr == c, true_arr == c)) for c in labels
    }


# -------------------------------------------------------------------- id.rate
def construct_distance_matrix(act, pred, max_vert_idx):
    """Official. d_mat[i, j] is the distance from pred[i] to act[j]."""
    act_stack = np.transpose(
        np.repeat(np.expand_dims(act, -1), max_vert_idx, axis=2), [2, 1, 0]
    )
    pred_stack = np.repeat(np.expand_dims(pred, -1), max_vert_idx, axis=2)
    d_mat = np.sqrt(np.sum(np.square(pred_stack - act_stack), axis=1))
    return d_mat


def get_hits(cent_list_gt, cent_list_pred, max_vert_idx=MAX_VERT_IDX):
    """Official identification count.

    A vertebra counts only when, among the labels present in BOTH the ground
    truth and the prediction, the ground-truth centroid nearest to predicted
    landmark i is ground truth i, and that distance is at most 20 mm. Note the
    direction: the code asks which ground truth is nearest to each prediction.
    The paper's wording is the other way round. This follows the code.

    Returns (hits, hit_list) where hit_list is NaN for vertebrae absent from the
    ground truth, 1 for a hit and 0 for a miss.
    """
    hit_list = np.full(max_vert_idx, np.nan)

    verts_in_im = np.argwhere(~np.isnan(cent_list_gt[:, 0])) + 1
    verts_in_pred = np.argwhere(~np.isnan(cent_list_pred[:, 0])) + 1

    hit_list[verts_in_im - 1] = 0

    intersect_verts = np.intersect1d(verts_in_im, verts_in_pred)

    if intersect_verts.size != 0:
        d_mat = construct_distance_matrix(cent_list_gt, cent_list_pred, max_vert_idx)
        d_mat_verts = d_mat[intersect_verts - 1, :][:, intersect_verts - 1]

        # 1. is the matching landmark the closest one
        mask = np.ones_like(d_mat_verts, dtype=bool)
        mask[range(mask.shape[0]), np.argmin(d_mat_verts, axis=1)] = False
        d_mat_verts[mask] = np.nan

        # 2. and is it within 20 mm
        d_id_verts = np.copy(np.diagonal(d_mat_verts))
        d_id_verts[d_id_verts > ID_THRESHOLD_MM] = np.nan

        hits = np.count_nonzero(~np.isnan(d_id_verts))
        hit_list[intersect_verts[~np.isnan(d_id_verts)] - 1] = 1
        return hits, hit_list

    return 0.0, hit_list


def identification_rate(gt_ctd_arr, pred_ctd_arr, max_vert_idx=MAX_VERT_IDX):
    """id.rate = hits / number of vertebrae annotated in the ground truth."""
    hits, hit_list = get_hits(gt_ctd_arr, pred_ctd_arr, max_vert_idx)
    verts_in_gt = np.argwhere(~np.isnan(gt_ctd_arr[:, 0])).reshape(-1) + 1
    n_gt = len(verts_in_gt)
    rate = (hits / n_gt) if n_gt else float("nan")
    return float(rate), int(hits), int(n_gt), hit_list


def localisation_distance(gt_ctd_arr, pred_ctd_arr):
    """NOT a VerSe'20 metric. Mean distance over vertebrae present in both.

    The official repo deliberately ships no script for this, because it is
    undefined for a vertebra the model missed. Reported here for completeness
    only, with missing vertebrae dropped rather than capped.
    """
    d, per_label = [], {}
    for i in range(gt_ctd_arr.shape[0]):
        if np.isnan(gt_ctd_arr[i, 0]) or np.isnan(pred_ctd_arr[i, 0]):
            per_label[i + 1] = float("nan")
            continue
        dist = float(np.linalg.norm(gt_ctd_arr[i] - pred_ctd_arr[i]))
        per_label[i + 1] = dist
        d.append(dist)
    return (float(np.mean(d)) if d else float("nan")), per_label


# ---------------------------------------------------------------- hausdorff
def _surface(mask):
    if not mask.any():
        return mask
    er = ndi.binary_erosion(
        mask, structure=ndi.generate_binary_structure(3, 1), border_value=0
    )
    return mask & ~er


def hausdorff_distance(pred_c, gt_c, spacing=(1.0, 1.0, 1.0)):
    """NOT a VerSe'20 metric. Symmetric surface maximum, in mm.

    Work is confined to the bounding box of the union so this stays usable on
    full-resolution volumes. Returns nan when either mask is empty.
    """
    if not pred_c.any() or not gt_c.any():
        return float("nan")

    union = pred_c | gt_c
    idx = np.argwhere(union)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, np.array(pred_c.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

    sp, sg = _surface(pred_c[sl]), _surface(gt_c[sl])
    if not sp.any() or not sg.any():
        return float("nan")

    dt_to_g = ndi.distance_transform_edt(~sg, sampling=spacing)
    dt_to_p = ndi.distance_transform_edt(~sp, sampling=spacing)
    return float(max(dt_to_g[sp].max(), dt_to_p[sg].max()))


def per_vertebra_hausdorff(pred_arr, true_arr, labels, spacing=(1.0, 1.0, 1.0)):
    return {
        int(c): hausdorff_distance(pred_arr == c, true_arr == c, spacing)
        for c in labels
    }


# ---------------------------------------------------------------- one volume
def evaluate_volume(
    pred_arr, true_arr, gt_ctd_arr, pred_ctd_arr, spacing=(1.0, 1.0, 1.0),
    with_hausdorff=False, max_vert_idx=MAX_VERT_IDX,
):
    """All metrics for one scan. Arrays must be on the same 1 mm grid.

    gt_ctd_arr / pred_ctd_arr are (max_vert_idx, 3) voxel-coordinate arrays at
    1 mm, so Euclidean distance in them is already millimetres.
    """
    pred_arr = np.asarray(pred_arr)
    true_arr = np.asarray(true_arr)

    gt_labels = sorted(int(c) for c in np.unique(true_arr) if c > 0)
    pred_labels = sorted(int(c) for c in np.unique(pred_arr) if c > 0)

    id_rate, hits, n_gt, hit_list = identification_rate(
        gt_ctd_arr, pred_ctd_arr, max_vert_idx
    )

    dice_lbl = per_vertebra_dice(pred_arr, true_arr, gt_labels)
    dice_mean = float(np.mean(list(dice_lbl.values()))) if dice_lbl else float("nan")

    hd_lbl = (
        per_vertebra_hausdorff(pred_arr, true_arr, gt_labels, spacing)
        if with_hausdorff
        else {c: float("nan") for c in gt_labels}
    )
    hd_vals = [v for v in hd_lbl.values() if not np.isnan(v)]

    d_mean, d_lbl = localisation_distance(gt_ctd_arr, pred_ctd_arr)

    return {
        # VerSe'20 ranking metrics
        "id_rate": id_rate,
        "dice_whole": dice_whole_mask(pred_arr, true_arr),
        # per-vertebra reading of Dice, the one most papers quote
        "dice_per_vert": dice_mean,
        # not VerSe'20 metrics
        "d_mean": d_mean,
        "hd": float(np.mean(hd_vals)) if hd_vals else float("nan"),
        # bookkeeping
        "n_gt": n_gt,
        "n_hits": hits,
        "n_spurious": len([c for c in pred_labels if c not in gt_labels]),
        "hit_list": hit_list,
        "per_label": {
            c: {
                "dice": dice_lbl.get(c, float("nan")),
                "hd": hd_lbl.get(c, float("nan")),
                "hit": (0 if np.isnan(hit_list[c - 1]) else int(hit_list[c - 1])),
                "dist": d_lbl.get(c, float("nan")),
            }
            for c in gt_labels
        },
    }
