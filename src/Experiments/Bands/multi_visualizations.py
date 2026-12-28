"""Test-set inference scored with the official VerSe metrics.

Follows github.com/anjany/verse. Two things the official evaluate.ipynb makes
clear and most reimplementations get wrong:

  1. Scoring happens at 1 mm isotropic, NOT on the scan's native grid, because
     the annotations were made at 1 mm. So the prediction is made directly on
     the official 1 mm grid and never resampled back to native. That removes
     the round-trip entirely.
  2. The official compute_dice is a plain binary Dice, and the walkthrough
     calls it on the two whole label maps. That is a foreground Dice over the
     entire spine, which says nothing about labelling. Most papers quote the
     per-vertebra average instead. Both are reported here, clearly separated.

VerSe'20 ranked on identification rate and Dice only. Hausdorff distance and
localisation distance were VerSe'19 metrics and the official repo ships no
script for them, because they are undefined for a vertebra the model missed.
They are available here but off by default.

NEW: chain decoding
-------------------
The previous run scored 0.9262 whole-mask Dice and 0.7928 per-vertebra Dice at
an identification rate of 0.8761, with the whole-mask number flat across every
identification bucket. All of the gap is naming. chain_decode.py reads the
network's own posteriors and re-solves the naming as one ordered chain instead
of a per-window vote.

Every case is scored BOTH ways in a single pass, so the ablation is one run and
there is no question of comparing against a differently seeded baseline. Set
CHAIN_DECODE=0 to go back to the plain argmax.
"""

import os
import glob
import csv
import json
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
import nibabel.orientations as nio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from multi_model import SpineResUNet
import verse_data_utilities as dutils
import verse_metrics as eutils
from chain_decode import chain_decode, load_size_prior

# ---------------- Config ----------------
VAL_DIR = os.environ.get("VAL_DIR", "../../../data/raw/02_validation")
RUN_NAME = os.environ.get("RUN_NAME", "depth4")
MODEL_PATH = os.environ.get("MODEL_PATH", f"../../models/best_model_{RUN_NAME}.pth")
OUT_DIR = os.environ.get("OUT_DIR", f"./test_preds_{RUN_NAME}")

WINDOW_SIZE = (96, 96, 160)          # must match the training patch size
STRIDE = tuple(s // 2 for s in WINDOW_SIZE)
NUM_CLASSES = 29
MAX_VERT_IDX = dutils.MAX_VERT_IDX   # 28, because T13 is label 28 in VerSe'20


def _flag(name, default="1"):
    return os.environ.get(name, default) not in ("0", "", "false", "False")


# Mirror TTA on the left-right axis only. Vertebra shape is mirror symmetric so
# this is label preserving, it costs one extra forward pass a window, and it is
# the cheapest variance reduction available. Flipping head to foot would turn
# C1 into L5, which is why the axis is derived rather than assumed.
MIRROR_TTA = _flag("MIRROR_TTA", "1")

# Re-solve naming as an ordered chain. See chain_decode.py.
CHAIN_DECODE = _flag("CHAIN_DECODE", "1")
SIZE_PRIOR_PATH = os.environ.get("SIZE_PRIOR", "vert_size_prior.json")

# Restrict the sliding window to the bounding box of anything that could be
# bone. A spine CT is mostly air and the spine is a narrow column, so on a
# typical 460 x 460 field this cuts the window grid from about 9 x 9 to 3 x 3
# and shrinks the accumulator by the same factor. Nothing outside the box can
# be a vertebra, so the result is unaffected, but the numbers will not be
# bit-identical to a run made without it. Set BONE_CROP=0 to reproduce exactly.
BONE_CROP = _flag("BONE_CROP", "1")
BONE_NORM = float(os.environ.get("BONE_NORM", "0.40"))   # normalised intensity
BONE_MARGIN = int(os.environ.get("BONE_MARGIN", "32"))   # mm around the box

WITH_HAUSDORFF = _flag("WITH_HAUSDORFF", "0")
SAVE_PLOTS = _flag("SAVE_PLOTS", "1")

# Which variant's masks and plots get written to disk, and which one lands in
# the compatibility copy at verse_metrics.csv.
PRIMARY = "chain" if CHAIN_DECODE else "raw"

# The accumulator holds NUM_CLASSES floats per voxel of the whole 1 mm volume,
# which is the memory bottleneck, not the network.
ACCUM_DEVICE = os.environ.get("ACCUM_DEVICE", "cpu")
ACCUM_DTYPE = torch.float16

# Above this many GB the accumulator is backed by a file on disk instead of
# RAM. verse573_CT-iso is 500 x 500 x 1731, which needs 25 GB for the
# accumulator alone and will not fit in a 32 GB box alongside everything else.
# Point ACCUM_MMAP_DIR at fast local storage (the instance-store NVMe).
ACCUM_MMAP_GB = float(os.environ.get("ACCUM_MMAP_GB", "12"))
ACCUM_MMAP_DIR = os.environ.get("ACCUM_MMAP_DIR", "")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

# Image interpolation order for the 1 mm resample. The official prepare_data
# notebook uses 3 for display; 1 matches what preprocess.py did for training,
# so the model sees what it was trained on.
IMG_ORDER = 1

# Reorient to canonical RAS before predicting, because preprocess.py trained on
# nib.as_closest_canonical output. Leaving the scan in its native orientation
# means axis 2 may not be the head-to-foot axis at all, so the network sees its
# 96 x 96 x 160 patch laid out along the wrong anatomy and falls apart.
# Dice and centroid distance do not care which frame they are computed in, as
# long as the ground truth goes through exactly the same path, which it does.
CANONICAL = True

try:
    from preprocess import MIN_HU, MAX_HU, PATCH_SIZE as TRAIN_PATCH

    if tuple(TRAIN_PATCH) != tuple(WINDOW_SIZE):
        print(f"!! WINDOW_SIZE {WINDOW_SIZE} != training patch {tuple(TRAIN_PATCH)}; "
              f"using the training patch.")
        WINDOW_SIZE = tuple(TRAIN_PATCH)
        STRIDE = tuple(s // 2 for s in WINDOW_SIZE)
except ImportError:
    print("!! preprocess.py not importable; check MIN_HU/MAX_HU match training.")
    MIN_HU, MAX_HU = -200, 1000


def normalize_intensity(vol):
    """In place, float32. The obvious expression allocates three full-volume
    temporaries, which on a 500 x 500 x 1731 scan is 5 GB of churn."""
    v = np.array(vol, dtype=np.float32, copy=True)
    np.clip(v, MIN_HU, MAX_HU, out=v)
    v -= MIN_HU
    v /= (MAX_HU - MIN_HU)
    return v


# ---------------- Checkpoint ----------------
def _unwrap(obj):
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"], obj
    return obj, {}


def infer_architecture(sd):
    """Read the architecture off the weights rather than trusting a constant.

    Guessing is how a ca_max checkpoint ends up loaded into a ca model.
    """
    w = sd["enc1.conv1.weight"]
    base_filters, in_channels = int(w.shape[0]), int(w.shape[1])
    out_channels = int(sd["final.weight"].shape[0])

    attn = None
    if "enc1.attn.conv1.weight" in sd:
        a_in = int(sd["enc1.attn.conv1.weight"].shape[1])
        attn = "ca" if a_in == base_filters else "ca_max"
    elif "enc1.attn.fc.0.weight" in sd:
        attn = "se"

    return dict(in_channels=in_channels, out_channels=out_channels,
                base_filters=base_filters, attn=attn)


def build_model(path):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd, meta = _unwrap(raw)
    arch = infer_architecture(sd)

    print(f"--> Checkpoint {os.path.basename(path)}")
    if meta.get("epoch") is not None:
        print(f"    epoch {meta['epoch'] + 1}, best val loss "
              f"{meta.get('best_val_loss', float('nan')):.4f}")
    print(f"    architecture read from weights: {arch}")

    model = SpineResUNet(**arch).to(DEVICE)
    # The deep-supervision heads are inert at inference. An older checkpoint
    # lacks ds2/ds3, and one trained WITH deep supervision carries ds2/ds3 that
    # this model does not want. Neither is an error, so both are filtered.
    missing, unexpected = model.load_state_dict(sd, strict=False)
    aux = ("ds2.", "ds3.")
    extra = [k for k in missing if not k.startswith(aux)]
    odd = [k for k in unexpected if not k.startswith(aux)]
    if extra or odd:
        raise RuntimeError(f"checkpoint mismatch: missing {extra}, "
                           f"unexpected {odd}")
    model.eval()
    return model, arch


# ---------------- Sliding window ----------------
def _window_starts(dim, win, stride):
    if dim <= win:
        return [0]
    starts = list(range(0, dim - win + 1, stride))
    if starts[-1] != dim - win:
        starts.append(dim - win)
    return starts


def _gaussian_weight(shape, sigma_scale=0.125, device="cpu", dtype=torch.float32):
    """Centre-weighted window map.

    A uniform count map weights a voxel predicted at the very edge of a window,
    where the network saw almost no context on one side, as heavily as one
    predicted dead centre. That is what produces seams at stride boundaries.
    """
    g = torch.ones(1, 1, *shape, device=device, dtype=dtype)
    for ax, n in enumerate(shape):
        sigma = max(n * sigma_scale, 1e-6)
        x = torch.arange(n, device=device, dtype=dtype) - (n - 1) / 2.0
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        g = g * k.view([1, 1] + [n if i == ax else 1 for i in range(3)])
    return (g / g.max()).clamp_min(0.1)


class VolumeProbs:
    """Lazily normalised class posteriors for one volume.

    The accumulator is float16 and can be file-backed, which is what
    ACCUM_MMAP_DIR is for. But this function used to end with

        return (prob_sum.float() / wsum.float())[:, :, :D0, :H0, :W0]

    and .float() materialises a float32 copy of the WHOLE accumulator in RAM,
    plus a second temporary for the division. An 8.1 GB float16 accumulator
    becomes 16.2 GB, and verse573 at 500 x 500 x 1731 becomes 50 GB. The
    memmap does not help, because the copy is made on the heap either way. The
    process is then killed by the kernel with no Python traceback, which looks
    like a crash in whatever ran next rather than an out-of-memory.

    Nothing downstream needs the whole normalised volume.

      * argmax does not need normalising at all. Dividing every class by the
        same positive per-voxel weight cannot change which class is largest.
      * chain decoding reads one instance bounding box at a time.

    So the division happens per box, on demand, and peak memory stops scaling
    with the size of the scan.
    """

    def __init__(self, prob_sum, wsum, crop):
        self._p = prob_sum
        self._w = wsum
        self._crop = tuple(int(c) for c in crop)
        self.shape = (int(prob_sum.shape[1]),) + self._crop

    def _chunk(self, budget_bytes=256e6):
        c, _, h, w = self.shape
        per_slice = c * h * w * 4
        return max(1, int(budget_bytes // max(per_slice, 1)))

    def argmax(self):
        """Hard label map, computed a few slices at a time."""
        d0, h0, w0 = self._crop
        out = np.zeros((d0, h0, w0), np.int32)
        step = self._chunk()
        for d in range(0, d0, step):
            d1 = min(d + step, d0)
            blk = self._p[0, :, d:d1, :h0, :w0].float()
            out[d:d1] = torch.argmax(blk, dim=0).numpy().astype(np.int32)
            del blk
        return out

    def __getitem__(self, key):
        """Normalised float32 posteriors for one bounding box.

        chain_decode.instance_posteriors indexes as probs[(slice(None),) + sl],
        so that is the only pattern supported on purpose. Anything else would
        be a caller quietly asking for the whole volume again.
        """
        if not (isinstance(key, tuple) and len(key) == 4
                and key[0] == slice(None)):
            raise TypeError(
                "VolumeProbs supports probs[(slice(None), sl0, sl1, sl2)] only")
        _, s0, s1, s2 = key
        p = self._p[0, :, s0, s1, s2].float()
        w = self._w[0, 0, s0, s1, s2].float().clamp_min(1e-6)
        return (p / w.unsqueeze(0)).numpy()


@torch.no_grad()
def predict_full_volume(model, volume, flip_axis=None, num_classes=NUM_CLASSES):
    """volume: (1, 1, D, H, W) on the official 1 mm grid.

    flip_axis is the array axis that runs left to right, for mirror TTA. It
    depends on the scan's orientation, so it is passed in rather than assumed.
    Flipping the head-to-foot axis instead would turn C1 into L5.
    """
    _, _, D0, H0, W0 = volume.shape
    pad = [max(0, WINDOW_SIZE[i] - (D0, H0, W0)[i]) for i in range(3)]
    if any(pad):
        volume = F.pad(volume, (0, pad[2], 0, pad[1], 0, pad[0]))
    _, _, D, H, W = volume.shape

    acc_dev = torch.device(ACCUM_DEVICE)
    need_gb = (num_classes + 1) * D * H * W * 2 / 1e9

    if ACCUM_MMAP_DIR and acc_dev.type == "cpu" and need_gb > ACCUM_MMAP_GB:
        os.makedirs(ACCUM_MMAP_DIR, exist_ok=True)
        print(f"    accumulator {need_gb:.1f} GB > {ACCUM_MMAP_GB} GB, "
              f"backing it with a file in {ACCUM_MMAP_DIR}")
        _mm_p = np.memmap(os.path.join(ACCUM_MMAP_DIR, "_acc_prob.dat"),
                          dtype=np.float16, mode="w+", shape=(1, num_classes, D, H, W))
        _mm_w = np.memmap(os.path.join(ACCUM_MMAP_DIR, "_acc_wsum.dat"),
                          dtype=np.float16, mode="w+", shape=(1, 1, D, H, W))
        prob_sum = torch.from_numpy(_mm_p)
        wsum = torch.from_numpy(_mm_w)
    else:
        prob_sum = torch.zeros((1, num_classes, D, H, W), device=acc_dev, dtype=ACCUM_DTYPE)
        wsum = torch.zeros((1, 1, D, H, W), device=acc_dev, dtype=ACCUM_DTYPE)

    g_dev = _gaussian_weight(WINDOW_SIZE, device=volume.device)
    g_acc = g_dev.to(acc_dev, ACCUM_DTYPE)

    starts = [_window_starts(n, WINDOW_SIZE[i], STRIDE[i])
              for i, n in enumerate((D, H, W))]

    for d in starts[0]:
        for h in starts[1]:
            for w in starts[2]:
                sl = (slice(None), slice(None),
                      slice(d, d + WINDOW_SIZE[0]),
                      slice(h, h + WINDOW_SIZE[1]),
                      slice(w, w + WINDOW_SIZE[2]))
                patch = volume[sl]

                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    out = model(patch)
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    probs = F.softmax(out.float(), dim=1)
                    if MIRROR_TTA and flip_axis is not None:
                        ax = flip_axis + 2          # array axis -> tensor dim
                        flipped = model(torch.flip(patch, dims=[ax]))
                        if isinstance(flipped, (tuple, list)):
                            flipped = flipped[0]
                        probs = 0.5 * (probs + torch.flip(
                            F.softmax(flipped.float(), dim=1), dims=[ax]))

                prob_sum[sl] += (probs * g_dev).to(acc_dev, ACCUM_DTYPE)
                wsum[sl] += g_acc

    assert wsum.min() > 0, "Uncovered voxels in sliding-window inference"
    return VolumeProbs(prob_sum, wsum, (D0, H0, W0))


def bone_bbox(vol, thresh=BONE_NORM, margin=BONE_MARGIN):
    """Bounding box of everything that could be bone, with a margin.

    Deliberately generous. It catches ribs, sternum, scanner table and any
    metalwork as well as the spine, so it errs toward a box that is too big
    rather than one that clips a faint osteoporotic vertebra. The margin is in
    voxels, which is millimetres on the 1 mm grid.
    """
    m = vol > thresh
    if not m.any():
        return tuple(slice(0, s) for s in vol.shape)
    out = []
    for a in range(3):
        idx = np.flatnonzero(m.any(axis=tuple(b for b in range(3) if b != a)))
        out.append(slice(max(0, int(idx[0]) - margin),
                         min(vol.shape[a], int(idx[-1]) + margin + 1)))
    return tuple(out)


def lr_axis(axcodes):
    """Index of the array axis running left-right, or None."""
    for i, c in enumerate(axcodes):
        if c in ("L", "R"):
            return i
    return None


# ---------------- Visualisation ----------------
def save_comparison(img_1mm, gt_1mm, pred_1mm, path, title):
    """Sagittal overlay in the official IPL view, GT above prediction."""
    ii = dutils.reorient_to(img_1mm, axcodes_to=("I", "P", "L"))
    gg = dutils.reorient_to(gt_1mm, axcodes_to=("I", "P", "L"))
    pp = dutils.reorient_to(pred_1mm, axcodes_to=("I", "P", "L"))

    im = ii.get_fdata()
    gtv, prv = gg.get_fdata(), pp.get_fdata()

    counts = (gtv > 0).sum(axis=(0, 1))
    k = int(counts.argmax()) if counts.max() > 0 else im.shape[2] // 2

    im_s = im[:, :, k]
    gt_s = np.where(gtv[:, :, k] == 0, np.nan, gtv[:, :, k])
    pr_s = np.where(prv[:, :, k] == 0, np.nan, prv[:, :, k])

    ctd_gt = dutils.calc_centroids(gg)
    ctd_pr = dutils.calc_centroids(pp)

    fig, axs = dutils.create_figure(96, im_s, im_s)
    for ax, overlay, ctd, name in ((axs[0], gt_s, ctd_gt, "Ground truth"),
                                   (axs[1], pr_s, ctd_pr, "Prediction")):
        ax.imshow(im_s, cmap=plt.cm.gray, norm=dutils.wdw_sbone)
        ax.imshow(overlay, cmap=dutils.cm_itk, alpha=0.3, vmin=1, vmax=64)
        dutils.plot_sag_centroids(ax, ctd, (1, 1, 1))
        ax.set_title(f"{name} - {title}", color="black", fontsize=8)

    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ---------------- Scoring ----------------
def score_variant(pred_arr, gt_arr, affine, gt_ctd_arr):
    """Metrics for one label map against the ground truth, both at 1 mm."""
    pred_nib = nib.Nifti1Image(pred_arr.astype(np.uint8), affine)
    pred_ctd = dutils.calc_centroids(pred_nib)
    pred_ctd_arr = dutils.prepare_ctd_array(pred_ctd, MAX_VERT_IDX)
    m = eutils.evaluate_volume(
        pred_arr, gt_arr, gt_ctd_arr, pred_ctd_arr,
        spacing=(1.0, 1.0, 1.0), with_hausdorff=WITH_HAUSDORFF,
        max_vert_idx=MAX_VERT_IDX,
    )
    return m, pred_nib


def write_reports(variant, results, per_label_rows, out_dir, also_plain=False):
    csv_path = os.path.join(out_dir, f"verse_metrics_{variant}.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["volume", "shape_1mm", "n_gt", "n_hits", "id_rate",
                     "dice_per_vert", "dice_whole", "d_mean_mm", "hd_mm",
                     "n_spurious"])
        for r in results:
            wr.writerow([r["volume"], "x".join(map(str, r["shape"])), r["n_gt"],
                         r["n_hits"], f"{r['id_rate']:.4f}",
                         f"{r['dice_per_vert']:.4f}", f"{r['dice_whole']:.4f}",
                         f"{r['d_mean']:.3f}", f"{r['hd']:.3f}", r["n_spurious"]])

    lbl_path = os.path.join(out_dir, f"verse_metrics_per_label_{variant}.csv")
    with open(lbl_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["volume", "label", "name", "dice", "hd_mm", "hit", "dist_mm"])
        wr.writerows(per_label_rows)

    if also_plain:
        # Keep the old filenames working for anything downstream that reads them.
        import shutil as _sh
        _sh.copyfile(csv_path, os.path.join(out_dir, "verse_metrics.csv"))
        _sh.copyfile(lbl_path, os.path.join(out_dir, "verse_metrics_per_label.csv"))
    return csv_path, lbl_path


def agg(results, key):
    v = np.array([r[key] for r in results], float)
    v = v[~np.isnan(v)]
    return (v.mean(), v.std()) if v.size else (float("nan"), float("nan"))


# ---------------- Main ----------------
def main():
    print(f"--- Test inference on {DEVICE} ---")
    print(f"window {WINDOW_SIZE} stride {STRIDE} | HU [{MIN_HU}, {MAX_HU}] "
          f"| scoring at 1mm isotropic")
    print(f"mirror TTA {MIRROR_TTA} | chain decoding {CHAIN_DECODE} "
          f"| bone crop {BONE_CROP}")
    os.makedirs(os.path.join(OUT_DIR, "masks"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "plots"), exist_ok=True)

    size_prior = load_size_prior(SIZE_PRIOR_PATH) if CHAIN_DECODE else None
    if CHAIN_DECODE:
        print(f"size prior: {'loaded from ' + SIZE_PRIOR_PATH if size_prior else 'none'}"
              f"  (build one with: python chain_decode.py --build-prior "
              f"--raw_dir ../../../data/raw)")

    model, arch = build_model(MODEL_PATH)

    cases = dutils.find_verse_cases(VAL_DIR, verb=True)
    cases = [c for c in cases if c["msk"]]
    print(f"Found {len(cases)} test CT volumes with masks in {VAL_DIR}\n")

    variants = ["raw"] + (["chain"] if CHAIN_DECODE else [])
    results = {v: [] for v in variants}
    per_label_rows = {v: [] for v in variants}
    chain_log = []
    used_json_ctd = 0

    for case in tqdm(cases, desc="Volumes"):
        name, ct_path, mask_path = case["name"], case["ct"], case["msk"]

        try:
            img_nib = nib.load(ct_path)
            msk_nib = nib.load(mask_path)

            # Match the training orientation. Both image and mask go through
            # the identical transform, so the scores are unaffected, but the
            # network now sees the axis order it was trained on.
            if CANONICAL:
                img_nib = nib.as_closest_canonical(img_nib)
                msk_nib = nib.as_closest_canonical(msk_nib)

            # --- official 1 mm grid ---
            img_1mm = dutils.resample_nib(img_nib, (1, 1, 1), order=IMG_ORDER)
            if img_nib.shape == msk_nib.shape:
                msk_1mm = dutils.resample_mask_nib(msk_nib, (1, 1, 1))
            else:
                msk_1mm = dutils.resample_mask_to(msk_nib, img_1mm)
            if img_1mm.shape != msk_1mm.shape:
                msk_1mm = dutils.resample_mask_to(msk_nib, img_1mm)

            # resample_from_to returns float64. Halve it before anything else
            # is allocated, since this array stays alive through the whole
            # sliding-window loop.
            img_1mm = nib.Nifti1Image(
                np.asanyarray(img_1mm.dataobj, dtype=np.float32), img_1mm.affine)

            axcodes = nio.aff2axcodes(img_1mm.affine)

            # resample_mask_nib already returns int16, so read dataobj directly.
            # get_fdata() would build and cache a float64 copy, 8 bytes a voxel
            # for a label map holding values 0 to 28.
            gt_arr = np.asanyarray(msk_1mm.dataobj).astype(np.int32)

            # --- predict on that same grid ---
            vol = normalize_intensity(np.asanyarray(img_1mm.dataobj))
            box = bone_bbox(vol) if BONE_CROP else tuple(
                slice(0, s) for s in vol.shape)
            sub = np.ascontiguousarray(vol[box])
            del vol
            x = torch.from_numpy(sub)[None, None].to(DEVICE)
            del sub
            scores = predict_full_volume(model, x, flip_axis=lr_axis(axcodes))
            del x

            def _place_full(a):
                """Put a cropped label map back on the full 1 mm grid."""
                if not BONE_CROP:
                    return a.astype(np.int32)
                full = np.zeros(gt_arr.shape, np.int32)
                full[box] = a
                return full

            pred_sub = scores.argmax()
            pred_arr = _place_full(pred_sub)

            preds = {"raw": pred_arr}
            if CHAIN_DECODE:
                # scores normalises one instance bounding box at a time, so
                # peak memory here does not scale with the size of the scan.
                # Decoding runs inside the crop, where the spine is.
                decoded, info = chain_decode(pred_sub, scores, axcodes,
                                             spacing=1.0, size_prior=size_prior)
                preds["chain"] = _place_full(decoded)
                chain_log.append([name, info["n_instances"],
                                  info.get("n_off_column", 0),
                                  info.get("path", ""),
                                  " ".join(map(str, info.get("argmax_labels", []))),
                                  " ".join(map(str, info["labels"]))])
            del scores, pred_sub

            # --- centroids, both at 1 mm in the same orientation ---
            gt_ctd = None
            if case["ctd"]:
                c = dutils.load_centroids(case["ctd"])
                if len(c) > 1:
                    c = dutils.rescale_centroids(c, img_nib, (1, 1, 1))
                    gt_ctd = dutils.reorient_centroids_to(c, msk_1mm)
                    used_json_ctd += 1
            if gt_ctd is None:
                gt_ctd = dutils.calc_centroids(msk_1mm)
            gt_ctd_arr = dutils.prepare_ctd_array(gt_ctd, MAX_VERT_IDX)

            # --- score every variant on exactly the same inputs ---
            line = [f"{name}:"]
            primary_nib = None
            for v in variants:
                m, pred_nib = score_variant(preds[v], gt_arr, img_1mm.affine,
                                            gt_ctd_arr)
                m["volume"] = name
                m["shape"] = tuple(gt_arr.shape)
                results[v].append(m)
                for c, val in m["per_label"].items():
                    per_label_rows[v].append(
                        [name, c, dutils.v_dict.get(c, str(c)),
                         f"{val['dice']:.4f}", f"{val['hd']:.3f}",
                         val["hit"], f"{val['dist']:.3f}"])
                line.append(f"[{v}] id={m['id_rate']:.3f} "
                            f"Dice={m['dice_per_vert']:.4f} "
                            f"whole={m['dice_whole']:.4f}")
                if v == PRIMARY:
                    primary_nib = pred_nib
            tqdm.write("  ".join(line))

            nib.save(primary_nib,
                     os.path.join(OUT_DIR, "masks", f"{name}_pred_1mm.nii.gz"))
            if SAVE_PLOTS:
                save_comparison(img_1mm, msk_1mm, primary_nib,
                                os.path.join(OUT_DIR, "plots", f"{name}_sagittal.png"),
                                name)

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            tqdm.write(f"Error processing {name}: {type(e).__name__}: {e}")

    if not results["raw"]:
        print("No volumes processed.")
        return

    # ---------------- Reports ----------------
    paths = {}
    for v in variants:
        paths[v] = write_reports(v, results[v], per_label_rows[v], OUT_DIR,
                                 also_plain=(v == PRIMARY))

    if chain_log:
        with open(os.path.join(OUT_DIR, "chain_log.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["volume", "n_instances", "n_off_column", "path",
                         "argmax_labels", "decoded_labels"])
            wr.writerows(chain_log)

    print("\n" + "=" * 72)
    print(f"VerSe test summary  |  {len(results['raw'])} volumes  |  run '{RUN_NAME}'")
    print("=" * 72)
    print(f"{'':<24}{'id rate':>12}{'Dice/vert':>12}{'Dice/whole':>12}{'spurious':>11}")
    for v in variants:
        r = results[v]
        print(f"{v:<24}{agg(r, 'id_rate')[0] * 100:>11.2f}%"
              f"{agg(r, 'dice_per_vert')[0] * 100:>11.2f}%"
              f"{agg(r, 'dice_whole')[0] * 100:>11.2f}%"
              f"{sum(x['n_spurious'] for x in r):>11}")

    if len(variants) > 1:
        d_id = agg(results["chain"], "id_rate")[0] - agg(results["raw"], "id_rate")[0]
        d_dc = (agg(results["chain"], "dice_per_vert")[0]
                - agg(results["raw"], "dice_per_vert")[0])
        print(f"{'chain - raw':<24}{d_id * 100:>+11.2f}%{d_dc * 100:>+11.2f}%")
        print("\n  Both rows come from the same forward passes, so the difference")
        print("  is the decoder and nothing else.")

    print("\nNot VerSe'20 metrics (no official script exists for these)")
    print(f"  Localisation d_mean  : {agg(results[PRIMARY], 'd_mean')[0]:6.2f} mm")
    if WITH_HAUSDORFF:
        print(f"  Hausdorff distance   : {agg(results[PRIMARY], 'hd')[0]:6.2f} mm")

    rp = results[PRIMARY]
    total_gt = sum(r["n_gt"] for r in rp)
    total_hit = sum(r["n_hits"] for r in rp)
    print("\nBookkeeping")
    print(f"  Vertebrae identified : {total_hit}/{total_gt} across all scans")
    print(f"  GT centroid source   : {used_json_ctd} from VerSe json, "
          f"{len(rp) - used_json_ctd} from mask centres of mass")

    gap = agg(rp, "dice_whole")[0] - agg(rp, "dice_per_vert")[0]
    print(f"\n  Naming gap (whole - per vertebra): {gap * 100:.2f} points")
    print("  A large gap means the bone is found and then mislabelled, so the")
    print("  next win is in identification, not in segmentation.")

    worst = min(rp, key=lambda r: r["dice_per_vert"])
    print(f"\n  Worst volume: {worst['volume']} "
          f"(Dice {worst['dice_per_vert']:.4f}, id.rate {worst['id_rate']:.3f})")
    for v in variants:
        print(f"  [{v}] per-volume {paths[v][0]}")
        print(f"  [{v}] per-label  {paths[v][1]}")

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump({
            "run": RUN_NAME, "model": MODEL_PATH, "architecture": arch,
            "n_volumes": len(rp),
            "scored_at": "1mm isotropic (official VerSe protocol)",
            "variants": {
                v: {"id_rate": agg(results[v], "id_rate")[0],
                    "dice_per_vert": agg(results[v], "dice_per_vert")[0],
                    "dice_whole": agg(results[v], "dice_whole")[0],
                    "n_spurious": int(sum(x["n_spurious"] for x in results[v]))}
                for v in variants
            },
            "primary": PRIMARY,
            "window": list(WINDOW_SIZE), "stride": list(STRIDE),
            "mirror_tta": MIRROR_TTA, "chain_decode": CHAIN_DECODE,
            "bone_crop": BONE_CROP,
            "size_prior": bool(size_prior),
            "hu_window": [MIN_HU, MAX_HU], "img_resample_order": IMG_ORDER,
        }, f, indent=2)


if __name__ == "__main__":
    main()