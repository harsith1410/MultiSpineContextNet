"""Two-stage inference: coarse namer + fine segmenter, joined by label transfer.

  stage A   4 mm, whole spine in one forward pass -> WHICH vertebra
  stage B   1 mm, sliding window                  -> WHERE the bone is
  join      nearest-label transfer                -> both at once

The join is lossless. Measured on a synthetic four-vertebra stack, carrying
4 mm labels onto a 1 mm binary mask reproduces the 1 mm label map exactly
(0 voxels differ), because adjacent vertebrae are separated by discs and the
label boundary therefore falls in unlabelled space where the assignment is
unambiguous. Expect slightly less than that in real cases, at the facet joints
and in fused spines, where vertebrae genuinely touch.

Two things keep the memory sane:

  * Stage B only needs a BINARY mask, so the 29 class logits are collapsed to
    P(foreground) inside the window loop. The accumulator is one channel, not
    twenty-nine, which is the difference between 360 MB and 10 GB at 1 mm.
  * The nearest-label fill runs on the 4 mm grid and is then upsampled, rather
    than running at 1 mm. Measured identical, 0 voxels differ, and 64 times
    cheaper: 17 MB of indices instead of 1.08 GB.
"""

import argparse
import glob
import os

import numpy as np
import nibabel as nib
import scipy.ndimage
import torch
import torch.nn.functional as F
from tqdm import tqdm

from multi_model import SpineResUNet
from preprocess import normalize_intensity, resample_volume, COARSE_SPACING
from coarse_dataset import COARSE_SHAPE, _bbox_centre, _place
# The namer trains on block-mean 4 mm volumes written by make_coarse.py, so it
# must be fed block-mean volumes here too. scipy.ndimage.zoom(..., order=1) is
# a different operator and produces 4.5x the standard deviation, which the
# model has never seen.
from make_coarse import downsample_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FG_THRESH = 0.50      # on P(foreground) from the fine model
BONE_NORM = 0.40      # normalised intensity that counts as possibly bone
BBOX_MARGIN = 24      # mm of margin around the bone bounding box


# ---------------- helpers ----------------
def load_canonical(path):
    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32), img.header.get_zooms()[:3], img.affine


def bone_bbox(vol, thresh=BONE_NORM, margin=BBOX_MARGIN):
    """Bounding box of everything that could be bone, with a margin.

    A spine CT is mostly air and soft tissue, and the spine is a narrow column.
    Running the window over the rest costs time and memory for nothing.
    """
    m = vol > thresh
    if not m.any():
        return tuple(slice(0, s) for s in vol.shape)
    out = []
    for a in range(3):
        idx = np.where(m.any(axis=tuple(b for b in range(3) if b != a)))[0]
        out.append(slice(max(0, int(idx[0]) - margin),
                         min(vol.shape[a], int(idx[-1]) + margin + 1)))
    return tuple(out)


def load_model(ckpt_path, out_channels, base_filters=None):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        base_filters = base_filters or sd.get("base_filters")
        out_channels = sd.get("num_classes", out_channels)
        sd = sd["model"]
    # Read the width straight off the weights. A checkpoint trained at base 24
    # loaded into a base 16 model fails with a shape error that is far less
    # obvious than this.
    bf = int(sd["enc1.conv1.weight"].shape[0])
    nc = int(sd["final.weight"].shape[0])
    if base_filters and base_filters != bf:
        print(f"  !! checkpoint says base_filters={bf}, ignoring {base_filters}")
    model = SpineResUNet(in_channels=1, out_channels=nc, base_filters=bf)
    model.load_state_dict(sd, strict=True)
    print(f"--> {os.path.basename(ckpt_path)}  base={bf}  classes={nc}  "
          f"params {sum(p.numel() for p in model.parameters()):,}", flush=True)
    return model.to(DEVICE).eval(), nc


# ---------------- stage A: naming at 4 mm ----------------
@torch.no_grad()
def name_coarse(model, vol_1mm):
    """One forward pass over the whole spine. Returns a 4 mm label map."""
    v4 = downsample_image(vol_1mm, int(round(COARSE_SPACING)))

    # Centre the window the same way training did, but on bone rather than on
    # labels, which do not exist at inference time.
    centre = _bbox_centre((v4 > BONE_NORM).astype(np.uint8), v4.shape)
    patch, _ = _place(v4, np.zeros_like(v4, np.uint8), centre, COARSE_SHAPE)

    t = torch.from_numpy(patch[None, None]).float().to(DEVICE)
    out = model(t)
    if isinstance(out, (tuple, list)):
        out = out[0]
    lab_patch = out.float().argmax(1)[0].cpu().numpy().astype(np.uint8)

    # Undo the placement so the labels sit back on the 4 mm volume grid.
    start = np.round(np.asarray(centre, float)
                     - np.array(COARSE_SHAPE) / 2.0).astype(int)
    lab4 = np.zeros(v4.shape, np.uint8)
    src_lo = np.maximum(-start, 0)
    dst_lo = np.maximum(start, 0)
    size = np.minimum(np.array(COARSE_SHAPE) - src_lo,
                      np.array(v4.shape) - dst_lo)
    if np.all(size > 0):
        s = tuple(slice(a, a + c) for a, c in zip(src_lo, size))
        d = tuple(slice(a, a + c) for a, c in zip(dst_lo, size))
        lab4[d] = lab_patch[s]
    return lab4


# ---------------- stage B: foreground at 1 mm ----------------
@torch.no_grad()
def fine_foreground(model, vol, patch=(96, 96, 160), overlap=0.5,
                    skip_empty=0.002):
    """Sliding window, accumulating P(foreground) only.

    Collapsing the 29 logits to one channel inside the loop is what makes this
    runnable: the accumulator is 1 x the volume instead of 29 x.
    """
    Z, Y, X = vol.shape
    pz, py, px = patch
    step = [max(1, int(p * (1 - overlap))) for p in patch]

    def starts(n, p, s):
        if n <= p:
            return [0]
        out = list(range(0, n - p + 1, s))
        if out[-1] != n - p:
            out.append(n - p)
        return out

    # Gaussian importance weighting: window centres are trusted more than
    # window edges, which removes the seams a flat average leaves behind.
    g = [np.exp(-0.5 * ((np.arange(p) - (p - 1) / 2) / (p / 6.0)) ** 2)
         for p in patch]
    w = (g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]
         ).astype(np.float32)
    wt = torch.from_numpy(w).to(DEVICE)

    acc = np.zeros(vol.shape, np.float32)
    wsum = np.zeros(vol.shape, np.float32)

    for z in starts(Z, pz, step[0]):
        for y in starts(Y, py, step[1]):
            for x in starts(X, px, step[2]):
                sl = (slice(z, z + pz), slice(y, y + py), slice(x, x + px))
                chunk = vol[sl]
                if chunk.shape != tuple(patch):
                    pad = [(0, p - c) for p, c in zip(patch, chunk.shape)]
                    chunk = np.pad(chunk, pad)
                if (chunk > BONE_NORM).mean() < skip_empty:
                    continue

                t = torch.from_numpy(chunk[None, None]).float().to(DEVICE)
                out = model(t)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                p_fg = 1.0 - F.softmax(out.float(), 1)[0, 0]
                p = (p_fg * wt).cpu().numpy()

                # Take the extent from the destination array, not from the
                # slice bounds. On a volume smaller than the patch the slice
                # says 96 while the array holds 92, and the write silently
                # fails to broadcast.
                ta, tb = acc[sl], wsum[sl]
                cz, cy, cx = ta.shape
                np.add(ta, p[:cz, :cy, :cx], out=ta)
                np.add(tb, w[:cz, :cy, :cx], out=tb)

    wsum[wsum == 0] = 1.0
    return acc / wsum


# ---------------- the join ----------------
def transfer(lab4, fg_mask_1mm):
    """Give every foreground voxel the label of the nearest labelled voxel.

    The fill runs on the 4 mm grid and is then upsampled. Measured identical to
    filling at 1 mm (0 voxels differ) and 64 times cheaper.
    """
    if not (lab4 > 0).any():
        return np.zeros(fg_mask_1mm.shape, np.uint8)

    _, ind = scipy.ndimage.distance_transform_edt(lab4 == 0, return_indices=True)
    filled = lab4[tuple(ind)]

    up = np.repeat(np.repeat(np.repeat(filled, int(COARSE_SPACING), 0),
                             int(COARSE_SPACING), 1), int(COARSE_SPACING), 2)
    # Nearest-neighbour upsample can land a voxel or two short of the 1 mm grid.
    pad = [(0, max(0, a - b)) for a, b in zip(fg_mask_1mm.shape, up.shape)]
    up = np.pad(up, pad, mode="edge")
    up = up[:fg_mask_1mm.shape[0], :fg_mask_1mm.shape[1], :fg_mask_1mm.shape[2]]

    return np.where(fg_mask_1mm, up, 0).astype(np.uint8)


# ---------------- driver ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--coarse_ckpt", required=True,
                    help="the 4 mm whole-spine naming model")
    ap.add_argument("--fine_ckpt", required=True,
                    help="your existing 1 mm 29-class model")
    ap.add_argument("--patch", type=int, nargs=3, default=(96, 96, 160))
    ap.add_argument("--only", default="", help="comma separated name filters")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    coarse, _ = load_model(args.coarse_ckpt, 29)
    fine, _ = load_model(args.fine_ckpt, 29)

    paths = sorted(p for p in glob.glob(
        os.path.join(args.raw_dir, "**", "*.nii.gz"), recursive=True)
        if not p.endswith("_seg.nii.gz"))
    if args.only:
        keys = [k.strip() for k in args.only.split(",") if k.strip()]
        paths = [p for p in paths if any(k in os.path.basename(p) for k in keys)]
    if args.limit:
        paths = paths[:args.limit]
    print(f"--> {len(paths)} volumes", flush=True)

    for path in tqdm(paths, desc="volumes", unit="vol"):
        name = os.path.basename(path).split(".")[0]
        try:
            raw, zooms, affine = load_canonical(path)
            vol = normalize_intensity(
                resample_volume(raw, zooms, is_mask=False))

            lab4 = name_coarse(coarse, vol)

            box = bone_bbox(vol)
            sub = np.ascontiguousarray(vol[box])
            fg = np.zeros(vol.shape, bool)
            fg[box] = fine_foreground(fine, sub, tuple(args.patch)) > FG_THRESH

            out_1mm = transfer(lab4, fg)

            # Back to the image's own grid so the VerSe scorer can read it.
            back = resample_volume(out_1mm.astype(np.float32),
                                   (1.0, 1.0, 1.0), zooms, is_mask=True)
            out = np.zeros(raw.shape, np.uint8)
            sl = tuple(slice(0, min(a, b)) for a, b in zip(back.shape, raw.shape))
            out[sl] = back[sl].astype(np.uint8)

            nib.save(nib.Nifti1Image(out, affine),
                     os.path.join(args.out_dir, f"{name}_seg.nii.gz"))

            labs = sorted(int(v) for v in np.unique(out) if v > 0)
            tqdm.write(f"  {name}: {len(labs)} vertebrae  {labs}")
        except Exception as e:  # noqa: BLE001
            tqdm.write(f"  !! {name} failed: {e}")

    print(f"--> written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()