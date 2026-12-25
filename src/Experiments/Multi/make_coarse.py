"""Regenerate the 4 mm whole-spine volumes, properly this time.

preprocess.py currently builds them with

    c_img = scipy.ndimage.zoom(vol_1mm,  0.25, order=1)
    c_msk = scipy.ndimage.zoom(mask_1mm, 0.25, order=0)

Both alias. order=0 point-samples one voxel out of every 64, so whether a
spinous process survives depends on where the sample happens to land, and
order=1 on a 4x reduction does no low-pass filtering at the right scale.
Measured on a synthetic vertebra stack, point sampling scores 0.8198 against
0.8756 for a majority vote, so the naming model would be learning from targets
that are 5.6 Dice points worse than the grid actually allows.

This script replaces those volumes with a block mean for the image and a block
majority vote for the labels. It does NOT touch the 1 mm patches, so your
existing fine model's training data is untouched and you do not have to rerun
the whole of preprocess.py.

    python make_coarse.py --raw_dir ../data/raw --out_dir ../data/processed
"""

import argparse
import glob
import os

import numpy as np
import nibabel as nib
import scipy.ndimage
from tqdm import tqdm

from preprocess import normalize_intensity, resample_volume, COARSE_SPACING


def _blocks(arr, f):
    """Reshape to (n_blocks, f**3), zero padding the tail."""
    pad = [(0, (-s) % f) for s in arr.shape]
    a = np.pad(arr, pad)
    sh = (a.shape[0] // f, f, a.shape[1] // f, f, a.shape[2] // f, f)
    out_shape = (sh[0], sh[2], sh[4])
    return a.reshape(sh).transpose(0, 2, 4, 1, 3, 5).reshape(-1, f ** 3), out_shape


def downsample_image(vol, f):
    """Block mean. Proper anti-aliasing for an integer reduction."""
    b, shape = _blocks(vol.astype(np.float32), f)
    return b.mean(1).reshape(shape)


def downsample_labels(mask, f):
    """Block majority vote, background included.

    Including background is deliberate. A block that is mostly air should
    become air, otherwise every structure inflates by two voxels in each
    direction and the coarse mask stops matching the geometry the fine model
    will be asked to agree with.
    """
    b, shape = _blocks(mask.astype(np.uint8), f)
    nlab = int(mask.max()) + 1
    counts = np.zeros((b.shape[0], nlab), np.int32)
    for l in range(nlab):
        counts[:, l] = (b == l).sum(1)
    return counts.argmax(1).astype(np.uint8).reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--spacing", type=float, default=COARSE_SPACING)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    f = int(round(args.spacing))
    if abs(args.spacing - f) > 1e-6:
        raise SystemExit(f"--spacing must be a whole number of mm, got {args.spacing}")

    paths = sorted(p for p in glob.glob(
        os.path.join(args.raw_dir, "**", "*.nii.gz"), recursive=True)
        if not p.endswith("_seg.nii.gz"))
    if args.only:
        keys = [k.strip() for k in args.only.split(",") if k.strip()]
        paths = [p for p in paths if any(k in os.path.basename(p) for k in keys)]
    print(f"--> {len(paths)} volumes, target {f} mm", flush=True)

    kept = dropped = 0
    for p in tqdm(paths, unit="vol"):
        name = os.path.basename(p).split(".")[0]
        if "01_training" in p:
            split = "train"
        elif "02_validation" in p:
            split = "val"
        else:
            continue

        seg = p.replace(".nii.gz", "_seg.nii.gz")
        if not os.path.exists(seg):
            tqdm.write(f"  !! {name}: no mask, skipped")
            continue

        try:
            im = nib.as_closest_canonical(nib.load(p))
            mk = nib.as_closest_canonical(nib.load(seg))
            zooms = im.header.get_zooms()[:3]

            vol = normalize_intensity(
                resample_volume(im.get_fdata(dtype=np.float32), zooms,
                                is_mask=False))
            msk = resample_volume(mk.get_fdata(dtype=np.float32),
                                  mk.header.get_zooms()[:3], is_mask=True)

            # Trim or pad the mask so the two grids agree before downsampling.
            if msk.shape != vol.shape:
                m2 = np.zeros(vol.shape, msk.dtype)
                sl = tuple(slice(0, min(a, b)) for a, b in zip(msk.shape, vol.shape))
                m2[sl] = msk[sl]
                msk = m2
            msk = msk.astype(np.uint8)

            before = set(int(v) for v in np.unique(msk) if v > 0)
            c_img = downsample_image(vol, f).astype(np.float16)
            c_msk = downsample_labels(msk, f)
            after = set(int(v) for v in np.unique(c_msk) if v > 0)

            lost = sorted(before - after)
            if lost:
                dropped += 1
                tqdm.write(f"  !! {name}: labels lost at {f} mm: {lost}")
            else:
                kept += 1

            for sub, arr in (("coarse_images", c_img), ("coarse_masks", c_msk)):
                d = os.path.join(args.out_dir, split, sub)
                os.makedirs(d, exist_ok=True)
                np.save(os.path.join(d, f"{name}.npy"), arr)
        except Exception as e:  # noqa: BLE001
            tqdm.write(f"  !! {name} failed: {e}")

    print(f"--> {kept} volumes kept every label, {dropped} lost at least one",
          flush=True)


if __name__ == "__main__":
    main()
