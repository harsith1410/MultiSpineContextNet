"""Preprocessing for the sagittal 2D pipeline. Standalone.

Nothing here is shared with the 3D patch pipeline. Drop this in its own folder
and it runs on the raw VerSe tree alone.

WHY SAGITTAL
------------
After nib.as_closest_canonical the axes are (LR, PA, IS), so slicing along
axis 0 gives a (PA, IS) image: the spine in profile, the whole visible chain in
one picture, with rib shadows on the off-midline slices.

A 3D patch is 160 mm along IS, about six vertebrae, so a 3D model CANNOT see
the whole chain however it is trained. That is why naming fails by relocating
the entire chain on hard scans: nothing in a six-vertebra window says WHERE
along the spine it is looking. A sagittal image holds ten to twenty-five
vertebrae and a 2D encoder with enough poolings covers all of them.

It also multiplies the data. 107 training spines become ten to twenty thousand
labelled images. Be honest about what that is worth: adjacent sagittal slices
are highly correlated, so the effective sample size is nearer 107 spines times
a handful of distinct views. The real gains are regularisation and access to a
2D backbone far larger than anything trainable in 3D.

TWO MODES, AND THE TRADE BETWEEN THEM
-------------------------------------
    --mode seg    1 mm, canvas 256 x 704, four poolings.
                  For a single 2D U-Net doing segmentation AND naming, then
                  recombining. Boundaries are scored at 1 mm by the official
                  VerSe protocol, so a coarser grid would quantise them and
                  cost real Dice.

    --mode name   3 mm, canvas 96 x 256, four poolings.
                  For naming only, behind the 3D band segmenter. Boundaries
                  come from that model, so the budget goes to context instead
                  of precision and the receptive field covers the spine easily.

PAD, NEVER RESIZE
-----------------
Absolute scale is an anatomical cue: C5 is about 15 mm tall, L3 about 25 mm,
and pitch runs 17 mm cervical to 35 mm lumbar. Resizing every scan to a fixed
pixel canvas destroys exactly the signal that says where along the spine the
field of view sits. Everything is cropped to the spine and padded to a fixed
MILLIMETRE canvas.

WHAT LANDS ON DISK
------------------
One block per volume, not one file per slice:

    sagittal/{case}_img.npy    (LR, PA, IS) uint8, cropped to the spine
    sagittal/{case}_msk.npy    (LR, PA, IS) uint8, 29 classes
    sagittal_meta.json         spacing, canvas, crop and slice range per case

Per-slice files would be 20 GB at 1 mm and would bake the channel count and
canvas into the data. Blocks are a few gigabytes and leave both as Dataset-time
decisions, so changing SAG_CHANNELS costs nothing. Call make_slice() from your
Dataset to cut a training sample.

USAGE
-----
    python preprocess.py --probe              # size the canvas, write nothing
    python preprocess.py --mode seg
    python preprocess.py --mode name
    python preprocess.py --self-test
"""

import argparse
import glob
import hashlib
import json
import os

import numpy as np
import nibabel as nib
import scipy.ndimage
from tqdm import tqdm

RAW_DATA_DIR = os.environ.get("RAW_DATA_DIR", "../../../data/raw")
OUT_DIR = os.environ.get("SAG_DIR", "../../../data/processed_sagittal")

# Must match whatever the inference path uses. The 3D pipeline trained on this
# window; a mismatch silently invalidates every prediction.
MIN_HU, MAX_HU = -1000, 2000

MODES = {
    # spacing is (LR, PA, IS). LR stays at 1 mm in both modes so a volume
    # yields a hundred-plus slices rather than a handful.
    # pools must match multi_model.POOLS. The canvas only has to divide by
    # 2**pools, so 6 did not trip the assert, but it made the metadata lie and
    # made --probe round its recommendation to the wrong multiple.
    "seg":  {"spacing": (1.0, 1.0, 1.0), "canvas": (256, 704), "pools": 4},
    "name": {"spacing": (1.0, 3.0, 3.0), "canvas": (96, 256),  "pools": 4},
}

SAG_MARGIN_MM = 24.0      # around the spine bounding box, in PA and IS
SAG_MIN_FRAC = 0.05       # a slice is "spine" if it holds this much of the best
SAG_SIDE_SLICES = 12      # extra slices either side, so the ribs come along
SAG_CHANNELS = 5          # odd; the centre channel is the labelled slice
SAG_CHANNEL_STRIDE = 2    # in LR voxels, 1 mm each


# ------------------------------------------------------------------- volume

def load_nifti(path):
    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32), img.header.get_zooms()


def resample(data, zooms, target, is_mask=False):
    factor = np.array(zooms[:3], np.float64) / np.array(target, np.float64)
    new_shape = np.round(np.array(data.shape) * factor)
    return scipy.ndimage.zoom(data, new_shape / np.array(data.shape),
                              order=0 if is_mask else 1)


def to_uint8(vol):
    """Normalised intensity as uint8.

    1/255 of a 3000 HU window is about 12 HU, far finer than anything that
    distinguishes bone from soft tissue, and it quarters the disk against
    float16 for a block that is mostly air.
    """
    v = np.clip(vol, MIN_HU, MAX_HU)
    v -= MIN_HU
    v *= 255.0 / (MAX_HU - MIN_HU)
    return v.astype(np.uint8)


def spine_window(mask, margin_mm=SAG_MARGIN_MM, spacing=(1.0, 1.0, 1.0)):
    """PA and IS crop around the labelled spine, plus a margin.

    A whole-body scan is mostly not spine. verse573 is 500 x 500 x 1731 at
    1 mm; cropping to the spine is what lets one fixed canvas hold every case
    without resizing anything.
    """
    out = {}
    for ax in (1, 2):
        axes = tuple(b for b in range(3) if b != ax)
        idx = np.flatnonzero(mask.any(axis=axes))
        if idx.size == 0:
            return None
        m = int(round(margin_mm / spacing[ax]))
        out[ax] = (max(0, int(idx[0]) - m),
                   min(mask.shape[ax], int(idx[-1]) + m + 1))
    return out


def slice_range(mask, min_frac=SAG_MIN_FRAC, side=SAG_SIDE_SLICES):
    """Which sagittal slices to keep, widened for the rib-bearing ones.

    The lateral slices are not padding to be cropped away. Ribs are the only
    locally visible evidence separating thoracic from lumbar, and the last rib
    is the landmark that pins the whole chain.
    """
    per = (mask > 0).sum(axis=(1, 2))
    best = int(per.max()) if per.size else 0
    if best == 0:
        return None
    keep = np.flatnonzero(per >= max(1, min_frac * best))
    return (max(0, int(keep[0]) - side),
            min(mask.shape[0], int(keep[-1]) + side + 1))


# -------------------------------------------------------------- slice cutter

def place(arr2d, canvas, pad_value=0):
    """Centre a (PA, IS) image on the canvas; centre-crop what does not fit."""
    out = np.full(canvas, pad_value, arr2d.dtype)
    src, dst = [], []
    for n_src, n_dst in zip(arr2d.shape, canvas):
        if n_src <= n_dst:
            o = (n_dst - n_src) // 2
            src.append(slice(0, n_src))
            dst.append(slice(o, o + n_src))
        else:
            o = (n_src - n_dst) // 2
            src.append(slice(o, o + n_dst))
            dst.append(slice(0, n_dst))
    out[tuple(dst)] = arr2d[tuple(src)]
    return out


def make_slice(img_block, msk_block, x, canvas, channels=SAG_CHANNELS,
               stride=SAG_CHANNEL_STRIDE):
    """Cut one training sample. Call this from your Dataset.

    Returns (image (channels, *canvas) float32 in [0, 1],
             target (*canvas) int64).

    The channels span (channels - 1) * stride millimetres of LR, so the default
    five at stride two reaches 8 mm either side of the labelled slice. A single
    1 mm slice is thin and noisy, and the midline one shows no ribs at all.
    """
    half = channels // 2
    n = img_block.shape[0]
    img = np.stack([
        place(img_block[int(np.clip(x + (j - half) * stride, 0, n - 1))],
              canvas, 0)
        for j in range(channels)
    ]).astype(np.float32) / 255.0
    tgt = place(msk_block[x], canvas, 0).astype(np.int64)
    return img, tgt


# -------------------------------------------------------------------- build

def _cases(raw_dir, limit=0):
    cts = []
    for pat in ("**/*_ct.nii.gz", "**/*_ct.nii"):
        cts.extend(glob.glob(os.path.join(raw_dir, pat), recursive=True))
    out = []
    for ct in sorted(set(cts)):
        stem = ct[:-len("_ct.nii.gz")] if ct.endswith("_ct.nii.gz") else ct[:-len("_ct.nii")]
        msk = None
        for cand in ([stem + "_seg-vert_msk.nii.gz", stem + "_seg-vert_msk.nii"]
                     + sorted(glob.glob(stem + "*msk.nii*"))
                     + sorted(glob.glob(stem + "*seg*.nii*"))):
            if os.path.exists(cand):
                msk = cand
                break
        if msk:
            out.append({"name": os.path.basename(stem), "ct": ct, "msk": msk})
    if not out:                                   # flat name.nii.gz layout
        for ct in sorted(glob.glob(os.path.join(raw_dir, "**/*.nii.gz"),
                                   recursive=True)):
            if ct.endswith("_seg.nii.gz") or "_msk" in ct or "_seg-" in ct:
                continue
            seg = ct[:-len(".nii.gz")] + "_seg.nii.gz"
            if os.path.exists(seg):
                out.append({"name": os.path.basename(ct)[:-len(".nii.gz")],
                            "ct": ct, "msk": seg})
    return out[:limit] if limit else out


# Fraction of the 01_training spines held out as a real validation set.
VAL_FRAC = float(os.environ.get("VAL_FRAC", 0.20))
SPLIT_SEED = os.environ.get("SPLIT_SEED", "verse2020")


def _split_of(path, name=None):
    """Assign a case to train, val or test.

    02_validation is the TEST set and nothing is selected on it. Routing it to
    'val', as this did before, makes it both the checkpoint selector and the
    reported score. That is the fault that made the band pipeline's numbers
    unquotable, and it would make these equally so.

    Validation therefore comes out of 01_training, chosen by a hash of the case
    name. Hashing rather than shuffling means the split is identical on every
    machine and every rerun, with no state to carry, and adding or removing a
    case never reshuffles the others.
    """
    p = path.replace("\\", "/")
    if "02_validation" in p:
        return "test"
    if "01_training" not in p:
        return None
    return split_for(name if name is not None else os.path.basename(p))


def split_for(name):
    """train or val for a case NAME, hashed. Used by build and by resplit."""
    h = hashlib.sha1((SPLIT_SEED + "|" + name).encode()).digest()
    return "val" if int.from_bytes(h[:4], "big") / 2 ** 32 < VAL_FRAC else "train"


def build(mode="seg", raw_dir=RAW_DATA_DIR, out_dir=OUT_DIR, limit=0):
    cfg = MODES[mode]
    spacing, canvas = cfg["spacing"], cfg["canvas"]
    assert all(c % (2 ** cfg["pools"]) == 0 for c in canvas), (
        f"canvas {canvas} must be divisible by {2 ** cfg['pools']} for "
        f"{cfg['pools']} poolings")

    cases = _cases(raw_dir, limit)
    print(f"--> {len(cases)} cases under {raw_dir}")
    print(f"--> mode '{mode}': spacing {spacing} mm, canvas {canvas} "
          f"= {canvas[0]*spacing[1]:.0f} x {canvas[1]*spacing[2]:.0f} mm, "
          f"{cfg['pools']} poolings")
    print(f"--> {SAG_CHANNELS} channels spanning "
          f"{(SAG_CHANNELS-1)*SAG_CHANNEL_STRIDE*spacing[0]:.0f} mm of LR\n")

    meta = {"mode": mode, "spacing": list(spacing), "canvas": list(canvas),
            "pools": cfg["pools"], "min_hu": MIN_HU, "max_hu": MAX_HU,
            "margin_mm": SAG_MARGIN_MM, "min_frac": SAG_MIN_FRAC,
            "side_slices": SAG_SIDE_SLICES,
            "default_channels": SAG_CHANNELS,
            "default_channel_stride": SAG_CHANNEL_STRIDE,
            "axis_order": "LR, PA, IS (RAS after as_closest_canonical)",
            "slice_axis": 0, "image_axes": "PA, IS", "cases": {}}
    n_slices = 0
    n_bytes = 0

    for case in tqdm(cases):
        split = _split_of(case["msk"], case["name"])
        if split is None:
            continue
        try:
            vol, vz = load_nifti(case["ct"])
            msk, mz = load_nifti(case["msk"])

            vol = resample(vol, vz, spacing, is_mask=False)
            msk = resample(msk, mz, spacing, is_mask=True)
            if msk.shape != vol.shape:               # trim or pad to match
                m2 = np.zeros(vol.shape, msk.dtype)
                sl = tuple(slice(0, min(a, b)) for a, b in zip(msk.shape, vol.shape))
                m2[sl] = msk[sl]
                msk = m2
            msk = np.rint(msk).astype(np.int16)
            msk[msk < 0] = 0

            win = spine_window(msk, SAG_MARGIN_MM, spacing)
            rng_ = slice_range(msk)
            if win is None or rng_ is None:
                print(f"  !! {case['name']}: no labels, skipped")
                continue
            pa, iz = win[1], win[2]
            lo, hi = rng_

            img_b = to_uint8(vol[lo:hi, pa[0]:pa[1], iz[0]:iz[1]])
            msk_b = msk[lo:hi, pa[0]:pa[1], iz[0]:iz[1]].astype(np.uint8)
            del vol, msk

            d = os.path.join(out_dir, split, "sagittal")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"{case['name']}_img.npy"), img_b)
            np.save(os.path.join(d, f"{case['name']}_msk.npy"), msk_b)

            labs = sorted(int(v) for v in np.unique(msk_b) if v > 0)
            meta["cases"][case["name"]] = {
                "split": split, "shape": list(map(int, img_b.shape)),
                "n_slices": int(hi - lo), "labels": labs,
                "pa_crop": [int(pa[0]), int(pa[1])],
                "is_crop": [int(iz[0]), int(iz[1])],
                "lr_range": [int(lo), int(hi)],
                "exceeds_canvas": bool(img_b.shape[1] > canvas[0]
                                       or img_b.shape[2] > canvas[1]),
            }
            n_slices += int(hi - lo)
            n_bytes += img_b.nbytes + msk_b.nbytes
            del img_b, msk_b

        except Exception as e:  # noqa: BLE001
            print(f"  !! {case['name']}: {type(e).__name__}: {e}")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"sagittal_meta_{mode}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    counts = {k: sum(1 for c in meta["cases"].values() if c["split"] == k)
              for k in ("train", "val", "test")}
    over = sum(1 for c in meta["cases"].values() if c["exceeds_canvas"])
    print(f"\n--> {len(meta['cases'])} volumes ({counts['train']} train, "
          f"{counts['val']} val, {counts['test']} test)")
    print(f"--> val is held out of 01_training at {VAL_FRAC:.0%}; "
          f"02_validation is the TEST set and nothing is selected on it")
    print(f"--> {n_slices:,} sagittal slices available "
          f"({n_slices / max(len(meta['cases']), 1):.0f} per volume)")
    print(f"--> {n_bytes / 1e9:.2f} GB on disk")
    if over:
        print(f"!!  {over} volumes exceed canvas {canvas} and will be "
              f"centre-cropped. Run --probe and raise it.")
    print(f"--> {out_dir}/sagittal_meta_{mode}.json")


def probe(raw_dir=RAW_DATA_DIR, mode="seg", limit=0):
    """Size the canvas from the data, write nothing."""
    cfg = MODES[mode]
    spacing, canvas = cfg["spacing"], cfg["canvas"]
    pa_mm, is_mm, n_sl, n_lab = [], [], [], []
    for case in tqdm(_cases(raw_dir, limit), desc="probe"):
        if _split_of(case["msk"], case["name"]) is None:
            continue
        try:
            msk, mz = load_nifti(case["msk"])
            msk = np.rint(resample(msk, mz, spacing, is_mask=True)).astype(np.int16)
            msk[msk < 0] = 0
            win = spine_window(msk, SAG_MARGIN_MM, spacing)
            rng_ = slice_range(msk)
            if win is None or rng_ is None:
                continue
            pa_mm.append((win[1][1] - win[1][0]) * spacing[1])
            is_mm.append((win[2][1] - win[2][0]) * spacing[2])
            n_sl.append(rng_[1] - rng_[0])
            n_lab.append(len(np.unique(msk[msk > 0])))
        except Exception as e:  # noqa: BLE001
            print(f"  !! {case['name']}: {e}")

    if not pa_mm:
        print("no cases probed")
        return
    q = lambda a, p: float(np.percentile(a, p))  # noqa: E731
    print(f"\n--- {len(pa_mm)} cases, mode '{mode}' at {spacing} mm ---")
    print(f"{'':<22}{'p50':>9}{'p90':>9}{'p99':>9}{'max':>9}")
    for name, a in (("spine PA extent mm", pa_mm), ("spine IS extent mm", is_mm),
                    ("slices per volume", n_sl), ("labels per volume", n_lab)):
        print(f"{name:<22}{q(a,50):>9.0f}{q(a,90):>9.0f}{q(a,99):>9.0f}{max(a):>9.0f}")

    step = 2 ** cfg["pools"]
    need = (q(pa_mm, 99) / spacing[1], q(is_mm, 99) / spacing[2])
    rec = tuple(int(np.ceil(n / step) * step) for n in need)
    over = sum(1 for p, i in zip(pa_mm, is_mm)
               if p / spacing[1] > canvas[0] or i / spacing[2] > canvas[1])
    print(f"\n  canvas is {canvas} = {canvas[0]*spacing[1]:.0f} x "
          f"{canvas[1]*spacing[2]:.0f} mm")
    print(f"  p99 needs {tuple(int(np.ceil(n)) for n in need)}, "
          f"rounded to a multiple of {step}: {rec}")
    print(f"  {over}/{len(pa_mm)} cases would be centre-cropped")
    print(f"  {sum(n_sl):,} slices total, {np.mean(n_lab):.1f} labels in an "
          f"average volume")
    print(f"\n  for comparison a 160 mm 3D patch holds about 6 labels, which is "
          f"why\n  a 3D model cannot see the whole chain.")


# ---------------------------------------------------------------- self test

def self_test():
    ok = 0
    D, H, W = 80, 70, 300
    vol = np.full((D, H, W), -900.0, np.float32)
    msk = np.zeros((D, H, W), np.int16)
    for k in range(9):
        z0 = 20 + k * 28
        vol[30:50, 25:45, z0:z0 + 24] = 900.0
        msk[30:50, 25:45, z0:z0 + 24] = 8 + k
        if k < 6:                                    # ribs on the thoracic ones
            vol[12:30, 30:36, z0 + 8:z0 + 14] = 700.0
            vol[50:68, 30:36, z0 + 8:z0 + 14] = 700.0

    win = spine_window(msk, 24.0, (1.0, 1.0, 1.0))
    assert win[1] == (1, 69) and win[2] == (0, 292), win
    print(f"  ok  spine_window crops to the spine plus margin: {win}"); ok += 1

    rng_ = slice_range(msk)
    assert rng_ == (18, 62), rng_
    print(f"  ok  slice_range keeps {rng_[1]-rng_[0]} slices: the 20-wide spine "
          f"plus 12 either side for ribs"); ok += 1

    pa, iz = win[1], win[2]
    img_b = to_uint8(vol[rng_[0]:rng_[1], pa[0]:pa[1], iz[0]:iz[1]])
    msk_b = msk[rng_[0]:rng_[1], pa[0]:pa[1], iz[0]:iz[1]].astype(np.uint8)
    assert img_b.dtype == np.uint8 and img_b.shape == msk_b.shape
    print(f"  ok  block {img_b.shape} uint8, {img_b.nbytes/1e6:.1f} MB image"); ok += 1

    canvas = (96, 320)
    img, tgt = make_slice(img_b, msk_b, img_b.shape[0] // 2, canvas)
    assert img.shape == (5, *canvas) and tgt.shape == canvas
    assert img.dtype == np.float32 and 0.0 <= img.min() and img.max() <= 1.0
    print(f"  ok  make_slice -> image {img.shape} in [0,1], target {tgt.shape}"); ok += 1

    labs = sorted(int(v) for v in np.unique(tgt) if v > 0)
    assert len(labs) == 9, labs
    print(f"  ok  one sagittal image holds {len(labs)}/9 vertebrae: {labs}"); ok += 1
    assert len(labs) > 6, "should beat a 160 mm 3D patch's ~6"

    # lateral slices are kept and are not blank: that is the rib evidence
    lat, _ = make_slice(img_b, msk_b, 2, canvas)
    assert lat.max() > 0.5, "lateral slice looks empty"
    print(f"  ok  a lateral slice is kept and carries signal "
          f"(max {lat.max():.2f})"); ok += 1

    # padding, not resizing: a smaller spine must occupy fewer rows
    small = np.zeros((D, H, W), np.int16)
    small[35:45, 30:40, 100:160] = 8
    w2 = spine_window(small, 24.0, (1.0, 1.0, 1.0))
    sb = small[:, w2[1][0]:w2[1][1], w2[2][0]:w2[2][1]].astype(np.uint8)
    _, t2 = make_slice(img_b[:sb.shape[0]], sb, 40, canvas)
    big_rows = int((tgt > 0).any(axis=1).sum())
    small_rows = int((t2 > 0).any(axis=1).sum())
    assert small_rows < big_rows, (small_rows, big_rows)
    print(f"  ok  absolute scale survives: smaller spine fills {small_rows} rows "
          f"against {big_rows}"); ok += 1

    # over-long input is centre-cropped, never squashed
    out = place(np.ones((40, 900), np.uint8), (96, 320))
    assert out.shape == (96, 320) and out.sum() == 40 * 320
    print("  ok  an over-long image is centre-cropped to the canvas"); ok += 1

    # channel span is what the docstring claims
    i2, _ = make_slice(img_b, msk_b, 20, canvas, channels=5, stride=2)
    assert i2.shape[0] == 5
    for name, cfg in MODES.items():
        assert all(c % (2 ** cfg["pools"]) == 0 for c in cfg["canvas"]), name
    print(f"  ok  both mode canvases divide by their pooling factor"); ok += 1

    # empty volume
    assert spine_window(np.zeros((8, 8, 8), np.int16)) is None
    assert slice_range(np.zeros((8, 8, 8), np.int16)) is None
    print("  ok  a volume with no labels returns None rather than crashing"); ok += 1

    print(f"\n{ok}/10 passed")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="seg", choices=sorted(MODES))
    ap.add_argument("--raw", default=RAW_DATA_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        raise SystemExit(0 if self_test() else 1)
    if a.probe:
        probe(a.raw, a.mode, a.limit)
    else:
        build(a.mode, a.raw, a.out, a.limit)