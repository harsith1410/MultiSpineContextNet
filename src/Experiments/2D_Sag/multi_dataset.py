"""Dataset over the sagittal blocks written by preprocess_sagittal.py.

Blocks, not per-slice files, so SAG_CHANNELS and the canvas stay Dataset-time
decisions. Slices are cut on the fly by make_slice().

AUGMENTATION, AND THE TWO AXES YOU MUST NEVER FLIP
--------------------------------------------------
The image is (PA, IS). Flipping IS turns C1 into L5 and silently destroys every
label. Flipping PA swaps anterior for posterior, and a vertebral body is not
symmetric front to back, so that is anatomically false too.

The one safe mirror is LEFT-RIGHT, and in this layout LR is the channel axis,
so mirroring is a reversal of the channel order. Vertebra shape is mirror
symmetric about the midline, which makes it label-preserving.

ON SCALING
----------
Absolute size is one of the few cues that says WHERE along the spine the field
of view sits: C5 is about 15 mm tall, L3 about 25 mm. Scaling augmentation
erodes exactly that signal. It is kept anyway, at nnU-Net's 0.85 to 1.25,
because real patients differ in size by about that much and a model that has
never seen the variation will not survive it. If the namer turns out to
relocate chains, narrowing SCALE_RANGE is the first thing to try.

USAGE
-----
    from multi_dataset import SagittalDataset
    ds = SagittalDataset("train", transform=True)
    img, tgt = ds[0]            # (C, H, W) float32, (H, W) int64

    python multi_dataset.py train      # inspect, time, and sanity-check
"""

import glob
import json
import os

import numpy as np
import scipy.ndimage as ndi
import torch
from torch.utils.data import Dataset

from preprocess import make_slice, SAG_CHANNELS, SAG_CHANNEL_STRIDE

SAG_DIR = os.environ.get("SAG_DIR", "../../../data/processed_sagittal")
MODE = os.environ.get("SAG_MODE", "seg")

# Probabilities are per sample, matching the 3D pipeline's schedule.
P_MIRROR = 0.50        # channel reversal, i.e. a left-right mirror
P_AFFINE = 0.30        # rotation and isotropic scaling in one resampling pass
P_GAMMA = 0.30
P_BRIGHT = 0.30
P_CONTRAST = 0.20
P_NOISE = 0.15
P_BLUR = 0.15

ROT_DEG = 10.0
SCALE_RANGE = (0.85, 1.25)
GAMMA_RANGE = (0.70, 1.50)
BRIGHT_RANGE = (-0.10, 0.10)
CONTRAST_RANGE = (0.75, 1.30)
NOISE_SD = 0.02
BLUR_SIGMA = (0.5, 1.2)


def _affine(img, tgt, rng):
    """One resampling pass for rotation and scale, applied to every channel.

    img is (C, H, W). Running affine_transform on the 3-D array with an
    identity row for the channel axis applies the SAME 2-D transform to all
    channels in one call, instead of C separate calls over 180k pixels each.

    scipy maps OUTPUT coordinates to INPUT coordinates, so the matrix here is
    the inverse of the transform being simulated: scaling the patient up by s
    means dividing by s.
    """
    h, w = img.shape[1:]
    a = np.deg2rad(rng.uniform(-ROT_DEG, ROT_DEG))
    s = float(rng.uniform(*SCALE_RANGE))
    ca, sa = np.cos(a) / s, np.sin(a) / s

    m = np.array([[1.0, 0.0, 0.0],
                  [0.0, ca, -sa],
                  [0.0, sa, ca]])
    centre = np.array([0.0, (h - 1) / 2.0, (w - 1) / 2.0])
    offset = centre - m @ centre

    out_i = ndi.affine_transform(img, m, offset=offset, order=1,
                                 mode="constant", cval=0.0,
                                 output_shape=img.shape)
    out_t = ndi.affine_transform(tgt, m[1:, 1:], offset=offset[1:], order=0,
                                 mode="constant", cval=0,
                                 output_shape=tgt.shape)
    return out_i.astype(np.float32), out_t.astype(tgt.dtype)


class SagittalDataset(Dataset):
    """One sample is one sagittal slice, with its neighbours as channels."""

    def __init__(self, split="train", root=None, mode=MODE, transform=False,
                 channels=SAG_CHANNELS, stride=SAG_CHANNEL_STRIDE,
                 canvas=None, seed=0, limit_cases=0):
        self.root = root if root is not None else SAG_DIR
        self.split = split
        self.transform = transform
        self.channels = int(channels)
        self.stride = int(stride)
        self.seed = seed
        self._rng = None
        self._cache = {}

        meta_path = os.path.join(self.root, f"sagittal_meta_{mode}.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"no {meta_path}. Build it with:\n"
                f"    python preprocess_sagittal.py --mode {mode}")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.canvas = tuple(canvas or self.meta["canvas"])
        self.spacing = tuple(self.meta["spacing"])

        d = os.path.join(self.root, split, "sagittal")
        imgs = sorted(glob.glob(os.path.join(d, "*_img.npy")))
        if not imgs:
            raise FileNotFoundError(f"no blocks under {d}")
        cases = [os.path.basename(p)[:-len("_img.npy")] for p in imgs]
        if limit_cases:
            cases = cases[:limit_cases]

        # (case, slice index) pairs. The block already holds only the slices
        # preprocess kept, so every index here is a usable slice.
        self.index = []
        self.shapes = {}
        for c in cases:
            n = int(np.load(os.path.join(d, f"{c}_img.npy"),
                            mmap_mode="r").shape[0])
            self.shapes[c] = n
            self.index.extend((c, x) for x in range(n))
        self.dir = d
        self.cases = cases

    def __len__(self):
        return len(self.index)

    def _get_rng(self):
        """One RNG per worker per epoch.

        numpy's global RNG is forked identically into every DataLoader worker
        and is not reseeded between epochs, so every worker would draw the same
        augmentations in the same order. torch.initial_seed() IS reseeded per
        worker per epoch, so folding it in fixes both.
        """
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng(
                [self.seed, wid, int(torch.initial_seed()) % (2 ** 31)])
        return self._rng

    def _blocks(self, case):
        """mmap, so only the five slices a sample touches are ever read."""
        if case not in self._cache:
            self._cache[case] = (
                np.load(os.path.join(self.dir, f"{case}_img.npy"), mmap_mode="r"),
                np.load(os.path.join(self.dir, f"{case}_msk.npy"), mmap_mode="r"),
            )
        return self._cache[case]

    def __getitem__(self, i):
        case, x = self.index[i]
        img_b, msk_b = self._blocks(case)
        img, tgt = make_slice(img_b, msk_b, x, self.canvas,
                              self.channels, self.stride)
        if self.transform:
            img, tgt = self._augment(img, tgt)
        return (torch.from_numpy(np.ascontiguousarray(img)).float(),
                torch.from_numpy(np.ascontiguousarray(tgt)).long())

    def _augment(self, img, tgt):
        r = self._get_rng()

        # LR is the CHANNEL axis here, so a left-right mirror is a channel
        # reversal. Vertebrae are mirror symmetric about the midline, so this
        # is label preserving. Never flip axis 1 (PA) or axis 2 (IS).
        if r.random() < P_MIRROR:
            img = img[::-1]

        if r.random() < P_AFFINE:
            img, tgt = _affine(img, tgt, r)

        if r.random() < P_CONTRAST:
            c = float(r.uniform(*CONTRAST_RANGE))
            m = float(img.mean())
            img = (img - m) * c + m

        if r.random() < P_BRIGHT:
            img = img + float(r.uniform(*BRIGHT_RANGE))

        if r.random() < P_GAMMA:
            img = np.clip(img, 0.0, 1.0) ** float(r.uniform(*GAMMA_RANGE))

        if r.random() < P_BLUR:
            sg = float(r.uniform(*BLUR_SIGMA))
            img = ndi.gaussian_filter(img, (0.0, sg, sg))

        if r.random() < P_NOISE:
            img = img + r.normal(0.0, NOISE_SD, img.shape).astype(np.float32)

        return np.clip(img, 0.0, 1.0).astype(np.float32), tgt


if __name__ == "__main__":
    import sys
    import time

    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    ds = SagittalDataset(split, transform=True)
    print(f"{len(ds):,} slices over {len(ds.cases)} cases in '{split}'")
    print(f"canvas {ds.canvas} at {ds.spacing} mm, {ds.channels} channels "
          f"stride {ds.stride}")

    t0 = time.time()
    n = min(16, len(ds))
    for i in range(n):
        img, tgt = ds[i]
    dt = (time.time() - t0) / n
    print(f"  {dt * 1000:.0f} ms a sample with augmentation on")
    print(f"  at batch 8 that is {dt * 8 * 1000:.0f} ms of loader work a batch, "
          f"so use num_workers >= {max(2, int(np.ceil(dt * 8 / 0.25)))}")

    img, tgt = ds[len(ds) // 2]
    labs = sorted(int(v) for v in tgt.unique() if v > 0)
    print(f"  image {tuple(img.shape)} range [{img.min():.3f}, {img.max():.3f}]")
    print(f"  target {tuple(tgt.shape)} holds {len(labs)} vertebrae: {labs}")

    # Augmentation must not invent or lose labels beyond what rotation pushing
    # a vertebra off the canvas explains.
    base_i, base_t = make_slice(*ds._blocks(ds.index[len(ds)//2][0]),
                                ds.index[len(ds)//2][1], ds.canvas,
                                ds.channels, ds.stride)
    before = set(int(v) for v in np.unique(base_t) if v > 0)
    lost = 0
    for _ in range(20):
        _, t = ds._augment(base_i.copy(), base_t.copy())
        lost += len(before - set(int(v) for v in np.unique(t) if v > 0))
    print(f"  labels lost to augmentation over 20 draws: {lost} "
          f"(a few is normal; rotation pushes end vertebrae off the canvas)")

    counts = np.zeros(29, np.int64)
    for i in np.random.default_rng(0).integers(0, len(ds), min(200, len(ds))):
        _, t = ds[int(i)]
        counts += np.bincount(t.numpy().ravel(), minlength=29)[:29]
    fg = counts[1:].sum()
    print(f"\n  class balance over 200 samples: background "
          f"{100 * counts[0] / counts.sum():.1f}%, foreground "
          f"{100 * fg / counts.sum():.1f}%")
    seen = [c for c in range(1, 29) if counts[c]]
    print(f"  {len(seen)}/28 vertebra classes seen: {seen}")