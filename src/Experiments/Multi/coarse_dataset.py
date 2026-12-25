"""Whole-spine dataset at coarse spacing, for the naming stage.

Your preprocessing already writes these volumes into coarse_images/ and
coarse_masks/ and nothing has ever read them. At 4 mm a spine CT is about
95 x 95 x 155 voxels, so the entire spine fits inside one 96 x 96 x 160 window.
That is the whole point: every training sample contains C1 and L5, so the
network can always count from a known end. The 1 mm patch dataset sees 160 mm
of spine, about six vertebrae, and in roughly 62 percent of those patches no
anchor vertebra is present at all, which is where the counting failures come
from.

One volume is one sample, so an epoch is only ~107 samples. Augmentation is
doing most of the work here and is deliberately stronger than the patch
pipeline's.
"""

import os
import glob

import numpy as np
import scipy.ndimage
import torch
from torch.utils.data import Dataset

# At 4 mm this spans 384 x 384 x 640 mm, which covers C1 to sacrum on every
# VerSe case. Divisible by 16 for the four poolings.
COARSE_SHAPE = (96, 96, 160)

# Axis 0 is left-right after as_closest_canonical. Safe to mirror.
# Never mirror axis 2, which is head to foot, or C1 becomes L5.
FLIP_AXIS = 0

DATA_ROOT = os.environ.get("DATA_ROOT", "../../../data/processed")


def _bbox_centre(mask, shape):
    """Centre of the labelled region, falling back to the volume centre."""
    idx = np.argwhere(mask > 0)
    if len(idx) == 0:
        return np.array(shape, float) / 2.0
    return (idx.min(0) + idx.max(0)) / 2.0


def _place(vol, mask, centre, out_shape, rng=None, jitter=0):
    """Cut out_shape around centre, zero padding wherever it falls outside.

    Volumes smaller than out_shape get padded, larger ones get cropped around
    the spine. Doing both in one operation means a 95-voxel volume and a
    whole-body 300-voxel volume are handled by the same code path.
    """
    out_shape = np.array(out_shape)
    centre = np.asarray(centre, float)
    if jitter:
        centre = centre + rng.integers(-jitter, jitter + 1, size=3)

    start = np.round(centre - out_shape / 2.0).astype(int)

    img = np.zeros(out_shape, np.float32)
    msk = np.zeros(out_shape, np.uint8)

    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + out_shape, vol.shape)
    if np.any(src_hi <= src_lo):
        return img, msk

    dst_lo = src_lo - start
    s = tuple(slice(a, b) for a, b in zip(src_lo, src_hi))
    d = tuple(slice(a, a + (b - c)) for a, b, c in zip(dst_lo, src_hi, src_lo))
    img[d] = vol[s]
    msk[d] = mask[s]
    return img, msk


class CoarseSpineDataset(Dataset):
    """One whole spine per sample, at COARSE_SPACING from preprocess.py."""

    def __init__(self, split="train", root_dir=None, transform=False,
                 out_shape=COARSE_SHAPE, seed=0, repeat=None):
        self.root = root_dir if root_dir is not None else DATA_ROOT
        self.split = split
        self.transform = transform
        self.out_shape = tuple(out_shape)
        # One window per volume gives only ~27 optimiser steps per epoch, which
        # is too few for ReduceLROnPlateau with patience 5 to mean anything and
        # makes per-epoch validation very noisy. Repeating each volume, with a
        # fresh random augmentation every time, restores a sensible epoch
        # without changing what the model sees over the whole run.
        self.repeat = (8 if repeat is None and transform else 1) \
            if repeat is None else int(repeat)

        self.images = sorted(
            glob.glob(os.path.join(self.root, split, "coarse_images", "*.npy")))
        self.masks = sorted(
            glob.glob(os.path.join(self.root, split, "coarse_masks", "*.npy")))

        if not self.images:
            raise FileNotFoundError(
                f"No volumes under {self.root}/{split}/coarse_images. "
                "Run preprocess.py with SAVE_COARSE = True.")
        if len(self.images) != len(self.masks):
            raise ValueError(
                f"{len(self.images)} images but {len(self.masks)} masks in "
                f"{self.root}/{split}")

        # Pair by basename rather than trusting two sorted lists to line up.
        # A single missing mask would otherwise shift every later pair by one
        # and train the model on mismatched volumes without any error.
        im = {os.path.basename(p): p for p in self.images}
        mk = {os.path.basename(p): p for p in self.masks}
        common = sorted(set(im) & set(mk))
        if len(common) != len(im):
            missing = sorted(set(im) ^ set(mk))
            print(f"  !! {len(missing)} unpaired coarse volumes ignored: "
                  f"{missing[:5]}{' ...' if len(missing) > 5 else ''}")
        self.images = [im[k] for k in common]
        self.masks = [mk[k] for k in common]
        self.names = [k[:-4] for k in common]

        self.seed = seed
        self._rng = None

    def _get_rng(self):
        """One RNG per worker per epoch.

        numpy's global RNG is forked identically into every DataLoader worker
        and is NOT reseeded between epochs, so `np.random.rand()` inside a
        Dataset makes every worker draw the same sequence and makes every epoch
        apply the same augmentations in the same order. torch.initial_seed() is
        reseeded per worker per epoch, so folding it in fixes both.

        Worth checking multi_dataset.py for the same issue: _augment there uses
        np.random.rand() with num_workers=2.
        """
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng(
                [self.seed, wid, int(torch.initial_seed()) % (2 ** 31)])
        return self._rng

    def __len__(self):
        return len(self.images) * self.repeat

    def __getitem__(self, idx):
        idx = idx % len(self.images)
        vol = np.load(self.images[idx]).astype(np.float32)
        msk = np.load(self.masks[idx]).astype(np.uint8)

        if vol.shape != msk.shape:
            raise ValueError(
                f"{self.names[idx]}: image {vol.shape} vs mask {msk.shape}")

        if self.transform:
            vol, msk = self._augment(vol, msk)
            centre = _bbox_centre(msk, vol.shape)
            # Jitter is capped well inside the padding so the spine never
            # leaves the window. Position must not become a naming cue, but
            # losing C1 off the top edge would defeat the whole design.
            vol, msk = _place(vol, msk, centre, self.out_shape,
                              self._get_rng(), jitter=6)
        else:
            centre = _bbox_centre(msk, vol.shape)
            vol, msk = _place(vol, msk, centre, self.out_shape)

        image = torch.from_numpy(vol[np.newaxis].copy()).float()
        mask = torch.from_numpy(msk.copy()).long()
        return image, mask

    # ---------------- augmentation ----------------
    def _augment(self, vol, msk):
        r = self._get_rng()

        # Left-right mirror. Vertebra labels are mirror symmetric.
        if r.random() < 0.5:
            vol = np.flip(vol, FLIP_AXIS)
            msk = np.flip(msk, FLIP_AXIS)
            vol, msk = np.ascontiguousarray(vol), np.ascontiguousarray(msk)

        # Isotropic scaling. This is the one that matters most for you: it is
        # a direct simulation of the size variation behind the L6, T13 and
        # eleven-thoracic cases, and nnU-Net uses a much wider range than most
        # pipelines for exactly this reason.
        if r.random() < 0.3:
            z = float(r.uniform(0.85, 1.18))
            vol = scipy.ndimage.zoom(vol, z, order=1)
            msk = scipy.ndimage.zoom(msk, z, order=0)

        # Small rotation in the coronal plane. Real spines are rarely straight
        # and scoliotic cases are over-represented among your failures.
        if r.random() < 0.25:
            ang = float(r.uniform(-8, 8))
            vol = scipy.ndimage.rotate(vol, ang, axes=(0, 2), order=1,
                                       reshape=False, mode="constant")
            msk = scipy.ndimage.rotate(msk, ang, axes=(0, 2), order=0,
                                       reshape=False, mode="constant")

        # Intensity. The data is already normalised to roughly [0, 1].
        if r.random() < 0.3:
            vol = vol + float(r.uniform(-0.08, 0.08))
        if r.random() < 0.3:
            g = float(r.uniform(0.75, 1.35))
            vol = np.clip(vol, 0, 1) ** g
        if r.random() < 0.15:
            vol = vol + r.normal(0, 0.02, vol.shape).astype(np.float32)

        return np.clip(vol, 0, 1).astype(np.float32), msk.astype(np.uint8)


if __name__ == "__main__":
    import sys
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    ds = CoarseSpineDataset(split=split, transform=True)
    print(f"{len(ds.images)} volumes in '{split}', repeat {ds.repeat} "
          f"-> {len(ds)} samples per epoch")
    img, msk = ds[0]
    print(f"sample 0  {ds.names[0]}")
    print(f"  image {tuple(img.shape)}  range [{img.min():.3f}, {img.max():.3f}]")
    print(f"  mask  {tuple(msk.shape)}  labels {sorted(msk.unique().tolist())}")

    # How many volumes keep every one of their labels after the fixed window?
    # If this is not 100 percent the window is too small and naming is being
    # trained on truncated spines.
    import collections
    lost = collections.Counter()
    for i in range(len(ds.images)):
        raw = np.load(ds.masks[i])
        full = set(int(v) for v in np.unique(raw) if v > 0)
        _, m = ds[i]
        kept = set(int(v) for v in m.unique().tolist() if v > 0)
        if full - kept:
            lost[ds.names[i]] = sorted(full - kept)
    print(f"\nvolumes losing labels to the {COARSE_SHAPE} window: "
          f"{len(lost)} of {len(ds.images)}")
    for k, v in list(lost.items())[:10]:
        print(f"  {k}: lost {v}")