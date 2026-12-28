import os
import glob

import numpy as np
import scipy.ndimage as ndi
import torch
from torch.utils.data import Dataset

# Expected patch shape, in the axis order your preprocessing saves.
# After nib.as_closest_canonical the array is (LR, PA, IS), so the LAST axis is
# the head-to-foot direction. It is the long one so the network sees roughly
# six vertebrae at once instead of two and a half.
# Every dimension must be divisible by 16, because the model pools four times.
PATCH_SHAPE = (96, 96, 160)

# Axis 0 is left-right. Flipping it is anatomically safe because vertebra labels
# are mirror symmetric. Flipping axis 2 would turn C1 into L5 and silently
# destroy every label, so never change this number without rechecking.
FLIP_AXIS = 0
IS_AXIS = 2

DATA_ROOT = os.environ.get("DATA_ROOT", "../data/processed")

# Which target to train against.
#   "labels"  the 29-class masks in masks/,  one value per vertebra
#   "band"    the 3-class targets in masks3/, background / vertebra / band
# The band version is what make_band_targets.py writes. It separates finding
# the bone from naming it, so a naming error can no longer move a boundary and
# a wobbly boundary can no longer break the chain.
TARGETS = os.environ.get("TARGETS", "labels")
TARGET_DIR = {"labels": "masks", "band": "masks3"}

# ---------------------------------------------------------------- augmentation
# The old version did a mirror and a brightness offset and nothing else. That is
# the thinnest augmentation in any of the VerSe pipelines, and it shows up as a
# model that scores 0.93 foreground Dice on its own patches and loses most of
# the identification rate on the public test set, which is the signature of a
# train/test distribution gap rather than a capacity problem.
#
# Probabilities are per sample. The spatial transform is a single affine, not a
# rotate followed by a zoom, because two interpolation passes over 1.47M voxels
# costs twice as much and blurs twice as hard.
P_MIRROR = 0.50
P_AFFINE = 0.30        # rotation and isotropic scaling together
P_GAMMA = 0.30
P_BRIGHT = 0.30
P_CONTRAST = 0.20
P_NOISE = 0.15
P_BLUR = 0.15
P_LOWRES = 0.15

ROT_DEG = 10.0         # per axis
SCALE_RANGE = (0.85, 1.25)
GAMMA_RANGE = (0.70, 1.50)
BRIGHT_RANGE = (-0.10, 0.10)
CONTRAST_RANGE = (0.75, 1.30)
NOISE_SD = 0.02
BLUR_SIGMA = (0.5, 1.2)
LOWRES_FACTOR = (1.0, 2.0)


def _rotation(rng, deg):
    """Random small rotation about each of the three axes, as one 3x3 matrix."""
    a = np.deg2rad(rng.uniform(-deg, deg, size=3))
    ca, sa = np.cos(a), np.sin(a)
    rx = np.array([[1, 0, 0], [0, ca[0], -sa[0]], [0, sa[0], ca[0]]])
    ry = np.array([[ca[1], 0, sa[1]], [0, 1, 0], [-sa[1], 0, ca[1]]])
    rz = np.array([[ca[2], -sa[2], 0], [sa[2], ca[2], 0], [0, 0, 1]])
    return rz @ ry @ rx


def _affine(image, mask, rng):
    """One resampling pass for rotation and isotropic scaling.

    scipy's affine_transform maps OUTPUT coordinates to INPUT coordinates, so
    the matrix stored here is the inverse of the transform being simulated.
    Scaling the patient up by s therefore means dividing the matrix by s.
    """
    shape = np.array(image.shape, float)
    s = float(rng.uniform(*SCALE_RANGE))
    m = _rotation(rng, ROT_DEG) / s
    centre = (shape - 1) / 2.0
    offset = centre - m @ centre

    img = ndi.affine_transform(image, m, offset=offset, order=1,
                               mode="constant", cval=0.0,
                               output_shape=image.shape)
    msk = ndi.affine_transform(mask, m, offset=offset, order=0,
                               mode="constant", cval=0,
                               output_shape=mask.shape)
    return img.astype(np.float32), msk.astype(mask.dtype)


def _lowres(image, rng):
    """Simulate a coarser acquisition, then put it back on the 1 mm grid.

    VerSe mixes scanners and reconstruction kernels, and this is the cheapest
    stand-in for that. Image only, the mask must not be touched.
    """
    f = float(rng.uniform(*LOWRES_FACTOR))
    if f <= 1.01:
        return image
    small = ndi.zoom(image, 1.0 / f, order=0)
    back = ndi.zoom(small, np.array(image.shape) / np.array(small.shape), order=1)
    out = np.zeros_like(image)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(back.shape, image.shape))
    out[sl] = back[sl]
    return out


class SpineDataset(Dataset):
    """1 mm patches written by preprocess.py.

    The patches on disk are fixed, 30 per volume, so the network sees the same
    ~3000 crops for the whole run. Augmentation is therefore the only source of
    variety and is worth spending real time on. If you later move preprocessing
    to saving whole 1 mm volumes, switch this to cropping on the fly and the
    effective dataset size stops being a constant.
    """

    def __init__(self, split="train", root_dir=None, transform=False,
                 check_shape=True, seed=0, targets=None):
        self.root_dir = root_dir if root_dir is not None else DATA_ROOT
        self.split = split
        self.transform = transform
        self.check_shape = check_shape
        self.seed = seed
        self._rng = None

        self.targets = targets or TARGETS
        if self.targets not in TARGET_DIR:
            raise ValueError(f"targets must be one of {list(TARGET_DIR)}, "
                             f"got {self.targets!r}")
        sub = TARGET_DIR[self.targets]

        self.image_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, "images", "*.npy")))
        self.mask_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, sub, "*.npy")))
        if not self.mask_paths and self.targets == "band":
            raise FileNotFoundError(
                f"No targets under {self.root_dir}/{split}/{sub}. Build them "
                f"with:  python make_band_targets.py --root {self.root_dir}")

        assert len(self.image_paths) == len(self.mask_paths), (
            f"{len(self.image_paths)} images but {len(self.mask_paths)} "
            f"targets in {self.root_dir}/{split}")
        assert len(self.image_paths) > 0, (
            f"No patches found under {self.root_dir}/{split}")

        # Pair by basename rather than trusting two sorted lists to line up.
        # One missing mask would otherwise shift every later pair by one and
        # train the model on mismatched data with no error anywhere.
        im = {os.path.basename(p): p for p in self.image_paths}
        mk = {os.path.basename(p): p for p in self.mask_paths}
        common = sorted(set(im) & set(mk))
        if len(common) != len(im):
            missing = sorted(set(im) ^ set(mk))
            print(f"  !! {len(missing)} unpaired patches ignored: "
                  f"{missing[:5]}{' ...' if len(missing) > 5 else ''}")
        self.image_paths = [im[k] for k in common]
        self.mask_paths = [mk[k] for k in common]

        if self.check_shape:
            probe = np.load(self.image_paths[0], mmap_mode="r")
            if tuple(probe.shape) != PATCH_SHAPE:
                raise ValueError(
                    f"Patches in {self.root_dir}/{split} have shape "
                    f"{tuple(probe.shape)} but PATCH_SHAPE is {PATCH_SHAPE}. "
                    f"Re-run preprocessing with the new patch size, or set "
                    f"check_shape=False to run anyway.")

    def _get_rng(self):
        """One RNG per worker per epoch.

        numpy's global RNG is forked identically into every DataLoader worker
        and is NOT reseeded between epochs, so np.random.rand() inside a
        Dataset makes every worker draw the same sequence and makes every
        epoch apply the same augmentations in the same order. With
        num_workers=2 that means half the augmentation diversity you think you
        have. torch.initial_seed() IS reseeded per worker per epoch, so
        folding it in fixes both.
        """
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng(
                [self.seed, wid, int(torch.initial_seed()) % (2 ** 31)])
        return self._rng

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.load(self.image_paths[idx]).astype(np.float32)
        mask = np.load(self.mask_paths[idx]).astype(np.int64)

        if self.transform:
            image, mask = self._augment(image, mask)

        image = torch.from_numpy(np.ascontiguousarray(image[np.newaxis])).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return image, mask

    # ---------------- augmentation ----------------
    def _augment(self, image, mask):
        r = self._get_rng()

        if r.random() < P_MIRROR:
            image = np.ascontiguousarray(np.flip(image, FLIP_AXIS))
            mask = np.ascontiguousarray(np.flip(mask, FLIP_AXIS))

        if r.random() < P_AFFINE:
            image, mask = _affine(image, mask, r)

        if r.random() < P_CONTRAST:
            c = float(r.uniform(*CONTRAST_RANGE))
            m = float(image.mean())
            image = (image - m) * c + m

        if r.random() < P_BRIGHT:
            image = image + float(r.uniform(*BRIGHT_RANGE))

        if r.random() < P_GAMMA:
            g = float(r.uniform(*GAMMA_RANGE))
            image = np.clip(image, 0.0, 1.0) ** g

        if r.random() < P_BLUR:
            image = ndi.gaussian_filter(image, float(r.uniform(*BLUR_SIGMA)))

        if r.random() < P_LOWRES:
            image = _lowres(image, r)

        if r.random() < P_NOISE:
            image = image + r.normal(0.0, NOISE_SD, image.shape).astype(np.float32)

        return np.clip(image, 0.0, 1.0).astype(np.float32), mask


if __name__ == "__main__":
    import sys
    import time

    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    ds = SpineDataset(split=split, transform=True)
    print(f"{len(ds)} patches in '{split}', targets '{ds.targets}'")

    t0 = time.time()
    n = min(16, len(ds))
    for i in range(n):
        img, msk = ds[i]
    dt = (time.time() - t0) / n
    print(f"  {dt * 1000:.0f} ms a sample with augmentation on")
    print(f"  at batch 4 that is {dt * 4 * 1000:.0f} ms a batch of loader work, "
          f"so use num_workers >= {max(2, int(np.ceil(dt * 4 / 0.25)))}")

    img, msk = ds[0]
    print(f"  image {tuple(img.shape)} range [{img.min():.3f}, {img.max():.3f}]")
    print(f"  mask  {tuple(msk.shape)} labels {sorted(msk.unique().tolist())[:8]}")

    # Augmentation must never move a label out of the mask or change which
    # vertebrae are present beyond what cropping at the edges explains.
    base = np.load(ds.mask_paths[0]).astype(np.int64)
    before = set(int(v) for v in np.unique(base) if v > 0)
    lost = 0
    for _ in range(20):
        _, m = ds._augment(np.load(ds.image_paths[0]).astype(np.float32), base.copy())
        after = set(int(v) for v in np.unique(m) if v > 0)
        lost += len(before - after)
    print(f"  labels lost to augmentation over 20 draws: {lost} "
          f"(a few is normal, rotation pushes edge vertebrae out of the patch)")