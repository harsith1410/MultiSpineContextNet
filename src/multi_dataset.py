import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

# Expected patch shape, in the axis order preprocessing saves.
# After nib.as_closest_canonical the array is (LR, PA, IS), so the LAST axis is
# head-to-foot. Every dimension must be divisible by 16 (the model pools 4x).
PATCH_SHAPE = (96, 96, 160)

# Axis 0 is left-right. Flipping it is anatomically safe because vertebra shape
# is mirror symmetric. Flipping axis 2 would turn C1 into L5. Never change this
# without rechecking.
FLIP_AXIS = 0

# Centroid heatmap sigma in mm. The volume is at 1 mm so this is also voxels.
# Must match losses.SIGMA and the value in dataset_meta.json.
SIGMA = 4.0

DATA_ROOT = os.environ.get("DATA_ROOT", "../data/processed")


def render_heatmap(rel, shape, sigma=SIGMA):
    """Render Gaussians at the given centroids.

    rel is (N, 4) = label, c0, c1, c2 in PATCH coordinates. Coordinates outside
    the patch are kept on purpose: a vertebra half-cut by the patch boundary
    must contribute the tail of its Gaussian, otherwise the head learns to put
    peaks on patch edges.

    Only a local window around each centre is touched. Rendering the full grid
    per centroid would cost ~150 ms a sample and starve the GPU.
    """
    hm = np.zeros(shape, np.float32)
    if rel is None or len(rel) == 0:
        return hm
    r = int(np.ceil(4 * sigma))          # beyond 4 sigma the value is < 1e-4
    two_s2 = 2.0 * sigma * sigma
    for row in rel:
        c = np.asarray(row[1:4], dtype=np.float32)
        lo = np.maximum(np.floor(c - r).astype(int), 0)
        hi = np.minimum(np.ceil(c + r).astype(int) + 1, np.asarray(shape, int))
        if np.any(hi <= lo):
            continue
        a0 = np.arange(lo[0], hi[0], dtype=np.float32) - c[0]
        a1 = np.arange(lo[1], hi[1], dtype=np.float32) - c[1]
        a2 = np.arange(lo[2], hi[2], dtype=np.float32) - c[2]
        d2 = (a0[:, None, None] ** 2 + a1[None, :, None] ** 2 + a2[None, None, :] ** 2)
        g = np.exp(-d2 / two_s2)
        sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
        np.maximum(hm[sl], g, out=hm[sl])
    return hm


class SpineDataset(Dataset):
    """Stage 1 dataset.

    Returns (image, binary_mask, centroid_heatmap). The multi-class masks stay
    on disk untouched because stage 2 and the evaluation both need them.
    """

    def __init__(self, split="train", root_dir=None, transform=False,
                 check_shape=True, sigma=SIGMA):
        self.root_dir = root_dir if root_dir is not None else DATA_ROOT
        self.split = split
        self.transform = transform
        self.check_shape = check_shape
        self.sigma = sigma

        self.image_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, "images", "*.npy")))
        self.mask_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, "masks", "*.npy")))
        self.ctr_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, "centroids", "*.npy")))

        assert len(self.image_paths) == len(self.mask_paths), (
            "Mismatch between images and masks!")
        assert len(self.image_paths) > 0, (
            f"No patches found under {self.root_dir}/{split}")
        if len(self.ctr_paths) != len(self.image_paths):
            raise FileNotFoundError(
                f"Found {len(self.image_paths)} patches but {len(self.ctr_paths)} "
                f"centroid files under {self.root_dir}/{split}/centroids. "
                f"Re-run preprocess.py, it now writes a centroids/ folder.")

        if self.check_shape:
            probe = np.load(self.image_paths[0], mmap_mode="r")
            if tuple(probe.shape) != PATCH_SHAPE:
                raise ValueError(
                    f"Patches in {self.root_dir}/{split} have shape "
                    f"{tuple(probe.shape)} but PATCH_SHAPE is {PATCH_SHAPE}. "
                    f"Re-run preprocessing, or set check_shape=False.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.load(self.image_paths[idx]).astype(np.float32)
        mask = np.load(self.mask_paths[idx])
        rel = np.load(self.ctr_paths[idx])

        heat = render_heatmap(rel, image.shape, self.sigma)
        mask_bin = (mask > 0).astype(np.int64)

        if self.transform:
            image, mask_bin, heat = self._augment(image, mask_bin, heat)

        image = torch.from_numpy(image[np.newaxis, ...].copy()).float()
        mask_bin = torch.from_numpy(mask_bin.copy()).long()
        heat = torch.from_numpy(heat.copy()).float()
        return image, mask_bin, heat

    def _augment(self, image, mask, heat):
        # Flip all three together so mask and heatmap stay consistent with the
        # image. Rendering before the flip is what makes this safe.
        if np.random.rand() > 0.5:
            image = np.flip(image, axis=FLIP_AXIS)
            mask = np.flip(mask, axis=FLIP_AXIS)
            heat = np.flip(heat, axis=FLIP_AXIS)

        if np.random.rand() > 0.5:
            image = np.clip(image + np.random.uniform(-0.1, 0.1), 0, 1)

        return image, mask, heat