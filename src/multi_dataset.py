import os
import numpy as np
import torch
from torch.utils.data import Dataset
import glob

# Expected patch shape, in the axis order your preprocessing saves.
# After nib.as_closest_canonical the array is (LR, PA, IS), so the LAST axis is
# the head-to-foot direction. It is now the long one so the network can see
# roughly six vertebrae at once instead of two and a half.
# Every dimension must be divisible by 16, because the model pools four times.
PATCH_SHAPE = (96, 96, 160)

# Axis 0 is left-right. Flipping it is anatomically safe because vertebra labels
# are mirror symmetric. Flipping axis 2 would turn C1 into L5 and silently
# destroy every label, so never change this number without rechecking.
FLIP_AXIS = 0

DATA_ROOT = os.environ.get("DATA_ROOT", "../data/processed")

class SpineDataset(Dataset):
    def __init__(
        self,
        split="train",
        root_dir=None,
        transform=False,
        check_shape=True,
    ):
        self.root_dir = root_dir if root_dir is not None else DATA_ROOT
        self.split = split
        self.transform = transform
        self.check_shape = check_shape

        self.image_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, "images", "*.npy"))
        )
        self.mask_paths = sorted(
            glob.glob(os.path.join(self.root_dir, split, "masks", "*.npy"))
        )

        assert len(self.image_paths) == len(self.mask_paths), (
            "Mismatch between images and masks!"
        )
        assert len(self.image_paths) > 0, (
            f"No patches found under {self.root_dir}/{split}"
        )

        if self.check_shape:
            probe = np.load(self.image_paths[0], mmap_mode="r")
            if tuple(probe.shape) != PATCH_SHAPE:
                raise ValueError(
                    f"Patches in {self.root_dir}/{split} have shape "
                    f"{tuple(probe.shape)} but PATCH_SHAPE is {PATCH_SHAPE}. "
                    f"Re-run preprocessing with the new patch size, or set "
                    f"check_shape=False to run anyway."
                )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.load(self.image_paths[idx])
        mask = np.load(self.mask_paths[idx])

        if self.transform:
            image, mask = self._augment(image, mask)

        image = torch.from_numpy(image[np.newaxis, ...].copy()).float()
        mask = torch.from_numpy(mask).long()
        return image, mask

    def _augment(self, image, mask):

        if np.random.rand() > 0.5:
            image = np.flip(image, axis=FLIP_AXIS).copy()
            mask = np.flip(mask, axis=FLIP_AXIS).copy()

        if np.random.rand() > 0.5:
            image = np.clip(image + np.random.uniform(-0.1, 0.1), 0, 1)

        return image, mask