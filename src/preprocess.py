import os
import glob
import json
import numpy as np
import nibabel as nib
from tqdm import tqdm
import scipy.ndimage

# ---------------- config ----------------
RAW_DATA_DIR = "G:/OUR/data/raw/"
PROCESSED_DIR = "../../../data/processed"

# After nib.as_closest_canonical the array axes are (LR, PA, IS).
# The LAST axis is head-to-foot, so it is the long one. 160 mm covers about six
# vertebrae. Every dimension must be divisible by 16 because the model pools 4x.
PATCH_SIZE = (96, 96, 160)

NUM_PATCHES_PER_VOLUME = 30
FG_PATCH_RATIO = 0.7        # share of patches centred on a vertebra
JITTER_FRACTION = 0.25      # random offset of the centre, as a fraction of the patch

# Share of the FOREGROUND patches that deliberately centre on the topmost or
# bottommost vertebra. The bottom vertebra of a volume scores 0.6995 against
# 0.8141 at the top, and 26 of 103 validation volumes score under 0.50 there,
# so the caudal edge needs to be oversampled rather than left to chance.
EDGE_PATCH_RATIO = 0.15

# Intensity window. Must match the inference script exactly.
MIN_HU, MAX_HU = -1000, 2000

# Centroid heatmap sigma in mm. Recorded in the metadata so the dataset and the
# metrics cannot silently disagree with preprocessing.
CENTROID_SIGMA = 4.0

# Save a whole-volume copy at coarse spacing.
SAVE_COARSE = True
COARSE_SPACING = 4.0

SEED = 0

IMG_DTYPE = np.float16
MASK_DTYPE = np.uint8
CTR_DTYPE = np.float32


def load_nifti(path):
    img = nib.load(path)
    img = nib.as_closest_canonical(img)
    return img.get_fdata(dtype=np.float32), img.header.get_zooms()


def normalize_intensity(vol):
    vol = np.clip(vol, MIN_HU, MAX_HU)
    return (vol - MIN_HU) / (MAX_HU - MIN_HU)


def resample_volume(data, current_zooms, target_zooms=(1.0, 1.0, 1.0), is_mask=False):
    factor = np.array(current_zooms[:3], dtype=np.float64) / np.array(target_zooms)
    new_shape = np.round(np.array(data.shape) * factor)
    real_factor = new_shape / np.array(data.shape)
    order = 0 if is_mask else 1
    return scipy.ndimage.zoom(data, real_factor, order=order)


def _force_shape(mask, target_shape):
    """Trim or zero-pad a mask so it matches the resampled image exactly."""
    if mask.shape == tuple(target_shape):
        return mask
    out = np.zeros(target_shape, dtype=mask.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(mask.shape, target_shape))
    out[sl] = mask[sl]
    return out


def _crop_with_pad(arr, start, size, pad_value=0):
    """Crop arr at start for size, padding where the crop falls outside."""
    out = np.full(size, pad_value, dtype=arr.dtype)
    src_start = [max(0, s) for s in start]
    src_stop = [min(arr.shape[i], start[i] + size[i]) for i in range(3)]
    dst_start = [src_start[i] - start[i] for i in range(3)]
    if any(src_stop[i] <= src_start[i] for i in range(3)):
        return out
    src = tuple(slice(src_start[i], src_stop[i]) for i in range(3))
    dst = tuple(slice(dst_start[i], dst_start[i] + (src_stop[i] - src_start[i]))
                for i in range(3))
    out[dst] = arr[src]
    return out


def compute_centroids(mask):
    """Centre of mass of every labelled vertebra, in FULL-VOLUME voxel coords.

    This has to happen on the whole volume, never per patch. A vertebra cut by a
    patch boundary must keep its true centre, otherwise the centroid head is
    trained to put peaks on patch faces.

    Returns (N, 4) float32 = label, c0, c1, c2.
    """
    labels = np.unique(mask)
    labels = labels[labels > 0]
    if len(labels) == 0:
        return np.zeros((0, 4), CTR_DTYPE)
    coms = scipy.ndimage.center_of_mass(mask > 0, mask, labels.tolist())
    out = np.zeros((len(labels), 4), CTR_DTYPE)
    for i, (l, c) in enumerate(zip(labels, coms)):
        out[i] = (float(l), float(c[0]), float(c[1]), float(c[2]))
    return out


def extract_patches(vol, mask, centroids, num_patches, rng):
    """Class-balanced patch sampling, now also returning the patch origins.

    A class is picked uniformly from the classes present, then a voxel inside
    it, then the centre is jittered. A share EDGE_PATCH_RATIO of the foreground
    patches is forced onto the first or last vertebra along the IS axis.
    """
    patch = np.array(PATCH_SIZE)
    jitter = np.maximum(1, (patch * JITTER_FRACTION).astype(int))

    fg = np.argwhere(mask > 0)
    if len(fg) == 0:
        return [], [], [], []

    fg_labels = mask[fg[:, 0], fg[:, 1], fg[:, 2]]
    classes = np.unique(fg_labels)
    by_class = {int(c): fg[fg_labels == c] for c in classes}

    # Topmost and bottommost vertebra along axis 2 (inferior-superior).
    edge_classes = []
    if len(centroids):
        order = np.argsort(centroids[:, 3])
        edge_classes = [int(centroids[order[0], 0]), int(centroids[order[-1], 0])]
        edge_classes = [c for c in edge_classes if c in by_class]

    patches_img, patches_mask, patches_ctr, starts = [], [], [], []

    for _ in range(num_patches):
        if rng.random() < FG_PATCH_RATIO:
            if edge_classes and rng.random() < EDGE_PATCH_RATIO:
                c = int(rng.choice(edge_classes))
            else:
                c = int(rng.choice(classes))
            pool = by_class[c]
            centre = pool[rng.integers(len(pool))].astype(int)
        else:
            centre = np.array([rng.integers(max(1, s)) for s in vol.shape], dtype=int)

        centre = centre + rng.integers(-jitter, jitter + 1, size=3)
        start = centre - patch // 2

        # keep the patch inside the volume where the volume is big enough
        for i in range(3):
            if vol.shape[i] >= patch[i]:
                start[i] = int(np.clip(start[i], 0, vol.shape[i] - patch[i]))

        patches_img.append(_crop_with_pad(vol, start, PATCH_SIZE, pad_value=0.0))
        patches_mask.append(_crop_with_pad(mask, start, PATCH_SIZE, pad_value=0))

        # Centroids in PATCH coordinates. Keep every vertebra of the volume,
        # including ones outside this patch: the renderer needs the tails.
        rel = centroids.copy()
        if len(rel):
            rel[:, 1:] -= np.asarray(start, dtype=CTR_DTYPE)
        patches_ctr.append(rel.astype(CTR_DTYPE))
        starts.append(np.asarray(start, dtype=np.int32))

    return patches_img, patches_mask, patches_ctr, starts


def process_dataset():
    assert all(s % 16 == 0 for s in PATCH_SIZE), (
        f"PATCH_SIZE {PATCH_SIZE} must be divisible by 16 for a 4-level U-Net")

    rng = np.random.default_rng(SEED)

    all_nifti_files = sorted(
        glob.glob(os.path.join(RAW_DATA_DIR, "**/*.nii.gz"), recursive=True))
    ct_files = [f for f in all_nifti_files if not f.endswith("_seg.nii.gz")]

    print(f"Found {len(ct_files)} CT volumes.")
    print(f"Patch size {PATCH_SIZE}, {NUM_PATCHES_PER_VOLUME} per volume, "
          f"HU window [{MIN_HU}, {MAX_HU}], centroid sigma {CENTROID_SIGMA} mm")

    class_counts = np.zeros(256, dtype=np.int64)
    case_meta = {}

    for ct_path in tqdm(ct_files):
        if "01_training" in ct_path:
            split = "train"
        elif "02_validation" in ct_path:
            split = "val"
        else:
            continue

        mask_path = ct_path.replace(".nii.gz", "_seg.nii.gz")
        if not os.path.exists(mask_path):
            print(f"Skipping {os.path.basename(ct_path)}: Mask NOT found.")
            continue

        try:
            vol, vol_zooms = load_nifti(ct_path)
            mask, mask_zooms = load_nifti(mask_path)

            vol_1mm = resample_volume(vol, vol_zooms, is_mask=False)
            mask_1mm = resample_volume(mask, mask_zooms, is_mask=True)
            mask_1mm = _force_shape(mask_1mm, vol_1mm.shape).astype(np.int16)

            vol_1mm = normalize_intensity(vol_1mm)

            present = np.unique(mask_1mm)
            present = present[present > 0]
            if len(present) == 0:
                print(f"Skipping {os.path.basename(ct_path)}: no labels after resample.")
                continue

            for c in present:
                class_counts[int(c)] += int((mask_1mm == c).sum())

            centroids = compute_centroids(mask_1mm)

            base_name = os.path.basename(ct_path).split(".")[0]
            case_meta[base_name] = {
                "split": split,
                "shape_1mm": list(map(int, vol_1mm.shape)),
                "native_zooms": [float(z) for z in vol_zooms[:3]],
                "classes": list(map(int, present)),
                "centroids": {int(r[0]): [float(r[1]), float(r[2]), float(r[3])]
                              for r in centroids},
            }

            img_patches, mask_patches, ctr_patches, starts = extract_patches(
                vol_1mm, mask_1mm, centroids, NUM_PATCHES_PER_VOLUME, rng)

            img_dir = os.path.join(PROCESSED_DIR, split, "images")
            msk_dir = os.path.join(PROCESSED_DIR, split, "masks")
            ctr_dir = os.path.join(PROCESSED_DIR, split, "centroids")
            for d in (img_dir, msk_dir, ctr_dir):
                os.makedirs(d, exist_ok=True)

            for i, (p_img, p_mask, p_ctr) in enumerate(
                    zip(img_patches, mask_patches, ctr_patches)):
                save_name = f"{base_name}_patch{i}.npy"
                np.save(os.path.join(img_dir, save_name), p_img.astype(IMG_DTYPE))
                np.save(os.path.join(msk_dir, save_name), p_mask.astype(MASK_DTYPE))
                np.save(os.path.join(ctr_dir, save_name), p_ctr.astype(CTR_DTYPE))

            if SAVE_COARSE:
                cf = 1.0 / COARSE_SPACING
                c_img = scipy.ndimage.zoom(vol_1mm, cf, order=1)
                c_msk = scipy.ndimage.zoom(mask_1mm, cf, order=0)
                c_msk = _force_shape(c_msk, c_img.shape)

                c_img_dir = os.path.join(PROCESSED_DIR, split, "coarse_images")
                c_msk_dir = os.path.join(PROCESSED_DIR, split, "coarse_masks")
                os.makedirs(c_img_dir, exist_ok=True)
                os.makedirs(c_msk_dir, exist_ok=True)
                np.save(os.path.join(c_img_dir, f"{base_name}.npy"),
                        c_img.astype(IMG_DTYPE))
                np.save(os.path.join(c_msk_dir, f"{base_name}.npy"),
                        c_msk.astype(MASK_DTYPE))

        except Exception as e:
            print(f"Error processing {ct_path}: {e}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    with open(os.path.join(PROCESSED_DIR, "dataset_meta.json"), "w") as f:
        json.dump(
            {
                "patch_size": list(PATCH_SIZE),
                "min_hu": MIN_HU,
                "max_hu": MAX_HU,
                "target_spacing": [1.0, 1.0, 1.0],
                "coarse_spacing": COARSE_SPACING if SAVE_COARSE else None,
                "centroid_sigma_mm": CENTROID_SIGMA,
                "edge_patch_ratio": EDGE_PATCH_RATIO,
                "axis_order": "LR, PA, IS (RAS after as_closest_canonical)",
                "cases": case_meta,
            },
            f, indent=2)

    print("\n--- Label frequency at 1 mm (voxels) ---")
    total = class_counts[1:].sum()
    for c in range(1, 256):
        if class_counts[c]:
            n_cases = sum(1 for m in case_meta.values() if c in m["classes"])
            print(f"  label {c:>2}: {class_counts[c]:>12,} voxels "
                  f"({100 * class_counts[c] / max(total, 1):5.2f}%)  in {n_cases} cases")
    print(f"\nMetadata written to {os.path.join(PROCESSED_DIR, 'dataset_meta.json')}")


if __name__ == "__main__":
    process_dataset()