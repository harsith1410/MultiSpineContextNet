"""Port of the VerSe challenge data_utilities.py (Loffler / El Husseini).

Only the parts the evaluation needs: resampling, reorientation and centroid
handling. Kept faithful to github.com/anjany/verse so results match the
official numbers, with two deliberate deviations, both marked DEVIATION below.
"""

import json
import numpy as np
import nibabel as nib
import nibabel.processing as nip
import nibabel.orientations as nio
from scipy.ndimage import center_of_mass

# Label 28 is T13 in VerSe'20, which is why MAX_VERT_IDX is 28 and not 24.
MAX_VERT_IDX = 28

v_dict = {
    1: "C1", 2: "C2", 3: "C3", 4: "C4", 5: "C5", 6: "C6", 7: "C7",
    8: "T1", 9: "T2", 10: "T3", 11: "T4", 12: "T5", 13: "T6", 14: "T7",
    15: "T8", 16: "T9", 17: "T10", 18: "T11", 19: "T12", 20: "L1",
    21: "L2", 22: "L3", 23: "L4", 24: "L5", 25: "L6", 26: "Sacrum",
    27: "Cocc", 28: "T13",
}


def reorient_to(img, axcodes_to=("P", "I", "R"), verb=False):
    aff = img.affine
    arr = np.asanyarray(img.dataobj, dtype=img.dataobj.dtype)
    ornt_fr = nio.io_orientation(aff)
    ornt_to = nio.axcodes2ornt(axcodes_to)
    ornt_trans = nio.ornt_transform(ornt_fr, ornt_to)
    arr = nio.apply_orientation(arr, ornt_trans)
    aff_trans = nio.inv_ornt_aff(ornt_trans, arr.shape)
    newaff = np.matmul(aff, aff_trans)
    newimg = nib.Nifti1Image(arr, newaff)
    if verb:
        print("[*] Image reoriented from", nio.ornt2axcodes(ornt_fr), "to", axcodes_to)
    return newimg


def resample_nib(img, voxel_spacing=(1, 1, 1), order=3, verb=False, cval=-1024):
    """Resample to a new spacing in the image's current x-y-z orientation.

    This is the function the official evaluation uses, so the 1 mm grid the
    scores are computed on is the one this produces. It is NOT the same grid
    scipy.ndimage.zoom gives you, which is why the prediction should be made on
    this grid too rather than resampled onto it afterwards.
    """
    aff = img.affine
    shp = img.shape
    zms = img.header.get_zooms()
    new_shp = tuple(
        np.rint(
            [
                shp[0] * zms[0] / voxel_spacing[0],
                shp[1] * zms[1] / voxel_spacing[1],
                shp[2] * zms[2] / voxel_spacing[2],
            ]
        ).astype(int)
    )
    new_aff = nib.affines.rescale_affine(aff, shp, voxel_spacing, new_shp)
    new_img = nip.resample_from_to(img, (new_shp, new_aff), order=order, cval=cval)
    if verb:
        print("[*] Image resampled to voxel size:", voxel_spacing)
    return new_img


def resample_mask_nib(msk, voxel_spacing=(1, 1, 1), verb=False):
    """Resample a LABEL MAP to a new spacing. Use this, not resample_nib.

    DEVIATION, and an important one. The official resample_nib hard-codes
    cval=-1024, which is sensible for a CT image and wrong for a label map.
    The new 1 mm grid does not line up exactly with the old field of view, so
    a shell of voxels along the border falls outside it and gets filled with
    -1024. On a realistic anisotropic scan that is thousands of voxels.

    Two things then break. The official compute_dice casts both label maps to
    bool, and -1024 is truthy, so those voxels count as spine and inflate the
    whole-mask Dice. And calc_centroids takes np.unique(...)[1:], which assumes
    the first unique value is the background 0; with -1024 present it drops
    that instead and computes a centroid for label 0.

    Filling with 0 and clipping fixes both.
    """
    out = resample_nib(msk, voxel_spacing, order=0, verb=verb, cval=0)
    arr = np.rint(np.asanyarray(out.dataobj)).astype(np.int16)
    arr[arr < 0] = 0
    return nib.Nifti1Image(arr, out.affine)


def resample_mask_to(msk, to_img, verb=False):
    to_img.header["bitpix"] = 8
    to_img.header["datatype"] = 2
    new_msk = nip.resample_from_to(msk, to_img, order=0)
    if verb:
        print("[*] Mask resampled to image size:", new_msk.header.get_data_shape())
    return new_msk


# ------------------------------------------------------------------ centroids
def load_centroids(ctd_path):
    with open(ctd_path) as json_data:
        dict_list = json.load(json_data)
    ctd_list = []
    for d in dict_list:
        if "direction" in d:
            ctd_list.append(tuple(d["direction"]))
        elif "nan" in str(d):
            continue
        else:
            ctd_list.append([d["label"], d["X"], d["Y"], d["Z"]])
    return ctd_list


def calc_centroids(msk, decimals=1, world=False):
    """Centre of mass of every label, in voxel coordinates of msk's own grid.

    First element of the returned list is the orientation tuple, matching the
    layout load_centroids produces.
    """
    msk_data = np.asanyarray(msk.dataobj, dtype=msk.dataobj.dtype)
    axc = nio.aff2axcodes(msk.affine)
    ctd_list = [axc]
    verts = np.unique(msk_data)
    verts = verts[~np.isnan(verts)]
    # DEVIATION: the original takes [1:], assuming the first unique value is
    # the background 0. Filtering on > 0 is equivalent when that holds and
    # correct when it does not (see resample_mask_nib).
    verts = verts[verts > 0]
    for i in verts:
        msk_temp = np.zeros(msk_data.shape, dtype=bool)
        msk_temp[msk_data == i] = True
        ctr_mass = center_of_mass(msk_temp)
        if world:
            ctr_mass = msk.affine[:3, :3].dot(ctr_mass) + msk.affine[:3, 3]
            ctr_mass = ctr_mass.tolist()
        ctd_list.append([int(i)] + [round(x, decimals) for x in ctr_mass])
    return ctd_list


def reorient_centroids_to(ctd_list, img, decimals=1, verb=False):
    ctd_arr = np.transpose(np.asarray(ctd_list[1:]))
    if len(ctd_arr) == 0:
        print("[#] No centroids present")
        return ctd_list
    v_list = ctd_arr[0].astype(int).tolist()
    ctd_arr = ctd_arr[1:]
    ornt_fr = nio.axcodes2ornt(ctd_list[0])
    axcodes_to = nio.aff2axcodes(img.affine)
    ornt_to = nio.axcodes2ornt(axcodes_to)
    trans = nio.ornt_transform(ornt_fr, ornt_to).astype(int)
    perm = trans[:, 0].tolist()
    shp = np.asarray(img.dataobj.shape)
    ctd_arr[perm] = ctd_arr.copy()
    for ax in trans:
        if ax[1] == -1:
            size = shp[ax[0]]
            ctd_arr[ax[0]] = np.around(size - ctd_arr[ax[0]], decimals)
    out_list = [axcodes_to]
    ctd_list = np.transpose(ctd_arr).tolist()
    for v, ctd in zip(v_list, ctd_list):
        out_list.append([v] + ctd)
    if verb:
        print("[*] Centroids reoriented from", nio.ornt2axcodes(ornt_fr), "to", axcodes_to)
    return out_list


def rescale_centroids(ctd_list, img, voxel_spacing=(1, 1, 1), verb=False):
    """Rescale centroid coordinates to a new spacing, current orientation."""
    ornt_img = nio.io_orientation(img.affine)
    ornt_ctd = nio.axcodes2ornt(ctd_list[0])
    if np.array_equal(ornt_img, ornt_ctd):
        zms = img.header.get_zooms()
    else:
        ornt_trans = nio.ornt_transform(ornt_img, ornt_ctd)
        aff_trans = nio.inv_ornt_aff(ornt_trans, img.dataobj.shape)
        new_aff = np.matmul(img.affine, aff_trans)
        zms = nib.affines.voxel_sizes(new_aff)
    ctd_arr = np.transpose(np.asarray(ctd_list[1:]))
    v_list = ctd_arr[0].astype(int).tolist()
    ctd_arr = ctd_arr[1:]
    ctd_arr[0] = np.around(ctd_arr[0] * zms[0] / voxel_spacing[0], decimals=1)
    ctd_arr[1] = np.around(ctd_arr[1] * zms[1] / voxel_spacing[1], decimals=1)
    ctd_arr[2] = np.around(ctd_arr[2] * zms[2] / voxel_spacing[2], decimals=1)
    out_list = [ctd_list[0]]
    ctd_list = np.transpose(ctd_arr).tolist()
    for v, ctd in zip(v_list, ctd_list):
        out_list.append([v] + ctd)
    if verb:
        print("[*] Rescaled centroid coordinates to spacing =", voxel_spacing, "mm")
    return out_list


def prepare_ctd_array(ctd_list, max_vert_idx=MAX_VERT_IDX):
    """(max_vert_idx, 3) array, row i-1 holds the centroid of label i, else NaN."""
    ctd_arr = np.full((max_vert_idx, 3), np.nan)
    for item in ctd_list[1:]:
        vert_idx = int(item[0])
        if 1 <= vert_idx <= max_vert_idx:
            ctd_arr[vert_idx - 1, :] = [item[1], item[2], item[3]]
    return ctd_arr


# ------------------------------------------------------- display (official)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Circle

colors_itk = (1 / 255) * np.array([
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255],
    [255, 0, 255], [255, 239, 213],                                   # 1-7  C1-C7
    [0, 0, 205], [205, 133, 63], [210, 180, 140], [102, 205, 170], [0, 0, 128],
    [0, 139, 139], [46, 139, 87], [255, 228, 225], [106, 90, 205], [221, 160, 221],
    [233, 150, 122], [165, 42, 42],                                   # 8-19 T1-T12
    [255, 250, 250], [147, 112, 219], [218, 112, 214], [75, 0, 130], [255, 182, 193],
    [60, 179, 113], [255, 235, 205],                                  # 20-26 L1-L6, sacrum
    [255, 235, 205], [255, 228, 196],                                 # 27 cocc, 28 T13
    [218, 165, 32], [0, 128, 128], [188, 143, 143], [255, 105, 180],
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255],
    [255, 0, 255], [255, 239, 213],
    [0, 0, 205], [205, 133, 63], [210, 180, 140], [102, 205, 170], [0, 0, 128],
    [0, 139, 139], [46, 139, 87], [255, 228, 225], [106, 90, 205], [221, 160, 221],
    [233, 150, 122],
    [255, 250, 250], [147, 112, 219], [218, 112, 214], [75, 0, 130], [255, 182, 193],
    [60, 179, 113], [255, 235, 205], [255, 105, 180], [165, 42, 42], [188, 143, 143],
    [255, 235, 205], [255, 228, 196], [218, 165, 32], [0, 128, 128],
])
cm_itk = ListedColormap(colors_itk)
cm_itk.set_bad(color="w", alpha=0)

wdw_sbone = Normalize(vmin=-500, vmax=1300, clip=True)
wdw_hbone = Normalize(vmin=-200, vmax=1000, clip=True)


def create_figure(dpi, *planes):
    fig_h = round(2 * planes[0].shape[0] / dpi, 2)
    plane_w = [p.shape[1] for p in planes]
    w = sum(plane_w)
    fig_w = round(2 * w / dpi, 2)
    x_pos = [0]
    for x in plane_w[:-1]:
        x_pos.append(x_pos[-1] + x)
    fig, axs = plt.subplots(1, len(planes), figsize=(fig_w, fig_h))
    if len(planes) == 1:
        axs = np.array([axs])
    for a in axs:
        a.axis("off")
        idx = axs.tolist().index(a)
        a.set_position([x_pos[idx] / w, 0, plane_w[idx] / w, 1])
    return fig, axs


def plot_sag_centroids(axs, ctd, zms):
    for v in ctd[1:]:
        axs.add_patch(Circle((v[2] * zms[1], v[1] * zms[0]), 2, color=colors_itk[v[0] - 1]))
        axs.text(4, v[1] * zms[0], v_dict.get(v[0], str(v[0])),
                 fontdict={"color": cm_itk(v[0] - 1), "weight": "bold"})


def plot_cor_centroids(axs, ctd, zms):
    for v in ctd[1:]:
        axs.add_patch(Circle((v[3] * zms[2], v[1] * zms[0]), 2, color=colors_itk[v[0] - 1]))
        axs.text(4, v[1] * zms[0], v_dict.get(v[0], str(v[0])),
                 fontdict={"color": cm_itk(v[0] - 1), "weight": "bold"})


# ---------------------------------------------------- VerSe file discovery
import os
import glob as _glob


def _first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def find_verse_cases(root, verb=False):
    """Pair CT, vertebra mask and centroid json across a VerSe directory tree.

    VerSe ships one folder per case, and the filenames carry BIDS-style
    suffixes rather than a plain _seg:

        GL017/sub-gl017_dir-ax_ct.nii.gz
        GL017/sub-gl017_dir-ax_seg-vert_msk.nii.gz
        GL017/sub-gl017_dir-ax_seg-subreg_ctd.json

    A filter like "not endswith('_seg.nii.gz')" therefore treats every mask as
    a CT, and "replace('.nii.gz', '_seg.nii.gz')" never finds a mask at all.
    This anchors on the _ct suffix instead and resolves the siblings from the
    shared stem, handling the _dir-ax / _dir-sag / _dir-iso and _split-
    variants. Falls back to the flat name.nii.gz + name_seg.nii.gz layout.

    Returns a list of dicts with keys name, ct, msk, ctd (msk/ctd may be None).
    """
    cases = []
    cts = []
    for pat in ("**/*_ct.nii.gz", "**/*_ct.nii"):
        cts.extend(_glob.glob(os.path.join(root, pat), recursive=True))
    cts = sorted(set(cts))

    for ct in cts:
        stem = ct[: -len("_ct.nii.gz")] if ct.endswith("_ct.nii.gz") else ct[: -len("_ct.nii")]
        msk = _first_existing(
            [stem + "_seg-vert_msk.nii.gz", stem + "_seg-vert_msk.nii"]
            + sorted(_glob.glob(stem + "*msk.nii*"))
            + sorted(_glob.glob(stem + "*seg*.nii*"))
        )
        ctd = _first_existing(
            [stem + "_seg-subreg_ctd.json", stem + "_ctd.json"]
            + sorted(_glob.glob(stem + "*ctd.json"))
        )
        cases.append({"name": os.path.basename(stem), "ct": ct, "msk": msk, "ctd": ctd})

    if not cases:  # flat layout: name.nii.gz alongside name_seg.nii.gz
        allf = sorted(_glob.glob(os.path.join(root, "**/*.nii.gz"), recursive=True))
        for ct in allf:
            if ct.endswith("_seg.nii.gz") or "_msk" in ct or "_seg-" in ct:
                continue
            stem = ct[: -len(".nii.gz")]
            cases.append({
                "name": os.path.basename(stem),
                "ct": ct,
                "msk": _first_existing([stem + "_seg.nii.gz"]),
                "ctd": _first_existing(sorted(_glob.glob(stem + "*ctd.json"))),
            })

    if verb:
        n_m = sum(1 for c in cases if c["msk"])
        n_c = sum(1 for c in cases if c["ctd"])
        print(f"[*] {len(cases)} cases under {root}: {n_m} with masks, {n_c} with centroid json")
    return cases


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "."
    found = find_verse_cases(target)
    print(f"{len(found)} case(s) under {target}\n")
    print(f"{'case':<34}{'mask':<8}{'ctd':<6}")
    print("-" * 48)
    for c in found:
        print(f"{c['name']:<34}{'yes' if c['msk'] else 'MISSING':<8}"
              f"{'yes' if c['ctd'] else 'no':<6}")
    miss = [c["name"] for c in found if not c["msk"]]
    if miss:
        print(f"\n!! {len(miss)} case(s) with no mask: {', '.join(miss[:10])}")