"""Boundary quality with naming removed.

WHY THIS EXISTS
---------------
The go-or-no-go for the 3-class segmenter is "did boundary quality improve",
and the old way of measuring that was the Dice of correctly NAMED vertebrae.
A 3-class model produces no names, so that number no longer exists.

This is the replacement, and it is a cleaner measurement anyway. Delete the
band, take connected components, match each predicted instance to the
ground-truth vertebra it overlaps most, and compute Dice on that pair. No
naming anywhere, so the number is purely about where the model put the
boundaries.

THE TARGET
----------
Your 29-class model scores 0.8751 on correctly named vertebrae across the whole
test set, but 0.9383 on the 37 cases it handles cleanly, and the median is
0.9274. So most vertebrae are already fine and a tail of 22 percent is badly
broken. Above 0.90 here means the augmentation closed that gap. Below it means
the weak cases are hard for reasons augmentation does not reach, and the plan
needs rethinking before more is built on top.

WHAT TO WATCH BESIDES DICE
--------------------------
Merges and splits matter as much as Dice, because they are what corrupts the
chain handed to the namer. A merged pair makes the chain one too short and
shifts every label below it. Dice can look respectable while the instance count
is wrong.

USAGE
-----
    # on the validation patches, straight after training
    python instance_eval.py --ckpt models/best_model_band.pth

    # on a specific data root
    python instance_eval.py --ckpt ... --root ../../../data/processed
"""

import argparse
import glob
import os

import numpy as np
import scipy.ndimage as ndi
import torch

from multi_model import SpineResUNet

BG, VERT, BAND = 0, 1, 2
EXCLUDE = {26, 27}
MIN_VOX = 100


def instances_from_3class(pred3, min_vox=MIN_VOX):
    """Band out, components in, band given back.

    Dilating each core back into the band is not cosmetic. Without it you
    discard a two or three voxel shell around every vertebra, which is pure
    lost Dice for nothing.
    """
    pred3 = np.asarray(pred3)
    cores = pred3 == VERT
    fg = pred3 > BG

    lab, n = ndi.label(cores)
    if n == 0:
        return np.zeros(pred3.shape, np.int32), 0

    sizes = ndi.sum_labels(cores, lab, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= min_vox) + 1
    if keep.size == 0:
        return np.zeros(pred3.shape, np.int32), 0

    lut = np.zeros(n + 1, np.int32)
    lut[keep] = np.arange(1, keep.size + 1)
    inst = lut[lab]

    # hand the band back to whichever core is nearest
    todo = fg & (inst == 0)
    if todo.any() and (inst > 0).any():
        _, ind = ndi.distance_transform_edt(inst == 0, return_indices=True)
        inst[todo] = inst[tuple(ind)][todo]
    return inst, int(keep.size)


def score_patch(pred3, gt_labels, min_vox=MIN_VOX, exclude=EXCLUDE):
    """Match predicted instances to ground-truth vertebrae and score the pairs."""
    gt = np.asarray(gt_labels).astype(np.int32)
    present = [int(c) for c in np.unique(gt)
               if c > 0 and int(c) not in exclude
               and (gt == c).sum() >= min_vox]
    if not present:
        return None

    inst, n_inst = instances_from_3class(pred3, min_vox)

    dices, best_of = [], {}
    missed = 0
    for g in present:
        gm = gt == g
        ids, counts = np.unique(inst[gm], return_counts=True)
        ok = ids > 0
        if not ok.any():
            missed += 1
            dices.append(0.0)
            continue
        b = int(ids[ok][counts[ok].argmax()])
        inter = int((inst == b)[gm].sum())
        dices.append(2.0 * inter / (int((inst == b).sum()) + int(gm.sum())))
        best_of.setdefault(b, []).append(g)

    merged = sum(len(v) - 1 for v in best_of.values() if len(v) > 1)
    return {
        "n_gt": len(present), "n_inst": n_inst,
        "dice": float(np.mean(dices)), "missed": missed, "merged": merged,
        "split": max(0, n_inst - len(best_of)),
    }


# ---------------------------------------------------------------- checkpoint
def load_model(path, device):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    bf = int(sd["enc1.conv1.weight"].shape[0])
    nc = int(sd["final.weight"].shape[0])
    if nc != 3:
        raise SystemExit(
            f"this checkpoint has {nc} output classes, not 3. instance_eval is "
            f"for the band model. Train with TARGETS=band.")
    m = SpineResUNet(out_channels=nc, base_filters=bf)
    # The deep-supervision heads are inert at inference. A checkpoint trained
    # WITH them carries ds2/ds3 weights this model does not want, and one
    # trained without them lacks weights a ds model would want. Neither is an
    # error, so both directions are filtered.
    missing, unexpected = m.load_state_dict(sd, strict=False)
    aux = ("ds2.", "ds3.")
    extra = [k for k in missing if not k.startswith(aux)]
    odd = [k for k in unexpected if not k.startswith(aux)]
    if extra or odd:
        raise RuntimeError(f"checkpoint mismatch: missing {extra}, "
                           f"unexpected {odd}")
    print(f"--> {os.path.basename(path)}  base={bf}  classes={nc}  "
          f"params {sum(p.numel() for p in m.parameters()):,}")
    return m.to(device).eval()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT",
                                                     "../../../data/processed"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)

    imgs = sorted(glob.glob(os.path.join(a.root, a.split, "images", "*.npy")))
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        raise SystemExit(f"no patches under {a.root}/{a.split}/images")
    print(f"--> {len(imgs)} '{a.split}' patches on {device}\n")

    rows = []
    for i, p in enumerate(imgs, 1):
        g = p.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
        if not os.path.exists(g):
            g = p.replace("/images/", "/masks/")
        x = torch.from_numpy(np.load(p).astype(np.float32))[None, None].to(device)
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        pred3 = out.float().argmax(1)[0].cpu().numpy()
        r = score_patch(pred3, np.load(g))
        if r:
            rows.append(r)
        if i % 200 == 0:
            print(f"  {i}/{len(imgs)}", flush=True)

    if not rows:
        raise SystemExit("no patch had a scoreable vertebra")

    dice = np.mean([r["dice"] for r in rows])
    n_gt = sum(r["n_gt"] for r in rows)
    print("\n" + "=" * 64)
    print(f"INSTANCE QUALITY, naming removed   {len(rows)} patches, "
          f"{n_gt} vertebrae")
    print("=" * 64)
    print(f"  mean instance Dice        {dice:.4f}")
    print(f"  vertebrae with no instance {sum(r['missed'] for r in rows)} "
          f"({100 * sum(r['missed'] for r in rows) / n_gt:.1f}%)")
    print(f"  merged into a neighbour    {sum(r['merged'] for r in rows)} "
          f"({100 * sum(r['merged'] for r in rows) / n_gt:.1f}%)")
    print(f"  surplus instances          {sum(r['split'] for r in rows)}")
    print(f"  instances per patch        {np.mean([r['n_inst'] for r in rows]):.2f} "
          f"against {np.mean([r['n_gt'] for r in rows]):.2f} vertebrae")
    print()
    print(f"  reference, 29-class model on the test set:")
    print(f"    0.8751 over everything, 0.9274 median, 0.9383 on its clean cases")
    print()
    if dice >= 0.90:
        print("  ABOVE 0.90. The augmentation closed the case-level gap and the")
        print("  3-class target is cutting cleanly. Build the namer behind it.")
    else:
        print("  BELOW 0.90. Check merges first. A high merge rate is a band")
        print("  problem, so raise BAND_WEIGHT or the band radius. Low merges")
        print("  with low Dice is a segmentation problem, not a band one.")


if __name__ == "__main__":
    main()
