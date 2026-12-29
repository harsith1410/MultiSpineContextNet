"""Boundary quality with naming removed, and a sweep over how the band is read.

WHY THIS EXISTS
---------------
The go-or-no-go for the 3-class segmenter is "did boundary quality improve",
and the old way of measuring that was the Dice of correctly NAMED vertebrae.
A 3-class model produces no names, so that number no longer exists.

This is the replacement. Delete the band, take connected components, match each
predicted instance to the ground-truth vertebra it overlaps most, and compute
Dice on that pair. No naming anywhere, so the number is purely about where the
model put the boundaries.

WHAT CHANGED, AND WHY
---------------------
The first run of this script scored 0.8099 with 13.0 percent of vertebrae
merged into a neighbour, against a ground-truth-band floor of 0.050 merges per
patch. Working backwards from those numbers the non-merged instances are at
0.930, which is already where they need to be. Every missing point is a merge.

A merge is a hole in the predicted band. Band Dice of 0.73 is an average and
an average hides holes, so the interfaces that fail are the tightly packed
mid-thoracic levels where the gap is under a millimetre.

The old code took the argmax and threw the probabilities away, which is the
most fragile possible way to read a band. It cuts only where P(band) beats both
other classes, so an interface where the band reached 0.35 and lost is left
wide open. Three readings are now available:

    argmax      the original. Kept so the 0.8099 baseline reproduces.
    thresh      cut wherever P(band) > t, for t well below 0.5.
    watershed   flood from confident vertebra interiors using P(band) as the
                elevation map. Basins meet at the ridge of band probability
                whether or not that ridge crosses any threshold, so holes
                stop mattering.

Everything else is held fixed between the readings. The foreground is always
"argmax is not background", exactly as before, so the only variable is where
the cut is made.

THE TARGET
----------
Non-merged instances sit at 0.930. To reach 0.90 overall the broken rate has
to fall from 13.6 percent to about 3.5 percent:

    (1 - f) * 0.930 + f * 0.05 = 0.90   ->   f = 0.034

So read the merge column before the Dice column.

USAGE
-----
    # the sweep, which is the point of this version
    python instance_eval.py --ckpt models/best_model_band_b16.pth --limit 200

    # one reading only, when you already know which you want
    python instance_eval.py --ckpt ... --modes argmax
    python instance_eval.py --ckpt ... --modes watershed --limit 400

    # the full grid, slower
    python instance_eval.py --ckpt ... --full --limit 200
"""

import argparse
import glob
import os

import numpy as np
import scipy.ndimage as ndi
import torch

from multi_model import SpineResUNet

try:
    from skimage.segmentation import watershed as _watershed
    HAVE_WATERSHED = True
except ImportError:
    HAVE_WATERSHED = False

BG, VERT, BAND = 0, 1, 2
EXCLUDE = {26, 27}
MIN_VOX = 100

# Defaults for the two new readings. The sweep exists because these are guesses.
BAND_THRESH = 0.30
SEED_THRESH = 0.60
SEED_BAND_MAX = 0.20
SEED_ERODE = 1


# ------------------------------------------------------------- instances

def _components_and_giveback(cores, fg, min_vox=MIN_VOX):
    """Components on a cut mask, small ones dropped, cut voxels handed back.

    Dilating each core back into the band is not cosmetic. Without it you
    discard a two or three voxel shell around every vertebra, which is pure
    lost Dice for nothing.
    """
    lab, n = ndi.label(cores)
    if n == 0:
        return np.zeros(cores.shape, np.int32), 0

    sizes = ndi.sum_labels(cores, lab, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= min_vox) + 1
    if keep.size == 0:
        return np.zeros(cores.shape, np.int32), 0

    lut = np.zeros(n + 1, np.int32)
    lut[keep] = np.arange(1, keep.size + 1)
    inst = lut[lab]

    # hand the band back to whichever core is nearest
    todo = fg & (inst == 0)
    if todo.any() and (inst > 0).any():
        _, ind = ndi.distance_transform_edt(inst == 0, return_indices=True)
        inst[todo] = inst[tuple(ind)][todo]
    return inst, int(keep.size)


def instances_from_3class(pred3, min_vox=MIN_VOX):
    """The original reading, kept verbatim so the baseline reproduces."""
    pred3 = np.asarray(pred3)
    return _components_and_giveback(pred3 == VERT, pred3 > BG, min_vox)


def instances_from_probs(probs, mode="argmax", band_thresh=BAND_THRESH,
                         seed_thresh=SEED_THRESH, seed_band_max=SEED_BAND_MAX,
                         seed_erode=SEED_ERODE, min_vox=MIN_VOX):
    """probs: (3, D, H, W) softmax over [background, vertebra, band]."""
    probs = np.asarray(probs, dtype=np.float32)
    pred3 = probs.argmax(0)
    fg = pred3 > BG                       # identical to the original, always
    if not fg.any():
        return np.zeros(pred3.shape, np.int32), 0

    if mode == "argmax":
        return _components_and_giveback(pred3 == VERT, fg, min_vox)

    if mode == "thresh":
        return _components_and_giveback(fg & (probs[BAND] <= band_thresh),
                                        fg, min_vox)

    if mode == "watershed":
        if not HAVE_WATERSHED:
            raise SystemExit("watershed needs scikit-image: pip install scikit-image")
        seeds = fg & (probs[VERT] >= seed_thresh) & (probs[BAND] <= seed_band_max)
        for _ in range(int(seed_erode)):
            seeds = ndi.binary_erosion(seeds)
        markers, n = ndi.label(seeds)
        if n == 0:
            # No confident interior anywhere. Fall back rather than return nothing.
            return _components_and_giveback(fg & (probs[BAND] <= band_thresh),
                                            fg, min_vox)
        # A seed smaller than a quarter of min_vox is noise and would otherwise
        # claim a basin of its own, turning one vertebra into two.
        sizes = ndi.sum_labels(seeds, markers, index=np.arange(1, n + 1))
        keep = np.flatnonzero(sizes >= max(min_vox // 4, 1)) + 1
        if keep.size == 0:
            return _components_and_giveback(fg & (probs[BAND] <= band_thresh),
                                            fg, min_vox)
        lut = np.zeros(n + 1, np.int32)
        lut[keep] = np.arange(1, keep.size + 1)
        markers = lut[markers]

        inst = _watershed(probs[BAND], markers, mask=fg).astype(np.int32)

        # Watershed fills the whole foreground, so drop undersized basins and
        # give their voxels to a neighbour rather than losing them.
        if inst.max() == 0:
            return inst, 0
        counts = np.bincount(inst.ravel())
        counts[0] = 0
        keep2 = np.flatnonzero(counts >= min_vox)
        if keep2.size == 0:
            return np.zeros(inst.shape, np.int32), 0
        lut2 = np.zeros(counts.size, np.int32)
        lut2[keep2] = np.arange(1, keep2.size + 1)
        inst = lut2[inst]
        todo = fg & (inst == 0)
        if todo.any() and (inst > 0).any():
            _, ind = ndi.distance_transform_edt(inst == 0, return_indices=True)
            inst[todo] = inst[tuple(ind)][todo]
        return inst, int(keep2.size)

    raise ValueError(f"unknown mode {mode!r}")


# ---------------------------------------------------------------- scoring

def score_instances(inst, n_inst, gt_labels, min_vox=MIN_VOX, exclude=EXCLUDE):
    """Match predicted instances to ground-truth vertebrae and score the pairs."""
    gt = np.asarray(gt_labels).astype(np.int32)
    present = [int(c) for c in np.unique(gt)
               if c > 0 and int(c) not in exclude
               and (gt == c).sum() >= min_vox]
    if not present:
        return None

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


def score_patch(pred3, gt_labels, min_vox=MIN_VOX, exclude=EXCLUDE):
    """Back-compatible entry point taking an argmax label volume."""
    inst, n = instances_from_3class(pred3, min_vox)
    return score_instances(inst, n, gt_labels, min_vox, exclude)


# ------------------------------------------------------------------ grid

def build_grid(modes=None, full=False):
    """The readings to try, cheapest first. argmax is always first."""
    grid = [{"mode": "argmax"}]
    thr = (0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15) if full else (0.40, 0.30, 0.20)
    grid += [{"mode": "thresh", "band_thresh": t} for t in thr]
    if HAVE_WATERSHED:
        seeds = (0.50, 0.60, 0.70) if full else (0.50, 0.60)
        erodes = (0, 1, 2) if full else (0, 1)
        grid += [{"mode": "watershed", "seed_thresh": s, "seed_erode": e}
                 for s in seeds for e in erodes]
    if modes:
        grid = [c for c in grid if c["mode"] in modes]
    return grid


def describe(cfg):
    if cfg["mode"] == "argmax":
        return "argmax (baseline)"
    if cfg["mode"] == "thresh":
        return f"thresh  t={cfg['band_thresh']:.2f}"
    return (f"watershed  seed={cfg.get('seed_thresh', SEED_THRESH):.2f} "
            f"erode={cfg.get('seed_erode', SEED_ERODE)}")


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


# ------------------------------------------------------------------- main

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT",
                                                     "../../../data/processed"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--modes", nargs="*", default=None,
                    choices=["argmax", "thresh", "watershed"],
                    help="restrict the sweep to these readings")
    ap.add_argument("--full", action="store_true",
                    help="the wide grid, roughly three times slower")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)

    imgs = sorted(glob.glob(os.path.join(a.root, a.split, "images", "*.npy")))
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        raise SystemExit(f"no patches under {a.root}/{a.split}/images")

    grid = build_grid(a.modes, a.full)
    if not HAVE_WATERSHED:
        print("!!! scikit-image not found, watershed skipped. pip install scikit-image")
    print(f"--> {len(imgs)} '{a.split}' patches on {device}, "
          f"{len(grid)} readings each\n")

    rows = {describe(c): [] for c in grid}

    for i, p in enumerate(imgs, 1):
        g = p.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
        if not os.path.exists(g):
            g = p.replace("/images/", "/masks/")
        x = torch.from_numpy(np.load(p).astype(np.float32))[None, None].to(device)
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        # One forward pass per patch, reused by every reading. This is where
        # the probabilities are kept instead of being collapsed to an argmax.
        probs = torch.softmax(out.float(), dim=1)[0].cpu().numpy()
        gt = np.load(g)

        for c in grid:
            inst, n = instances_from_probs(probs, **c)
            r = score_instances(inst, n, gt)
            if r:
                rows[describe(c)].append(r)

        if i % 25 == 0:
            print(f"  {i}/{len(imgs)}", flush=True)

    # ------------------------------------------------------------- report
    def agg(rs):
        n_gt = sum(r["n_gt"] for r in rs)
        return {
            "dice": float(np.mean([r["dice"] for r in rs])),
            "missed": 100 * sum(r["missed"] for r in rs) / n_gt,
            "merged": 100 * sum(r["merged"] for r in rs) / n_gt,
            "surplus": sum(r["split"] for r in rs),
            "inst": float(np.mean([r["n_inst"] for r in rs])),
            "gt": float(np.mean([r["n_gt"] for r in rs])),
            "n_gt": n_gt, "n": len(rs),
        }

    table = {k: agg(v) for k, v in rows.items() if v}
    if not table:
        raise SystemExit("no patch had a scoreable vertebra")

    first = next(iter(table.values()))
    print("\n" + "=" * 78)
    print(f"INSTANCE QUALITY, naming removed   {first['n']} patches, "
          f"{first['n_gt']} vertebrae")
    print("=" * 78)
    print(f"{'reading':<28} {'Dice':>7} {'merged':>8} {'missed':>8} "
          f"{'surplus':>8} {'inst/gt':>12}")
    print("-" * 78)
    for k, v in table.items():
        print(f"{k:<28} {v['dice']:>7.4f} {v['merged']:>7.1f}% {v['missed']:>7.1f}% "
              f"{v['surplus']:>8d} {v['inst']:>5.2f}/{v['gt']:<6.2f}")
    print("-" * 78)

    base = table.get("argmax (baseline)")
    if base:
        print(f"\n  baseline check: argmax gives {base['dice']:.4f} with "
              f"{base['merged']:.1f}% merged.")
        print(f"  the earlier run gave 0.8099 with 13.0%. if these differ by more")
        print(f"  than rounding, the data or checkpoint is not the same one.")

    best_k = max(table, key=lambda k: table[k]["dice"])
    best = table[best_k]
    print(f"\n  best reading: {best_k}")
    print(f"    Dice   {best['dice']:.4f}" +
          (f"  ({best['dice'] - base['dice']:+.4f} vs argmax)" if base else ""))
    print(f"    merged {best['merged']:.1f}%" +
          (f"  ({best['merged'] - base['merged']:+.1f} points)" if base else ""))

    broken = best["merged"] + best["missed"]
    clean = (best["dice"] - (broken / 100) * 0.05) / (1 - broken / 100) \
        if broken < 100 else float("nan")
    print(f"\n  implied Dice of non-merged instances: {clean:.3f}")
    print(f"  broken rate: {broken:.1f}%, and 3.5% is what 0.90 overall needs")
    print()
    print("  reference, 29-class model on the test set:")
    print("    0.8751 over everything, 0.9274 median, 0.9383 on its clean cases")
    print()

    if best["dice"] >= 0.90:
        print("  ABOVE 0.90. The band is cutting cleanly under this reading.")
        print("  Fix the reading in the combine script and build the namer.")
    elif best["merged"] < 5.0:
        print("  BELOW 0.90 but merges are under 5%. The band is no longer the")
        print("  bottleneck, so the remaining gap is boundary quality and more")
        print("  post-processing will not reach it. Retraining would.")
    else:
        print("  BELOW 0.90 with merges still high. The band has holes the")
        print("  reading cannot close. Retrain at radius 3, or BAND_WEIGHT 8.")


if __name__ == "__main__":
    main()