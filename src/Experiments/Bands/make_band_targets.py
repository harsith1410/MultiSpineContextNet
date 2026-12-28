"""Build 3-class targets from the 29-class mask patches you already have.

WHY A THIRD CLASS
-----------------
Adjacent vertebrae touch at the facet joints. There is no background between
them, so a background-against-foreground mask comes back as ONE connected
object running the whole length of the spine. Connected components on that
gives you one instance, not seventeen.

The 29-class model currently gets its instance boundaries for free, because the
label value changes where one vertebra ends. But that welds two failures
together: a naming mistake also moves a boundary, and a wobbly boundary also
breaks the chain. Splitting them is the whole point of the redesign.

So the target becomes

    0  background
    1  vertebra
    2  separation band, where two vertebrae meet

Delete class 2 and the spine falls apart into individual bones. Give it back
afterwards, by growing each instance into the band next to it, and no
foreground voxel is lost.

HOW THE BAND IS FOUND
---------------------
A foreground voxel is on a junction when two different labels appear within a
small neighbourhood of it. The obvious implementation dilates every label and
looks for overlaps, which costs one dilation per label. This does it in two
filter passes regardless of how many vertebrae are in the patch, by comparing
the largest and smallest label in each neighbourhood.

WHY THIS AND NOT A FULL RE-PREPROCESS
-------------------------------------
Deriving the band from the saved patches costs ten minutes and no re-upload.
The one imperfection is at patch borders, where a neighbouring vertebra may sit
just outside the patch and go unseen, so a junction there is missed. That
affects a thin rim of each patch, which is also where the network has least
context and the sliding window trusts it least. Rebuilding from the raw volumes
would fix it, at the cost of regenerating and re-uploading about 28 GB.

USAGE
-----
    # look before you leap: compare radii on your real data, write nothing
    python make_band_targets.py --root ../../../data/processed --dry-run

    # build it
    python make_band_targets.py --root ../../../data/processed --radius 2
"""

import argparse
import glob
import os

import numpy as np
import scipy.ndimage as ndi

BG, VERT, BAND = 0, 1, 2

# Labels that are not presacral vertebrae. VerSe'20 test masks contain none of
# these, and a sacrum touching L5 would otherwise manufacture a junction that
# the test set never has.
EXCLUDE = {26, 27}

MIN_PIECE_VOX = 100     # ignore slivers when counting, both in GT and after


def band_from_labels(mask, radius=2, exclude=EXCLUDE):
    """3-class target from a 29-class label patch.

    For every foreground voxel, compare the largest and the smallest label in
    a cube of side 2*radius+1 around it. If they differ, two vertebrae meet
    there. Two separable filter passes, independent of the number of labels.
    """
    lab = np.asarray(mask).astype(np.int16)
    if exclude:
        lab = lab.copy()
        for c in exclude:
            lab[lab == c] = 0

    fg = lab > 0
    out = np.where(fg, VERT, BG).astype(np.uint8)
    if radius <= 0 or not fg.any():
        return out

    k = 2 * int(radius) + 1
    hi = ndi.maximum_filter(lab, size=k, mode="nearest")
    # Background must not win the minimum, or every surface voxel looks like a
    # junction. Sending it to a value above every real label keeps it out.
    lo = ndi.minimum_filter(np.where(fg, lab, np.int16(999)), size=k,
                            mode="nearest")

    out[fg & (hi != lo)] = BAND
    return out


# ---------------------------------------------------------------- validation
def _count_pieces(binary, min_vox=MIN_PIECE_VOX):
    lab, n = ndi.label(binary)
    if n == 0:
        return 0
    sizes = ndi.sum_labels(binary, lab, index=np.arange(1, n + 1))
    return int((sizes >= min_vox).sum())


def _touches_border(binary):
    """Does this piece reach any face of the patch?"""
    return bool(binary[0].any() or binary[-1].any()
                or binary[:, 0].any() or binary[:, -1].any()
                or binary[:, :, 0].any() or binary[:, :, -1].any())


def check_patch(mask, radius, exclude=EXCLUDE):
    """Does deleting the band split this patch into the right number of bones?

    Splits are counted per vertebra rather than per patch, and separately for
    vertebrae that touch a face of the patch. A bone clipped by the crop can
    easily land inside as two disconnected blobs, its body and the tip of a
    process, joined only by material that fell outside. That is an artifact of
    cutting patches out of a volume, not a fault in the band, and it cannot
    happen at inference where the model sees whole volumes.
    """
    lab = np.asarray(mask).astype(np.int16)
    present = [int(c) for c in np.unique(lab)
               if c > 0 and int(c) not in exclude
               and (lab == c).sum() >= MIN_PIECE_VOX]
    n_true = len(present)
    if n_true == 0:
        return None

    t = band_from_labels(lab, radius, exclude)
    n_found = _count_pieces(t == VERT)
    fg = (t > 0).sum()

    # per-vertebra split, split by whether the bone reaches the patch edge
    edge_tot = edge_split = inner_tot = inner_split = 0
    core = t == VERT
    for c in present:
        piece = core & (lab == c)
        k = _count_pieces(piece)
        if _touches_border(lab == c):
            edge_tot += 1
            edge_split += int(k > 1)
        else:
            inner_tot += 1
            inner_split += int(k > 1)

    return {
        "n_true": n_true,
        "n_found": n_found,
        "merged": max(0, n_true - n_found),
        "split": max(0, n_found - n_true),
        "band_frac": float((t == BAND).sum() / max(fg, 1)),
        "edge_tot": edge_tot, "edge_split": edge_split,
        "inner_tot": inner_tot, "inner_split": inner_split,
    }


def validate(root, radii=(1, 2, 3), split="train", sample=400, seed=0):
    paths = sorted(glob.glob(os.path.join(root, split, "masks", "*.npy")))
    if not paths:
        raise SystemExit(f"no mask patches under {root}/{split}/masks")
    rng = np.random.default_rng(seed)
    if sample and len(paths) > sample:
        paths = [paths[i] for i in rng.choice(len(paths), sample, replace=False)]

    print(f"--- validating on {len(paths)} '{split}' patches ---")
    print(f"{'radius':>7}{'exact':>9}{'merged':>9}{'split':>8}"
          f"{'band % of fg':>14}{'mean bones':>12}"
          f"{'split@edge':>12}{'split@inner':>13}")
    best = None
    for r in radii:
        rows = [c for c in (check_patch(np.load(p), r) for p in paths) if c]
        if not rows:
            continue
        exact = np.mean([c["merged"] == 0 and c["split"] == 0 for c in rows])
        merged = np.mean([c["merged"] for c in rows])
        splt = np.mean([c["split"] for c in rows])
        frac = np.mean([c["band_frac"] for c in rows])
        bones = np.mean([c["n_true"] for c in rows])
        et = sum(c["edge_tot"] for c in rows); es = sum(c["edge_split"] for c in rows)
        it = sum(c["inner_tot"] for c in rows); isp = sum(c["inner_split"] for c in rows)
        print(f"{r:>7}{exact * 100:>8.1f}%{merged:>9.3f}{splt:>8.3f}"
              f"{frac * 100:>13.1f}%{bones:>12.2f}"
              f"{100 * es / max(et, 1):>11.1f}%{100 * isp / max(it, 1):>12.1f}%")
        # Merges are what break the chain and they are the thing the band is
        # for. Band fraction is a mild cost. Splits at the patch edge are an
        # artifact and are deliberately not scored.
        score = -merged - 0.3 * frac
        if best is None or score > best[1]:
            best = (r, score)

    print()
    print("  exact   fraction of patches where deleting the band gives exactly")
    print("          one component per vertebra. This is the number that matters.")
    print("  merged  vertebrae per patch still stuck to a neighbour. Raise the")
    print("          radius to fix, at the cost of a thicker band.")
    print("  split   one vertebra broken into two. The two columns on the right")
    print("          separate bones that touch a patch face from those fully")
    print("          inside it. Only the inner number is real: an edge split is")
    print("          the crop cutting a bone in half, which cannot happen at")
    print("          inference, where the model sees whole volumes.")
    print("  band %  how much of the foreground is spent on the band. It is all")
    print("          given back after the split, but a fat band is a harder")
    print("          target to learn and a blunter instrument.")
    if best:
        print(f"\n  suggested radius {best[0]}")
    print("  Prefer 2 over 1 unless merges force you higher. A one-voxel band is")
    print("  a very thin target, and at inference a predicted band with any gap")
    print("  in it fails to cut the spine apart at all.")
    return best[0] if best else 2


# ---------------------------------------------------------------- build
def build(root, radius, splits=("train", "val"), overwrite=True):
    total = 0
    for split in splits:
        src = os.path.join(root, split, "masks")
        dst = os.path.join(root, split, "masks3")
        paths = sorted(glob.glob(os.path.join(src, "*.npy")))
        if not paths:
            print(f"  !! no patches under {src}, skipping")
            continue
        os.makedirs(dst, exist_ok=True)

        n_band = n_fg = 0
        for i, p in enumerate(paths, 1):
            out_path = os.path.join(dst, os.path.basename(p))
            if not overwrite and os.path.exists(out_path):
                continue
            t = band_from_labels(np.load(p), radius)
            np.save(out_path, t)
            n_band += int((t == BAND).sum())
            n_fg += int((t > 0).sum())
            if i % 500 == 0:
                print(f"  {split}: {i}/{len(paths)}", flush=True)
        total += len(paths)
        print(f"--> {split}: {len(paths)} targets in {dst}, "
              f"band is {100 * n_band / max(n_fg, 1):.1f}% of foreground")

    print(f"--> {total} patches written at radius {radius}")
    print("\n  Class weights for training. The band is thin and rare, so without")
    print("  a weight the network scores well by never predicting it, and then")
    print("  nothing separates the vertebrae. Start at BAND_WEIGHT=4.")


# ---------------------------------------------------------------- self test
def self_test():
    ok = True
    # three stacked blocks that TOUCH, which is the whole problem
    v = np.zeros((40, 40, 150), np.uint8)
    for i, lab in enumerate((11, 12, 13)):
        v[10:30, 10:30, 10 + i * 45: 10 + (i + 1) * 45] = lab

    binary_pieces = _count_pieces(v > 0)
    print(f"[1] touching bones, binary mask -> {binary_pieces} object(s)")
    ok &= binary_pieces == 1

    t = band_from_labels(v, radius=2)
    pieces = _count_pieces(t == VERT)
    print(f"[2] after deleting the band  -> {pieces} object(s)")
    ok &= pieces == 3

    # no foreground may be lost once the band is given back
    ok &= bool(((t > 0) == (v > 0)).all())
    print(f"[3] foreground preserved exactly: {bool(((t > 0) == (v > 0)).all())}")

    # a gap between bones must not invent a band
    g = np.zeros((40, 40, 150), np.uint8)
    for i, lab in enumerate((11, 12)):
        g[10:30, 10:30, 10 + i * 60: 50 + i * 60] = lab
    tg = band_from_labels(g, radius=2)
    print(f"[4] bones with a real gap, band voxels: {(tg == BAND).sum()}")
    ok &= (tg == BAND).sum() == 0

    # sacrum must not manufacture a junction with L5
    s = np.zeros((40, 40, 100), np.uint8)
    s[10:30, 10:30, 10:50] = 24
    s[10:30, 10:30, 50:90] = 26
    ts = band_from_labels(s, radius=2)
    print(f"[5] L5 against sacrum, band voxels: {(ts == BAND).sum()}, "
          f"sacrum kept as foreground: {bool((ts[:, :, 50:90] > 0).any())}")
    ok &= (ts == BAND).sum() == 0
    ok &= not bool((ts[:, :, 50:90] > 0).any())

    print("\nSELF TEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../../../data/processed")
    ap.add_argument("--radius", type=int, default=0,
                    help="0 means validate first and use the suggestion")
    ap.add_argument("--dry-run", action="store_true",
                    help="compare radii and write nothing")
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        raise SystemExit(0 if self_test() else 1)

    suggested = validate(a.root, sample=a.sample)
    if a.dry_run:
        raise SystemExit(0)
    build(a.root, a.radius or suggested)