"""Boundary quality with naming removed, sweeping how instances are formed.

WHY THIS EXISTS
---------------
The go-or-no-go for the 3-class segmenter is "did boundary quality improve",
and the old way of measuring that was the Dice of correctly NAMED vertebrae.
A 3-class model produces no names, so that number no longer exists.

This is the replacement. Match each predicted instance to the ground-truth
vertebra it overlaps most and compute Dice on that pair. No naming anywhere,
so the number is purely about where the model put the boundaries.

WHAT THE SWEEP IS FOR
---------------------
Run 1, argmax only:          0.8099   13.0% merged
Run 2, adding thresh and watershed:
    thresh t=0.20            0.8143   12.3% merged
    watershed erode=1        0.8484    5.1% merged, but surplus 169 -> 321

Two findings came out of that.

Lowering the band threshold barely moved anything, so the holes in the band
are real gaps rather than near-misses that argmax lost by a nose. There is
nothing for a threshold to recover.

Watershed with erosion halved the merges but created splits, because a single
global erosion count is wrong in both directions at once. Too little and the
seed bridges through a hole, giving one marker for two vertebrae. Too much and
a vertebra's seed breaks into a body plus crumbs, each of which claims a basin.

The deciding observation is that EVERY growing method returns exactly one
region per marker. Euclidean Voronoi, geodesic Voronoi, Dijkstra, fast
marching and watershed all place the boundary BETWEEN seeds and none of them
can manufacture a boundary that was never seeded. So merges and splits are
both seeding failures, and the growing method is not the lever.

Hence this version sweeps SEEDING, with the growing method held fixed.

    erode   threshold on P(vertebra), then N binary erosions. What you ran.
    hmax    distance transform of the band-free interior, then h-maxima.
            Each vertebra is roughly convex so its distance transform has
            one dominant peak at its centre. h sets how deep a valley must
            be for two peaks to count as separate objects, which scales
            with the object instead of being a fixed voxel count. A crumb
            has a shallow peak and is absorbed. A real neighbour has a deep
            valley and survives.

THE TARGET
----------
Non-merged instances sit at 0.930. To reach 0.90 overall the broken rate has
to fall to about 3.5 percent, so read the merged and split columns before the
Dice column.

USAGE
-----
    python instance_eval.py --ckpt models/best_model_band_b16.pth --limit 200
    python instance_eval.py --ckpt ... --limit 200 --full
    python instance_eval.py --ckpt ... --seeding hmax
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
    from skimage.morphology import h_maxima as _h_maxima
    HAVE_SKIMAGE = True
except ImportError:
    HAVE_SKIMAGE = False

BG, VERT, BAND = 0, 1, 2
EXCLUDE = {26, 27}
MIN_VOX = 100


# ----------------------------------------------------------------- growing

def _components_and_giveback(cores, fg, min_vox=MIN_VOX):
    """Components on a cut mask, small ones dropped, cut voxels handed back.

    Handing the band back is not cosmetic. Without it you discard a two or
    three voxel shell around every vertebra, which is pure lost Dice.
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
    todo = fg & (inst == 0)
    if todo.any() and (inst > 0).any():
        _, ind = ndi.distance_transform_edt(inst == 0, return_indices=True)
        inst[todo] = inst[tuple(ind)][todo]
    return inst, int(keep.size)


def _prune_and_giveback(inst, fg, min_vox=MIN_VOX):
    """Drop undersized regions from an already-grown labelling, give them away."""
    if inst.max() == 0:
        return inst, 0
    counts = np.bincount(inst.ravel())
    counts[0] = 0
    keep = np.flatnonzero(counts >= min_vox)
    if keep.size == 0:
        return np.zeros(inst.shape, np.int32), 0
    lut = np.zeros(counts.size, np.int32)
    lut[keep] = np.arange(1, keep.size + 1)
    inst = lut[inst]
    todo = fg & (inst == 0)
    if todo.any() and (inst > 0).any():
        _, ind = ndi.distance_transform_edt(inst == 0, return_indices=True)
        inst[todo] = inst[tuple(ind)][todo]
    return inst, int(keep.size)


# ----------------------------------------------------------------- seeding

def seeds_erode(probs, fg, seed_thresh=0.60, seed_band_max=0.20, seed_erode=1,
                min_seed=MIN_VOX // 4):
    """Threshold P(vertebra), exclude anything bandish, erode N times."""
    s = fg & (probs[VERT] >= seed_thresh) & (probs[BAND] <= seed_band_max)
    for _ in range(int(seed_erode)):
        s = ndi.binary_erosion(s)
    m, n = ndi.label(s)
    if n == 0:
        return m, 0
    sizes = ndi.sum_labels(s, m, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= max(min_seed, 1)) + 1
    if keep.size == 0:
        return np.zeros_like(m), 0
    lut = np.zeros(n + 1, np.int32)
    lut[keep] = np.arange(1, keep.size + 1)
    return lut[m], int(keep.size)


def seeds_hmax(probs, fg, core_band_max=0.30, h=2.5, min_seed=MIN_VOX // 4,
               dt_cache=None):
    """h-maxima of the distance transform of the band-free interior.

    dt_cache keyed on core_band_max, because the distance transform is the
    expensive part and is shared by every h value in the sweep.
    """
    key = round(float(core_band_max), 4)
    if dt_cache is not None and key in dt_cache:
        core, dt = dt_cache[key]
    else:
        core = fg & (probs[BAND] <= core_band_max)
        dt = ndi.distance_transform_edt(core).astype(np.float32)
        if dt_cache is not None:
            dt_cache[key] = (core, dt)

    if not core.any():
        return np.zeros(fg.shape, np.int32), 0
    peaks = _h_maxima(dt, float(h)) & core
    m, n = ndi.label(peaks)
    if n == 0:
        return m.astype(np.int32), 0
    sizes = ndi.sum_labels(peaks, m, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= max(min_seed // 8, 1)) + 1
    if keep.size == 0:
        return np.zeros(fg.shape, np.int32), 0
    lut = np.zeros(n + 1, np.int32)
    lut[keep] = np.arange(1, keep.size + 1)
    return lut[m], int(keep.size)



def seeds_profile(probs, fg, prom=0.08, smooth=3, union_t=None, is_axis=2,
                  min_seed=MIN_VOX // 4):
    """Cut planes from the 1-D band profile along the head-to-foot axis.

    Why this and not h-maxima. A column of stacked vertebrae has NO axial
    structure in its distance transform. The distance to the nearest surface
    is set by how wide the column is, not where you are along it, so the
    transform is flat at the cross-sectional radius and h-maxima returns one
    marker for the whole column. Measured: flat at 10 for a 20-voxel-wide
    column, 1 marker for 6 vertebrae at every h.

    The band profile is not flat. Average P(band) over the foreground of each
    IS slice and the joints appear as peaks. This is robust to exactly the
    failure that defeats erosion, because a hole affects a small patch of one
    interface while the mean over the whole cross-section stays elevated.

    The cut planes only need to SEPARATE the cores. Watershed then places the
    real boundary using the band probability, so a flat cut is fine even
    though endplates are tilted.
    """
    band = probs[BAND]
    axes = tuple(i for i in range(3) if i != is_axis)
    denom = np.maximum(fg.sum(axis=axes), 1)
    prof = (band * fg).sum(axis=axes) / denom
    if smooth and smooth > 1:
        prof = ndi.uniform_filter1d(prof.astype(np.float32), int(smooth))

    core = fg.copy()
    cut = prof >= prom
    if cut.all():
        return np.zeros(fg.shape, np.int32), 0
    idx = [slice(None)] * 3
    idx[is_axis] = cut
    core[tuple(idx)] = False
    if union_t is not None:
        core &= band <= union_t

    m, n = ndi.label(core)
    if n == 0:
        return m.astype(np.int32), 0
    sizes = ndi.sum_labels(core, m, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= max(min_seed, 1)) + 1
    if keep.size == 0:
        return np.zeros(fg.shape, np.int32), 0
    lut = np.zeros(n + 1, np.int32)
    lut[keep] = np.arange(1, keep.size + 1)
    return lut[m], int(keep.size)


# --------------------------------------------------------------- instances

def instances_from_3class(pred3, min_vox=MIN_VOX):
    """The original reading, kept verbatim so the baseline reproduces."""
    pred3 = np.asarray(pred3)
    return _components_and_giveback(pred3 == VERT, pred3 > BG, min_vox)


def instances_from_probs(probs, mode="watershed", seeding="erode",
                         band_thresh=0.30, seed_thresh=0.60,
                         seed_band_max=0.20, seed_erode=1,
                         core_band_max=0.30, h=2.5, compactness=0.0,
                         prom=0.08, smooth=3, union_t=None, is_axis=2,
                         min_vox=MIN_VOX, dt_cache=None):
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
    if mode != "watershed":
        raise ValueError(f"unknown mode {mode!r}")
    if not HAVE_SKIMAGE:
        raise SystemExit("needs scikit-image: pip install scikit-image")

    if seeding == "erode":
        markers, n = seeds_erode(probs, fg, seed_thresh, seed_band_max,
                                 seed_erode)
    elif seeding == "hmax":
        markers, n = seeds_hmax(probs, fg, core_band_max, h, dt_cache=dt_cache)
    elif seeding == "profile":
        markers, n = seeds_profile(probs, fg, prom, smooth, union_t, is_axis)
    else:
        raise ValueError(f"unknown seeding {seeding!r}")

    if n == 0:
        # No usable seed. Fall back rather than return nothing.
        return _components_and_giveback(fg & (probs[BAND] <= band_thresh),
                                        fg, min_vox)

    inst = _watershed(probs[BAND], markers, mask=fg,
                      compactness=float(compactness)).astype(np.int32)
    return _prune_and_giveback(inst, fg, min_vox)


# ----------------------------------------------------------------- scoring

SPLIT_FRAC = 0.20   # a second instance must cover this much of a vertebra


def score_instances(inst, n_inst, gt_labels, min_vox=MIN_VOX, exclude=EXCLUDE,
                    split_frac=SPLIT_FRAC):
    """Match predicted instances to ground-truth vertebrae and score the pairs.

    split_gt counts ground-truth vertebrae covered by more than one instance
    holding at least split_frac of that vertebra. The first version of this
    used an absolute 100 voxels, which is 0.3 percent of a vertebra, so a
    sliver from a neighbour counted as a split and the column read 75
    percent. A fraction is the honest measure.
    """
    gt = np.asarray(gt_labels).astype(np.int32)
    present = [int(c) for c in np.unique(gt)
               if c > 0 and int(c) not in exclude
               and (gt == c).sum() >= min_vox]
    if not present:
        return None

    dices, best_of = [], {}
    missed = 0
    split_gt = 0
    per_gt = {}          # g -> (dice, best instance id, was_split)
    for g in present:
        gm = gt == g
        vol = int(gm.sum())
        ids, counts = np.unique(inst[gm], return_counts=True)
        ok = ids > 0
        if not ok.any():
            missed += 1
            dices.append(0.0)
            continue
        was_split = int((counts[ok] >= split_frac * vol).sum()) > 1
        if was_split:
            split_gt += 1
        b = int(ids[ok][counts[ok].argmax()])
        inter = int((inst == b)[gm].sum())
        d = 2.0 * inter / (int((inst == b).sum()) + int(gm.sum()))
        dices.append(d)
        best_of.setdefault(b, []).append(g)
        per_gt[g] = (d, b, was_split)

    merged = sum(len(v) - 1 for v in best_of.values() if len(v) > 1)
    # Measured, not inferred. A vertebra is clean when it owns its instance
    # alone and no second instance holds a real share of it. Inferring this
    # from the aggregate needs an assumption about what a merged vertebra
    # scores, and that assumption was wrong: a merged pair scores about
    # 0.667 each, not 0.05, because BOTH map to the same oversized instance.
    bad = {g for v in best_of.values() if len(v) > 1 for g in v}
    clean = [d for g, (d, b, sp) in per_gt.items() if g not in bad and not sp]
    return {
        "n_gt": len(present), "n_inst": n_inst,
        "dice": float(np.mean(dices)), "missed": missed, "merged": merged,
        "split_gt": split_gt,
        "surplus": max(0, n_inst - len(best_of)),
        "clean_sum": float(np.sum(clean)), "clean_n": len(clean),
        "merged_sum": float(np.sum([per_gt[g][0] for g in bad if g in per_gt])),
        "merged_n": len(bad),
    }


def score_patch(pred3, gt_labels, min_vox=MIN_VOX, exclude=EXCLUDE):
    """Back-compatible entry point taking an argmax label volume."""
    inst, n = instances_from_3class(pred3, min_vox)
    return score_instances(inst, n, gt_labels, min_vox, exclude)


# -------------------------------------------------------------------- grid

def build_grid(seeding=None, full=False):
    g = [
        {"mode": "argmax"},
        # the best of the previous run, carried forward as the thing to beat
        {"mode": "watershed", "seeding": "erode", "seed_thresh": 0.60,
         "seed_erode": 1},
    ]
    proms = (0.03, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25) if full else \
            (0.04, 0.06, 0.08, 0.12, 0.18)
    g += [{"mode": "watershed", "seeding": "profile", "prom": p} for p in proms]
    # band cuts AND profile cuts. The band handles tilted endplates where it
    # is confident, the profile handles the joints where it has a hole.
    g += [{"mode": "watershed", "seeding": "profile", "prom": p,
           "union_t": 0.20} for p in ((0.06, 0.08, 0.12) if full else (0.08,))]
    # compactness pulls the cut toward the geometric midplane where the band
    # has nothing to say.
    g += [{"mode": "watershed", "seeding": "profile", "prom": 0.08,
           "compactness": c} for c in ((0.01, 0.05) if full else (0.02,))]
    if full:
        # h-maxima is kept only so the failure stays on the record. The
        # distance transform of a column is flat along its axis, so this
        # returns one marker for many vertebrae. Measured 3.21 instances
        # against 8.62 vertebrae, 66.8 percent merged.
        g += [{"mode": "watershed", "seeding": "hmax", "h": h}
              for h in (2.5, 6.0)]
    if seeding:
        g = [c for c in g if c.get("seeding", c["mode"]) in seeding
             or c["mode"] in seeding]
    return g


def describe(cfg):
    if cfg["mode"] == "argmax":
        return "argmax (baseline)"
    if cfg["mode"] == "thresh":
        return f"thresh  t={cfg['band_thresh']:.2f}"
    s = cfg.get("seeding", "erode")
    if s == "erode":
        return (f"ws/erode  seed={cfg.get('seed_thresh', 0.6):.2f} "
                f"e={cfg.get('seed_erode', 1)}")
    if s == "hmax":
        tag = f"ws/hmax  h={cfg.get('h', 2.5):.1f}"
    else:
        tag = f"ws/profile  prom={cfg.get('prom', 0.08):.2f}"
        if cfg.get("union_t") is not None:
            tag += f" +band<={cfg['union_t']:.2f}"
    if cfg.get("compactness"):
        tag += f" C={cfg['compactness']}"
    return tag


# -------------------------------------------------------------- checkpoint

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
    # Deep-supervision heads are inert at inference, and a checkpoint may carry
    # them or lack them. Neither is an error, so both directions are filtered.
    missing, unexpected = m.load_state_dict(sd, strict=False)
    aux = ("ds2.", "ds3.")
    extra = [k for k in missing if not k.startswith(aux)]
    odd = [k for k in unexpected if not k.startswith(aux)]
    if extra or odd:
        raise RuntimeError(f"checkpoint mismatch: missing {extra}, unexpected {odd}")
    print(f"--> {os.path.basename(path)}  base={bf}  classes={nc}  "
          f"params {sum(p.numel() for p in m.parameters()):,}")
    return m.to(device).eval()


# -------------------------------------------------------------------- main

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=os.environ.get("DATA_ROOT",
                                                     "../../../data/processed"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeding", nargs="*", default=None,
                    choices=["argmax", "thresh", "erode", "hmax", "profile"],
                    help="restrict the sweep")
    ap.add_argument("--full", action="store_true", help="the wide grid")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)

    imgs = sorted(glob.glob(os.path.join(a.root, a.split, "images", "*.npy")))
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        raise SystemExit(f"no patches under {a.root}/{a.split}/images")
    if not HAVE_SKIMAGE:
        raise SystemExit("needs scikit-image: pip install scikit-image")

    grid = build_grid(a.seeding, a.full)
    print(f"--> {len(imgs)} '{a.split}' patches on {device}, "
          f"{len(grid)} configs each\n")

    rows = {describe(c): [] for c in grid}

    for i, p in enumerate(imgs, 1):
        g = p.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
        if not os.path.exists(g):
            g = p.replace("/images/", "/masks/")
        x = torch.from_numpy(np.load(p).astype(np.float32))[None, None].to(device)
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        # One forward pass per patch, reused by every config. Keeping the
        # probabilities rather than collapsing to argmax is the whole point.
        probs = torch.softmax(out.float(), dim=1)[0].cpu().numpy()
        gt = np.load(g)
        dt_cache = {}          # distance transforms shared across h values

        for c in grid:
            inst, n = instances_from_probs(probs, dt_cache=dt_cache, **c)
            r = score_instances(inst, n, gt)
            if r:
                rows[describe(c)].append(r)

        if i % 25 == 0:
            print(f"  {i}/{len(imgs)}", flush=True)

    # ------------------------------------------------------------- report
    def agg(rs):
        n_gt = sum(r["n_gt"] for r in rs)
        return {"dice": float(np.mean([r["dice"] for r in rs])),
                "missed": 100 * sum(r["missed"] for r in rs) / n_gt,
                "merged": 100 * sum(r["merged"] for r in rs) / n_gt,
                "split": 100 * sum(r["split_gt"] for r in rs) / n_gt,
                "surplus": sum(r["surplus"] for r in rs),
                "clean_d": (sum(r["clean_sum"] for r in rs) /
                            max(sum(r["clean_n"] for r in rs), 1)),
                "clean_pc": 100 * sum(r["clean_n"] for r in rs) / n_gt,
                "mrg_d": (sum(r["merged_sum"] for r in rs) /
                          max(sum(r["merged_n"] for r in rs), 1)),
                "inst": float(np.mean([r["n_inst"] for r in rs])),
                "gt": float(np.mean([r["n_gt"] for r in rs])),
                "n_gt": n_gt, "n": len(rs)}

    table = {k: agg(v) for k, v in rows.items() if v}
    if not table:
        raise SystemExit("no patch had a scoreable vertebra")
    first = next(iter(table.values()))

    print("\n" + "=" * 82)
    print(f"INSTANCE QUALITY, naming removed   {first['n']} patches, "
          f"{first['n_gt']} vertebrae")
    print("=" * 82)
    print(f"{'config':<32}{'Dice':>8}{'clean':>8}{'clean%':>8}{'mrgDice':>9}"
          f"{'merged':>8}{'split':>7}{'inst/gt':>13}")
    print("-" * 82)
    for k, v in table.items():
        print(f"{k:<32}{v['dice']:>8.4f}{v['clean_d']:>8.4f}{v['clean_pc']:>7.1f}%"
              f"{v['mrg_d']:>9.4f}{v['merged']:>7.1f}%{v['split']:>6.1f}%"
              f"{v['inst']:>7.2f}/{v['gt']:<5.2f}")
    print("-" * 82)

    base = table.get("argmax (baseline)")
    if base:
        print(f"\n  baseline check: argmax {base['dice']:.4f} at "
              f"{base['merged']:.1f}% merged. run 1 gave 0.8099 at 13.0%.")
        print(f"  if those differ by more than rounding, the data or checkpoint "
              f"is not the same.")

    best_k = max(table, key=lambda k: table[k]["dice"])
    best = table[best_k]
    print(f"\n  best: {best_k}")
    print(f"    Dice   {best['dice']:.4f}" +
          (f"  ({best['dice'] - base['dice']:+.4f} vs argmax)" if base else ""))
    print(f"    merged {best['merged']:.1f}%   split {best['split']:.1f}%   "
          f"missed {best['missed']:.1f}%")

    print(f"\n  MEASURED Dice of clean instances: {best['clean_d']:.4f}  "
          f"over {best['clean_pc']:.1f}% of vertebrae")
    print(f"  measured Dice of merged ones:     {best['mrg_d']:.4f}")
    print(f"\n  This is the ceiling. Perfect separation of everything else")
    print(f"  would score {best['clean_d']:.4f}, no higher, because that is what the")
    print(f"  segmenter achieves where separation already works.")
    print()
    print("  reference, 29-class model on the test set:")
    print("    0.8751 over everything, 0.9274 median, 0.9383 on its clean cases")
    print()

    if best["dice"] >= 0.90:
        print("  ABOVE 0.90. Fix this config in the combine script and build")
        print("  the namer behind it.")
    elif best["clean_d"] < 0.915:
        print("  The ceiling is the segmenter, not the separation. Even perfect")
        print(f"  instances cap at {best['clean_d']:.3f}, so no further post-processing")
        print("  reaches 0.90. Retraining is the only thing that moves this.")
    elif best["merged"] <= 3.0 and best["split"] <= 3.0:
        print("  Separation is no longer the bottleneck but Dice is still short.")
        print("  The gap is boundary quality. Retraining at radius 3 moves it.")
    else:
        print(f"  Headroom exists: clean instances are at {best['clean_d']:.3f} and")
        print(f"  {100 - best['clean_pc']:.1f}% of vertebrae are not clean. Separation work")
        print("  is still worth doing.")


if __name__ == "__main__":
    main()