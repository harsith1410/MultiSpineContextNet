"""Instance quality on WHOLE VOLUMES, naming removed.

WHY THIS EXISTS
---------------
Every number measured so far is patch-level, on 96 x 96 x 160 crops. That is
not the scale the model will be judged at, and it distorts in both directions.

Patches flatter the model. No field-of-view edges, no unusual anatomy at the
ends of a scan, every patch centred on bone by construction.

Patches also handicap the profile seeding. A 160 mm crop holds about eight
vertebrae with partial ones at both ends, and whatever rib and sternum fall in
the box dilute the band profile. On a whole scan the profile runs the length of
the spine with far more periodic structure to lock onto. The method that scored
0.767 on patches is not the same method on a full volume, so the patch ranking
cannot simply be assumed to carry over.

WHAT IT MEASURES
----------------
The same thing instance_eval.py measures, at full scale. Instances are formed
from the 3-class probabilities, matched to the ground-truth vertebra each
overlaps most, and scored. No naming anywhere.

It does NOT produce the official VerSe figures. Identification rate and
per-label Dice need labels 1 to 28 and there is no namer yet. This measures
separation and boundaries, which is what decides whether building the namer is
worth it.

DEPENDENCIES
------------
multi_model.py, verse_data_utilities.py, instance_eval.py. That is all.

The inference path is copied verbatim out of multi_visualizations.py rather
than imported, because that file is the VerSe-metrics script: it pulls in
chain_decode and verse_metrics, both of which assume 29 labels, and it falls
back to an intensity window of -200 to 1000 when preprocess.py is not
importable, which would silently invalidate every prediction here. The copy is
marked and the HU window is asserted instead of defaulted.

MEMORY
------
Instances are built inside the bounding box of the PREDICTED foreground, not
the bone box. The bone box is deliberately generous and catches ribs, sternum
and the scanner table, so it can be ten times the volume of the spine itself.
The distance transform in the give-back step is the expensive operation and it
scales with that volume, so cropping to the spine first is the difference
between twenty seconds a case and four minutes.

USAGE
-----
    # a few cases first, to check it runs and see the scale of the numbers
    python volume_eval.py --ckpt models/best_model_band_b16.pth --limit 5

    # the full public test set
    python volume_eval.py --ckpt models/best_model_band_b16.pth

    # one reading only, much faster
    python volume_eval.py --ckpt ... --configs argmax erode
"""

import argparse
import csv
import os
import time

import numpy as np
import nibabel as nib
import nibabel.orientations as nio
import torch

import torch.nn.functional as F

import instance_eval as ie
import verse_data_utilities as dutils
from multi_model import SpineResUNet

BG, VERT, BAND = ie.BG, ie.VERT, ie.BAND

# ---------------------------------------------------------------------------
# Everything from here to the next banner is lifted VERBATIM from
# multi_visualizations.py. It is copied rather than imported on purpose.
#
# multi_visualizations.py is the VerSe-metrics script. It imports chain_decode,
# verse_metrics and verse_data_utilities, and all three assume 29 labels, so
# importing it drags that whole chain into a folder that has no use for it.
#
# Worse, it carries this fallback:
#
#     except ImportError:
#         print("!! preprocess.py not importable; check MIN_HU/MAX_HU ...")
#         MIN_HU, MAX_HU = -200, 1000
#
# Run from a folder where preprocess.py is not importable and the intensity
# window silently becomes -200 to 1000 when the model was trained on -1000 to
# 2000. One warning line, then every prediction is wrong, and it would look
# like the band model failing on whole volumes rather than a path problem.
#
# So the window is asserted here instead of defaulted, and this file depends
# only on multi_model, verse_data_utilities and instance_eval.
# ---------------------------------------------------------------------------

# Must match preprocess.py exactly. Not a default: if preprocess.py is
# importable and disagrees, that is an error worth stopping for.
MIN_HU, MAX_HU = -1000, 2000
try:
    from preprocess import MIN_HU as _P_MIN, MAX_HU as _P_MAX
    if (_P_MIN, _P_MAX) != (MIN_HU, MAX_HU):
        raise SystemExit(
            f"preprocess.py uses HU window [{_P_MIN}, {_P_MAX}] but this file "
            f"has [{MIN_HU}, {MAX_HU}]. The checkpoint was trained under one of "
            f"them; fix this line rather than guessing.")
except ImportError:
    print(f"--> preprocess.py not importable, using HU window "
          f"[{MIN_HU}, {MAX_HU}] (must match training)")

WINDOW_SIZE = (96, 96, 160)
STRIDE = tuple(s // 2 for s in WINDOW_SIZE)
IMG_ORDER = 1                     # matches preprocess.py's resample order

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

ACCUM_DEVICE = os.environ.get("ACCUM_DEVICE", "cpu")
ACCUM_DTYPE = torch.float16
ACCUM_MMAP_GB = float(os.environ.get("ACCUM_MMAP_GB", "12"))
ACCUM_MMAP_DIR = os.environ.get("ACCUM_MMAP_DIR", "")

# Mirror TTA on the LEFT-RIGHT axis only. Vertebra shape is mirror symmetric so
# it is label preserving. Flipping head to foot would turn C1 into L5, which is
# why the axis is derived from the orientation rather than assumed.
MIRROR_TTA = os.environ.get("MIRROR_TTA", "1") not in ("0", "", "false")
BONE_CROP = os.environ.get("BONE_CROP", "1") not in ("0", "", "false")
BONE_NORM = float(os.environ.get("BONE_NORM", "0.40"))
BONE_MARGIN = int(os.environ.get("BONE_MARGIN", "32"))


def normalize_intensity(vol):
    """In place, float32. The obvious expression allocates three full-volume
    temporaries, which on a 500 x 500 x 1731 scan is 5 GB of churn."""
    v = np.array(vol, dtype=np.float32, copy=True)
    np.clip(v, MIN_HU, MAX_HU, out=v)
    v -= MIN_HU
    v /= (MAX_HU - MIN_HU)
    return v


def bone_bbox(vol, thresh=BONE_NORM, margin=BONE_MARGIN):
    """Bounding box of everything that could be bone, with a margin."""
    m = vol > thresh
    if not m.any():
        return tuple(slice(0, s) for s in vol.shape)
    out = []
    for a in range(3):
        idx = np.flatnonzero(m.any(axis=tuple(b for b in range(3) if b != a)))
        out.append(slice(max(0, int(idx[0]) - margin),
                         min(vol.shape[a], int(idx[-1]) + margin + 1)))
    return tuple(out)


def lr_axis(axcodes):
    """Index of the array axis running left-right, or None."""
    for i, c in enumerate(axcodes):
        if c in ("L", "R"):
            return i
    return None


def _window_starts(dim, win, stride):
    if dim <= win:
        return [0]
    starts = list(range(0, dim - win + 1, stride))
    if starts[-1] != dim - win:
        starts.append(dim - win)
    return starts


def _gaussian_weight(shape, sigma_scale=0.125, device="cpu", dtype=torch.float32):
    """Centre-weighted window map, so edge-of-window voxels count for less."""
    g = torch.ones(1, 1, *shape, device=device, dtype=dtype)
    for ax, n in enumerate(shape):
        sigma = max(n * sigma_scale, 1e-6)
        x = torch.arange(n, device=device, dtype=dtype) - (n - 1) / 2.0
        k = torch.exp(-0.5 * (x / sigma) ** 2)
        g = g * k.view([1, 1] + [n if i == ax else 1 for i in range(3)])
    return (g / g.max()).clamp_min(0.1)


class VolumeProbs:
    """Lazily normalised class posteriors. See multi_visualizations.py for why.

    In short: returning (prob_sum.float() / wsum.float()) materialises a
    float32 copy of the whole accumulator, which turned an 8.1 GB float16
    accumulator into 16.2 GB and got the process killed with no traceback.
    Nothing downstream needs the whole normalised volume at once.
    """

    def __init__(self, prob_sum, wsum, crop):
        self._p = prob_sum
        self._w = wsum
        self._crop = tuple(int(c) for c in crop)
        self.shape = (int(prob_sum.shape[1]),) + self._crop

    def _chunk(self, budget_bytes=256e6):
        c, _, h, w = self.shape
        return max(1, int(budget_bytes // max(c * h * w * 4, 1)))

    def argmax(self):
        d0, h0, w0 = self._crop
        out = np.zeros((d0, h0, w0), np.int32)
        step = self._chunk()
        for d in range(0, d0, step):
            d1 = min(d + step, d0)
            blk = self._p[0, :, d:d1, :h0, :w0].float()
            out[d:d1] = torch.argmax(blk, dim=0).numpy().astype(np.int32)
            del blk
        return out

    def __getitem__(self, key):
        if not (isinstance(key, tuple) and len(key) == 4
                and key[0] == slice(None)):
            raise TypeError(
                "VolumeProbs supports probs[(slice(None), sl0, sl1, sl2)] only")
        _, s0, s1, s2 = key
        p = self._p[0, :, s0, s1, s2].float()
        w = self._w[0, 0, s0, s1, s2].float().clamp_min(1e-6)
        return (p / w.unsqueeze(0)).numpy()


@torch.no_grad()
def predict_full_volume(model, volume, flip_axis=None, num_classes=3):
    """volume: (1, 1, D, H, W) on the official 1 mm grid."""
    _, _, D0, H0, W0 = volume.shape
    pad = [max(0, WINDOW_SIZE[i] - (D0, H0, W0)[i]) for i in range(3)]
    if any(pad):
        volume = F.pad(volume, (0, pad[2], 0, pad[1], 0, pad[0]))
    _, _, D, H, W = volume.shape

    acc_dev = torch.device(ACCUM_DEVICE)
    need_gb = (num_classes + 1) * D * H * W * 2 / 1e9

    if ACCUM_MMAP_DIR and acc_dev.type == "cpu" and need_gb > ACCUM_MMAP_GB:
        os.makedirs(ACCUM_MMAP_DIR, exist_ok=True)
        print(f"    accumulator {need_gb:.1f} GB, backing it with a file in "
              f"{ACCUM_MMAP_DIR}")
        _mm_p = np.memmap(os.path.join(ACCUM_MMAP_DIR, "_acc_prob.dat"),
                          dtype=np.float16, mode="w+",
                          shape=(1, num_classes, D, H, W))
        _mm_w = np.memmap(os.path.join(ACCUM_MMAP_DIR, "_acc_wsum.dat"),
                          dtype=np.float16, mode="w+", shape=(1, 1, D, H, W))
        prob_sum = torch.from_numpy(_mm_p)
        wsum = torch.from_numpy(_mm_w)
    else:
        prob_sum = torch.zeros((1, num_classes, D, H, W), device=acc_dev,
                               dtype=ACCUM_DTYPE)
        wsum = torch.zeros((1, 1, D, H, W), device=acc_dev, dtype=ACCUM_DTYPE)

    g_dev = _gaussian_weight(WINDOW_SIZE, device=volume.device)
    g_acc = g_dev.to(acc_dev, ACCUM_DTYPE)

    starts = [_window_starts(n, WINDOW_SIZE[i], STRIDE[i])
              for i, n in enumerate((D, H, W))]

    for d in starts[0]:
        for h in starts[1]:
            for w in starts[2]:
                sl = (slice(None), slice(None),
                      slice(d, d + WINDOW_SIZE[0]),
                      slice(h, h + WINDOW_SIZE[1]),
                      slice(w, w + WINDOW_SIZE[2]))
                patch = volume[sl]
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    out = model(patch)
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    probs = F.softmax(out.float(), dim=1)
                    if MIRROR_TTA and flip_axis is not None:
                        ax = flip_axis + 2
                        flipped = model(torch.flip(patch, dims=[ax]))
                        if isinstance(flipped, (tuple, list)):
                            flipped = flipped[0]
                        probs = 0.5 * (probs + torch.flip(
                            F.softmax(flipped.float(), dim=1), dims=[ax]))
                prob_sum[sl] += (probs * g_dev).to(acc_dev, ACCUM_DTYPE)
                wsum[sl] += g_acc

    assert wsum.min() > 0, "Uncovered voxels in sliding-window inference"
    return VolumeProbs(prob_sum, wsum, (D0, H0, W0))


def build_model(path):
    """Architecture read off the weights, not from a constant."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    bf = int(sd["enc1.conv1.weight"].shape[0])
    nc = int(sd["final.weight"].shape[0])
    if nc != 3:
        raise SystemExit(
            f"this checkpoint has {nc} output classes, not 3. volume_eval is "
            f"for the band model.")
    m = SpineResUNet(out_channels=nc, base_filters=bf)
    # Deep-supervision heads are inert at inference and a checkpoint may carry
    # them or lack them. Neither is an error, so both directions are filtered.
    missing, unexpected = m.load_state_dict(sd, strict=False)
    aux = ("ds2.", "ds3.")
    extra = [k for k in missing if not k.startswith(aux)]
    odd = [k for k in unexpected if not k.startswith(aux)]
    if extra or odd:
        raise RuntimeError(f"checkpoint mismatch: missing {extra}, "
                           f"unexpected {odd}")
    if isinstance(raw, dict) and raw.get("epoch") is not None:
        print(f"    epoch {raw['epoch'] + 1}, targets {raw.get('targets')}")
    print(f"--> {os.path.basename(path)}  base={bf}  classes={nc}  "
          f"params {sum(p.numel() for p in m.parameters()):,}")
    return m.to(DEVICE).eval(), {"base_filters": bf, "out_channels": nc}


# ---------------------------------------------------------------------------
# End of the copied inference path. Everything below is this file's own.
# ---------------------------------------------------------------------------

# A real vertebra at 1 mm is 20k to 60k voxels. The patch-level MIN_VOX of 100
# was sized for crops where a clipped vertebra can be genuinely small; on a
# whole volume anything under a few thousand voxels is a fragment.
MIN_VOX_VOL = int(os.environ.get("MIN_VOX_VOL", 1500))

# Margin in voxels (millimetres at 1 mm) around the predicted foreground before
# instances are built. Enough that the give-back has room to work.
FG_MARGIN = 8


def _bbox(mask, margin=0):
    """Bounding box slices of a boolean mask, or None if empty.

    Three cheap reductions rather than np.argwhere, which would allocate an
    int64 triple per True voxel. On a whole spine that is tens of megabytes
    for a number three any() calls give for free.
    """
    out = []
    for a in range(mask.ndim):
        axes = tuple(b for b in range(mask.ndim) if b != a)
        idx = np.flatnonzero(mask.any(axis=axes))
        if idx.size == 0:
            return None
        lo = max(0, int(idx[0]) - margin)
        hi = min(mask.shape[a], int(idx[-1]) + margin + 1)
        out.append(slice(lo, hi))
    return tuple(out)


def materialise(scores, box=None, chunk=48):
    """Build a (3, D, H, W) float32 probability volume from VolumeProbs.

    VolumeProbs normalises on demand, one box at a time, which is what keeps
    peak memory off the size of the scan. Reading it in slabs keeps the
    temporary small while still producing the dense array the instance
    readings need.
    """
    c, d0, h0, w0 = scores.shape
    if box is None:
        box = (slice(0, d0), slice(0, h0), slice(0, w0))
    s0, s1, s2 = box
    dd = s0.stop - s0.start
    out = np.empty((c, dd, s1.stop - s1.start, s2.stop - s2.start), np.float32)
    for d in range(0, dd, chunk):
        d1 = min(d + chunk, dd)
        out[:, d:d1] = scores[(slice(None),
                               slice(s0.start + d, s0.start + d1), s1, s2)]
    return out


def build_grid(names=None):
    """Whole-volume configs. The patch winner first, then the profile sweep."""
    g = [
        ("argmax", {"mode": "argmax"}),
        ("ws/erode e=1", {"mode": "watershed", "seeding": "erode",
                          "seed_thresh": 0.60, "seed_erode": 1}),
        ("ws/erode e=2", {"mode": "watershed", "seeding": "erode",
                          "seed_thresh": 0.60, "seed_erode": 2}),
        ("ws/profile 0.04", {"mode": "watershed", "seeding": "profile",
                             "prom": 0.04}),
        ("ws/profile 0.06", {"mode": "watershed", "seeding": "profile",
                             "prom": 0.06}),
        ("ws/profile 0.08", {"mode": "watershed", "seeding": "profile",
                             "prom": 0.08}),
        ("ws/profile 0.12", {"mode": "watershed", "seeding": "profile",
                             "prom": 0.12}),
    ]
    if names:
        keep = set(names)
        g = [(k, c) for k, c in g
             if c["mode"] in keep or c.get("seeding") in keep]
    return g


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--raw", default=os.environ.get(
        "VAL_DIR", "../../../data/raw/02_validation"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--configs", nargs="*", default=None,
                    choices=["argmax", "erode", "profile"])
    ap.add_argument("--out", default="volume_instance_eval.csv")
    ap.add_argument("--min-vox", type=int, default=MIN_VOX_VOL)
    a = ap.parse_args()

    device = DEVICE
    model, arch = build_model(a.ckpt)
    if arch["out_channels"] != 3:
        raise SystemExit(f"checkpoint has {arch['out_channels']} classes, not 3")

    cases = [c for c in dutils.find_verse_cases(a.raw, verb=True) if c["msk"]]
    if a.limit:
        cases = cases[:a.limit]
    if not cases:
        raise SystemExit(f"no cases with masks under {a.raw}")

    grid = build_grid(a.configs)
    print(f"--> {len(cases)} volumes on {device}, {len(grid)} readings each")
    print(f"--> mirror TTA {MIRROR_TTA} | bone crop {BONE_CROP} | "
          f"min vertebra {a.min_vox} vox\n")

    rows = {k: [] for k, _ in grid}
    per_case = []
    t_start = time.time()

    for n, case in enumerate(cases, 1):
        name = case["name"]
        t0 = time.time()
        try:
            img_nib = nib.as_closest_canonical(nib.load(case["ct"]))
            msk_nib = nib.as_closest_canonical(nib.load(case["msk"]))

            img_1mm = dutils.resample_nib(img_nib, (1, 1, 1), order=IMG_ORDER)
            if img_nib.shape == msk_nib.shape:
                msk_1mm = dutils.resample_mask_nib(msk_nib, (1, 1, 1))
            else:
                msk_1mm = dutils.resample_mask_to(msk_nib, img_1mm)
            if img_1mm.shape != msk_1mm.shape:
                msk_1mm = dutils.resample_mask_to(msk_nib, img_1mm)

            img_1mm = nib.Nifti1Image(
                np.asanyarray(img_1mm.dataobj, dtype=np.float32), img_1mm.affine)
            axcodes = nio.aff2axcodes(img_1mm.affine)
            gt_arr = np.asanyarray(msk_1mm.dataobj).astype(np.int32)

            # --- inference on the official 1 mm grid, through your own path ---
            vol = normalize_intensity(np.asanyarray(img_1mm.dataobj))
            bone = bone_bbox(vol) if BONE_CROP else tuple(
                slice(0, s) for s in vol.shape)
            sub = np.ascontiguousarray(vol[bone])
            del vol
            x = torch.from_numpy(sub)[None, None].to(device)
            del sub
            scores = predict_full_volume(model, x, flip_axis=lr_axis(axcodes),
                                            num_classes=3)
            del x

            # --- crop to the PREDICTED spine before building instances ---
            pred3 = scores.argmax()
            fg_box = _bbox(pred3 > BG, margin=FG_MARGIN)
            if fg_box is None:
                print(f"  !! {name}: no foreground predicted, skipped")
                continue
            probs = materialise(scores, fg_box)
            del scores, pred3

            # ground truth on the same crop, in full-volume coordinates
            def place(inst_crop):
                full = np.zeros(gt_arr.shape, np.int32)
                outer = tuple(slice(b.start + f.start, b.start + f.stop)
                              for b, f in zip(bone, fg_box))
                full[outer] = inst_crop
                return full

            line = [f"{name}"]
            case_row = {"volume": name,
                        "shape": "x".join(map(str, gt_arr.shape))}
            for key, cfg in grid:
                inst_crop, n_inst = ie.instances_from_probs(
                    probs, min_vox=a.min_vox, **cfg)
                inst = place(inst_crop)
                r = ie.score_instances(inst, n_inst, gt_arr,
                                       min_vox=a.min_vox)
                del inst, inst_crop
                if r:
                    rows[key].append(r)
                    case_row[key] = r["dice"]
                    line.append(f"[{key}] {r['dice']:.3f} "
                                f"m{r['merged']} s{r['split_gt']} "
                                f"({n_inst}/{r['n_gt']})")
            del probs
            per_case.append(case_row)
            print(f"  {n}/{len(cases)}  " + "  ".join(line) +
                  f"   {time.time() - t0:.0f}s", flush=True)

            if device == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:  # noqa: BLE001
            print(f"  !! {name}: {type(e).__name__}: {e}")

    if not any(rows.values()):
        raise SystemExit("no volume scored")

    # ----------------------------------------------------------- report
    def agg(rs):
        n_gt = sum(r["n_gt"] for r in rs)
        clean_n = sum(r["clean_n"] for r in rs)
        return {
            "dice": float(np.mean([r["dice"] for r in rs])),
            "clean_d": sum(r["clean_sum"] for r in rs) / max(clean_n, 1),
            "clean_pc": 100 * clean_n / max(n_gt, 1),
            "mrg_d": (sum(r["merged_sum"] for r in rs) /
                      max(sum(r["merged_n"] for r in rs), 1)),
            "merged": 100 * sum(r["merged"] for r in rs) / max(n_gt, 1),
            "split": 100 * sum(r["split_gt"] for r in rs) / max(n_gt, 1),
            "missed": 100 * sum(r["missed"] for r in rs) / max(n_gt, 1),
            "inst": float(np.mean([r["n_inst"] for r in rs])),
            "gt": float(np.mean([r["n_gt"] for r in rs])),
            "n_gt": n_gt, "n": len(rs),
        }

    table = {k: agg(v) for k, v in rows.items() if v}
    first = next(iter(table.values()))

    print("\n" + "=" * 84)
    print(f"WHOLE-VOLUME INSTANCE QUALITY, naming removed   "
          f"{first['n']} volumes, {first['n_gt']} vertebrae")
    print("=" * 84)
    print(f"{'reading':<20}{'Dice':>8}{'clean':>8}{'clean%':>8}{'mrgDice':>9}"
          f"{'merged':>8}{'split':>7}{'missed':>8}{'inst/gt':>13}")
    print("-" * 84)
    for k, v in table.items():
        print(f"{k:<20}{v['dice']:>8.4f}{v['clean_d']:>8.4f}{v['clean_pc']:>7.1f}%"
              f"{v['mrg_d']:>9.4f}{v['merged']:>7.1f}%{v['split']:>6.1f}%"
              f"{v['missed']:>7.1f}%{v['inst']:>7.2f}/{v['gt']:<5.2f}")
    print("-" * 84)

    best_k = max(table, key=lambda k: table[k]["dice"])
    best = table[best_k]
    print(f"\n  best: {best_k}   Dice {best['dice']:.4f}")
    print(f"    clean instances {best['clean_d']:.4f} over "
          f"{best['clean_pc']:.1f}% of vertebrae")
    print(f"    merged {best['merged']:.1f}%   split {best['split']:.1f}%   "
          f"missed {best['missed']:.1f}%")

    print(f"\n  patch-level reference, same checkpoint:")
    print(f"    argmax 0.8099, ws/erode e=1 0.8484")
    print(f"  29-class model on this same test set:")
    print(f"    0.7928 per-vertebra end to end, 0.9262 whole-mask, id 0.8761")

    print(f"\n  CEILING. Perfect separation of everything else scores "
          f"{best['clean_d']:.4f},")
    print(f"  because that is what the segmenter achieves where separation")
    print(f"  already works. With naming at 0.95 the end-to-end figure would be")
    print(f"  about {0.95 * best['dice'] + 0.05 * 0.17:.3f}, against 0.7928 today.")
    print()
    if best["clean_d"] < 0.915:
        print("  The ceiling is the segmenter, not the separation. More")
        print("  post-processing cannot reach 0.90. Retraining is what moves it.")
    elif best["merged"] <= 3.0 and best["split"] <= 3.0:
        print("  Separation is solved. The remaining gap is boundary quality.")
    else:
        print(f"  Headroom exists: {100 - best['clean_pc']:.1f}% of vertebrae are not")
        print("  clean and clean ones are good. Separation work is worth more.")

    if per_case:
        with open(a.out, "w", newline="") as f:
            cols = ["volume", "shape"] + [k for k, _ in grid if k in table]
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(per_case)
        print(f"\n  per-volume Dice written to {a.out}")
    print(f"  total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()