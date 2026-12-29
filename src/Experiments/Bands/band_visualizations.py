"""End-to-end band pipeline, scored with the official VerSe metrics.

WHAT THIS IS
------------
multi_visualizations.py for the 3-class model. Same official protocol, same
CSVs, same sagittal plots, same numbers you can put next to the 29-class
model's 0.7928 without an asterisk.

THE PIPELINE
------------
    CT  ->  band segmenter (3 classes)      volume_eval / instance_eval
        ->  instances                       watershed, erode seeding
        ->  geometric features per instance
        ->  namer (BiGRU over the chain)    oracle_naming
        ->  legality repair                 chain_decode
        ->  label map 1..28
        ->  official VerSe metrics          verse_metrics

Nothing here is new. Every stage is a module that already exists and already
has its own self tests; this file is the wiring and the scoring.

WHY ws/erode e=1
----------------
Measured on whole volumes, which is the only scale that counts:

    reading            Dice    merged   split   missed
    argmax            0.8431    11.6%    0.0%     0.0%
    ws/erode e=1      0.9027     2.7%    0.0%     0.0%
    ws/erode e=2      0.8908     0.9%    8.0%     0.0%
    ws/profile 0.08   0.7430    12.5%   31.2%     0.0%

Override with INSTANCE_MODE / SEED_ERODE if a fuller run moves the winner.

THE NAMER
---------
oracle_naming.py trains it on ground-truth instances, which is why it was
called an oracle. The features it reads (size, extent, spacing to neighbours,
offset from the column axis, index within the visible run) are computed the
same way from predicted instances, so the trained weights transfer directly.

They will not transfer perfectly. The oracle measured 93.89 percent with
PERFECT instances. Here 2.7 percent of vertebrae arrive merged, which makes
the chain one short and shifts every label below the merge, so expect lower.
chain_decode repairs sequences that no spine could carry, which is exactly
that failure, and the raw-against-decoded columns show how much it recovers.

Build the namer first if you have not:

    python oracle_naming.py --raw_dir ../../../data/raw --no-image

USAGE
-----
    python band_visualizations.py --ckpt models/best_model_band_b16.pth \
        --namer oracle_namer.pth --raw ../../../data/raw/02_validation

    python band_visualizations.py --ckpt ... --namer ... --limit 10
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import nibabel as nib
import nibabel.orientations as nio
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

import instance_eval as ie
import verse_data_utilities as dutils
import verse_metrics as eutils
import volume_eval as ve
from chain_decode import (VERT_ORDER, decode_chain, is_legal_chain,
                          _reject_off_column)
from oracle_naming import N_GEOM, Namer, sequence_features, _crop

MAX_VERT_IDX = dutils.MAX_VERT_IDX

# The instance reading, from the whole-volume sweep above.
INSTANCE_CFG = {"mode": "watershed", "seeding": "erode",
                "seed_thresh": float(os.environ.get("SEED_THRESH", 0.60)),
                "seed_erode": int(os.environ.get("SEED_ERODE", 1))}
MIN_VOX_VOL = int(os.environ.get("MIN_VOX_VOL", 1500))

# Drop instances that do not sit on the spine before naming. instance_eval
# knows nothing about anatomy, so a rib, a scapula fragment or a piece of the
# scanner table that survives the size filter becomes an instance, joins the
# chain and shifts every label below it. Measured on the first five volumes:
# 12.80 instances against 11.60 vertebrae, 7 spurious labels, and GL045 went
# to 13 instances for 11 vertebrae with an identification rate of 0.636.
#
# chain_decode._reject_off_column was written for this. It fits a line through
# the instance centroids in the two axes perpendicular to head-to-foot and
# drops anything far off it, a line rather than a point so a scoliotic spine
# keeps its ends. Size cannot do this job: a rib fragment is often larger than
# a cervical vertebra.
REJECT_OFF_COLUMN = os.environ.get("REJECT_OFF_COLUMN", "1") not in ("0", "", "false")

# Scored separately in one pass, so the choice of naming policy is made by
# measurement. Which one writes the masks and plots.
# How much of the chain the decoder may rewrite before it is distrusted.
# Measured on 24 volumes with the geometry namer: the decoder helped 10 cases
# by +0.092 each and hurt 5 by -0.160 each, including three driven to exactly
# zero while raw argmax kept 0.2224, 0.1414 and 0.3837. Its gains and its
# catastrophes cancel, so the whole value of the decoder is in separating
# them.
#
# The separating idea is that a REPAIR touches a few labels. A rewrite of most
# of the chain is the decoder relocating the spine, which is the failure that
# scores zero. Several thresholds are scored at once, costing nothing extra
# since they all read the same two chains, so the data picks the threshold.
GUARDS = [0.34, 0.50, 0.67]
VARIANTS = ["raw", "decoded"] + [f"guard{g:.2f}" for g in GUARDS]
PRIMARY = os.environ.get("PRIMARY", "guard0.50")


# --------------------------------------------------------------- geometry

def instance_geometry(inst, n_inst, is_axis, is_sign, spacing=1.0):
    """Per-instance measurements, ordered head to foot.

    Measured inside each instance's own bounding box. np.argwhere over a whole
    spine would allocate an int64 triple per foreground voxel, which is tens of
    megabytes for numbers a per-box pass gives for nothing.
    """
    recs = []
    for i, sl in enumerate(ndi.find_objects(inst), start=1):
        if sl is None:
            continue
        m = inst[sl] == i
        idx = np.argwhere(m)
        if idx.size == 0:
            continue
        off = np.array([s.start for s in sl], float)
        centre = idx.mean(0) + off
        recs.append({
            "inst": i,
            "centre": centre.astype(np.float32),
            "size": float(len(idx)),
            "extent": (idx.max(0) - idx.min(0) + 1).astype(np.float32),
            "is_pos": float(centre[is_axis]) * is_sign * spacing,
        })
    recs.sort(key=lambda r: -r["is_pos"])     # head to foot, as the namer expects
    return recs


def as_namer_record(recs, is_axis):
    """Pack instance measurements into the dict sequence_features() reads."""
    return {
        "is_axis": is_axis,
        "is_pos": np.array([r["is_pos"] for r in recs], np.float32),
        "size": np.array([r["size"] for r in recs], np.float32),
        "extent": np.stack([r["extent"] for r in recs]).astype(np.float32),
        "centre": np.stack([r["centre"] for r in recs]).astype(np.float32),
    }


# ------------------------------------------------------------------ namer

def load_namers(paths, device):
    """One or more namers. Several are ensembled by averaging log-posteriors.

    Why ensemble. Geometry measured 93.89 against the image-crop namer's
    88.51 on perfect instances, so it is better on average. But geometry
    carries nothing that says WHERE along the spine the field of view sits,
    so on an unusual scan it can place the whole chain in the wrong region
    with confidence and every name is wrong. Measured: GL153 went from 0.6712
    under the image namer to 0.0000 under geometry, whole-mask 0.8682 either
    way, which is the systematic-shift failure.

    The crops are 96 mm wide precisely so a thoracic vertebra's ribs fall
    inside them, and ribs are the only locally visible evidence separating
    thoracic from lumbar. Averaging buys geometry's accuracy with the crops'
    veto on relocating the chain.
    """
    out = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ui = bool(ck.get("use_image", False))
        m = Namer(use_image=ui)
        m.load_state_dict(ck["model"])
        out.append((m.to(device).eval(), ui))
        print(f"--> namer {os.path.basename(p)}  "
              f"{'WITH image crops' if ui else 'geometry only'}  "
              f"params {sum(q.numel() for q in m.parameters()):,}")
    if len(out) > 1:
        print(f"    ensembling {len(out)} namers by averaging log-posteriors")
    elif out[0][1]:
        print("    note: this is the image-crop namer, 88.51 against 93.89 for")
        print("    geometry alone. Pass both to --namer to ensemble them.")
    return out


@torch.no_grad()
def name_instances(namers, recs, is_axis, vol_1mm, device):
    """Name an ordered run of instances.

    Returns a dict of three readings, scored separately upstream so the policy
    is chosen by measurement rather than assumption. multi_visualizations.py
    does the same for the 29-class chain decoder, and for the same reason:
    both come from one forward pass, so the difference IS the decoder.

        raw          the namer's argmax, legal or not
        decoded      argmax when legal, else chain_decode
        guard<f>     decoded, unless it rewrote more than f of the chain,
                     in which case raw
    """
    rec = as_namer_record(recs, is_axis)
    sel = np.arange(len(recs))
    geom = torch.from_numpy(sequence_features(rec, sel)).float()[None].to(device)

    crops = None
    if any(ui for _, ui in namers):
        c = np.stack([_crop(vol_1mm, r["centre"]) for r in recs])
        crops = torch.from_numpy(c.astype(np.float32))[None].to(device)

    # Averaged in log space, a product of experts rather than a mixture, so a
    # namer that is confidently wrong is overruled by one confidently right.
    lps = []
    for m, ui in namers:
        logits, _ = m(geom, crops if ui else None)
        lps.append(F.log_softmax(logits[0].float(), dim=-1).cpu().numpy())
    lp = np.mean(lps, axis=0)
    pos = [r["is_pos"] for r in recs]

    raw = [VERT_ORDER[int(i)] for i in lp.argmax(1)]
    if is_legal_chain(raw):
        # Nothing to repair, and overruling a legal chain is how
        # verse400_verse090 went from an identification rate of 1.000 to 0.125.
        return _with_guards(raw, raw), "argmax"
    return _with_guards(raw, decode_chain(lp, pos, None)), "decoded"
# The anchored decoder that used to live here is gone. Pinning the most
# confident instance to its argmax label measured 0.325 against the plain
# decoder's 0.752 under noise, because when the anchor's own argmax is wrong
# the whole chain is nailed to the wrong place. A soft bias toward argmax
# measured no better than the plain decoder either.
#
# The same experiment showed the decoder is doing real work: 0.161 -> 0.752
# under heavy noise, 0.592 -> 0.991 with a vertebra merged away. The failures
# that score exactly 0.000, such as GL153, come from posteriors that are
# SYSTEMATICALLY shifted, and there raw argmax (0.002) and the decoder (0.000)
# both collapse. That is a namer problem, which the ensemble below addresses.


def _with_guards(raw, decoded):
    """Every naming policy, from the two chains the namer and decoder produced."""
    out = {"raw": raw, "decoded": decoded}
    n = max(len(raw), 1)
    changed = sum(a != b for a, b in zip(raw, decoded)) / n
    for g in GUARDS:
        out[f"guard{g:.2f}"] = raw if changed > g else decoded
    return out


def label_map(inst, recs, labels):
    """Rewrite the instance map as a VerSe label map."""
    lut = np.zeros(int(inst.max()) + 1, np.uint8)
    for r, lab in zip(recs, labels):
        lut[r["inst"]] = lab
    return lut[inst]


# ------------------------------------------------------------------ plots
# Lifted from save_comparison in multi_visualizations.py. The output here is a
# real 1..28 label map, so it needs no adaptation at all.

def save_comparison(img_1mm, gt_1mm, pred_1mm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ii = dutils.reorient_to(img_1mm, axcodes_to=("I", "P", "L"))
    gg = dutils.reorient_to(gt_1mm, axcodes_to=("I", "P", "L"))
    pp = dutils.reorient_to(pred_1mm, axcodes_to=("I", "P", "L"))

    im = ii.get_fdata()
    gtv, prv = gg.get_fdata(), pp.get_fdata()
    counts = (gtv > 0).sum(axis=(0, 1))
    k = int(counts.argmax()) if counts.max() > 0 else im.shape[2] // 2

    im_s = im[:, :, k]
    gt_s = np.where(gtv[:, :, k] == 0, np.nan, gtv[:, :, k])
    pr_s = np.where(prv[:, :, k] == 0, np.nan, prv[:, :, k])

    ctd_gt = dutils.calc_centroids(gg)
    ctd_pr = dutils.calc_centroids(pp)

    fig, axs = dutils.create_figure(96, im_s, im_s)
    for ax, overlay, ctd in ((axs[0], gt_s, ctd_gt), (axs[1], pr_s, ctd_pr)):
        ax.imshow(im_s, cmap=plt.cm.gray, norm=dutils.wdw_sbone)
        ax.imshow(overlay, cmap=dutils.cm_itk, alpha=0.3, vmin=1, vmax=64)
        dutils.plot_sag_centroids(ax, ctd, (1, 1, 1))
    axs[0].text(4, 10, "GROUND TRUTH", fontsize=7, color="white", weight="bold")
    axs[1].text(4, 10, "PREDICTION", fontsize=7, color="white", weight="bold")
    # Only axs[0] gets a title, so a long one has the full width and cannot
    # collide with its neighbour's.
    axs[0].set_title(title, color="black", fontsize=8, loc="left", pad=6)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------- main

def agg(results, key):
    v = np.array([r[key] for r in results], float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else float("nan")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="3-class band checkpoint")
    ap.add_argument("--namer", nargs="+", default=["oracle_namer.pth"],
                    help="one path, or several to ensemble")
    ap.add_argument("--raw", default=os.environ.get(
        "VAL_DIR", "../../../data/raw/02_validation"))
    ap.add_argument("--out", default="band_preds")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--min-vox", type=int, default=MIN_VOX_VOL)
    a = ap.parse_args()

    for p in a.namer:
        if not os.path.exists(p):
            raise SystemExit(
                f"no namer at {p}. Build it first:\n"
                f"    python oracle_naming.py --raw_dir ../../../data/raw --no-image")

    device = ve.DEVICE
    model, _ = ve.build_model(a.ckpt)
    namers = load_namers(a.namer, device)

    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "plots"), exist_ok=True)

    cases = [c for c in dutils.find_verse_cases(a.raw, verb=True) if c["msk"]]
    if a.limit:
        cases = cases[:a.limit]
    print(f"--> {len(cases)} volumes on {device}")
    print(f"--> instances: {INSTANCE_CFG}  min {a.min_vox} vox")
    print(f"--> mirror TTA {ve.MIRROR_TTA} | bone crop {ve.BONE_CROP}\n")

    results = {v: [] for v in VARIANTS}
    per_label_rows, name_log = [], []
    used_json_ctd = 0
    t_start = time.time()

    for n, case in enumerate(cases, 1):
        name = case["name"]
        t0 = time.time()
        try:
            img_nib = nib.as_closest_canonical(nib.load(case["ct"]))
            msk_nib = nib.as_closest_canonical(nib.load(case["msk"]))

            img_1mm = dutils.resample_nib(img_nib, (1, 1, 1), order=ve.IMG_ORDER)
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

            is_axis = next(i for i, c in enumerate(axcodes) if c in ("S", "I"))
            is_sign = 1 if axcodes[is_axis] == "S" else -1

            # ---- segment ----
            vol = ve.normalize_intensity(np.asanyarray(img_1mm.dataobj))
            bone = ve.bone_bbox(vol) if ve.BONE_CROP else tuple(
                slice(0, s) for s in vol.shape)
            x = torch.from_numpy(np.ascontiguousarray(vol[bone]))[None, None].to(device)
            scores = ve.predict_full_volume(model, x, flip_axis=ve.lr_axis(axcodes),
                                            num_classes=3)
            del x

            pred3 = scores.argmax()
            fg_box = ve._bbox(pred3 > ie.BG, margin=ve.FG_MARGIN)
            if fg_box is None:
                print(f"  !! {name}: nothing predicted, skipped")
                continue
            probs = ve.materialise(scores, fg_box)
            del scores, pred3

            # ---- instances ----
            inst_crop, n_inst = ie.instances_from_probs(
                probs, min_vox=a.min_vox, **INSTANCE_CFG)
            del probs
            inst = np.zeros(gt_arr.shape, np.int32)
            outer = tuple(slice(b.start + f.start, b.start + f.stop)
                          for b, f in zip(bone, fg_box))
            inst[outer] = inst_crop
            del inst_crop

            recs = instance_geometry(inst, n_inst, is_axis, is_sign)
            if not recs:
                print(f"  !! {name}: no instances, skipped")
                continue

            n_off = 0
            if REJECT_OFF_COLUMN and len(recs) >= 3:
                kept, dropped = _reject_off_column(recs, is_axis, spacing=1.0)
                # Never let the rejection empty the chain. If it wants to drop
                # so much that fewer than three instances remain, the line fit
                # has gone wrong and keeping everything is the safer failure.
                if len(kept) >= 3:
                    n_off = len(dropped)
                    recs = kept

            # ---- name ----
            chains, path_used = name_instances(
                namers, recs, is_axis, vol, device)
            del vol
            preds = {v: label_map(inst, recs, chains[v]) for v in VARIANTS}
            del inst

            # ---- score, official protocol, every variant on the same inputs --
            gt_ctd = None
            if case["ctd"]:
                c = dutils.load_centroids(case["ctd"])
                if len(c) > 1:
                    c = dutils.rescale_centroids(c, img_nib, (1, 1, 1))
                    gt_ctd = dutils.reorient_centroids_to(c, msk_1mm)
                    used_json_ctd += 1
            if gt_ctd is None:
                gt_ctd = dutils.calc_centroids(msk_1mm)
            gt_ctd_arr = dutils.prepare_ctd_array(gt_ctd, MAX_VERT_IDX)

            line, pred_nib = [], None
            for v in VARIANTS:
                pn = nib.Nifti1Image(preds[v].astype(np.uint8), img_1mm.affine)
                m = eutils.evaluate_volume(
                    preds[v], gt_arr, gt_ctd_arr,
                    dutils.prepare_ctd_array(dutils.calc_centroids(pn),
                                             MAX_VERT_IDX),
                    spacing=(1.0, 1.0, 1.0), with_hausdorff=False,
                    max_vert_idx=MAX_VERT_IDX)
                m["volume"] = name
                m["shape"] = tuple(gt_arr.shape)
                m["n_inst"] = len(recs)
                m["n_off_column"] = n_off
                m["path"] = path_used
                results[v].append(m)
                if v in ("raw", "decoded", PRIMARY):
                    line.append(f"[{v}] id={m['id_rate']:.3f} "
                                f"D={m['dice_per_vert']:.4f}")
                if v == PRIMARY:
                    pred_nib = pn
                    for c_, val in m["per_label"].items():
                        per_label_rows.append(
                            [name, c_, dutils.v_dict.get(c_, str(c_)),
                             f"{val['dice']:.4f}", val["hit"],
                             f"{val['dist']:.3f}"])
            m = results[PRIMARY][-1]
            rewrote = (sum(a != b for a, b in zip(chains["raw"],
                                                  chains["decoded"]))
                       / max(len(chains["raw"]), 1))
            name_log.append([name, len(recs), n_off, m["n_gt"], path_used,
                             f"{rewrote:.3f}",
                             " ".join(map(str, chains["raw"])),
                             " ".join(map(str, chains["decoded"]))])

            nib.save(pred_nib,
                     os.path.join(a.out, "masks", f"{name}_pred_1mm.nii.gz"))
            if not a.no_plots:
                save_comparison(
                    img_1mm, msk_1mm, pred_nib,
                    os.path.join(a.out, "plots", f"{name}_sagittal.png"),
                    f"{name} [{PRIMARY}]   id {m['id_rate']:.3f}   "
                    f"Dice {m['dice_per_vert']:.4f}   "
                    f"whole {m['dice_whole']:.4f}   [{path_used}]")

            print(f"  {n}/{len(cases)}  {name}  " + "  ".join(line) +
                  f"   whole={m['dice_whole']:.4f} inst={len(recs)}/{m['n_gt']}"
                  f"{(' -' + str(n_off) + 'off') if n_off else ''} "
                  f"[{path_used}]  {time.time() - t0:.0f}s", flush=True)

            if device == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:  # noqa: BLE001
            print(f"  !! {name}: {type(e).__name__}: {e}")

    if not results[PRIMARY]:
        raise SystemExit("no volume scored")
    rp = results[PRIMARY]

    # ------------------------------------------------------------ reports
    for v in VARIANTS:
        with open(os.path.join(a.out, f"verse_metrics_{v}.csv"), "w",
                  newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["volume", "shape_1mm", "n_gt", "n_hits", "n_inst",
                         "n_off_column", "id_rate", "dice_per_vert",
                         "dice_whole", "d_mean_mm", "n_spurious", "namer_path"])
            for r in results[v]:
                wr.writerow([r["volume"], "x".join(map(str, r["shape"])),
                             r["n_gt"], r["n_hits"], r["n_inst"],
                             r["n_off_column"], f"{r['id_rate']:.4f}",
                             f"{r['dice_per_vert']:.4f}",
                             f"{r['dice_whole']:.4f}", f"{r['d_mean']:.3f}",
                             r["n_spurious"], r["path"]])
    # the primary one also under the plain name, for anything downstream
    import shutil as _sh
    _sh.copyfile(os.path.join(a.out, f"verse_metrics_{PRIMARY}.csv"),
                 os.path.join(a.out, "verse_metrics_band.csv"))

    with open(os.path.join(a.out, "verse_metrics_per_label_band.csv"), "w",
              newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["volume", "label", "name", "dice", "hit", "dist_mm"])
        wr.writerows(per_label_rows)

    with open(os.path.join(a.out, "naming_log.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["volume", "n_instances", "n_off_column", "n_gt", "path",
                     "rewrote_frac", "raw_labels", "decoded_labels"])
        wr.writerows(name_log)

    print("\n" + "=" * 78)
    print(f"BAND PIPELINE, official VerSe metrics   {len(rp)} volumes")
    print("=" * 78)
    print(f"{'naming policy':<26}{'id rate':>12}{'Dice/vert':>12}"
          f"{'Dice/whole':>12}{'spurious':>11}{'zeros':>7}")
    print("-" * 78)
    for v in VARIANTS:
        r = results[v]
        z = sum(1 for x in r if x["dice_per_vert"] < 0.05)
        print(f"{v + (' *' if v == PRIMARY else ''):<26}"
              f"{agg(r, 'id_rate') * 100:>11.2f}%"
              f"{agg(r, 'dice_per_vert') * 100:>11.2f}%"
              f"{agg(r, 'dice_whole') * 100:>11.2f}%"
              f"{sum(x['n_spurious'] for x in r):>11}{z:>7}")
    print(f"{'29-class, same test set':<26}{87.61:>11.2f}%{79.28:>11.2f}%"
          f"{92.62:>11.2f}%")
    print("-" * 78)

    best_v = max(VARIANTS, key=lambda v: agg(results[v], "dice_per_vert"))
    bd = agg(results[best_v], "dice_per_vert")
    bi = agg(results[best_v], "id_rate")
    print(f"\n  best policy: {best_v}   Dice {bd * 100:.2f}%  "
          f"({bd * 100 - 79.28:+.2f} vs 29-class)   "
          f"id {bi * 100:.2f}%  ({bi * 100 - 87.61:+.2f})")
    if best_v != PRIMARY:
        print(f"  !! masks and plots were written from '{PRIMARY}'. "
              f"Re-run with PRIMARY={best_v} to match.")

    n_dec = sum(1 for r in rp if r["path"] == "decoded")
    print(f"\n  decoder needed on {n_dec}/{len(rp)} volumes "
          f"({100 * n_dec / len(rp):.0f}%), the rest were legal at argmax")
    for v in VARIANTS:
        sub = [x for x, p in zip(results[v], rp) if p["path"] == "decoded"]
        if sub:
            print(f"    on those {len(sub)}: {v:<9} "
                  f"Dice {agg(sub, 'dice_per_vert') * 100:>6.2f}%  "
                  f"id {agg(sub, 'id_rate') * 100:>6.2f}%  "
                  f"zeros {sum(1 for x in sub if x['dice_per_vert'] < 0.05)}")
    leg = [x for x, p in zip(results[PRIMARY], rp) if p["path"] == "argmax"]
    if leg:
        print(f"    on the {len(leg)} already legal: "
              f"Dice {agg(leg, 'dice_per_vert') * 100:.2f}%  "
              f"id {agg(leg, 'id_rate') * 100:.2f}%")

    off = sum(r["n_off_column"] for r in rp)
    print(f"\n  instances per volume   {np.mean([r['n_inst'] for r in rp]):.2f} "
          f"against {np.mean([r['n_gt'] for r in rp]):.2f} vertebrae")
    print(f"  off-column rejected    {off} fragments"
          f"{'' if REJECT_OFF_COLUMN else '   (REJECTION IS OFF)'}")
    print(f"  vertebrae identified   {sum(r['n_hits'] for r in rp)}/"
          f"{sum(r['n_gt'] for r in rp)}")

    gap = agg(rp, "dice_whole") - agg(rp, "dice_per_vert")
    print(f"\n  Naming gap (whole - per vertebra): {gap * 100:.2f} points")
    print(f"  The 29-class model's gap was 13.34.")

    print("\n  Worst five volumes under the best policy")
    for r in sorted(results[best_v], key=lambda r: r["dice_per_vert"])[:5]:
        print(f"    {r['volume']:<28} Dice {r['dice_per_vert']:.4f}  "
              f"id {r['id_rate']:.3f}  whole {r['dice_whole']:.4f}  "
              f"inst {r['n_inst']}/{r['n_gt']}  [{r['path']}]")

    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({
            "n_volumes": len(rp), "model": a.ckpt, "namer": list(a.namer),
            "instance_cfg": INSTANCE_CFG, "min_vox": a.min_vox,
            "reject_off_column": REJECT_OFF_COLUMN, "primary": PRIMARY,
            "scored_at": "1mm isotropic (official VerSe protocol)",
            "variants": {v: {"id_rate": agg(results[v], "id_rate"),
                             "dice_per_vert": agg(results[v], "dice_per_vert"),
                             "dice_whole": agg(results[v], "dice_whole"),
                             "n_spurious": int(sum(x["n_spurious"]
                                                   for x in results[v])),
                             "zeros": sum(1 for x in results[v]
                                          if x["dice_per_vert"] < 0.05)}
                         for v in VARIANTS},
            "baseline_29class": {"id_rate": 0.8761, "dice_per_vert": 0.7928,
                                 "dice_whole": 0.9262},
        }, f, indent=2)

    print(f"\n  masks   {a.out}/masks/   [{PRIMARY}]")
    if not a.no_plots:
        print(f"  plots   {a.out}/plots/")
    print(f"  csv     {a.out}/verse_metrics_{{{','.join(VARIANTS)}}}.csv")
    print(f"          {a.out}/naming_log.csv  (raw, decoded, rewrite fraction)")
    print(f"  total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()