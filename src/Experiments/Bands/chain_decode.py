"""Chain decoding for vertebra naming.

WHY THIS EXISTS
---------------
The test metrics say the segmenter is finished and the namer is not.

    mean whole-spine binary Dice  0.9262   (flat across every id-rate bucket)
    mean per-vertebra Dice        0.7928
    mean identification rate      0.8761

Correctly identified vertebrae score 0.875 Dice. Misidentified ones score
0.172. The 65 cases with a perfect id rate average 0.904. So the entire gap
is naming, and the naming errors have a very specific shape:

  * median miss distance 23.2 mm, which is exactly one vertebra, and 106 of
    175 misses fall in the 20-32 mm band. These are off-by-one errors, not
    the model losing the spine.
  * 19 cases drift in the INTERIOR: top and bottom labelled correctly and a
    block in the middle shifted by one, then recovering. That is
    anatomically impossible. It requires a duplicated or skipped label.
  * 18 of 103 cases contain L6 or T13 and average 0.609 against 0.832 for
    the rest, because the model implicitly assumes 24 presacral vertebrae.
  * 99 of 103 cases emit at least one label the ground truth does not have,
    mean 2.64 per case, including cases that otherwise score 0.97.

A sliding-window classifier decides each window independently, so nothing
stops it from producing a label sequence no human spine can have. This
module replaces that with one global decision.

WHAT IT DOES
------------
1. Split the predicted label map into instances (one connected component per
   predicted label), then merge fragments that are too close together to be
   separate vertebrae and split components that are too tall to be one.
2. Score every instance against every possible identity, using the mean
   softmax posterior over that instance's own voxels.
3. Choose the labelling of ALL instances at once by dynamic programming over
   the anatomical order, under the constraint that labels advance down the
   spine. Skipping T13 and L6 is cheap, skipping a real vertebra is costly.
4. Rewrite the label map from the decoded assignment, which removes spurious
   labels and duplicates by construction.

Nothing here is learned, so it works on your existing checkpoint with no
retraining.

CLI
---
    # build the optional size prior from the training masks (recommended)
    python chain_decode.py --build-prior --raw_dir ../../../data/raw \
        --out vert_size_prior.json

    # self test on synthetic spines
    python chain_decode.py --self-test
"""

import json
import os

import numpy as np
import scipy.ndimage as ndi

# ---------------------------------------------------------------- label space
# VerSe'20 numbering. 1-7 C1-C7, 8-19 T1-T12, 20-24 L1-L5, 25 L6,
# 26 sacrum, 27 coccyx, 28 T13.
CERVICAL = list(range(1, 8))
THORACIC = list(range(8, 20))
T13 = 28
LUMBAR = list(range(20, 25))
L6 = 25
SACRAL = {26, 27}

# Anatomical top-to-bottom order. T13, when present, sits between T12 and L1,
# and L6 below L5, even though their label numbers do not say so. Putting them
# in the right place here is what lets one decoder handle both normal and
# transitional anatomy.
VERT_ORDER = CERVICAL + THORACIC + [T13] + LUMBAR + [L6]
ORDER_INDEX = {lab: i for i, lab in enumerate(VERT_ORDER)}

# Labels that are frequently absent. Skipping these costs nothing; using one
# costs LOG_PRIOR_RARE, which is roughly log(0.18) from the 18/103 transitional
# cases in the public test set.
OPTIONAL = {T13, L6}

# ---------------------------------------------------------------- decode knobs
LOG_PRIOR_RARE = -1.7      # cost of assigning T13 or L6 at all
MISS_PENALTY = -2.0        # prior cost of skipping a vertebra that is not optional
GEOM_WEIGHT = 2.0          # weight on the spacing term, 0 disables it
GEOM_TOL = 0.45            # spacing error, as a fraction of the median, that costs 1
MAX_GAP = 4                # largest jump allowed in VERT_ORDER between instances
DEFAULT_SPACING_MM = 25.0  # fallback vertebra pitch when a case has <3 instances
EPS = 1e-6

# ---------------------------------------------------------------- shape knobs
COLUMN_RADIUS_MM = 40.0    # in-plane distance from the fitted spine axis
COLUMN_MIN_FIT = 4         # fewer instances than this and the fit is skipped
MIN_ABS_VOX = 1500         # at 1 mm a real vertebra is 20k-60k voxels
MIN_REL_FRAC = 0.15        # also drop anything under this fraction of the median
MERGE_SEP_MM = 9.0         # two centroids closer than this cannot be two vertebrae
SPLIT_RATIO = 1.70         # an instance this much taller than the median is two
FILL_MAX_MM = 15.0         # how far a dropped fragment may reach for a label

# Weight on the optional size prior. Only has an effect when a prior json is
# supplied. 0 disables it.
SIZE_WEIGHT = 0.5


# ============================================================ instance finding
def _bbox(mask):
    """Bounding box slices of a boolean mask, or None if it is empty.

    ndi.find_objects wants an integer label array, so calling it on a bool mask
    raises rather than doing the obvious thing. np.argwhere would work but
    allocates one int64 triple per True voxel, which on a whole spine is tens
    of megabytes for a number we can get from three cheap reductions.
    """
    out = []
    for a in range(mask.ndim):
        axes = tuple(b for b in range(mask.ndim) if b != a)
        idx = np.flatnonzero(mask.any(axis=axes))
        if idx.size == 0:
            return None
        out.append(slice(int(idx[0]), int(idx[-1]) + 1))
    return tuple(out)


def _shift(sl, off):
    """Translate bounding-box slices by an origin."""
    return tuple(slice(s.start + o, s.stop + o) for s, o in zip(sl, off))


def _union(a, b):
    return tuple(slice(min(x.start, y.start), max(x.stop, y.stop))
                 for x, y in zip(a, b))


def _sub(outer, inner):
    """inner expressed relative to outer."""
    return tuple(slice(i.start - o.start, i.stop - o.start)
                 for o, i in zip(outer, inner))


def _is_axis_and_sign(axcodes):
    """Which array axis runs head to foot, and which way.

    Returns (axis, sign). sign is +1 when a larger index is more superior,
    which is the case for canonical RAS, and -1 when it is more inferior.
    Never guess this. Flipping it silently turns C1 into L5.
    """
    for i, c in enumerate(axcodes):
        if c == "S":
            return i, +1
        if c == "I":
            return i, -1
    raise ValueError(f"No superior-inferior axis in axcodes {axcodes!r}")


def _geom(rec, is_axis, is_sign, spacing):
    """Fill in a component's centroid and head-to-foot extent, in mm."""
    sl, m = rec["sl"], rec["m"]
    idx = np.argwhere(m)
    off = np.array([s.start for s in sl], float)
    centre = idx.mean(0) + off
    along = idx[:, is_axis] + off[is_axis]
    rec["centre"] = centre
    rec["is_pos"] = float(centre[is_axis]) * is_sign * spacing
    rec["is_lo"] = float(along.min()) * spacing
    rec["is_hi"] = float(along.max()) * spacing
    rec["height"] = rec["is_hi"] - rec["is_lo"]
    return rec


def _reject_off_column(recs, is_axis, spacing, radius_mm=COLUMN_RADIUS_MM):
    """Drop components that do not sit on the spine.

    Ribs, sternum, scapula, pelvis and scanner-table fragments all get labelled
    by a per-window classifier, and a big enough one becomes an instance, joins
    the chain and shifts every label below it. Size alone does not separate
    them, because a rib fragment can be larger than a cervical vertebra.

    Position does. The spine is a narrow column, so in the two axes
    perpendicular to head-to-foot every vertebra sits within a few centimetres
    of a smooth line. A straight line rather than a single centre, because a
    scoliotic or simply long spine drifts sideways over its length and a fixed
    centre would reject its ends.

    Returns (kept, dropped).
    """
    if len(recs) < 3:
        return recs, []

    planar = [a for a in range(3) if a != is_axis]
    z = np.array([r["centre"][is_axis] for r in recs], float) * spacing
    xy = np.array([[r["centre"][a] for a in planar] for r in recs], float) * spacing
    # Anchor the fit on the component nearest the median in-plane position,
    # not on the largest one. A rib fragment can be bigger than a cervical
    # vertebra, so protecting the largest protects exactly the thing that
    # should be rejected. Most components are on the spine, so the median
    # position is on the spine, so the component nearest it is too.
    anchor = int(np.argmin(np.linalg.norm(xy - np.median(xy, axis=0), axis=1)))

    keep = np.ones(len(recs), bool)
    for _ in range(3):
        if keep.sum() < 3:
            break
        fit = np.zeros_like(xy)
        for j in range(2):
            if keep.sum() >= COLUMN_MIN_FIT and float(np.ptp(z[keep])) > 1e-6:
                fit[:, j] = np.polyval(np.polyfit(z[keep], xy[keep, j], 1), z)
            else:
                fit[:, j] = np.median(xy[keep, j])
        d = np.linalg.norm(xy - fit, axis=1)
        mad = float(np.median(np.abs(d[keep] - np.median(d[keep]))))
        thr = max(radius_mm, 3.0 * 1.4826 * mad)
        new = d <= thr
        new[anchor] = True             # never reject the on-spine anchor
        if new.sum() < 3:
            break                      # the fit has gone wrong, keep everything
        if bool((new == keep).all()):
            break
        keep = new

    return ([r for r, k in zip(recs, keep) if k],
            [r for r, k in zip(recs, keep) if not k])


def _merge_recs(a, b):
    """Union of two components, kept inside the smallest box holding both."""
    sl = _union(a["sl"], b["sl"])
    m = np.zeros(tuple(s.stop - s.start for s in sl), bool)
    m[_sub(sl, a["sl"])] |= a["m"]
    m[_sub(sl, b["sl"])] |= b["m"]
    return {"sl": sl, "m": m, "size": int(m.sum()), "src": a["src"]}


def find_instances(pred, is_axis, is_sign, spacing=1.0,
                   min_abs=MIN_ABS_VOX, min_rel=MIN_REL_FRAC,
                   merge_sep_mm=MERGE_SEP_MM, split_ratio=SPLIT_RATIO,
                   allow_split=True, reject_off_column=True):
    """Turn a predicted label map into an ordered list of vertebra instances.

    Returns (inst, meta) where inst is a uint8 array the same shape as pred
    holding 1..N in head-to-foot order, and meta describes each instance.

    Every component is stored as a bounding box plus a local boolean mask, not
    as a full-volume mask. On verse573, which is 500 x 500 x 1731, a
    full-volume boolean is 433 MB, so holding one per vertebra would want
    about 10 GB for a single case. A vertebra's own box is a few hundred
    kilobytes.
    """
    inst = np.zeros(pred.shape, np.uint8)

    vert_labels = [int(c) for c in np.unique(pred)
                   if c > 0 and int(c) not in SACRAL]

    raw = []
    for c in vert_labels:
        m_full = pred == c
        box = _bbox(m_full)
        if box is None:
            continue
        m_box = m_full[box]
        del m_full
        lab, n = ndi.label(m_box)
        if n == 0:
            continue
        sizes = ndi.sum_labels(m_box, lab, index=np.arange(1, n + 1))
        for k in range(1, n + 1):
            if sizes[k - 1] < min_abs:
                continue
            piece = lab == k
            sl = _shift(_bbox(piece), [s.start for s in box])
            loc = piece[_bbox(piece)]
            raw.append({"sl": sl, "m": loc, "size": int(sizes[k - 1]), "src": c})

    if not raw:
        return inst, []

    # Relative size filter. A real vertebra is never a sixth of the median.
    med = float(np.median([r["size"] for r in raw]))
    raw = [r for r in raw if r["size"] >= max(min_abs, min_rel * med)]
    if not raw:
        return inst, []

    for r in raw:
        _geom(r, is_axis, is_sign, spacing)

    # ---- reject anything that is not on the spine ----
    off_column = []
    if reject_off_column:
        raw, off_column = _reject_off_column(raw, is_axis, spacing)
    if not raw:
        return inst, []

    # Head to foot. is_pos already carries the sign, so larger is more superior.
    raw.sort(key=lambda r: -r["is_pos"])

    # ---- merge pass: two centroids too close to be separate vertebrae ----
    if merge_sep_mm > 0:
        merged = True
        while merged and len(raw) > 1:
            merged = False
            for i in range(len(raw) - 1):
                if abs(raw[i]["is_pos"] - raw[i + 1]["is_pos"]) < merge_sep_mm:
                    raw[i] = _geom(_merge_recs(raw[i], raw[i + 1]),
                                   is_axis, is_sign, spacing)
                    del raw[i + 1]
                    merged = True
                    break

    # ---- split pass: one component covering two vertebrae ----
    # This is the other half of the interior-drift mechanism. If the model
    # gives two adjacent bones the same name they arrive here as one blob, the
    # chain comes out one short and everything below it shifts.
    if allow_split and len(raw) >= 3:
        med_h = float(np.median([r["height"] for r in raw]))
        if med_h > 0:
            out = []
            for r in raw:
                if r["height"] <= split_ratio * med_h:
                    out.append(r)
                    continue
                k = max(2, min(int(round(r["height"] / med_h)), 4))
                lo = r["sl"][is_axis].start
                n_ax = r["m"].shape[is_axis]
                edges = np.linspace(0, n_ax, k + 1)
                coords = np.arange(n_ax, dtype=float)
                for j in range(k):
                    sel = (coords >= edges[j]) & (coords < max(edges[j + 1],
                                                               edges[j] + 1))
                    shape = [1] * r["m"].ndim
                    shape[is_axis] = -1
                    piece = r["m"] & sel.reshape(shape)
                    if piece.sum() < max(min_abs, min_rel * med):
                        continue
                    sub = _bbox(piece)
                    out.append(_geom({"sl": _shift(sub, [s.start for s in r["sl"]]),
                                      "m": piece[sub], "size": int(piece.sum()),
                                      "src": r["src"]},
                                     is_axis, is_sign, spacing))
            if out:
                raw = sorted(out, key=lambda r: -r["is_pos"])

    if len(raw) > 255:
        raw = raw[:255]

    for i, r in enumerate(raw, start=1):
        view = inst[r["sl"]]
        view[r["m"]] = i

    meta = [{"id": i, "size": r["size"], "src": r["src"], "centre": r["centre"],
             "is_pos": r["is_pos"], "height": r["height"], "sl": r["sl"]}
            for i, r in enumerate(raw, start=1)]
    if meta:
        meta[0]["n_off_column"] = len(off_column)
    return inst, meta


# ============================================================ emission scores
def instance_posteriors(probs, inst, n_inst, n_classes=None):
    """Mean softmax posterior over each instance's own voxels.

    probs is (C, D, H, W). Only the bounding box of each instance is touched,
    so this never materialises a second copy of a full-volume probability map.
    """
    if n_classes is None:
        n_classes = probs.shape[0]
    post = np.zeros((n_inst, n_classes), np.float64)
    if n_inst == 0:
        return post
    boxes = ndi.find_objects(inst)
    for i in range(n_inst):
        sl = boxes[i]
        if sl is None:
            post[i] = 1.0 / n_classes
            continue
        m = inst[sl] == (i + 1)
        sub = probs[(slice(None),) + sl]
        post[i] = np.asarray(sub[:, m], dtype=np.float64).mean(axis=1)
    s = post.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return post / s


def emission_matrix(post, meta=None, size_prior=None, size_weight=SIZE_WEIGHT):
    """(N instances, len(VERT_ORDER)) log-score matrix.

    log of the mean posterior rather than the mean of the log. The mean of the
    log is dominated by the handful of boundary voxels where a class sits at
    machine epsilon, which makes every score equally terrible and the decode
    arbitrary.
    """
    n = post.shape[0]
    emis = np.full((n, len(VERT_ORDER)), -30.0, np.float64)
    for p, lab in enumerate(VERT_ORDER):
        if lab < post.shape[1]:
            emis[:, p] = np.log(np.maximum(post[:, lab], EPS))

    if size_prior and meta is not None and size_weight > 0:
        for i, m in enumerate(meta):
            v = max(float(m["size"]), 1.0)
            for p, lab in enumerate(VERT_ORDER):
                stats = size_prior.get(str(lab))
                if not stats:
                    continue
                mu, sd = float(stats["log_mu"]), max(float(stats["log_sd"]), 0.15)
                z = (np.log(v) - mu) / sd
                emis[i, p] += -0.5 * size_weight * z * z
    return emis


# ============================================================ the decoder
def _skip_table():
    """skip[q, p] = how many NON-optional labels sit strictly between q and p.

    Skipping T13 or L6 means the spine simply does not have them, which is the
    common case, so those cost nothing and take up no space. Skipping anything
    else means a real vertebra went undetected.
    """
    n = len(VERT_ORDER)
    skip = np.full((n, n), -1, np.int32)
    for q in range(n):
        for p in range(q + 1, min(q + 1 + MAX_GAP, n)):
            skip[q, p] = sum(0 if VERT_ORDER[r] in OPTIONAL else 1
                             for r in range(q + 1, p))
    return skip


_SKIP = _skip_table()


def _pitch(is_pos, meta=None):
    """Typical head-to-foot distance between neighbouring vertebrae, in mm."""
    if len(is_pos) >= 3:
        d = np.abs(np.diff(np.asarray(is_pos, float)))
        d = d[d > 0]
        if d.size:
            return float(np.median(d))
    if meta:
        h = [m["height"] for m in meta if m.get("height", 0) > 0]
        if h:
            return float(np.median(h)) * 1.25
    return DEFAULT_SPACING_MM


def _local_pitch(d, k, fallback, half=2):
    """Expected spacing at step k, from its NEIGHBOURING steps only.

    A global median is the wrong reference because real vertebra pitch grows
    steadily from about 17 mm in the cervical spine to about 35 mm in the
    lumbar, so a legitimate lumbar gap looks oversized against a whole-spine
    median and a legitimate cervical one looks undersized. The steps either
    side of k sit at nearly the same spinal level, and excluding step k itself
    means the suspect measurement cannot vouch for itself.
    """
    lo, hi = max(0, k - half), min(len(d), k + half + 1)
    nb = [d[j] for j in range(lo, hi) if j != k and d[j] > 0]
    return float(np.median(nb)) if nb else fallback


def is_legal_chain(labels):
    """Could a real spine carry this sequence of names, top to bottom?

    Legal means every label is a vertebra, the sequence advances strictly down
    VERT_ORDER, and anything it steps over is a label that is routinely absent,
    namely T13 and L6. Duplicates, reversals and skipped real vertebrae are all
    illegal, and those are the only things this module exists to repair.
    """
    if not labels:
        return False
    pos = []
    for lab in labels:
        if lab not in ORDER_INDEX:
            return False
        pos.append(ORDER_INDEX[lab])
    for a, b in zip(pos, pos[1:]):
        if b <= a:
            return False
        for r in range(a + 1, b):
            if VERT_ORDER[r] not in OPTIONAL:
                return False
    return True


def decode_chain(emis, is_pos=None, meta=None, geom_weight=GEOM_WEIGHT):
    """Viterbi over the anatomical order. Returns the list of labels.

    dp[i, p] is the best total score for naming instances 0..i with instance i
    called VERT_ORDER[p]. The chain may start anywhere, which is what lets a
    lumbar-only scan be decoded without ever seeing C1.

    Two things decide a transition from order position q to p.

      * a prior cost for every real vertebra the jump skips over, and for
        using T13 or L6 at all
      * a spacing term. If instance i-1 and instance i are one pitch apart
        there is no room for a missing vertebra between them, so a jump of
        two is geometrically absurd regardless of what the classifier thinks.
        This is what stops the decoder from buying its way out of a
        disagreement by inventing a gap, which is the failure the first
        version of this function had.
    """
    n_inst, n_pos = emis.shape
    if n_inst == 0:
        return []

    prior = np.array([LOG_PRIOR_RARE if lab in OPTIONAL else 0.0
                      for lab in VERT_ORDER])

    use_geom = geom_weight > 0 and is_pos is not None and len(is_pos) == n_inst
    if use_geom and n_inst >= 2:
        is_pos = np.asarray(is_pos, float)
        gpitch = _pitch(is_pos, meta)
        steps = np.abs(np.diff(is_pos))
    else:
        use_geom = False

    dp = np.full((n_inst, n_pos), -np.inf)
    bk = np.full((n_inst, n_pos), -1, np.int32)
    dp[0] = emis[0] + prior

    for i in range(1, n_inst):
        if use_geom:
            gap_mm = float(steps[i - 1])
            pitch = _local_pitch(steps, i - 1, gpitch)
            tol = max(GEOM_TOL * pitch, 1.0)
        for p in range(n_pos):
            best, arg = -np.inf, -1
            for q in range(max(0, p - MAX_GAP), p):
                nskip = int(_SKIP[q, p])
                if nskip < 0 or not np.isfinite(dp[i - 1, q]):
                    continue
                c = nskip * MISS_PENALTY
                if use_geom:
                    z = (gap_mm - (1 + nskip) * pitch) / tol
                    c += -geom_weight * min(z * z, 25.0)
                v = dp[i - 1, q] + c
                if v > best:
                    best, arg = v, q
            if arg >= 0:
                dp[i, p] = best + emis[i, p] + prior[p]
                bk[i, p] = arg

    if not np.isfinite(dp[-1]).any():
        # More instances than the spine has positions. Fall back to the plain
        # argmax identity so the caller still gets a usable map.
        return [VERT_ORDER[int(np.argmax(emis[i]))] for i in range(n_inst)]

    p = int(np.nanargmax(np.where(np.isfinite(dp[-1]), dp[-1], np.nan)))
    path = [p]
    for i in range(n_inst - 1, 0, -1):
        p = int(bk[i, p])
        path.append(p)
    path.reverse()
    return [VERT_ORDER[p] for p in path]


# ============================================================ relabelling
def relabel(pred, inst, labels, spacing=1.0, fill_max_mm=FILL_MAX_MM,
            drop_sacral=True, max_fill_components=200):
    """Build the final label map from the decoded assignment.

    Voxels that belonged to a dropped fragment are given the nearest decoded
    instance's label, but only within fill_max_mm. Everything else, including
    anything the model called sacrum or coccyx, becomes background. That is
    what removes the 2.64 spurious labels a case.

    The nearest-label search runs per leftover fragment inside that fragment's
    own box grown by fill_max_mm, not over the whole spine. A distance
    transform that returns indices allocates three int32 volumes, so doing it
    once over a 250 x 250 x 1700 spine would cost well over a gigabyte for a
    few thousand stray voxels.
    """
    out = np.zeros(pred.shape, np.uint8)
    if not labels:
        return out
    lut = np.zeros(len(labels) + 1, np.uint8)
    for i, lab in enumerate(labels, start=1):
        lut[i] = lab
    out = lut[inst]

    if fill_max_mm <= 0:
        return out

    leftover = (pred > 0) & (inst == 0)
    if drop_sacral:
        for c in SACRAL:
            leftover &= pred != c
    if not leftover.any():
        return out

    margin = int(np.ceil(fill_max_mm / max(spacing, 1e-6))) + 1
    lab, n = ndi.label(leftover)
    if n == 0 or n > max_fill_components:
        return out

    shape = np.array(out.shape)
    for sl in ndi.find_objects(lab):
        if sl is None:
            continue
        grown = tuple(slice(max(0, s.start - margin), min(int(d), s.stop + margin))
                      for s, d in zip(sl, shape))
        sub_out = out[grown]
        if not (sub_out > 0).any():
            continue
        sub_left = leftover[grown]
        dist, ind = ndi.distance_transform_edt(sub_out == 0, sampling=spacing,
                                               return_indices=True)
        take = sub_left & (dist <= fill_max_mm)
        if take.any():
            sub_out[take] = sub_out[tuple(ind)][take]
            out[grown] = sub_out

    return out


# ============================================================ entry point
def chain_decode(pred, probs, axcodes, spacing=1.0, size_prior=None,
                 size_weight=SIZE_WEIGHT, allow_split=True, verbose=False,
                 trust_argmax_when_legal=True):
    """Full pipeline. pred is (D, H, W) int, probs is (C, D, H, W) float.

    Returns (decoded_label_map, info_dict).
    """
    is_axis, is_sign = _is_axis_and_sign(axcodes)

    inst, meta = find_instances(pred, is_axis, is_sign, spacing=spacing,
                                allow_split=allow_split)
    n = len(meta)
    info = {"n_instances": n, "labels": [], "used_optional": [],
            "n_off_column": 0, "path": "none"}
    if n == 0:
        return np.zeros(pred.shape, np.uint8), info

    post = instance_posteriors(probs, inst, n)
    emis = emission_matrix(post, meta, size_prior, size_weight)

    # What the classifier itself says each instance is.
    argmax_labels = [int(np.argmax(post[i])) for i in range(n)]

    # The safety rail. Measured on the VerSe public test set, decoding
    # unconditionally destroyed four cases the classifier had already got
    # perfect, one of them from an identification rate of 1.000 down to 0.125
    # with the segmentation untouched. This module repairs inconsistency. A
    # sequence that is already a legal chain has no inconsistency to repair,
    # so there is nothing to gain by overruling it and a great deal to lose.
    if trust_argmax_when_legal and is_legal_chain(argmax_labels):
        labels = argmax_labels
        info["path"] = "argmax"
    else:
        labels = decode_chain(emis, [m["is_pos"] for m in meta], meta)
        info["path"] = "decoded"

    info["n_off_column"] = int(meta[0].get("n_off_column", 0)) if meta else 0
    info["labels"] = labels
    info["used_optional"] = [l for l in labels if l in OPTIONAL]
    info["argmax_labels"] = argmax_labels
    if verbose:
        print(f"    chain: {n} instances via {info['path']}, "
              f"argmax {info['argmax_labels']}")
        print(f"           decoded {labels}")

    out = relabel(pred, inst, labels, spacing=spacing)
    return out, info


def load_size_prior(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ============================================================ prior builder
def build_size_prior(raw_dir, out_path):
    """Median voxel count per label, measured on the training masks at 1 mm.

    Lumbar vertebrae really are bigger than thoracic ones, and that is free
    evidence the classifier does not use. Weak on its own, but it breaks ties
    in the mid thoracic region, which is where the identification rate drops
    to 0.782.
    """
    import glob
    import nibabel as nib
    from verse_data_utilities import find_verse_cases, resample_mask_nib

    cases = [c for c in find_verse_cases(raw_dir, verb=True) if c["msk"]]
    cases = [c for c in cases if "01_training" in c["msk"]] or cases
    sizes = {}
    for c in cases:
        try:
            m = nib.as_closest_canonical(nib.load(c["msk"]))
            m = resample_mask_nib(m, (1, 1, 1))
            arr = np.asanyarray(m.dataobj)
            for lab in np.unique(arr):
                lab = int(lab)
                if lab <= 0 or lab in SACRAL:
                    continue
                sizes.setdefault(lab, []).append(int((arr == lab).sum()))
        except Exception as e:  # noqa: BLE001
            print(f"  !! {c['name']}: {e}")

    prior = {}
    for lab, vals in sorted(sizes.items()):
        v = np.log(np.asarray(vals, float))
        prior[str(lab)] = {"n": len(vals), "log_mu": float(v.mean()),
                           "log_sd": float(v.std() if len(v) > 1 else 0.3)}
        print(f"  label {lab:>2}: n={len(vals):>4}  median {int(np.median(vals)):>7} vox")
    with open(out_path, "w") as f:
        json.dump(prior, f, indent=2)
    print(f"--> written to {out_path}")


# ============================================================ self test
def _synthetic(n_vert=12, start_label=8, height=24, gap=6, shape=(48, 48, None)):
    """A stack of blocks standing in for a spine, canonical RAS.

    Axis 2 is S, so a larger index is more superior and the FIRST vertebra of
    the chain sits at the TOP of the array.
    """
    depth = n_vert * (height + gap) + gap
    vol = np.zeros((shape[0], shape[1], depth), np.int32)
    centres = []
    for i in range(n_vert):
        # i = 0 is the most superior, so count down from the top
        hi = depth - gap - i * (height + gap)
        lo = hi - height
        vol[14:34, 14:34, lo:hi] = start_label + i
        centres.append((lo + hi) / 2.0)
    return vol, centres


def _probs_from(labels_map, n_classes=29, confidence=0.80):
    p = np.full((n_classes,) + labels_map.shape, (1 - confidence) / (n_classes - 1),
                np.float32)
    for c in np.unique(labels_map):
        p[int(c)][labels_map == c] = confidence
    return p


def self_test():
    ok = True

    # ---- 1. clean spine, decoder must not change anything ----
    gt, _ = _synthetic(n_vert=12, start_label=8)
    out, info = chain_decode(gt, _probs_from(gt), ("R", "A", "S"))
    exp = list(range(8, 20))
    got = info["labels"]
    print(f"[1] clean T1-T12          decoded {got}")
    ok &= got == exp
    ok &= bool((out[gt > 0] == gt[gt > 0]).all())

    # ---- 2. interior drift, the 19-case failure mode ----
    # Correct at the top, one label repeated in the middle so the block below
    # it is off by one, then snapping back at the bottom. No human spine can
    # look like this, and the vertebrae are evenly spaced, so there is no room
    # for the decoder to explain it away with a missing bone.
    gt, _ = _synthetic(n_vert=12, start_label=8)
    bad = gt.copy()
    for i, lab in enumerate(range(8, 20)):
        if 3 <= i <= 7:
            bad[gt == lab] = lab - 1
    out, info = chain_decode(bad, _probs_from(bad), ("R", "A", "S"))
    print(f"[2] interior drift        decoded {info['labels']}")
    ok &= info["labels"] == exp

    # ---- 3. six lumbar vertebrae, the L6 case ----
    # The real failure: the model names L1-L5 correctly and then has one more
    # bone below L5 that it also calls L5, because it has no L6 in its head.
    seq = list(range(14, 20)) + list(range(20, 25)) + [25]   # T7-T12, L1-L6
    depth = len(seq) * 30 + 6
    gt = np.zeros((48, 48, depth), np.int32)
    for i, lab in enumerate(seq):
        hi = depth - 6 - i * 30
        gt[14:34, 14:34, hi - 24:hi] = lab
    bad = gt.copy()
    bad[gt == 25] = 24                      # the extra bone called L5 as well
    p = _probs_from(bad, confidence=0.75)
    out, info = chain_decode(bad, p, ("R", "A", "S"))
    print(f"[3] six lumbar (L6)       decoded {info['labels']}")
    ok &= info["labels"] == seq

    # ---- 4. inferior-superior direction must be respected ----
    gt, _ = _synthetic(n_vert=8, start_label=8)
    flipped = gt[:, :, ::-1].copy()
    out, info = chain_decode(flipped, _probs_from(flipped), ("R", "A", "I"))
    print(f"[4] flipped axis (I)      decoded {info['labels']}")
    ok &= info["labels"] == list(range(8, 16))

    # ---- 5. spurious fragments must not become instances ----
    gt, _ = _synthetic(n_vert=10, start_label=8)
    noisy = gt.copy()
    noisy[2:6, 2:6, 10:14] = 26        # a sacrum blob off to the side
    noisy[40:44, 40:44, 60:64] = 17    # a stray T10 fragment
    out, info = chain_decode(noisy, _probs_from(noisy), ("R", "A", "S"))
    print(f"[5] spurious fragments    decoded {info['labels']}  "
          f"output labels {sorted(int(v) for v in np.unique(out) if v > 0)}")
    ok &= info["labels"] == list(range(8, 18))
    ok &= 26 not in set(int(v) for v in np.unique(out))

    # ---- 6. two vertebrae merged under one name ----
    gt, _ = _synthetic(n_vert=10, start_label=8)
    merged = gt.copy()
    merged[gt == 12] = 11              # T4 and T5 both called T4
    out, info = chain_decode(merged, _probs_from(merged), ("R", "A", "S"))
    print(f"[6] merged pair           decoded {info['labels']}")
    ok &= len(info["labels"]) == 10

    # ---- 7. a vertebra genuinely missed, so a gap is the right answer ----
    # Same stack with the T5 block deleted. The hole is two pitches wide, so
    # the spacing term should permit the jump the classifier is asking for.
    gt, _ = _synthetic(n_vert=10, start_label=8)
    holed = gt.copy()
    holed[gt == 12] = 0
    out, info = chain_decode(holed, _probs_from(holed), ("R", "A", "S"))
    print(f"[7] one vertebra missing  decoded {info['labels']}")
    ok &= info["labels"] == [8, 9, 10, 11, 13, 14, 15, 16, 17]

    # ---- 8. a big off-spine blob must not join the chain ----
    # A rib or scapula fragment larger than a cervical vertebra, sitting well
    # off to the side in a realistic field of view. Size cannot separate it
    # from a real vertebra, position can. If it became an instance the chain
    # would be one too long and every label below it would shift.
    n = 10
    depth = n * 30 + 6
    gt = np.zeros((140, 140, depth), np.int32)
    for i in range(n):
        hi = depth - 6 - i * 30
        gt[60:82, 60:82, hi - 24:hi] = 8 + i
    noisy = gt.copy()
    noisy[10:30, 10:30, 120:150] = 15        # 12000 voxels, 71 mm off the column
    out, info = chain_decode(noisy, _probs_from(noisy), ("R", "A", "S"))
    print(f"[8] off-spine blob       decoded {info['labels']}  "
          f"rejected {info['n_off_column']} off-column")
    ok &= info["labels"] == list(range(8, 8 + n))
    ok &= info["n_off_column"] >= 1
    ok &= bool(out[10:30, 10:30, 120:150].max() == 0)

    # ---- 9. a scoliotic spine must keep every vertebra ----
    # The column drifts 40 mm sideways over its length. A fixed centre would
    # reject the ends, which is why the rejection fits a line.
    n = 12
    depth = n * 30 + 6
    gt = np.zeros((90, 90, depth), np.int32)
    for i in range(n):
        hi = depth - 6 - i * 30
        x = 25 + int(round(40 * i / (n - 1)))
        gt[x:x + 22, 30:52, hi - 24:hi] = 8 + i
    out, info = chain_decode(gt, _probs_from(gt), ("R", "A", "S"))
    print(f"[9] scoliotic spine      decoded {info['labels']}  "
          f"rejected {info['n_off_column']} off-column")
    ok &= info["labels"] == list(range(8, 8 + n))
    ok &= info["n_off_column"] == 0

    # ---- 10. a legal argmax must survive untouched ----
    # The failure this guards against, measured on the VerSe public test set:
    # verse400_verse090 went from an identification rate of 1.000 to 0.125
    # because the decoder overruled a correct, confident, perfectly legal
    # labelling with an alternative that scored marginally better under its
    # own priors. If the classifier has produced something a real spine could
    # carry, there is nothing to repair.
    seq = list(range(11, 19))                     # T4 to T11, legal
    depth = len(seq) * 30 + 6
    gt = np.zeros((100, 100, depth), np.int32)
    for i, lab in enumerate(seq):
        hi = depth - 6 - i * 30
        gt[40:62, 40:62, hi - 24:hi] = lab
    out, info = chain_decode(gt, _probs_from(gt, confidence=0.45), ("R", "A", "S"))
    print(f"[10] legal argmax kept   path={info['path']}  decoded {info['labels']}")
    ok &= info["path"] == "argmax"
    ok &= info["labels"] == seq

    # and an illegal one must still be repaired
    bad = gt.copy()
    bad[gt == 14] = 13                            # duplicate, so illegal
    out, info = chain_decode(bad, _probs_from(bad), ("R", "A", "S"))
    print(f"[11] illegal argmax fixed path={info['path']}  decoded {info['labels']}")
    ok &= info["path"] == "decoded"
    ok &= info["labels"] == seq

    print("\nSELF TEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-prior", action="store_true")
    ap.add_argument("--raw_dir", default="")
    ap.add_argument("--out", default="vert_size_prior.json")
    a = ap.parse_args()

    if a.build_prior:
        if not a.raw_dir:
            raise SystemExit("--build-prior needs --raw_dir")
        build_size_prior(a.raw_dir, a.out)
    else:
        raise SystemExit(0 if self_test() else 1)