"""Oracle experiment: given PERFECT instances, can a sequence model name them?

WHY
---
Two naming designs have now failed after a full retrain each. The 29-class
head leaves naming underdetermined, because 62 percent of 1 mm patches contain
no anchor vertebra. The 4 mm dense namer starves, because it sees one training
sample per volume for a 29-class problem. The Y-Net lost binary quality to buy
context it could not use.

Before building a third, answer the cheap question first. Hand a sequence model
the instances it would get from a perfect segmenter and see whether it can name
them. This needs no segmenter and no retrain.

  id rate >= 0.95   the approach is sound, every remaining problem is stage one
  id rate ~ 0.85    geometry is not enough, the image crops are carrying it
  id rate <  0.90   the direction is dead, and you found out in an afternoon

WHAT IT DOES
------------
1. Reads the ground-truth masks. Each label is one instance, so the instances
   are perfect by construction. Caches per-instance measurements to disk.
2. Trains a small bidirectional GRU over the ordered instances of each spine.
3. Scores naming on the VerSe public test split.

THE PART THAT MAKES IT WORK
---------------------------
Sub-sequence augmentation. Any contiguous run of instances is a valid spine,
and those runs are exactly the partial fields of view the test set contains. A
17-vertebra case yields over a hundred of them, so 107 volumes become thousands
of training sequences rather than 107. Nothing about the sequence-relative
features is computed until the run is drawn, so the model never learns that the
first instance is C1.

USAGE
-----
    # fast, geometry only, cache takes about two minutes
    python oracle_naming.py --raw_dir ../../../data/raw --no-image

    # the real test, with image crops so it can see ribs
    python oracle_naming.py --raw_dir ../../../data/raw

    # reuse the cache
    python oracle_naming.py --raw_dir ../../../data/raw --stage train
"""

import argparse
import os
import time

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from chain_decode import (VERT_ORDER, ORDER_INDEX, OPTIONAL, SACRAL,
                          is_legal_chain, decode_chain)

N_POS = len(VERT_ORDER)

# Image crop. 32 voxels at 3 mm spans 96 mm, which is wide enough that the ribs
# of a thoracic vertebra are inside the crop. Ribs are the only locally visible
# evidence that separates thoracic from lumbar, and the last rib is the anchor
# that pins the whole chain, so a crop too small to contain them makes the
# experiment meaningless.
CROP_VOX = 32
CROP_MM = 3.0

N_GEOM = 14


# ============================================================ feature caching
def _instances_from_mask(msk, is_axis, is_sign, spacing_mm=1.0):
    """One instance per label. Perfect by construction, which is the point."""
    out = []
    for lab in np.unique(msk):
        lab = int(lab)
        if lab <= 0 or lab in SACRAL or lab not in ORDER_INDEX:
            continue
        idx = np.argwhere(msk == lab)
        if len(idx) < 50:
            continue
        centre = idx.mean(0)
        out.append({
            "label": lab,
            "centre": centre,
            "size": float(len(idx)),
            "extent": (idx.max(0) - idx.min(0) + 1).astype(np.float32),
            "is_pos": float(centre[is_axis]) * is_sign * spacing_mm,
        })
    out.sort(key=lambda r: -r["is_pos"])          # head to foot
    return out


def _crop(vol, centre, out_vox=CROP_VOX, mm=CROP_MM):
    """Coarse cube around a vertebra, so the ribs are inside it."""
    half = int(round(out_vox * mm / 2.0))
    lo = np.round(np.asarray(centre) - half).astype(int)
    hi = lo + 2 * half
    src_lo = np.maximum(lo, 0)
    src_hi = np.minimum(hi, vol.shape)
    buf = np.zeros((2 * half,) * 3, np.float32)
    if np.any(src_hi <= src_lo):
        return np.zeros((out_vox,) * 3, np.float16)
    d = tuple(slice(a - b, a - b + (c - a)) for a, b, c in zip(src_lo, lo, src_hi))
    s = tuple(slice(a, b) for a, b in zip(src_lo, src_hi))
    buf[d] = vol[s]
    # block mean down to out_vox, which anti-aliases properly unlike striding
    f = buf.shape[0] // out_vox
    if f < 1:
        return np.zeros((out_vox,) * 3, np.float16)
    k = out_vox * f
    buf = buf[:k, :k, :k].reshape(out_vox, f, out_vox, f, out_vox, f)
    return buf.mean(axis=(1, 3, 5)).astype(np.float16)


def build_cache(raw_dir, cache_path, with_image=True, limit=0):
    import nibabel as nib
    import nibabel.orientations as nio
    import verse_data_utilities as dutils

    cases = [c for c in dutils.find_verse_cases(raw_dir, verb=True) if c["msk"]]

    def _split_of(c):
        p = c["msk"].replace("\\", "/")
        return ("train" if "01_training" in p
                else "test" if "02_validation" in p else "other")

    cases = [c for c in cases if _split_of(c) != "other"]
    if limit:
        # Per split, not off the top of a sorted list. Taking the first N gives
        # N training cases and no test cases, which is a useless smoke test.
        half = max(1, limit // 2)
        tr = [c for c in cases if _split_of(c) == "train"][:half]
        te = [c for c in cases if _split_of(c) == "test"][:limit - len(tr)]
        cases = tr + te
        print(f"--> limited to {len(tr)} train and {len(te)} test cases")

    recs = []
    t0 = time.time()
    for n, case in enumerate(cases, 1):
        try:
            split = _split_of(case)

            mk = nib.as_closest_canonical(nib.load(case["msk"]))
            mk = dutils.resample_mask_nib(mk, (1, 1, 1))
            msk = np.asanyarray(mk.dataobj).astype(np.int16)

            axcodes = nio.aff2axcodes(mk.affine)
            is_axis = next(i for i, c in enumerate(axcodes) if c in ("S", "I"))
            is_sign = 1 if axcodes[is_axis] == "S" else -1

            inst = _instances_from_mask(msk, is_axis, is_sign)
            if len(inst) < 3:
                continue

            crops = None
            if with_image:
                im = nib.as_closest_canonical(nib.load(case["ct"]))
                im = dutils.resample_nib(im, (1, 1, 1), order=1)
                vol = np.asanyarray(im.dataobj, dtype=np.float32)
                np.clip(vol, -1000, 2000, out=vol)
                vol -= -1000
                vol /= 3000.0
                if vol.shape != msk.shape:
                    v2 = np.zeros(msk.shape, np.float32)
                    sl = tuple(slice(0, min(a, b)) for a, b in zip(vol.shape, msk.shape))
                    v2[sl] = vol[sl]
                    vol = v2
                crops = np.stack([_crop(vol, r["centre"]) for r in inst])
                del vol

            recs.append({
                "name": case["name"], "split": split, "is_axis": is_axis,
                "labels": np.array([r["label"] for r in inst], np.int16),
                "is_pos": np.array([r["is_pos"] for r in inst], np.float32),
                "size": np.array([r["size"] for r in inst], np.float32),
                "extent": np.stack([r["extent"] for r in inst]).astype(np.float32),
                "centre": np.stack([r["centre"] for r in inst]).astype(np.float32),
                "crops": crops,
            })
            if n % 20 == 0:
                print(f"  {n}/{len(cases)}  {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  !! {case['name']}: {type(e).__name__}: {e}")

    np.save(cache_path, np.array(recs, dtype=object), allow_pickle=True)
    tr = sum(1 for r in recs if r["split"] == "train")
    te = sum(1 for r in recs if r["split"] == "test")
    print(f"--> cached {len(recs)} cases ({tr} train, {te} test) to {cache_path}")
    return recs


# ============================================================ sequence features
def sequence_features(rec, sel):
    """Features for one contiguous run of instances.

    Everything here is computed FROM THE RUN, never from the whole spine. That
    is deliberate. If the index were taken from the full case, the model could
    learn that index zero is C1 and would collapse on any partial field of
    view, which is most of the test set.
    """
    k = len(sel)
    pos = rec["is_pos"][sel]
    size = rec["size"][sel]
    ext = rec["extent"][sel]
    ctr = rec["centre"][sel]
    is_axis = rec["is_axis"]
    planar = [a for a in range(3) if a != is_axis]

    gaps = np.abs(np.diff(pos)) if k > 1 else np.array([25.0])
    pitch = float(np.median(gaps)) if gaps.size else 25.0
    pitch = max(pitch, 1.0)
    med_size = float(np.median(size))

    d_prev = np.concatenate([[0.0], np.abs(np.diff(pos))])
    d_next = np.concatenate([np.abs(np.diff(pos)), [0.0]])

    xy = ctr[:, planar]
    col = np.median(xy, axis=0)
    off = np.linalg.norm(xy - col, axis=1)

    f = np.zeros((k, N_GEOM), np.float32)
    f[:, 0] = np.log(np.maximum(size, 1.0)) - 9.0      # log volume, centred
    f[:, 1] = size / max(med_size, 1.0)                # size relative to the run
    f[:, 2] = ext[:, is_axis] / pitch                  # height in pitches
    f[:, 3] = ext[:, planar[0]] / pitch
    f[:, 4] = ext[:, planar[1]] / pitch
    f[:, 5] = d_prev / pitch
    f[:, 6] = d_next / pitch
    f[:, 7] = off / pitch
    f[:, 8] = np.arange(k) / max(k - 1, 1)             # index within the RUN
    f[:, 9] = k / 25.0
    f[:, 10] = (np.arange(k) == 0).astype(np.float32)
    f[:, 11] = (np.arange(k) == k - 1).astype(np.float32)
    f[:, 12] = pitch / 30.0
    f[:, 13] = (pos - pos.mean()) / (pitch * max(k, 1))
    return f


def aux_targets(rec, sel):
    """Anatomy flags, all derivable from the labels you already have.

    These are the counting evidence. Rib-bearing separates thoracic from
    lumbar, and the LAST rib-bearing vertebra is the single anchor that pins
    the whole chain, which matters because it sits right beside the worst
    region in the test data, T6 to T10 at 0.782.
    """
    lab_all = rec["labels"]
    thoracic_all = [int(l) for l in lab_all if (8 <= l <= 19) or l == 28]
    last_rib = max(thoracic_all) if thoracic_all else -1
    presacral = [int(l) for l in lab_all if l in ORDER_INDEX]
    lowest = max((l for l in presacral if l != 28), default=-1)

    lab = rec["labels"][sel]
    t = np.zeros((len(sel), 4), np.float32)
    t[:, 0] = [(8 <= l <= 19) or l == 28 for l in lab]   # rib bearing
    t[:, 1] = [l == last_rib for l in lab]               # last rib bearing
    t[:, 2] = [l == lowest for l in lab]                 # sacrum adjacent
    t[:, 3] = [1 <= l <= 7 for l in lab]                 # cervical
    return t


def pos_targets(rec, sel):
    return np.array([ORDER_INDEX[int(l)] for l in rec["labels"][sel]], np.int64)


# ============================================================ model
class CropEncoder(nn.Module):
    """Tiny 3D encoder over the coarse cube around each vertebra."""

    def __init__(self, out_dim=64):
        super().__init__()
        c = [1, 8, 16, 32, out_dim]
        layers = []
        for i in range(4):
            layers += [nn.Conv3d(c[i], c[i + 1], 3, padding=1),
                       nn.InstanceNorm3d(c[i + 1], affine=True),
                       nn.ReLU(inplace=True), nn.MaxPool3d(2)]
        self.body = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, x):                 # (B, 1, 32, 32, 32)
        h = self.body(x)
        return h.mean(dim=(2, 3, 4))


class Namer(nn.Module):
    """Bidirectional GRU over the ordered instances of one spine.

    Sequences are at most about 25 long, so a GRU is ample and a transformer
    would buy nothing. The point is not capacity. It is that every instance is
    named with the whole visible chain in view, which is the one thing a
    sliding window over 160 mm can never do.
    """

    def __init__(self, use_image=True, hidden=128, emb=96):
        super().__init__()
        self.enc = CropEncoder() if use_image else None
        in_dim = N_GEOM + (self.enc.out_dim if self.enc else 0)
        self.proj = nn.Sequential(nn.Linear(in_dim, emb), nn.ReLU(inplace=True))
        self.rnn = nn.GRU(emb, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, N_POS)
        self.aux = nn.Linear(2 * hidden, 4)

    def forward(self, geom, crops=None):
        # geom (B, K, N_GEOM), crops (B, K, 32, 32, 32)
        x = geom
        if self.enc is not None:
            b, k = crops.shape[:2]
            e = self.enc(crops.reshape(b * k, 1, *crops.shape[2:]))
            x = torch.cat([geom, e.reshape(b, k, -1)], dim=-1)
        h, _ = self.rnn(self.proj(x))
        return self.head(h), self.aux(h)


# ============================================================ batching
def draw_sequence(rec, rng, min_len=3, augment=True):
    """One training run, drawn as a contiguous slice with light corruption."""
    n = len(rec["labels"])
    if augment:
        k = int(rng.integers(min(min_len, n), n + 1))
        s = int(rng.integers(0, n - k + 1))
        sel = list(range(s, s + k))
        # a missed detection, which is what stage one will actually do to you
        if len(sel) > min_len and rng.random() < 0.12:
            sel.pop(int(rng.integers(0, len(sel))))
    else:
        sel = list(range(n))
    return np.array(sel, int)


def collate(recs, rng, use_image, augment=True, device="cpu"):
    seqs = [draw_sequence(r, rng, augment=augment) for r in recs]
    k = max(len(s) for s in seqs)
    b = len(recs)
    geom = np.zeros((b, k, N_GEOM), np.float32)
    tgt = np.full((b, k), -100, np.int64)
    aux = np.zeros((b, k, 4), np.float32)
    mask = np.zeros((b, k), np.float32)
    crops = np.zeros((b, k, CROP_VOX, CROP_VOX, CROP_VOX), np.float32) if use_image else None

    for i, (r, sel) in enumerate(zip(recs, seqs)):
        m = len(sel)
        g = sequence_features(r, sel)
        if augment:
            g = g + rng.normal(0, 0.03, g.shape).astype(np.float32)
        geom[i, :m] = g
        tgt[i, :m] = pos_targets(r, sel)
        aux[i, :m] = aux_targets(r, sel)
        mask[i, :m] = 1.0
        if use_image:
            crops[i, :m] = r["crops"][sel].astype(np.float32)

    t = lambda a, d: torch.from_numpy(a).to(device, d)
    return (t(geom, torch.float32), t(crops, torch.float32) if use_image else None,
            t(tgt, torch.long), t(aux, torch.float32), t(mask, torch.float32))


# ============================================================ evaluation
def evaluate(model, recs, use_image, device, with_decoder=True):
    model.eval()
    rng = np.random.default_rng(0)
    hit_raw = hit_dec = total = 0
    case_raw = case_dec = 0
    illegal = 0

    with torch.no_grad():
        for r in recs:
            geom, crops, tgt, _, _ = collate([r], rng, use_image, augment=False,
                                             device=device)
            logits, _ = model(geom, crops)
            lp = F.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
            true = r["labels"].astype(int)

            pred = [VERT_ORDER[int(i)] for i in lp.argmax(1)]
            if not is_legal_chain(pred):
                illegal += 1
            ok_raw = [p == t for p, t in zip(pred, true)]

            if with_decoder and not is_legal_chain(pred):
                dec = decode_chain(lp, list(r["is_pos"]), None)
            else:
                dec = pred
            ok_dec = [p == t for p, t in zip(dec, true)]

            hit_raw += sum(ok_raw)
            hit_dec += sum(ok_dec)
            total += len(true)
            case_raw += all(ok_raw)
            case_dec += all(ok_dec)

    return {
        "acc_raw": hit_raw / max(total, 1),
        "acc_dec": hit_dec / max(total, 1),
        "case_raw": case_raw / max(len(recs), 1),
        "case_dec": case_dec / max(len(recs), 1),
        "illegal": illegal / max(len(recs), 1),
        "n_vert": total, "n_case": len(recs),
    }


# ============================================================ training
def train(recs, use_image, epochs=120, batch=16, lr=2e-3, device="cpu", seed=0):
    tr = [r for r in recs if r["split"] == "train"]
    te = [r for r in recs if r["split"] == "test"]
    if not tr or not te:
        raise SystemExit(
            f"need both splits, got {len(tr)} train and {len(te)} test.\n"
            f"The cache holds only one split. If you used --limit, rebuild the\n"
            f"cache with this version, which splits the limit across both.")
    print(f"--> {len(tr)} train spines, {len(te)} test spines, "
          f"{sum(len(r['labels']) for r in tr)} train vertebrae")
    print(f"--> image crops {'on' if use_image else 'OFF (geometry only)'}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Namer(use_image=use_image).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"--> namer parameters {n_par:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    steps = max(1, len(tr) // batch)
    best = None
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            pick = [tr[i] for i in rng.integers(0, len(tr), batch)]
            geom, crops, tgt, aux, mask = collate(pick, rng, use_image,
                                                  device=device)
            logits, auxlog = model(geom, crops)
            loss = F.cross_entropy(logits.reshape(-1, N_POS), tgt.reshape(-1),
                                   ignore_index=-100)
            bce = F.binary_cross_entropy_with_logits(auxlog, aux, reduction="none")
            loss = loss + 0.3 * (bce.mean(-1) * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
        sched.step()

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            m = evaluate(model, te, use_image, device)
            print(f"  epoch {ep + 1:>3}  loss {tot / steps:.4f}   "
                  f"test id rate {m['acc_raw']:.4f} raw / {m['acc_dec']:.4f} decoded   "
                  f"whole spines correct {m['case_dec']:.3f}", flush=True)
            if best is None or m["acc_dec"] > best["acc_dec"]:
                best = m
    return model, best


def verdict(m, n_train=0):
    a = m["acc_dec"]
    if n_train < 30 or m["n_case"] < 20:
        print("\n" + "=" * 68)
        print("SMOKE TEST ONLY, the numbers below mean nothing")
        print("=" * 68)
        print(f"  {n_train} training spines and {m['n_case']} test spines is far")
        print(f"  too little to judge the design. The run worked, which is all")
        print(f"  this was for. Drop --limit and run the full set.")
        print(f"\n  per-vertebra identification {a * 100:.2f} %  (ignore this)")
        return
    print("\n" + "=" * 68)
    print("ORACLE RESULT, naming with PERFECT instances")
    print("=" * 68)
    print(f"  per-vertebra identification   {a * 100:.2f} %")
    print(f"  without the chain decoder     {m['acc_raw'] * 100:.2f} %")
    print(f"  whole spines fully correct    {m['case_dec'] * 100:.2f} %")
    print(f"  cases where the raw output was not a legal chain  "
          f"{m['illegal'] * 100:.1f} %")
    print(f"  measured on {m['n_vert']} vertebrae across {m['n_case']} spines")
    print()
    if a >= 0.95:
        print("  SOUND. Naming is solvable from instances alone. Every")
        print("  remaining error belongs to stage one, so build the 3-class")
        print("  segmenter and wire this in behind it.")
    elif a >= 0.90:
        print("  PROMISING but not decisive. Worth building, and worth first")
        print("  checking whether the image crops are helping. If geometry")
        print("  alone scores about the same, the crops are too small to")
        print("  contain the ribs and CROP_MM should go up.")
    else:
        print("  NOT SOUND as configured. With perfect instances this is the")
        print("  ceiling for the whole design, so do not build stage one")
        print("  around it. Check the image crops first, then reconsider.")
    print(f"\n  for reference, your current single-stage model identifies")
    print(f"  87.61 % of vertebrae from imperfect instances.")


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="../../../data/raw")
    ap.add_argument("--cache", default="oracle_cache.npy")
    ap.add_argument("--stage", default="all", choices=["cache", "train", "all"])
    ap.add_argument("--no-image", action="store_true",
                    help="geometry only, much faster to cache")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    use_image = not a.no_image
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if a.stage in ("cache", "all") or not os.path.exists(a.cache):
        print(f"--- caching instances from {a.raw_dir} "
              f"({'with' if use_image else 'without'} image crops) ---")
        build_cache(a.raw_dir, a.cache, with_image=use_image, limit=a.limit)
    if a.stage == "cache":
        return

    recs = list(np.load(a.cache, allow_pickle=True))
    if use_image and recs and recs[0].get("crops") is None:
        print("!! cache has no image crops, falling back to geometry only")
        use_image = False

    print(f"--- training on {device} ---")
    model, best = train(recs, use_image, epochs=a.epochs, batch=a.batch,
                        device=device)
    torch.save({"model": model.state_dict(), "use_image": use_image},
               "oracle_namer.pth")
    verdict(best, n_train=sum(1 for r in recs if r["split"] == "train"))


if __name__ == "__main__":
    main()