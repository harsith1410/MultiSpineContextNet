"""Naming accuracy on TRAIN vs VAL, from a saved checkpoint.

This is the test that separates the two explanations for a stalled naming
number, and they need opposite fixes:

  train ~95%, val ~77%   -> MEMORISING. The model can name the 107 spines it
                            has seen and cannot generalise. Fix with stronger
                            augmentation and weight decay. More epochs hurt.

  train ~80%, val ~77%   -> NOT memorising. The model cannot name spines it
                            HAS seen, so it is capacity or signal limited, not
                            overfitting. Augmentation would make it worse. Fix
                            with more capacity, longer training, or accept that
                            some volumes are genuinely unanswerable.

Both splits are evaluated with transform=False, so this is a like-for-like
comparison and not a comparison of augmented against clean data.

    python check_naming.py models/best_model_coarse_namer_byname.pth
"""

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from coarse_dataset import CoarseSpineDataset
from multi_model import SpineResUNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def naming(logits, target):
    pred = logits.argmax(dim=1)
    hits = total = 0
    per_label = {}
    for b in range(target.shape[0]):
        t, p = target[b], pred[b]
        for lab in torch.unique(t):
            lab = int(lab)
            if lab == 0:
                continue
            vals, counts = torch.unique(p[t == lab], return_counts=True)
            ok = int(int(vals[counts.argmax()]) == lab)
            hits += ok
            total += 1
            h, n = per_label.get(lab, (0, 0))
            per_label[lab] = (h + ok, n + 1)
    return hits, total, per_label


def run(model, split):
    ds = CoarseSpineDataset(split=split, transform=False)
    # batch 1 and no workers: this is a short diagnostic and one volume at a
    # time keeps the peak memory at a single 96x96x160x29 logit tensor
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    hits = total = 0
    per = {}
    exact = 0
    for imgs, masks in dl:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        out = model(imgs)
        if isinstance(out, (tuple, list)):
            out = out[0]
        h, t, pl = naming(out.float(), masks)
        hits += h
        total += t
        # one volume per batch, so this is also the per-volume result
        exact += int(h == t and t > 0)
        for k, (a, b) in pl.items():
            x, y = per.get(k, (0, 0))
            per[k] = (x + a, y + b)
        del out
    return hits, total, per, exact, len(ds)


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else \
        f"models/best_model_{os.environ.get('RUN_NAME', 'coarse_namer')}_byname.pth"
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        ep = sd.get("epoch")
        sd = sd["model"]
    else:
        ep = None
    bf = int(sd["enc1.conv1.weight"].shape[0])
    nc = int(sd["final.weight"].shape[0])
    model = SpineResUNet(in_channels=1, out_channels=nc, base_filters=bf)
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()
    print(f"--> {ckpt_path}  base={bf} classes={nc}"
          f"{f' epoch={ep + 1}' if ep is not None else ''}\n", flush=True)

    res = {}
    for split in ("train", "val"):
        h, t, per, exact, n = run(model, split)
        res[split] = (h, t, per, exact, n)
        print(f"{split:>6}: naming {h}/{t} = {100 * h / max(t, 1):6.2f}%   "
              f"fully correct volumes {exact}/{n} = {100 * exact / max(n, 1):5.1f}%",
              flush=True)

    tr = 100 * res["train"][0] / max(res["train"][1], 1)
    va = 100 * res["val"][0] / max(res["val"][1], 1)
    gap = tr - va
    print(f"\ngap = {gap:.2f} points")
    if gap > 12:
        print("  MEMORISING. Stronger augmentation and weight decay. "
              "More epochs will not help.")
    elif gap < 5:
        print("  NOT memorising. It cannot name spines it has already seen, so "
              "this is capacity or signal limited.\n"
              "  Stronger augmentation would make it WORSE. Consider more "
              "capacity, longer training, or check how many volumes contain "
              "an anchor vertebra at all.")
    else:
        print("  In between. Mild overfitting, but headroom on train too.")

    # where the errors live. cervical and upper thoracic are the usual suspects
    print("\nper-label validation naming accuracy, worst 12:")
    per = res["val"][2]
    rows = sorted(((100 * h / n, lab, n) for lab, (h, n) in per.items()
                   if n >= 3))
    for acc, lab, n in rows[:12]:
        print(f"  label {lab:>2}: {acc:6.2f}%  ({n} volumes)")


if __name__ == "__main__":
    main()
