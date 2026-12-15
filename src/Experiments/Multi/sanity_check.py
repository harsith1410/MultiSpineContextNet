"""Is it the model or the pipeline?

Runs the checkpoint on validation patches straight off disk, the exact same
arrays the training loop saw. No NIfTI loading, no resampling, no sliding
window, no orientation handling. Just model in, Dice out.

  High Dice here, low Dice in multi_visualizations.py
      -> the model is fine, something in the inference pipeline is wrong.

  Low Dice here too
      -> the checkpoint itself is the problem: undertrained, or built against
         different preprocessing than the patches currently on disk.

It also cross-checks the settings the patches were built with against what
preprocess.py declares now, which is the usual way a trained model and its
inference end up disagreeing.
"""

import os
import json
import glob
import numpy as np
import torch
import torch.nn.functional as F

from multi_model import SpineResUNet

RUN_NAME = os.environ.get("RUN_NAME", "depth4")
MODEL_PATH = os.environ.get("MODEL_PATH", f"../../models/best_model_{RUN_NAME}.pth")
DATA_ROOT = os.environ.get("DATA_ROOT", "../../../data/processed2")
SPLIT = os.environ.get("SPLIT", "val")
N_PATCHES = int(os.environ.get("N_PATCHES", "24"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"


def _unwrap(obj):
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"], obj
    return obj, {}


def infer_architecture(sd):
    w = sd["enc1.conv1.weight"]
    base_filters, in_channels = int(w.shape[0]), int(w.shape[1])
    out_channels = int(sd["final.weight"].shape[0])
    attn = None
    if "enc1.attn.conv1.weight" in sd:
        a_in = int(sd["enc1.attn.conv1.weight"].shape[1])
        attn = "ca" if a_in == base_filters else "ca_max"
    elif "enc1.attn.fc.0.weight" in sd:
        attn = "se"
    return dict(in_channels=in_channels, out_channels=out_channels,
                base_filters=base_filters, attn=attn)


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def main():
    print("=" * 62)
    print("Sanity check: model on training-format patches")
    print("=" * 62)

    # ---- what the patches on disk were actually built with ----
    meta_path = os.path.join(DATA_ROOT, "dataset_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        print(f"patches on disk were built with:")
        print(f"   patch_size {tuple(meta.get('patch_size', []))}  "
              f"HU window [{meta.get('min_hu')}, {meta.get('max_hu')}]")
    else:
        print(f"!! no {meta_path}; cannot verify how the patches were built")

    try:
        from preprocess import MIN_HU, MAX_HU, PATCH_SIZE
        print(f"preprocess.py currently declares:")
        print(f"   patch_size {tuple(PATCH_SIZE)}  HU window [{MIN_HU}, {MAX_HU}]")
        if meta:
            if meta.get("min_hu") != MIN_HU or meta.get("max_hu") != MAX_HU:
                print("   !! HU WINDOW MISMATCH. The inference script imports these two")
                print("      constants, so it will normalise differently from the data")
                print("      this model was trained on. Re-run preprocess.py, or put")
                print("      the constants back to what the patches used.")
            if tuple(meta.get("patch_size", ())) != tuple(PATCH_SIZE):
                print("   !! PATCH SIZE MISMATCH between the saved patches and the module.")
    except ImportError:
        print("!! preprocess.py not importable")

    # ---- checkpoint ----
    raw = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    sd, ck = _unwrap(raw)
    arch = infer_architecture(sd)
    print(f"\ncheckpoint {MODEL_PATH}")
    if ck.get("epoch") is not None:
        print(f"   epoch {ck['epoch'] + 1}, best val loss "
              f"{ck.get('best_val_loss', float('nan')):.4f}")
    print(f"   architecture from weights: {arch}")

    model = SpineResUNet(**arch).to(DEVICE)
    model.load_state_dict(sd)
    model.eval()

    # ---- patches ----
    img_paths = sorted(glob.glob(os.path.join(DATA_ROOT, SPLIT, "images", "*.npy")))
    if not img_paths:
        print(f"\n!! no patches under {DATA_ROOT}/{SPLIT}/images")
        return
    img_paths = img_paths[:: max(1, len(img_paths) // N_PATCHES)][:N_PATCHES]
    probe = np.load(img_paths[0], mmap_mode="r")
    print(f"\n{len(img_paths)} patches from {SPLIT}, shape {tuple(probe.shape)}, "
          f"dtype {probe.dtype}")

    fg_list, pv_list, hit_any = [], [], 0
    with torch.no_grad():
        for p in img_paths:
            m = p.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
            if not os.path.exists(m):
                m = p.replace("/images/", "/masks/")
            img = np.load(p).astype(np.float32)
            msk = np.load(m).astype(np.int32)

            x = torch.from_numpy(img)[None, None].to(DEVICE)
            logits = model(x).float()
            pred = logits.argmax(dim=1)[0].cpu().numpy()

            fg_list.append(dice(pred > 0, msk > 0))
            labels = [int(c) for c in np.unique(msk) if c > 0]
            if labels:
                pv_list.append(np.mean([dice(pred == c, msk == c) for c in labels]))
                hit_any += int(any((pred == c).any() for c in labels))

    fg = float(np.mean(fg_list)) if fg_list else float("nan")
    pv = float(np.mean(pv_list)) if pv_list else float("nan")

    print("\n" + "-" * 62)
    print(f"  Foreground Dice on patches : {fg * 100:6.2f} %")
    print(f"  Per-vertebra Dice          : {pv * 100:6.2f} %")
    print(f"  Patches where the right label appeared at all : {hit_any}/{len(pv_list)}")
    print("-" * 62)

    if fg > 0.7:
        print("\n  The model segments its own training-format patches well.")
        print("  So a low score in multi_visualizations.py is a PIPELINE problem:")
        print("  orientation, HU window, patch geometry or the sliding window,")
        print("  not the weights.")
    elif fg > 0.3:
        print("\n  Mediocre even on its own patches. Likely undertrained, or the")
        print("  patches on disk were rebuilt with different settings after this")
        print("  checkpoint was saved. Check the two mismatch warnings above.")
    else:
        print("\n  The model fails on the very data it was trained on. The")
        print("  checkpoint and the patches do not belong together. Most often")
        print("  this is the HU window or the patch size having changed since")
        print("  training. Re-run preprocess.py and retrain, or load the")
        print("  checkpoint that matches the current patches.")


if __name__ == "__main__":
    main()
