"""End-to-end smoke test for the Experiments/Multi folder.

Builds a tiny synthetic VerSe case on disk, runs the real inference script over
it with a randomly initialised network, and checks that nothing throws and the
report files appear. Then runs a controlled experiment where the prediction is
a known interior drift, and checks that chain decoding actually recovers the
identification rate rather than merely not crashing.

    python test_pipeline.py

Needs no GPU, no data and no checkpoint. Takes about a minute.
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import nibabel as nib

ROOT = tempfile.mkdtemp(prefix="spine_test_")
VAL = os.path.join(ROOT, "02_validation")
OUT = os.path.join(ROOT, "preds")
CKPT = os.path.join(ROOT, "fake.pth")

N_VERT = 6
V_H, V_GAP = 22, 8
FIRST = 14               # T7


def build_case(name="sub-test01_dir-ax"):
    d = os.path.join(VAL, "test01")
    os.makedirs(d, exist_ok=True)
    depth = N_VERT * (V_H + V_GAP) + V_GAP
    ct = np.full((40, 40, depth), -900.0, np.float32)
    msk = np.zeros((40, 40, depth), np.uint8)
    for i in range(N_VERT):
        hi = depth - V_GAP - i * (V_H + V_GAP)
        lo = hi - V_H
        ct[12:28, 12:28, lo:hi] = 600.0 + 30 * i
        msk[12:28, 12:28, lo:hi] = FIRST + i
    # RAS, 1 mm, so axis 2 increases toward the head
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(ct, aff), os.path.join(d, f"{name}_ct.nii.gz"))
    nib.save(nib.Nifti1Image(msk, aff),
             os.path.join(d, f"{name}_seg-vert_msk.nii.gz"))
    return msk, aff


def make_checkpoint(path):
    import torch
    from multi_model import SpineResUNet
    m = SpineResUNet(base_filters=4, out_channels=29)
    torch.save({"model": m.state_dict(), "epoch": 0, "best_val_loss": 1.0,
                "base_filters": 4, "num_classes": 29}, path)


# ---------------------------------------------------------------- test 1
def test_inference_runs():
    os.environ["VAL_DIR"] = VAL
    os.environ["OUT_DIR"] = OUT
    os.environ["MODEL_PATH"] = CKPT
    os.environ["SAVE_PLOTS"] = "0"
    os.environ["CHAIN_DECODE"] = "1"
    os.environ["SIZE_PRIOR"] = os.path.join(ROOT, "no_such_prior.json")

    import multi_visualizations as mv
    mv.main()

    need = ["verse_metrics.csv", "verse_metrics_raw.csv",
            "verse_metrics_chain.csv", "verse_metrics_per_label.csv",
            "chain_log.csv", "summary.json"]
    missing = [f for f in need if not os.path.exists(os.path.join(OUT, f))]
    assert not missing, f"reports not written: {missing}"
    assert os.listdir(os.path.join(OUT, "masks")), "no mask written"
    print("[1] inference script runs end to end and writes every report  OK")


# ---------------------------------------------------------------- test 2
def test_chain_recovers_drift(gt, aff):
    """A controlled interior drift, scored with the official metrics."""
    import verse_data_utilities as dutils
    import verse_metrics as eutils
    from chain_decode import chain_decode

    labels = [FIRST + i for i in range(N_VERT)]
    bad = gt.astype(np.int32).copy()
    # instances 2, 3 and 4 shifted up by one, so instance 2 repeats instance
    # 1's name and the run rejoins the truth at instance 5
    for i in (2, 3, 4):
        bad[gt == labels[i]] = labels[i] - 1

    probs = np.full((29,) + gt.shape, 0.2 / 28, np.float32)
    for c in np.unique(bad):
        probs[int(c)][bad == c] = 0.8
    probs[0][bad == 0] = 0.8

    fixed, info = chain_decode(bad, probs, ("R", "A", "S"), spacing=1.0)

    gt_nib = nib.Nifti1Image(gt.astype(np.uint8), aff)
    gt_ctd = dutils.prepare_ctd_array(dutils.calc_centroids(gt_nib), 28)

    def score(arr):
        nii = nib.Nifti1Image(arr.astype(np.uint8), aff)
        ctd = dutils.prepare_ctd_array(dutils.calc_centroids(nii), 28)
        return eutils.evaluate_volume(arr.astype(np.int32), gt.astype(np.int32),
                                      gt_ctd, ctd, max_vert_idx=28)

    a, b = score(bad), score(fixed)
    print(f"[2] interior drift   id rate {a['id_rate']:.3f} -> {b['id_rate']:.3f}"
          f"   Dice/vert {a['dice_per_vert']:.4f} -> {b['dice_per_vert']:.4f}"
          f"   spurious {a['n_spurious']} -> {b['n_spurious']}")
    assert b["id_rate"] > a["id_rate"], "chain decoding did not improve id rate"
    assert b["dice_per_vert"] > a["dice_per_vert"], "chain decoding did not improve Dice"
    assert info["labels"] == labels, f"decoded {info['labels']} wanted {labels}"
    print("    chain decoding recovers the correct naming  OK")


# ---------------------------------------------------------------- test 3
def test_deep_supervision():
    import torch
    from multi_model import SpineResUNet
    from losses import DeepSupervisionLoss, CEDiceLoss

    m = SpineResUNet(base_filters=4, out_channels=29, deep_supervision=True)
    x = torch.randn(1, 1, 32, 32, 32)
    t = torch.randint(0, 29, (1, 32, 32, 32))

    m.train()
    out = m(x)
    assert isinstance(out, (tuple, list)) and len(out) == 3, "no auxiliary heads"
    loss, ce, dice = DeepSupervisionLoss()(out, t)
    loss.backward()
    assert torch.isfinite(loss), "deep supervision loss is not finite"

    m.eval()
    with torch.no_grad():
        out = m(x)
    assert torch.is_tensor(out), "eval must return a single tensor"
    l2, _, _ = CEDiceLoss()(out, t)
    assert torch.isfinite(l2)
    print("[3] deep supervision trains and stays inert at eval  OK")


# ---------------------------------------------------------------- test 4
def test_dataset_augmentation():
    import torch
    from multi_dataset import SpineDataset, PATCH_SHAPE

    root = os.path.join(ROOT, "processed")
    for sub in ("images", "masks"):
        os.makedirs(os.path.join(root, "train", sub), exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        img = rng.random(PATCH_SHAPE).astype(np.float16)
        msk = np.zeros(PATCH_SHAPE, np.uint8)
        for k in range(5):
            msk[30:60, 30:60, 10 + k * 28: 32 + k * 28] = 14 + k
        np.save(os.path.join(root, "train", "images", f"c{i}_patch0.npy"), img)
        np.save(os.path.join(root, "train", "masks", f"c{i}_patch0.npy"), msk)

    ds = SpineDataset(split="train", root_dir=root, transform=True)
    seen = set()
    for _ in range(6):
        img, msk = ds[0]
        assert img.shape == (1,) + PATCH_SHAPE, img.shape
        assert msk.shape == PATCH_SHAPE
        assert torch.isfinite(img).all()
        assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
        seen.add(float(img.sum()))
    assert len(seen) > 1, "augmentation produced identical samples"

    off = SpineDataset(split="train", root_dir=root, transform=False)
    a, b = off[0], off[0]
    assert float(a[0].sum()) == float(b[0].sum()), "val split is not deterministic"
    print(f"[4] augmentation varies ({len(seen)}/6 distinct) and val is "
          f"deterministic  OK")


if __name__ == "__main__":
    try:
        gt, aff = build_case()
        make_checkpoint(CKPT)
        test_dataset_augmentation()
        test_deep_supervision()
        test_chain_recovers_drift(gt, aff)
        test_inference_runs()
        print("\nALL PIPELINE TESTS PASSED")
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
