import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from multi_dataset import SpineDataset, PATCH_SHAPE
from multi_model import SpineResUNet
import os
import re
import random
import shutil
import subprocess
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from losses import (CEDiceLoss, DeepSupervisionLoss, band_class_weights,
                    NUM_CLASSES as _DEFAULT_CLASSES,
                    foreground_dice, hard_dice_stats)
import numpy as np
from tqdm import tqdm

# ---------------- config ----------------
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4))   # micro-batch sent to the GPU
ACCUM_STEPS = 1         # raise to 2 and drop BATCH_SIZE to 2 if you hit OOM
LR = float(os.environ.get("LR", 0.001))
EPOCHS = int(os.environ.get("EPOCHS", 100))
BASE_FILTERS = int(os.environ.get("BASE_FILTERS", 24))
#   16 -> 5.9M params, 20 -> 9.2M, 24 -> 13.3M

# Augmentation is now doing real work, so the loader needs more hands. At
# num_workers=2 the affine transform becomes the bottleneck and the GPU idles.
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 6))

# What the network predicts.
#   TARGETS=labels  29 classes, one per vertebra. Finding and naming at once.
#   TARGETS=band     3 classes, background / vertebra / separation band.
#                    Naming moves to a separate model over instances.
# Build the band targets first with make_band_targets.py.
TARGETS = os.environ.get("TARGETS", "labels")
NUM_CLASSES = int(os.environ.get("NUM_CLASSES",
                                 3 if TARGETS == "band" else _DEFAULT_CLASSES))

# How hard to push the network to predict the band. It is a two or three voxel
# shell, so without this the network scores well by ignoring it, and then
# nothing separates touching vertebrae.
BAND_WEIGHT = float(os.environ.get("BAND_WEIGHT", 4.0))

# Local smoke test. SMOKE=64 trains on 64 patches for 2 epochs with S3 off, so
# you can prove the whole loop works before spending GPU time elsewhere.
SMOKE = int(os.environ.get("SMOKE", 0))

DATASET = os.environ.get("DATASET", "patch")
_DS = SpineDataset
USE_AMP = True          # mixed precision, roughly halves activation memory

# Auxiliary segmentation heads at the 1/2 and 1/4 decoder levels. Costs two
# 1x1 convolutions and gives the middle of the decoder a direct gradient.
DEEP_SUPERVISION = os.environ.get("DEEP_SUPERVISION", "1") not in ("0", "", "false")

# "poly" is nnU-Net's schedule and is the default here. ReduceLROnPlateau with
# patience 5 over a 100-epoch run tends to collapse the rate in the first third
# and then never recover, which is what the old default did.
SCHED = os.environ.get("SCHED", "poly")

# Which number decides the best checkpoint. The old code used validation loss,
# but the thing the final metric actually rests on is whether each vertebra got
# the right NAME: the test data says per-vertebra Dice tracks identification
# almost perfectly and is flat in binary Dice.
# With the band target there are no names to score, so Dice over the vertebra
# and band classes is the selection criterion instead.
SELECT_ON = os.environ.get("SELECT_ON",
                           "dice" if TARGETS == "band" else "naming")

# ---------------- checkpointing ----------------
# RUN_NAME keys both the local folder and the S3 prefix. Change it per
# experiment so runs never overwrite each other.
RUN_NAME = os.environ.get("RUN_NAME", "depth4")

# Local scratch. On the EC2 instance this sits on the ephemeral NVMe and is
# wiped when the instance stops, which is exactly why S3 is the durable copy.
CKPT_LOCAL = os.environ.get("CKPT_LOCAL", f"checkpoints/{RUN_NAME}")

# Durable copy. Set to "" to disable S3 entirely and run purely local.
CKPT_S3 = os.environ.get(
    "CKPT_S3", f"s3://harsith-verse20/checkpoints/{RUN_NAME}"
).rstrip("/")

KEEP_LAST = 2           # how many per-epoch checkpoints to retain
if SMOKE:
    EPOCHS = min(EPOCHS, 2)
    CKPT_S3 = ""
    NUM_WORKERS = min(NUM_WORKERS, 2)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

AMP_ON = USE_AMP and DEVICE == "cuda"
AMP_DTYPE = (
    torch.bfloat16
    if AMP_ON and torch.cuda.is_bf16_supported()
    else torch.float16
)


# ---------------- S3 helpers ----------------
# Uses whichever CLI is on PATH. s5cmd if present because it is much faster,
# otherwise the AWS CLI, which ships with the Deep Learning AMI.
_S5 = shutil.which("s5cmd")
_AWS = shutil.which("aws")


def _s3_enabled():
    return bool(CKPT_S3) and (_S5 or _AWS)


def _run(cmd):
    """Run a command, return (ok, stdout). Never raises."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        return p.returncode == 0, p.stdout
    except Exception as e:  # noqa: BLE001
        print(f"  !! command failed: {' '.join(cmd)} -> {e}")
        return False, ""


def s3_upload(local_path, key):
    if not _s3_enabled():
        return
    dest = f"{CKPT_S3}/{key}"
    cmd = [_S5, "cp", local_path, dest] if _S5 else [_AWS, "s3", "cp", local_path, dest]
    ok, _ = _run(cmd)
    if not ok:
        print(f"  !! S3 upload failed for {key}, continuing with local copy only")


def s3_download(key, local_path):
    if not _s3_enabled():
        return False
    src = f"{CKPT_S3}/{key}"
    cmd = [_S5, "cp", src, local_path] if _S5 else [_AWS, "s3", "cp", src, local_path]
    ok, _ = _run(cmd)
    return ok and os.path.exists(local_path)


def s3_list_epochs():
    """Return sorted epoch numbers present under the S3 prefix."""
    if not _s3_enabled():
        return []
    cmd = [_S5, "ls", f"{CKPT_S3}/"] if _S5 else [_AWS, "s3", "ls", f"{CKPT_S3}/"]
    ok, out = _run(cmd)
    if not ok:
        return []
    return sorted(int(m) for m in re.findall(r"epoch_(\d+)\.pt", out))


def s3_delete(key):
    if not _s3_enabled():
        return
    target = f"{CKPT_S3}/{key}"
    cmd = [_S5, "rm", target] if _S5 else [_AWS, "s3", "rm", target]
    _run(cmd)


# ---------------- checkpoint save / load ----------------
def save_checkpoint(epoch, model, optimizer, scheduler, scaler, best):
    """Atomic local write, then push to S3, then prune old copies."""
    os.makedirs(CKPT_LOCAL, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "best_val_loss": best["loss"],
        "best_score": best["score"],
        "select_on": SELECT_ON,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "config": {
            "batch_size": BATCH_SIZE,
            "accum_steps": ACCUM_STEPS,
            "lr": LR,
            "base_filters": BASE_FILTERS,
            "patch_shape": PATCH_SHAPE,
            "num_classes": NUM_CLASSES,
            "targets": TARGETS,
            "band_weight": BAND_WEIGHT if TARGETS == "band" else None,
            "deep_supervision": DEEP_SUPERVISION,
            "sched": SCHED,
        },
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if DEVICE == "cuda" else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }

    key = f"epoch_{epoch:03d}.pt"
    final = os.path.join(CKPT_LOCAL, key)
    tmp = final + ".tmp"

    # Write to a temp name first. Writing straight to the final name means an
    # interruption mid-write leaves a truncated file that is also the newest
    # checkpoint, and the next resume would load garbage.
    torch.save(ckpt, tmp)
    os.replace(tmp, final)

    s3_upload(final, key)
    _prune(epoch)


def save_best(model, best, epoch):
    os.makedirs("models", exist_ok=True)
    path = f"models/best_model_{RUN_NAME}.pth"
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_val_loss": best["loss"],
            "best_score": best["score"],
            "select_on": SELECT_ON,
            "base_filters": BASE_FILTERS,
            "num_classes": NUM_CLASSES,
            "targets": TARGETS,
            # The inference scripts read the architecture straight off the
            # weights, and the auxiliary heads are inert outside training, so
            # this flag is recorded for provenance only.
            "deep_supervision": DEEP_SUPERVISION,
        },
        tmp,
    )
    os.replace(tmp, path)
    s3_upload(path, "best.pt")


def _prune(current_epoch):
    """Keep only the last KEEP_LAST per-epoch checkpoints, locally and on S3."""
    keep = {current_epoch - i for i in range(KEEP_LAST)}

    if os.path.isdir(CKPT_LOCAL):
        for name in os.listdir(CKPT_LOCAL):
            m = re.fullmatch(r"epoch_(\d+)\.pt", name)
            if m and int(m.group(1)) not in keep:
                try:
                    os.remove(os.path.join(CKPT_LOCAL, name))
                except OSError:
                    pass

    for e in s3_list_epochs():
        if e not in keep:
            s3_delete(f"epoch_{e:03d}.pt")


def load_latest(model, optimizer, scheduler, scaler):
    """Find the newest checkpoint, local or S3, and restore everything.

    Returns (start_epoch, best) where best is {"loss": float, "score": float}.
    No arguments, no flags: a fresh instance running this script must resume by
    itself, otherwise unattended and spot running does not work.
    """
    fresh = {"loss": float("inf"), "score": -1.0}

    local_epochs = []
    if os.path.isdir(CKPT_LOCAL):
        local_epochs = sorted(
            int(m.group(1))
            for m in (
                re.fullmatch(r"epoch_(\d+)\.pt", n) for n in os.listdir(CKPT_LOCAL)
            )
            if m
        )
    remote_epochs = s3_list_epochs()

    if not local_epochs and not remote_epochs:
        print("--> No checkpoint found. Starting from scratch.")
        return 0, fresh

    latest = max(local_epochs + remote_epochs)
    key = f"epoch_{latest:03d}.pt"
    path = os.path.join(CKPT_LOCAL, key)

    if latest not in local_epochs:
        os.makedirs(CKPT_LOCAL, exist_ok=True)
        print(f"--> Fetching {key} from S3...")
        if not s3_download(key, path):
            print("  !! download failed, starting from scratch")
            return 0, fresh

    # weights_only=False is required because the checkpoint holds RNG states
    # and a config dict, not just tensors. Safe here since we wrote it.
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])

    # A run started under ReduceLROnPlateau cannot restore into a poly
    # schedule, and vice versa. That is not a reason to throw the weights away.
    try:
        scheduler.load_state_dict(ckpt["scheduler"])
    except Exception as e:  # noqa: BLE001
        print(f"  !! scheduler state not restored ({e}). The checkpoint was "
              f"written under a different schedule; the new one picks up from "
              f"the resumed epoch.")

    rng = ckpt.get("rng") or {}
    try:
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and DEVICE == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("python") is not None:
            random.setstate(rng["python"])
    except Exception as e:  # noqa: BLE001
        print(f"  !! could not restore RNG state ({e}), continuing anyway")

    start_epoch = ckpt["epoch"] + 1
    best = {"loss": ckpt.get("best_val_loss", float("inf")),
            "score": ckpt.get("best_score", -1.0)}
    if ckpt.get("select_on") != SELECT_ON:
        print(f"  !! checkpoint selected on '{ckpt.get('select_on')}', this run "
              f"selects on '{SELECT_ON}'. Resetting the best score so the new "
              f"criterion is not fighting an old record.")
        best["score"] = -1.0
    print(f"--> Resumed from {key}. Continuing at epoch {start_epoch + 1}, "
          f"best loss {best['loss']:.4f}, best score {best['score']:.4f}")
    return start_epoch, best


@torch.no_grad()
def naming_accuracy(logits, target):
    """Per-vertebra naming accuracy. Returns (hits, total).

    For every label present in the ground truth, take the majority prediction
    over that vertebra's voxels and check it matches. This is the quantity the
    final metric rests on, and it is NOT the same as Dice: a correctly named
    vertebra with a mediocre outline still scores, while a beautifully
    segmented vertebra with the wrong name scores zero on the test set.
    """
    pred = logits.argmax(dim=1)
    hits = total = 0
    for b in range(target.shape[0]):
        t, p = target[b], pred[b]
        for lab in torch.unique(t):
            lab = int(lab)
            if lab == 0:
                continue
            vals, counts = torch.unique(p[t == lab], return_counts=True)
            hits += int(int(vals[counts.argmax()]) == lab)
            total += 1
    return hits, total


def save_visualization(epoch, img_tensor, mask_tensor, pred_tensor, save_dir):

    # Sagittal slice: fix the left-right axis so the vertebrae appear stacked
    # head to foot and the numbering is actually readable.
    # Count labelled voxels, do not sum label values, otherwise the choice is
    # biased toward slices containing high-numbered vertebrae.

    mid = (mask_tensor[0] > 0).sum(dim=(1, 2)).argmax().item()

    img_slice = np.rot90(img_tensor[0, 0, mid].cpu().float().numpy())
    mask_slice = np.rot90(mask_tensor[0, mid].cpu().numpy())
    pred_slice = np.rot90(
        pred_tensor[0].argmax(dim=0)[mid].detach().cpu().numpy()
    )

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].imshow(img_slice, cmap="gray")
    ax[0].set_title(f"Input (Epoch {epoch}, slice {mid})")

    for a, data, title in (
        (ax[1], mask_slice, "Ground Truth"),
        (ax[2], pred_slice, "Prediction"),
    ):
        a.imshow(img_slice, cmap="gray")
        a.imshow(
            np.ma.masked_where(data == 0, data),
            cmap="nipy_spectral",
            vmin=0,
            vmax=NUM_CLASSES - 1,
            alpha=0.6,
        )
        a.set_title(title)

    for a in ax:
        a.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch:03d}.png"))
    plt.close(fig)


def build_scheduler(optimizer):
    if SCHED == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=5)
    # nnU-Net's poly decay. Smooth, monotone and reproducible, so two runs with
    # the same seed see the same rate at the same step.
    return optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: (1.0 - min(e, EPOCHS - 1) / EPOCHS) ** 0.9)


def train():
    print(f"--- Starting Training on {DEVICE} ---")
    print(f"Patch {PATCH_SHAPE} | batch {BATCH_SIZE} x accum {ACCUM_STEPS} "
          f"| AMP {'on (' + str(AMP_DTYPE).split('.')[-1] + ')' if AMP_ON else 'off'}")
    print(f"Run '{RUN_NAME}' | local ckpt {CKPT_LOCAL} | "
          f"S3 {CKPT_S3 if _s3_enabled() else 'disabled'}")
    print(f"Deep supervision {DEEP_SUPERVISION} | schedule {SCHED} | "
          f"selecting best on '{SELECT_ON}'")

    train_ds = _DS(split="train", transform=True)
    val_ds = _DS(split="val", transform=False)
    if SMOKE:
        from torch.utils.data import Subset
        train_ds = Subset(train_ds, range(min(SMOKE, len(train_ds))))
        val_ds = Subset(val_ds, range(min(max(SMOKE // 4, BATCH_SIZE),
                                          len(val_ds))))
        print(f"!! SMOKE TEST: {len(train_ds)} train / {len(val_ds)} val "
              f"patches, {EPOCHS} epochs, S3 off. Nothing here is a result.")
    print(f"--> dataset '{DATASET}' targets '{TARGETS}' | {NUM_CLASSES} classes "
          f"| {len(train_ds)} train samples, {len(val_ds)} val samples")

    loader_kw = dict(num_workers=NUM_WORKERS,
                     persistent_workers=NUM_WORKERS > 0,
                     pin_memory=DEVICE == "cuda")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            **loader_kw)

    vis_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    fixed_img, fixed_mask = next(iter(vis_loader))
    fixed_img = fixed_img.to(DEVICE)
    fixed_mask = fixed_mask.to(DEVICE)

    vis_dir = f"visualizations/multi_{RUN_NAME}"
    os.makedirs(vis_dir, exist_ok=True)
    print(f"--> Visualizations will be saved to: {vis_dir}/")

    # out_channels was previously left at its default of 29. With a 3-class
    # target that silently trains 26 heads that can never fire.
    model = SpineResUNet(out_channels=NUM_CLASSES, base_filters=BASE_FILTERS,
                         deep_supervision=DEEP_SUPERVISION).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"--> Model parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = build_scheduler(optimizer)
    cw = band_class_weights(NUM_CLASSES, BAND_WEIGHT, DEVICE) \
        if TARGETS == "band" else None
    if cw is not None:
        print(f"--> class weights {cw.tolist()} (band weighted {BAND_WEIGHT})")
    criterion = (DeepSupervisionLoss(num_classes=NUM_CLASSES, include_bg=False,
                                     class_weights=cw)
                 if DEEP_SUPERVISION
                 else CEDiceLoss(num_classes=NUM_CLASSES, include_bg=False,
                                 class_weights=cw))

    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ON and AMP_DTYPE == torch.float16)

    # ---- resume if a checkpoint exists, otherwise start fresh ----
    start_epoch, best = load_latest(model, optimizer, scheduler, scaler)
    os.makedirs("models", exist_ok=True)
    os.makedirs(CKPT_LOCAL, exist_ok=True)

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_train_loss = 0

        loop = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]", leave=True
        )

        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, masks) in enumerate(loop):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_ON):
                preds = model(imgs)
                loss, loss_ce, loss_dice = criterion(preds, masks)

            scaler.scale(loss / ACCUM_STEPS).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            epoch_train_loss += loss.item()
            loop.set_postfix(loss=loss.item(), ce=loss_ce.item(), dice=loss_dice.item())

        model.eval()
        epoch_val_loss = 0
        epoch_val_fg = 0
        dice_sum = torch.zeros(NUM_CLASSES, device=DEVICE)
        dice_cnt = torch.zeros(NUM_CLASSES, device=DEVICE)
        name_hit = name_tot = 0

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_ON):
                    preds = model(imgs)

                # In eval the model returns a single tensor even with deep
                # supervision on, so validation is directly comparable with
                # runs made before the auxiliary heads existed.
                if isinstance(preds, (tuple, list)):
                    preds = preds[0]
                preds = preds.float()
                loss, loss_ce, loss_dice = criterion(preds, masks)

                epoch_val_loss += loss.item()
                epoch_val_fg += foreground_dice(preds, masks, NUM_CLASSES)

                d, present = hard_dice_stats(preds, masks, NUM_CLASSES)
                dice_sum += d * present.float()
                dice_cnt += present.float()

                if TARGETS != "band":
                    h, t = naming_accuracy(preds, masks)
                    name_hit += h
                    name_tot += t

            vis_pred = model(fixed_img)
            if isinstance(vis_pred, (tuple, list)):
                vis_pred = vis_pred[0]
            save_visualization(epoch + 1, fixed_img, fixed_mask,
                               vis_pred.float(), vis_dir)

        # per-class hard Dice over the val set, vertebrae only
        per_class = dice_sum[1:] / dice_cnt[1:].clamp(min=1)
        seen = dice_cnt[1:] > 0
        avg_val_dice = per_class[seen].mean().item() if seen.any() else 0.0

        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        avg_val_fg = epoch_val_fg / len(val_loader)
        naming = name_hit / max(name_tot, 1)

        print(f"Epoch {epoch + 1} Results:")
        print(f"  Train Loss   : {avg_train_loss:.4f}")
        print(f"  Val Loss     : {avg_val_loss:.4f}")
        print(f"  Val FG Dice  : {avg_val_fg:.4f}   <- finding the spine")
        if TARGETS == "band":
            pc = [f"{v:.4f}" for v in per_class[seen].tolist()]
            print(f"  Val Mean Dice: {avg_val_dice:.4f}   <- vertebra and band")
            print(f"  per class    : {pc}   <- the second one is the band")
            print(f"                 a band Dice near zero means the network is")
            print(f"                 ignoring it. Raise BAND_WEIGHT.")
        else:
            print(f"  Val Mean Dice: {avg_val_dice:.4f}   <- vertebra labels (hard)")
            print(f"  Val Naming   : {name_hit}/{name_tot} = "
                  f"{100 * naming:.2f}%   <- THE number")
        print("-" * 30)

        prev_lr = optimizer.param_groups[0]["lr"]
        if SCHED == "plateau":
            scheduler.step(avg_val_loss)
        else:
            scheduler.step()
        curr_lr = optimizer.param_groups[0]["lr"]
        if curr_lr < prev_lr:
            print(f"  --> Learning Rate: {prev_lr:.6g} -> {curr_lr:.6g}")

        score = {"naming": naming, "dice": avg_val_dice,
                 "loss": -avg_val_loss}[SELECT_ON]
        if avg_val_loss < best["loss"]:
            best["loss"] = avg_val_loss
        if score > best["score"]:
            best["score"] = score
            save_best(model, best, epoch)
            print(f"  --> New Best Model Saved! ({SELECT_ON} = {score:.4f})")
            print("-" * 30)

        # Full resumable checkpoint. Written last so best above is already
        # updated and gets stored with it.
        save_checkpoint(epoch, model, optimizer, scheduler, scaler, best)

    if SMOKE:
        print("\n!! SMOKE TEST COMPLETE. The loop runs end to end. Clear SMOKE "
              "and run for real.")


if __name__ == "__main__":
    train()