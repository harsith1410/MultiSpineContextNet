import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from multi_dataset import SagittalDataset
from multi_model import SagResUNet
import os
import re
import random
import shutil
import subprocess
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from losses import (CEDiceLoss, DeepSupervisionLoss, NUM_CLASSES,
                        foreground_dice, hard_dice_stats)
import numpy as np
from tqdm import tqdm

# ---------------- config ----------------
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4))
ACCUM_STEPS = int(os.environ.get("ACCUM_STEPS", 1))
LR = float(os.environ.get("LR", 0.001))
EPOCHS = int(os.environ.get("EPOCHS", 60))

# At 4 poolings and cap 256: 16 -> 2.6M params, 24 -> 4.4M, 32 -> 6.8M,
# 48 -> 8.2M. Starting at 32 deliberately: 19,409 slices sound like a lot, but
# adjacent sagittal slices are highly correlated, so the effective sample size
# is nearer 107 spines times a handful of distinct views. Raise it only if
# training loss plateaus well above zero.
BASE_FILTERS = int(os.environ.get("BASE_FILTERS", 32))

# The width cap matters more than BASE_FILTERS, because the deep levels hold
# most of the parameters. Raising it to 512 roughly doubles the model and
# changes the receptive field not at all. 6.8 M is half the 3D model's 13.3 M.
MAX_FILTERS = int(os.environ.get("MAX_FILTERS", 256))

# Four encoder levels and four decoder levels. The reach that pooling depth
# would have bought is bought instead by anisotropic dilation at the
# bottleneck, which keeps a 16 x 44 feature map there instead of 4 x 11.
POOLS = int(os.environ.get("POOLS", 4))

# The affine augmentation resamples five channels of 180k pixels per sample,
# so the loader needs hands or the GPU idles.
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 6))

SAG_MODE = os.environ.get("SAG_MODE", "seg")
CHANNELS = int(os.environ.get("SAG_CHANNELS", 5))

USE_AMP = True
DEEP_SUPERVISION = os.environ.get("DEEP_SUPERVISION", "1") not in ("0", "", "false")
SCHED = os.environ.get("SCHED", "poly")

# Which number decides the best checkpoint. Same reasoning as the 3D run: the
# final metric rests on whether each vertebra got the right NAME, and
# per-vertebra Dice tracks identification almost perfectly while binary Dice is
# flat across it.
SELECT_ON = os.environ.get("SELECT_ON", "naming")   # naming | dice | loss

# Local smoke test. SMOKE=64 trains on 64 slices for 2 epochs with S3 off, so
# you can prove the loop works before spending GPU time.
SMOKE = int(os.environ.get("SMOKE", 0))

# ---------------- checkpointing ----------------
RUN_NAME = os.environ.get("RUN_NAME", "sag2d")
CKPT_LOCAL = os.environ.get("CKPT_LOCAL", f"checkpoints/{RUN_NAME}")
CKPT_S3 = os.environ.get(
    "CKPT_S3", f"s3://harsith-verse20/checkpoints/{RUN_NAME}"
).rstrip("/")
MODEL_DIR = os.environ.get("MODEL_DIR", "models")

KEEP_LAST = 2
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
def save_checkpoint(epoch, model, optimizer, scheduler, scaler, best, cfg):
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
        "config": cfg,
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


def save_best(model, best, epoch, cfg):
    # The 3D script makes ../Multi/models but saves to models/, so the mkdir
    # protects the wrong directory and the save fails if models/ is absent.
    # One directory, used for both.
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"best_model_{RUN_NAME}.pth")
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_val_loss": best["loss"],
            "best_score": best["score"],
            "select_on": SELECT_ON,
            "config": cfg,
            # The inference script reads the architecture off the weights, and
            # the auxiliary heads are inert outside training, so this flag is
            # recorded for provenance only.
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

    Returns (start_epoch, best). No arguments, no flags: a fresh instance
    running this script must resume by itself, otherwise unattended and spot
    running does not work.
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

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])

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
    over that vertebra's pixels and check it matches. This is the quantity the
    final metric rests on, and it is NOT the same as Dice: a correctly named
    vertebra with a mediocre outline still scores, while a beautifully
    segmented vertebra with the wrong name scores zero on the test set.

    On a sagittal slice this counts about 13 vertebrae a sample rather than the
    six a 3D patch offers, so the number is far less noisy per epoch.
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
    """Input, ground truth and prediction for one fixed validation slice.

    The array is (PA, IS). Transposing puts IS on the vertical axis and
    flipping puts superior at the top, so the vertebrae read head to foot the
    way a radiologist expects and the numbering is checkable by eye.
    """
    def view(a):
        return np.flipud(a.T)

    mid = img_tensor.shape[1] // 2          # the labelled centre channel
    img_slice = view(img_tensor[0, mid].cpu().float().numpy())
    mask_slice = view(mask_tensor[0].cpu().numpy())
    pred_slice = view(pred_tensor[0].argmax(dim=0).detach().cpu().numpy())

    h, w = img_slice.shape
    fig, ax = plt.subplots(1, 3, figsize=(3 * max(w / 40, 3), max(h / 40, 4)))

    ax[0].imshow(img_slice, cmap="gray")
    ax[0].set_title(f"Input (epoch {epoch})")

    for a, data, title in (
        (ax[1], mask_slice, "Ground truth"),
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
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch:03d}.png"), dpi=110)
    plt.close(fig)


def build_scheduler(optimizer):
    if SCHED == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=5)
    # nnU-Net's poly decay. Smooth, monotone and reproducible, so two runs with
    # the same seed see the same rate at the same step.
    return optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: (1.0 - min(e, EPOCHS - 1) / EPOCHS) ** 0.9)


def train():
    print(f"--- Sagittal 2D training on {DEVICE} ---")

    train_ds = SagittalDataset("train", mode=SAG_MODE, transform=True,
                               channels=CHANNELS)
    val_ds = SagittalDataset("val", mode=SAG_MODE, transform=False,
                             channels=CHANNELS)
    if SMOKE:
        from torch.utils.data import Subset

        def _spread(ds, n):
            # Evenly spaced, never the first n. The first slices of a volume
            # are the lateral padding ones and carry no labels at all, so a
            # head-of-list subset would validate on empty masks and report
            # naming 0/0 while looking like it ran.
            n = min(n, len(ds))
            return Subset(ds, np.linspace(0, len(ds) - 1, n).astype(int).tolist())

        train_ds = _spread(train_ds, SMOKE)
        val_ds = _spread(val_ds, max(SMOKE // 4, BATCH_SIZE))
        print(f"!! SMOKE TEST: {len(train_ds)} train / {len(val_ds)} val "
              f"slices, {EPOCHS} epochs, S3 off. Nothing here is a result.")

    base = train_ds.dataset if SMOKE else train_ds
    canvas, spacing = base.canvas, base.spacing
    print(f"Canvas {canvas} at {spacing} mm | {CHANNELS} channels | "
          f"batch {BATCH_SIZE} x accum {ACCUM_STEPS} | "
          f"AMP {'on (' + str(AMP_DTYPE).split('.')[-1] + ')' if AMP_ON else 'off'}")
    print(f"Run '{RUN_NAME}' | local ckpt {CKPT_LOCAL} | "
          f"S3 {CKPT_S3 if _s3_enabled() else 'disabled'}")
    print(f"Deep supervision {DEEP_SUPERVISION} | schedule {SCHED} | "
          f"selecting best on '{SELECT_ON}'")
    print(f"--> {len(train_ds):,} train slices, {len(val_ds):,} val slices")

    loader_kw = dict(num_workers=NUM_WORKERS,
                     persistent_workers=NUM_WORKERS > 0,
                     pin_memory=DEVICE == "cuda")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            **loader_kw)

    # Index 0 of a split is the FIRST slice of the first volume, which is one
    # of the lateral padding slices and carries no labels at all. Visualising
    # that would show an empty ground truth in every epoch's PNG, which looks
    # exactly like a model that has learnt nothing. Find a slice with
    # vertebrae in it instead, once, at startup.
    def _pick_vis_index(ds, tries=60):
        """The sampled index whose target holds the most labelled pixels."""
        best_i, best_n = 0, -1
        for i in np.linspace(0, len(ds) - 1, min(tries, len(ds))).astype(int):
            n = int((ds[int(i)][1] > 0).sum())
            if n > best_n:
                best_i, best_n = int(i), n
        return best_i, best_n

    vis_i, vis_px = _pick_vis_index(val_ds)
    fixed_img, fixed_mask = val_ds[vis_i]
    fixed_img = fixed_img.unsqueeze(0).to(DEVICE)
    fixed_mask = fixed_mask.unsqueeze(0).to(DEVICE)
    n_vis_labels = int(len(torch.unique(fixed_mask)) - 1)
    print(f"--> Visualising val slice {vis_i} ({n_vis_labels} vertebrae, "
          f"{vis_px:,} labelled pixels)")

    vis_dir = f"visualizations/{RUN_NAME}"
    os.makedirs(vis_dir, exist_ok=True)
    print(f"--> Visualizations will be saved to: {vis_dir}/")

    model = SagResUNet(in_channels=CHANNELS, out_channels=NUM_CLASSES,
                       base_filters=BASE_FILTERS, max_filters=MAX_FILTERS,
                       pools=POOLS,
                       deep_supervision=DEEP_SUPERVISION).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    from multi_model import receptive_field
    pa_rf, is_rf = receptive_field(pools=POOLS)
    print(f"--> Model parameters: {n_params:,}  channels {model.filters}")
    print(f"    {POOLS} poolings, receptive field {pa_rf} mm PA / {is_rf} mm IS "
          f"(a spine runs to 703 mm, so IS must clear it)")

    cfg = {"batch_size": BATCH_SIZE, "accum_steps": ACCUM_STEPS, "lr": LR,
           "base_filters": BASE_FILTERS, "max_filters": MAX_FILTERS,
           "pools": POOLS,
           "canvas": list(canvas),
           "spacing": list(spacing), "channels": CHANNELS,
           "num_classes": NUM_CLASSES, "mode": SAG_MODE,
           "deep_supervision": DEEP_SUPERVISION, "sched": SCHED}

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = build_scheduler(optimizer)
    criterion = (DeepSupervisionLoss(num_classes=NUM_CLASSES, include_bg=False)
                 if DEEP_SUPERVISION
                 else CEDiceLoss(num_classes=NUM_CLASSES, include_bg=False))

    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ON and AMP_DTYPE == torch.float16)

    start_epoch, best = load_latest(model, optimizer, scheduler, scaler)
    os.makedirs(MODEL_DIR, exist_ok=True)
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
                # supervision on, so validation stays comparable across runs.
                if isinstance(preds, (tuple, list)):
                    preds = preds[0]
                preds = preds.float()
                loss, loss_ce, loss_dice = criterion(preds, masks)

                epoch_val_loss += loss.item()
                epoch_val_fg += foreground_dice(preds, masks)

                d, present = hard_dice_stats(preds, masks)
                dice_sum += d * present.float()
                dice_cnt += present.float()

                h, t = naming_accuracy(preds, masks)
                name_hit += h
                name_tot += t

            vis_pred = model(fixed_img)
            if isinstance(vis_pred, (tuple, list)):
                vis_pred = vis_pred[0]
            save_visualization(epoch + 1, fixed_img, fixed_mask,
                               vis_pred.float(), vis_dir)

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
        print(f"  Val Mean Dice: {avg_val_dice:.4f}   <- vertebra labels (hard)")
        print(f"  Val Naming   : {name_hit}/{name_tot} = "
              f"{100 * naming:.2f}%   <- THE number")
        print(f"                 the 3D oracle plateaued at 93.89% on PERFECT")
        print(f"                 instances; this is on predicted pixels.")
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
            save_best(model, best, epoch, cfg)
            print(f"  --> New Best Model Saved! ({SELECT_ON} = {score:.4f})")
            print("-" * 30)

        save_checkpoint(epoch, model, optimizer, scheduler, scaler, best, cfg)

    if SMOKE:
        print("\n!! SMOKE TEST COMPLETE. The loop runs end to end. Clear SMOKE "
              "and run for real.")


if __name__ == "__main__":
    train()