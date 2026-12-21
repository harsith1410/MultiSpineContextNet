import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from multi_dataset import SpineDataset, PATCH_SHAPE
from multi_model import SpineStage1
import os
import re
import random
import shutil
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from losses import Stage1Loss, NUM_CLASSES, foreground_dice, centroid_stats
import numpy as np
from tqdm import tqdm

# ---------------- config ----------------
BATCH_SIZE = 4          # micro-batch actually sent to the GPU
ACCUM_STEPS = 1         # raise to 2 and drop BATCH_SIZE to 2 if you hit OOM
LR = 0.001
EPOCHS = 100
BASE_FILTERS = 16       # 16 -> 5.90M params, 20 -> 9.22M, 24 -> 13.27M
USE_AMP = True

# Weight on the centroid heatmap term. Watch the two components in the progress
# bar: if ctr sits an order of magnitude below ce+dice after a few epochs, raise
# this rather than raising alpha inside centroid_loss.
LAMBDA_CTR = 1.0

# ---------------- checkpointing ----------------
RUN_NAME = os.environ.get("RUN_NAME", "stage1_binary")
CKPT_LOCAL = os.environ.get("CKPT_LOCAL", f"checkpoints/{RUN_NAME}")
CKPT_S3 = os.environ.get(
    "CKPT_S3", f"s3://harsith-verse20/checkpoints/{RUN_NAME}").rstrip("/")
KEEP_LAST = 2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

AMP_ON = USE_AMP and DEVICE == "cuda"
AMP_DTYPE = (torch.bfloat16
             if AMP_ON and torch.cuda.is_bf16_supported()
             else torch.float16)


# ---------------- S3 helpers ----------------
_S5 = shutil.which("s5cmd")
_AWS = shutil.which("aws")


def _s3_enabled():
    return bool(CKPT_S3) and (_S5 or _AWS)


def _run(cmd):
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
def save_checkpoint(epoch, model, optimizer, scheduler, scaler, best_val_loss):
    os.makedirs(CKPT_LOCAL, exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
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
            "lambda_ctr": LAMBDA_CTR,
            "stage": 1,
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
    torch.save(ckpt, tmp)
    os.replace(tmp, final)
    s3_upload(final, key)
    _prune(epoch)


def save_best(model, best_val_loss, epoch):
    os.makedirs("models", exist_ok=True)
    path = f"models/best_model_{RUN_NAME}.pth"
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "base_filters": BASE_FILTERS,
        "num_classes": NUM_CLASSES,
        "stage": 1,
    }, tmp)
    os.replace(tmp, path)
    s3_upload(path, "best.pt")


def _prune(current_epoch):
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
    local_epochs = []
    if os.path.isdir(CKPT_LOCAL):
        local_epochs = sorted(
            int(m.group(1))
            for m in (re.fullmatch(r"epoch_(\d+)\.pt", n)
                      for n in os.listdir(CKPT_LOCAL))
            if m)
    remote_epochs = s3_list_epochs()

    if not local_epochs and not remote_epochs:
        print("--> No checkpoint found. Starting from scratch.")
        return 0, float("inf")

    latest = max(local_epochs + remote_epochs)
    key = f"epoch_{latest:03d}.pt"
    path = os.path.join(CKPT_LOCAL, key)

    if latest not in local_epochs:
        os.makedirs(CKPT_LOCAL, exist_ok=True)
        print(f"--> Fetching {key} from S3...")
        if not s3_download(key, path):
            print("  !! download failed, starting from scratch")
            return 0, float("inf")

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    # Guard against resuming a 29-class run into the 2-class model.
    cfg = ckpt.get("config", {})
    if cfg.get("num_classes", NUM_CLASSES) != NUM_CLASSES:
        raise RuntimeError(
            f"Checkpoint {key} was written with num_classes="
            f"{cfg.get('num_classes')} but this is a {NUM_CLASSES}-class stage-1 "
            f"run. Change RUN_NAME so the old run is not resumed into this one.")

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])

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
    best = ckpt.get("best_val_loss", float("inf"))
    print(f"--> Resumed from {key}. Continuing at epoch {start_epoch + 1}, "
          f"best val loss so far {best:.4f}")
    return start_epoch, best


def save_visualization(epoch, img_t, mask_t, heat_t, seg_t, ctr_t, save_dir):
    """Four panels: input, ground-truth mask, predicted mask, predicted heatmap.

    Slice chosen by counting labelled voxels, not summing label values.
    """
    mid = (mask_t[0] > 0).sum(dim=(1, 2)).argmax().item()

    img = np.rot90(img_t[0, 0, mid].cpu().float().numpy())
    gt = np.rot90(mask_t[0, mid].cpu().numpy())
    pr = np.rot90(seg_t[0].argmax(dim=0)[mid].detach().cpu().numpy())
    hm_gt = np.rot90(heat_t[0, mid].cpu().float().numpy())
    hm_pr = np.rot90(torch.sigmoid(ctr_t[0, 0, mid]).detach().cpu().float().numpy())

    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title(f"Input (epoch {epoch}, slice {mid})")

    for a, data, title in ((ax[1], gt, "GT mask"), (ax[2], pr, "Pred mask")):
        a.imshow(img, cmap="gray")
        a.imshow(np.ma.masked_where(data == 0, data), cmap="autumn",
                 vmin=0, vmax=1, alpha=0.6)
        a.set_title(title)

    ax[3].imshow(img, cmap="gray")
    ax[3].imshow(np.ma.masked_where(hm_pr < 0.05, hm_pr), cmap="jet",
                 vmin=0, vmax=1, alpha=0.7)
    ax[3].contour(hm_gt, levels=[0.5], colors="w", linewidths=0.8)
    ax[3].set_title("Pred centroids (GT contour)")

    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch:03d}.png"))
    plt.close(fig)


def train():
    print(f"--- Stage 1: binary segmentation + centroid heatmap, on {DEVICE} ---")
    print(f"Patch {PATCH_SHAPE} | batch {BATCH_SIZE} x accum {ACCUM_STEPS} "
          f"| AMP {'on (' + str(AMP_DTYPE).split('.')[-1] + ')' if AMP_ON else 'off'}")
    print(f"Run '{RUN_NAME}' | local ckpt {CKPT_LOCAL} | "
          f"S3 {CKPT_S3 if _s3_enabled() else 'disabled'}")

    train_ds = SpineDataset(split="train", transform=True)
    val_ds = SpineDataset(split="val", transform=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=2)

    vis_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    fixed_img, fixed_mask, fixed_heat = next(iter(vis_loader))
    fixed_img = fixed_img.to(DEVICE)
    fixed_mask = fixed_mask.to(DEVICE)
    fixed_heat = fixed_heat.to(DEVICE)

    vis_dir = f"visualizations/{RUN_NAME}"
    os.makedirs(vis_dir, exist_ok=True)
    print(f"--> Visualizations will be saved to: {vis_dir}/")

    model = SpineStage1(base_filters=BASE_FILTERS).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"--> Model parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=5)
    criterion = Stage1Loss(num_classes=NUM_CLASSES, include_bg=False,
                           lambda_ctr=LAMBDA_CTR)

    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ON and AMP_DTYPE == torch.float16)

    start_epoch, best_val_loss = load_latest(model, optimizer, scheduler, scaler)
    os.makedirs("models", exist_ok=True)
    os.makedirs(CKPT_LOCAL, exist_ok=True)

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_train_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]",
                    leave=True)
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, masks, heats) in enumerate(loop):
            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)
            heats = heats.to(DEVICE)

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_ON):
                seg, ctr = model(imgs)
                loss, l_ce, l_dice, l_ctr = criterion(seg, ctr, masks, heats)

            scaler.scale(loss / ACCUM_STEPS).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            epoch_train_loss += loss.item()
            loop.set_postfix(loss=loss.item(), ce=l_ce.item(),
                             dice=l_dice.item(), ctr=l_ctr.item())

        model.eval()
        epoch_val_loss = 0
        epoch_val_fg = 0
        n_gt = n_hit = n_pred = 0
        dist_sum = 0.0

        with torch.no_grad():
            for imgs, masks, heats in val_loader:
                imgs = imgs.to(DEVICE)
                masks = masks.to(DEVICE)
                heats = heats.to(DEVICE)

                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_ON):
                    seg, ctr = model(imgs)

                seg = seg.float()
                ctr = ctr.float()
                loss, l_ce, l_dice, l_ctr = criterion(seg, ctr, masks, heats)

                epoch_val_loss += loss.item()
                epoch_val_fg += foreground_dice(seg, masks)

                g, h, p, d = centroid_stats(ctr, heats)
                n_gt += g
                n_hit += h
                n_pred += p
                dist_sum += d

            vseg, vctr = model(fixed_img)
            save_visualization(epoch + 1, fixed_img, fixed_mask, fixed_heat,
                               vseg.float(), vctr.float(), vis_dir)

        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        avg_val_fg = epoch_val_fg / len(val_loader)
        recall = n_hit / max(n_gt, 1)
        precision = n_hit / max(n_pred, 1)
        mean_d = dist_sum / max(n_hit, 1)

        print(f"Epoch {epoch + 1} Results:")
        print(f"  Train Loss   : {avg_train_loss:.4f}")
        print(f"  Val Loss     : {avg_val_loss:.4f}")
        print(f"  Val FG Dice  : {avg_val_fg:.4f}   <- headline, compare to 0.9262")
        print(f"  Centroid     : recall {recall:.3f}  precision {precision:.3f}  "
              f"mean dist {mean_d:.2f} mm  ({n_hit}/{n_gt} matched, {n_pred} predicted)")
        print("-" * 30)

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_val_loss)
        curr_lr = optimizer.param_groups[0]["lr"]
        if curr_lr < prev_lr:
            print(f"  --> Learning Rate Reduced: {prev_lr} -> {curr_lr}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_best(model, best_val_loss, epoch)
            print("  --> New Best Model Saved!")
            print("-" * 30)

        save_checkpoint(epoch, model, optimizer, scheduler, scaler, best_val_loss)


if __name__ == "__main__":
    train()