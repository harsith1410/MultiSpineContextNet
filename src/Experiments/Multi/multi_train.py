import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from multi_dataset import SpineDataset, PATCH_SHAPE
from multi_model import SpineResUNet
import os
import matplotlib.pyplot as plt
from losses import CEDiceLoss, NUM_CLASSES, foreground_dice, hard_dice_stats
import numpy as np
from tqdm import tqdm

# ---------------- config ----------------
BATCH_SIZE = 4          # micro-batch actually sent to the GPU
ACCUM_STEPS = 1         # raise to 2 and drop BATCH_SIZE to 2 if you hit OOM
LR = 0.001
EPOCHS = 100
BASE_FILTERS = 24       # 16 -> 5.9M params, 20 -> 9.2M, 24 -> 13.3M
USE_AMP = True          # mixed precision, roughly halves activation memory

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

AMP_ON = USE_AMP and DEVICE == "cuda"
AMP_DTYPE = (
    torch.bfloat16
    if AMP_ON and torch.cuda.is_bf16_supported()
    else torch.float16
)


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


def train():
    print(f"--- Starting Training on {DEVICE} ---")
    print(f"Patch {PATCH_SHAPE} | batch {BATCH_SIZE} x accum {ACCUM_STEPS} "
          f"| AMP {'on (' + str(AMP_DTYPE).split('.')[-1] + ')' if AMP_ON else 'off'}")

    train_ds = SpineDataset(split="train", transform=True)
    val_ds = SpineDataset(split="val", transform=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    vis_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    fixed_img, fixed_mask = next(iter(vis_loader))
    fixed_img = fixed_img.to(DEVICE)
    fixed_mask = fixed_mask.to(DEVICE)

    vis_dir = "visualizations/multi_depth4"
    os.makedirs(vis_dir, exist_ok=True)
    print(f"--> Visualizations will be saved to: {vis_dir}/")

    model = SpineResUNet(base_filters=BASE_FILTERS).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"--> Model parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=5)
    criterion = CEDiceLoss(num_classes=NUM_CLASSES, include_bg=False)

    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ON and AMP_DTYPE == torch.float16)

    best_val_loss = float("inf")
    os.makedirs("models", exist_ok=True)
    os.makedirs("checkpoints/depth4", exist_ok=True)

    for epoch in range(EPOCHS):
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

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_ON):
                    preds = model(imgs)

                preds = preds.float()
                loss, loss_ce, loss_dice = criterion(preds, masks)

                epoch_val_loss += loss.item()
                epoch_val_fg += foreground_dice(preds, masks)

                d, present = hard_dice_stats(preds, masks)
                dice_sum += d * present.float()
                dice_cnt += present.float()

            vis_pred = model(fixed_img).float()
            save_visualization(epoch + 1, fixed_img, fixed_mask, vis_pred, vis_dir)

        # per-class hard Dice over the val set, vertebrae only
        per_class = dice_sum[1:] / dice_cnt[1:].clamp(min=1)
        seen = dice_cnt[1:] > 0
        avg_val_dice = per_class[seen].mean().item() if seen.any() else 0.0

        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        avg_val_fg = epoch_val_fg / len(val_loader)

        print(f"Epoch {epoch + 1} Results:")
        print(f"  Train Loss   : {avg_train_loss:.4f}")
        print(f"  Val Loss     : {avg_val_loss:.4f}")
        print(f"  Val FG Dice  : {avg_val_fg:.4f}   <- finding the spine")
        print(f"  Val Mean Dice: {avg_val_dice:.4f}   <- vertebra labels (hard)")
        print("-" * 30)

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_val_loss)
        curr_lr = optimizer.param_groups[0]["lr"]
        if curr_lr < prev_lr:
            print(f"  --> Learning Rate Reduced: {prev_lr} -> {curr_lr}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "models/best_model_depth4.pth")
            print("  --> New Best Model Saved!")
            print("-" * 30)

        torch.save(
            model.state_dict(), f"checkpoints/depth4/model_epoch_{epoch + 1}.pth"
        )


if __name__ == "__main__":
    train()