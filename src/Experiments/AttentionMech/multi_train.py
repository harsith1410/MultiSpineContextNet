
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from multi_dataset import SpineDataset
from multi_model import SpineResUNet
from losses import CEDiceLoss, NUM_CLASSES, foreground_dice, hard_dice_stats

import os
import time
import logging
import matplotlib.pyplot as plt
import numpy as np


BATCH_SIZE = 2
LR = 0.001
EPOCHS = 100

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if torch.backends.mps.is_available():
    DEVICE = "mps"


def setup_logging():

    log_dir = "../../logs/attn_ca_max"
    os.makedirs(log_dir, exist_ok=True)

    job_id = os.environ.get("SLURM_JOB_ID", "local")
    log_file = os.path.join(log_dir, f"training_{job_id}.txt")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, mode="a"),
            logging.StreamHandler()
        ],
        force=True
    )

    logging.info("=" * 60)
    logging.info("Starting SpineResUNet Training")
    logging.info("Device: %s", DEVICE)
    logging.info("Batch size: %d", BATCH_SIZE)
    logging.info("Learning rate: %f", LR)
    logging.info("Epochs: %d", EPOCHS)
    logging.info("Log file: %s", log_file)
    logging.info("=" * 60)


def save_visualization(epoch, img_tensor, mask_tensor, pred_tensor, save_dir):

    # Sagittal slice: fix the left-right axis so the vertebrae appear stacked.
    # Pick the slice holding the most labelled voxels.

    mid = mask_tensor[0].sum(dim=(1, 2)).argmax().item()

    img_slice = np.rot90(img_tensor[0, 0, mid].cpu().numpy())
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

    setup_logging()

    logging.info("Loading datasets...")

    train_ds = SpineDataset(split="train", transform=True)
    val_ds = SpineDataset(split="val", transform=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    vis_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False
    )

    fixed_img, fixed_mask = next(iter(vis_loader))

    fixed_img = fixed_img.to(DEVICE)
    fixed_mask = fixed_mask.to(DEVICE)

    # Visualization directory
    vis_dir = "../../visualizations/multi_plan_attn_ca_max"
    os.makedirs(vis_dir, exist_ok=True)

    logging.info("Visualizations will be saved to: %s", vis_dir)

    # Model
    model = SpineResUNet(attn="ca_max").to(DEVICE)

    # Optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=LR)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        "min",
        patience=5
    )

    criterion = CEDiceLoss(
        num_classes=NUM_CLASSES,
        include_bg=False
    )

    best_val_loss = float("inf")

    os.makedirs("../../models", exist_ok=True)
    os.makedirs("../../checkpoints/attn_ca_max", exist_ok=True)

    logging.info("Model initialized successfully.")
    logging.info("Training samples: %d", len(train_ds))
    logging.info("Validation samples: %d", len(val_ds))
    logging.info("Training batches per epoch: %d", len(train_loader))
    logging.info("Validation batches per epoch: %d", len(val_loader))

    # Training loop
    for epoch in range(EPOCHS):

        epoch_start = time.time()

        model.train()

        epoch_train_loss = 0

        logging.info("=" * 60)
        logging.info("Epoch %d/%d started", epoch + 1, EPOCHS)

        # ---------------- TRAINING ----------------

        for batch_idx, (imgs, masks) in enumerate(train_loader):

            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)

            preds = model(imgs)

            loss, loss_ce, loss_dice = criterion(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()

            # Log every 10 batches
            if (
                (batch_idx + 1) % 10 == 0
                or (batch_idx + 1) == len(train_loader)
            ):

                logging.info(
                    "Epoch %d | Train Batch %d/%d | "
                    "Loss: %.4f | CE: %.4f | Dice: %.4f",
                    epoch + 1,
                    batch_idx + 1,
                    len(train_loader),
                    loss.item(),
                    loss_ce.item(),
                    loss_dice.item()
                )

        # ---------------- VALIDATION ----------------

        model.eval()

        epoch_val_loss = 0
        epoch_val_fg = 0

        with torch.no_grad():

            for imgs, masks in val_loader:

                imgs = imgs.to(DEVICE)
                masks = masks.to(DEVICE)

                preds = model(imgs)

                loss, loss_ce, loss_dice = criterion(preds, masks)

                epoch_val_loss += loss.item()
                epoch_val_fg += foreground_dice(preds, masks)

            # Generate visualization
            vis_pred = model(fixed_img)

            save_visualization(
                epoch + 1,
                fixed_img,
                fixed_mask,
                vis_pred,
                vis_dir
            )

        # ---------------- EPOCH METRICS ----------------

        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        avg_val_fg = epoch_val_fg / len(val_loader)

        epoch_time = time.time() - epoch_start

        logging.info("-" * 50)
        logging.info("Epoch %d/%d completed", epoch + 1, EPOCHS)
        logging.info("Train Loss       : %.4f", avg_train_loss)
        logging.info("Validation Loss  : %.4f", avg_val_loss)
        logging.info("Foreground Dice  : %.4f", avg_val_fg)
        logging.info(
            "Epoch Duration   : %.2f minutes",
            epoch_time / 60
        )

        # ---------------- LEARNING RATE SCHEDULER ----------------

        prev_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(avg_val_loss)

        curr_lr = optimizer.param_groups[0]["lr"]

        logging.info("Learning Rate    : %.7f", curr_lr)

        if curr_lr < prev_lr:

            logging.info(
                "Learning rate reduced: %.7f -> %.7f",
                prev_lr,
                curr_lr
            )

        # ---------------- SAVE BEST MODEL ----------------

        if avg_val_loss < best_val_loss:

            best_val_loss = avg_val_loss

            torch.save(
                model.state_dict(),
                "../../models/best_model_attn_ca_max.pth"
            )

            logging.info(
                "New best model saved! Validation Loss: %.4f",
                best_val_loss
            )

        # ---------------- SAVE EPOCH CHECKPOINT ----------------

        checkpoint_path = (
            f"../../checkpoints/attn_ca_max/model_epoch_{epoch + 1}.pth"
        )

        torch.save(model.state_dict(), checkpoint_path)

        logging.info("Checkpoint saved: %s", checkpoint_path)

        logging.info(
            "Epoch %d finished in %.2f minutes",
            epoch + 1,
            epoch_time / 60
        )

    # ---------------- TRAINING COMPLETE ----------------

    logging.info("=" * 60)
    logging.info("TRAINING COMPLETED")
    logging.info("Best Validation Loss: %.4f", best_val_loss)
    logging.info("=" * 60)


if __name__ == "__main__":
    train()
