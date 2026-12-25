"""Also keep the checkpoint with the best NAMING, not just the best val loss.

multi_train.py saves models/best_model_<RUN>.pth whenever validation LOSS
improves, and prunes all but the last KEEP_LAST epoch checkpoints. Once
overfitting starts, loss and naming diverge, so the lowest-loss epoch is not
the best namer. With the pruning, the better namer is then gone for good.

This adds a second file, models/best_model_<RUN>_byname.pth, tracked on
naming accuracy. It does not touch the existing loss-based file or the resume
logic, so it is safe to apply to a run already in progress: kill it, patch,
restart, and load_latest picks up from the last epoch checkpoint.

    python patch_bestname.py
"""

import os
import shutil
import sys

TARGET = sys.argv[1] if len(sys.argv) > 1 else "multi_train.py"

EDITS = [
    # a module-level tracker, persisted through the checkpoint so a resume
    # does not forget the best naming seen so far and overwrite a better file
    ("KEEP_LAST = 2           # how many per-epoch checkpoints to retain",
     "KEEP_LAST = 2           # how many per-epoch checkpoints to retain\n"
     "BEST_NAMING = 0.0       # best val naming accuracy seen, 0 to 1"),

    ("def save_best(model, best_val_loss, epoch):\n"
     "    os.makedirs(\"models\", exist_ok=True)\n"
     "    path = f\"models/best_model_{RUN_NAME}.pth\"",
     "def save_best(model, best_val_loss, epoch, suffix=\"\"):\n"
     "    os.makedirs(\"models\", exist_ok=True)\n"
     "    path = f\"models/best_model_{RUN_NAME}{suffix}.pth\""),

    ("    os.replace(tmp, path)\n"
     "    s3_upload(path, \"best.pt\")",
     "    os.replace(tmp, path)\n"
     "    s3_upload(path, f\"best{suffix}.pt\")"),

    ("        \"epoch\": epoch,\n"
     "        \"best_val_loss\": best_val_loss,",
     "        \"epoch\": epoch,\n"
     "        \"best_val_loss\": best_val_loss,\n"
     "        \"best_naming\": BEST_NAMING,"),

    ("def load_latest(model, optimizer, scheduler, scaler):",
     "def load_latest(model, optimizer, scheduler, scaler):\n"
     "    global BEST_NAMING"),

    ("    start_epoch = ckpt[\"epoch\"] + 1\n"
     "    best = ckpt.get(\"best_val_loss\", float(\"inf\"))",
     "    BEST_NAMING = ckpt.get(\"best_naming\", 0.0)\n"
     "    start_epoch = ckpt[\"epoch\"] + 1\n"
     "    best = ckpt.get(\"best_val_loss\", float(\"inf\"))"),

    ("def train():\n"
     "    print(f\"--- Starting Training on {DEVICE} ---\")",
     "def train():\n"
     "    global BEST_NAMING\n"
     "    print(f\"--- Starting Training on {DEVICE} ---\")"),

    # save on naming improvement, independently of the loss-based save
    ("        print(f\"  Val Naming   : {name_hit}/{name_tot} = \"\n"
     "              f\"{100 * name_hit / max(name_tot, 1):.2f}%   <- THE number\")",
     "        print(f\"  Val Naming   : {name_hit}/{name_tot} = \"\n"
     "              f\"{100 * name_hit / max(name_tot, 1):.2f}%   <- THE number\")\n"
     "\n"
     "        nacc = name_hit / max(name_tot, 1)\n"
     "        if nacc > BEST_NAMING:\n"
     "            BEST_NAMING = nacc\n"
     "            save_best(model, avg_val_loss, epoch, suffix=\"_byname\")\n"
     "            print(f\"  --> New Best NAMING Model Saved \"\n"
     "                  f\"({100 * nacc:.2f}%)  -> best_model_{RUN_NAME}_byname.pth\")"),
]


def main():
    if not os.path.exists(TARGET):
        raise SystemExit(f"{TARGET} not found.")

    src = open(TARGET, encoding="utf-8").read()

    if "BEST_NAMING" in src:
        raise SystemExit(f"{TARGET} already looks patched. Nothing to do.")
    if "naming_accuracy" not in src:
        raise SystemExit(
            f"{TARGET} has no naming_accuracy. Run patch_train.py first.")

    missing = [i for i, (old, _) in enumerate(EDITS, 1) if src.count(old) != 1]
    if missing:
        print("Refusing to patch. These anchors did not match exactly once:")
        for i in missing:
            old = EDITS[i - 1][0]
            print(f"\n  edit {i}: found {src.count(old)} times")
            print("  " + old.replace("\n", "\n  "))
        raise SystemExit(1)

    out = src
    for old, new in EDITS:
        out = out.replace(old, new, 1)

    shutil.copy2(TARGET, TARGET + ".bak2")
    open(TARGET, "w", encoding="utf-8").write(out)
    print(f"--> patched {TARGET}, previous version saved as {TARGET}.bak2")
    print("--> now writes models/best_model_<RUN>_byname.pth alongside the "
          "loss-based one")


if __name__ == "__main__":
    main()
