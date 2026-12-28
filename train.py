"""
Two-Stage Transfer Learning trainer for Real-Time Face Localization (PyTorch ResNet18).
  Stage 1: Frozen ResNet18 backbone -> trains 512 x 4 regression matrix W rapidly.
  Stage 2: Unfreezes layer3 + layer4 + bbox_head with bounding-box Data Augmentation
           and combined SmoothL1 + GIoU loss.

Saves:
  - saved_models/face_resnet18.pt
  - saved_models/metrics.json
  - assets/training_curves.png
  - assets/augmentation_preview.png
  - assets/val_predictions_grid.png
  - assets/samples/ (6 held-out validation images + ground-truth boxes for interactive web testing)
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import (
    FaceLocalizationDataset,
    augment_image_and_bbox,
    compute_iou_batch,
    giou_loss,
)
from src.model import FaceLocalizerResNet18

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
IMG_DIR = DATA_DIR / "images"
ANNOTATIONS_CSV = DATA_DIR / "annotations.csv"
MODELS_DIR = ROOT_DIR / "saved_models"
ASSETS_DIR = ROOT_DIR / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_augmentation_preview(df: pd.DataFrame):
    """Save a visual grid showing 1 original face + 3 bounding-box-aware augmented variants."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    row = df.iloc[min(5, len(df) - 1)]
    orig_img = Image.open(IMG_DIR / row["filename"]).convert("RGB")
    orig_box = np.array([row["x1"], row["y1"], row["x2"], row["y2"]], dtype=np.float32)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")

    titles = ["Original WIDER FACE", "Augmented #1", "Augmented #2", "Augmented #3"]
    for i, ax in enumerate(axes):
        if i == 0:
            im, box = orig_img, orig_box
        else:
            im, box = augment_image_and_bbox(orig_img.copy(), orig_box.copy())
        w, h = im.size
        ax.imshow(im)
        rect = patches.Rectangle(
            (box[0] * w, box[1] * h),
            (box[2] - box[0]) * w,
            (box[3] - box[1]) * h,
            linewidth=2,
            edgecolor="#10b981",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.set_title(titles[i], color="#f4f4f5", fontsize=9.5, pad=6)
        ax.axis("off")

    plt.tight_layout()
    out = ASSETS_DIR / "augmentation_preview.png"
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved augmentation preview -> {out}")


def save_training_curves(history: list):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_iou = [h["val_mean_iou"] for h in history]
    val_r2 = [h["val_r2"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#161922")
        ax.tick_params(colors="#d4d4d8")
        for spine in ax.spines.values():
            spine.set_color("#2e3240")

    axes[0].plot(epochs, train_loss, marker="o", color="#38bdf8", label="Train Loss (L1 + GIoU)")
    axes[0].plot(epochs, val_loss, marker="o", color="#f59e0b", label="Val Loss (L1 + GIoU)")
    axes[0].set_title("ResNet18 Transfer Learning Loss", color="#f4f4f5", fontsize=11)
    axes[0].set_xlabel("Epoch", color="#a1a1aa")
    axes[0].set_ylabel("Combined Loss", color="#a1a1aa")
    axes[0].legend(facecolor="#161922", edgecolor="#2e3240", labelcolor="#f4f4f5")

    axes[1].plot(epochs, val_iou, marker="o", color="#10b981", linewidth=2, label="Val Mean IoU")
    axes[1].plot(epochs, val_r2, marker="s", color="#f59e0b", linewidth=2, label="Val R2 Score")
    axes[1].set_title("Validation IoU and Coordinate R2 Score", color="#f4f4f5", fontsize=11)
    axes[1].set_xlabel("Epoch", color="#a1a1aa")
    axes[1].set_ylabel("Score", color="#a1a1aa")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(facecolor="#161922", edgecolor="#2e3240", labelcolor="#f4f4f5")

    plt.tight_layout()
    out = ASSETS_DIR / "training_curves.png"
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved training curves -> {out}")


def save_val_predictions_grid(val_df: pd.DataFrame, preds: np.ndarray, ious: np.ndarray):
    """Save 6 held-out validation photos (green=ground truth, amber=predicted) + copy samples for web UI."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # Pick 6 diverse validation examples spanning high and moderate IoU
    order = np.argsort(ious)[::-1]
    picks = [order[i] for i in [2, 8, 18, 35, 55, 80] if i < len(order)][:6]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    sample_meta = []

    for ax, idx in zip(axes.flat, picks):
        row = val_df.iloc[idx]
        im = Image.open(IMG_DIR / row["filename"]).convert("RGB")
        w, h = im.size
        gt = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
        pr = [float(v) for v in preds[idx]]
        iou_val = float(ious[idx])

        # Copy sample image into assets/samples/ for interactive browser testing
        dst_name = f"val_sample_{len(sample_meta) + 1}.jpg"
        shutil.copyfile(IMG_DIR / row["filename"], SAMPLES_DIR / dst_name)
        sample_meta.append({
            "id": f"sample_{len(sample_meta) + 1}",
            "label": f"Validation face {len(sample_meta) + 1}",
            "filename": dst_name,
            "url": f"/assets/samples/{dst_name}",
            "ground_truth": [round(v, 4) for v in gt],
            "val_iou": round(iou_val, 4),
        })

        ax.imshow(im)
        gt_rect = patches.Rectangle(
            (gt[0] * w, gt[1] * h),
            (gt[2] - gt[0]) * w,
            (gt[3] - gt[1]) * h,
            linewidth=2.2,
            edgecolor="#10b981",
            facecolor="none",
            label="Ground Truth",
        )
        pr_rect = patches.Rectangle(
            (pr[0] * w, pr[1] * h),
            (pr[2] - pr[0]) * w,
            (pr[3] - pr[1]) * h,
            linewidth=2.2,
            edgecolor="#f59e0b",
            linestyle="--",
            facecolor="none",
            label="ResNet18 Pred",
        )
        ax.add_patch(gt_rect)
        ax.add_patch(pr_rect)
        ax.set_title(f"IoU = {iou_val:.3f} (Green: True | Amber: Pred)", color="#f4f4f5", fontsize=9, pad=5)
        ax.axis("off")

    (SAMPLES_DIR / "samples_meta.json").write_text(json.dumps(sample_meta, indent=2), encoding="utf-8")
    plt.tight_layout()
    out = ASSETS_DIR / "val_predictions_grid.png"
    plt.savefig(out, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved validation prediction grid -> {out}")


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, smooth_l1: nn.Module):
    model.eval()
    loss_sum = 0.0
    n_batches = 0
    all_preds = []
    all_targets = []
    all_ious = []

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            preds = model(imgs)
            loss = smooth_l1(preds, targets) + 0.5 * giou_loss(preds, targets)
            loss_sum += float(loss.item())
            n_batches += 1

            ious = compute_iou_batch(preds, targets)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_ious.append(ious.cpu().numpy())

    preds_np = np.vstack(all_preds)
    targets_np = np.vstack(all_targets)
    ious_np = np.concatenate(all_ious)

    return {
        "val_loss": round(loss_sum / max(1, n_batches), 5),
        "val_smooth_l1": round(float(nn.functional.smooth_l1_loss(torch.from_numpy(preds_np), torch.from_numpy(targets_np)).item()), 5),
        "val_mean_iou": round(float(ious_np.mean()), 4),
        "val_median_iou": round(float(np.median(ious_np)), 4),
        "val_iou_50": round(float((ious_np >= 0.50).mean()), 4),
        "val_iou_75": round(float((ious_np >= 0.75).mean()), 4),
        "val_r2": round(float(r2_score(targets_np, preds_np)), 4),
        "preds": preds_np,
        "ious": ious_np,
    }


def train(stage1_epochs: int = 3, stage2_epochs: int = 5, batch_size: int = 32):
    set_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    print(f"Training PyTorch ResNet18 Face Localizer on device={device} (threads={torch.get_num_threads()})")

    df = pd.read_csv(ANNOTATIONS_CSV)
    train_df, val_df = train_test_split(df, test_size=0.20, random_state=42)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    print(f"Dataset: {len(df)} single-face images | Train: {len(train_df)} | Val: {len(val_df)}")

    save_augmentation_preview(train_df)

    train_ds = FaceLocalizationDataset(train_df, IMG_DIR, augment=True)
    val_ds = FaceLocalizationDataset(val_df, IMG_DIR, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = FaceLocalizerResNet18(pretrained=True, dropout=0.2).to(device)
    smooth_l1 = nn.SmoothL1Loss(beta=0.05)

    total_epochs = stage1_epochs + stage2_epochs
    history = []
    best_iou = -1.0
    best_state = None
    best_eval = None
    t0 = time.time()

    # Stage 1: Freeze backbone, train spatial neck + 784x4 head
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        list(model.spatial_neck.parameters()) + list(model.bbox_head.parameters()),
        lr=3e-3,
        weight_decay=1e-4,
    )

    for epoch in range(1, total_epochs + 1):
        if epoch == stage1_epochs + 1:
            print("\n--- Stage 2: Unfreezing ResNet18 layer3 + layer4 for fine-tuning ---")
            model.unfreeze_top_blocks()
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.layer3.parameters(), "lr": 2e-4},
                    {"params": model.layer4.parameters(), "lr": 4e-4},
                    {"params": model.spatial_neck.parameters(), "lr": 1.2e-3},
                    {"params": model.bbox_head.parameters(), "lr": 1.2e-3},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2_epochs)
        elif epoch == 1:
            scheduler = None

        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = model(imgs)
            loss = smooth_l1(preds, targets) + 0.5 * giou_loss(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        avg_train_loss = round(running_loss / max(1, n_batches), 5)
        ev = evaluate(model, val_loader, device, smooth_l1)
        ep_sec = round(time.time() - ep_t0, 1)
        stage_tag = "Stage 1 (Frozen)" if epoch <= stage1_epochs else "Stage 2 (Fine-Tune)"

        row_hist = {
            "epoch": epoch,
            "stage": stage_tag,
            "train_loss": avg_train_loss,
            "val_loss": ev["val_loss"],
            "val_smooth_l1": ev["val_smooth_l1"],
            "val_mean_iou": ev["val_mean_iou"],
            "val_iou_50": ev["val_iou_50"],
            "val_iou_75": ev["val_iou_75"],
            "val_r2": ev["val_r2"],
            "seconds": ep_sec,
        }
        history.append(row_hist)
        print(
            f"Epoch {epoch:2d}/{total_epochs} [{stage_tag}] ({ep_sec}s) | "
            f"train_loss={avg_train_loss:.4f} | val_loss={ev['val_loss']:.4f} | "
            f"Mean IoU={ev['val_mean_iou']:.4f} | IoU@0.5={ev['val_iou_50']*100:.1f}% | R2={ev['val_r2']:.4f}"
        )

        if ev["val_mean_iou"] > best_iou:
            best_iou = ev["val_mean_iou"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_eval = ev

    # Measure CPU inference speed (FPS) on 20 single-image passes
    model.load_state_dict(best_state)
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(3):
            _ = model(dummy)
        inf_t0 = time.time()
        for _ in range(25):
            _ = model(dummy)
        avg_ms = (time.time() - inf_t0) / 25.0 * 1000.0
        cpu_fps = round(1000.0 / avg_ms, 1)

    ckpt_path = MODELS_DIR / "face_resnet18.pt"
    torch.save({"state_dict": best_state, "dropout": 0.2}, ckpt_path)

    save_training_curves(history)
    save_val_predictions_grid(val_df, best_eval["preds"], best_eval["ious"])

    total_sec = round(time.time() - t0, 1)
    effective_augmented_views = len(train_df) * total_epochs

    report = {
        "model": "PyTorch ResNet18 Transfer Learning (Spatial 784x4 Bounding Box Regressor)",
        "dataset": "WIDER FACE (Single-Face Subset)",
        "total_images": int(len(df)),
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "effective_augmented_samples_seen": int(effective_augmented_views),
        "epochs": total_epochs,
        "train_seconds": total_sec,
        "cpu_latency_ms": round(avg_ms, 1),
        "cpu_fps": cpu_fps,
        "best_val": {
            "mean_iou": best_eval["val_mean_iou"],
            "median_iou": best_eval["val_median_iou"],
            "iou_50": best_eval["val_iou_50"],
            "iou_75": best_eval["val_iou_75"],
            "r2_score": best_eval["val_r2"],
            "smooth_l1_loss": best_eval["val_smooth_l1"],
            "combined_loss": best_eval["val_loss"],
        },
        "history": history,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved best checkpoint -> {ckpt_path} ({total_sec}s total)")
    print(
        f"BEST VALIDATION ({len(val_df)} images): "
        f"Mean IoU={best_eval['val_mean_iou']:.4f} | Median IoU={best_eval['val_median_iou']:.4f} | "
        f"IoU@0.50={best_eval['val_iou_50']*100:.1f}% | IoU@0.75={best_eval['val_iou_75']*100:.1f}% | "
        f"R2={best_eval['val_r2']:.4f} | SmoothL1={best_eval['val_smooth_l1']:.4f} | CPU={cpu_fps} FPS"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=3)
    parser.add_argument("--stage2-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(stage1_epochs=args.stage1_epochs, stage2_epochs=args.stage2_epochs, batch_size=args.batch_size)
