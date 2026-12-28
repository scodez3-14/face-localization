"""
Bounding-box-aware Data Augmentation, PyTorch Dataset, IoU, and GIoU Loss.
"""

import random
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Resize PIL RGB image to 224x224 and apply ImageNet normalization -> (3, 224, 224)."""
    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def augment_image_and_bbox(
    img: Image.Image,
    bbox: np.ndarray,
) -> Tuple[Image.Image, np.ndarray]:
    """
    Apply bounding-box-preserving augmentations:
      1. Random horizontal flip (updates x1, x2)
      2. Random safe crop/zoom keeping the entire face inside the frame (updates x1, y1, x2, y2)
      3. Random brightness, contrast, and color jitter
    """
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    # 1. Horizontal Flip (50%)
    if random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        x1, x2 = 1.0 - x2, 1.0 - x1

    # 2. Random Safe Crop & Shift (65%) — shifts face position & scale naturally
    if random.random() < 0.65:
        w, h = img.size
        # Pick crop margins strictly outside the ground-truth box so the face stays intact
        left = random.uniform(0.0, max(0.0, x1 * 0.85))
        top = random.uniform(0.0, max(0.0, y1 * 0.85))
        right = random.uniform(min(1.0, x2 + (1.0 - x2) * 0.15), 1.0)
        bottom = random.uniform(min(1.0, y2 + (1.0 - y2) * 0.15), 1.0)

        crop_w = right - left
        crop_h = bottom - top
        if crop_w > 0.35 and crop_h > 0.35:
            px_l = int(round(left * w))
            px_t = int(round(top * h))
            px_r = max(px_l + 16, int(round(right * w)))
            px_b = max(px_t + 16, int(round(bottom * h)))
            img = img.crop((px_l, px_t, px_r, px_b))
            x1 = (x1 - left) / crop_w
            y1 = (y1 - top) / crop_h
            x2 = (x2 - left) / crop_w
            y2 = (y2 - top) / crop_h

    # 3. Photometric Jitter (brightness, contrast, color)
    if random.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.7:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.25))
    if random.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.80, 1.25))

    x1 = float(np.clip(x1, 0.0, 0.98))
    y1 = float(np.clip(y1, 0.0, 0.98))
    x2 = float(np.clip(x2, x1 + 0.02, 1.0))
    y2 = float(np.clip(y2, y1 + 0.02, 1.0))
    return img, np.array([x1, y1, x2, y2], dtype=np.float32)


class FaceLocalizationDataset(Dataset):
    """Loads single-face images and normalized [x1, y1, x2, y2] bounding boxes."""

    def __init__(self, df: Any, img_dir: Path, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img = Image.open(self.img_dir / row["filename"]).convert("RGB")
        bbox = np.array([row["x1"], row["y1"], row["x2"], row["y2"]], dtype=np.float32)

        if self.augment:
            img, bbox = augment_image_and_bbox(img, bbox)

        tensor = pil_to_tensor(img)
        return tensor, torch.from_numpy(bbox)


def compute_iou_batch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute element-wise IoU for batches of [x1, y1, x2, y2] boxes in [0, 1]."""
    px1 = torch.minimum(pred[:, 0], pred[:, 2])
    py1 = torch.minimum(pred[:, 1], pred[:, 3])
    px2 = torch.maximum(pred[:, 0], pred[:, 2])
    py2 = torch.maximum(pred[:, 1], pred[:, 3])

    tx1, ty1, tx2, ty2 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)

    inter_area = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    pred_area = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    target_area = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union = (pred_area + target_area - inter_area).clamp(min=1e-6)
    return inter_area / union


def giou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Generalized IoU Loss: directly optimizes overlap even when boxes do not yet intersect."""
    px1 = torch.minimum(pred[:, 0], pred[:, 2])
    py1 = torch.minimum(pred[:, 1], pred[:, 3])
    px2 = torch.maximum(pred[:, 0], pred[:, 2])
    py2 = torch.maximum(pred[:, 1], pred[:, 3])

    tx1, ty1, tx2, ty2 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)

    inter_area = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)
    pred_area = (px2 - px1).clamp(min=0.0) * (py2 - py1).clamp(min=0.0)
    target_area = (tx2 - tx1).clamp(min=0.0) * (ty2 - ty1).clamp(min=0.0)
    union = (pred_area + target_area - inter_area).clamp(min=1e-6)
    iou = inter_area / union

    enc_x1 = torch.minimum(px1, tx1)
    enc_y1 = torch.minimum(py1, ty1)
    enc_x2 = torch.maximum(px2, tx2)
    enc_y2 = torch.maximum(py2, ty2)
    enc_area = ((enc_x2 - enc_x1).clamp(min=0.0) * (enc_y2 - enc_y1).clamp(min=0.0)).clamp(min=1e-6)

    giou = iou - (enc_area - union) / enc_area
    return (1.0 - giou).mean()
