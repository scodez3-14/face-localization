# FaceScope — Real-Time Face Localization with Transfer Learning (PyTorch ResNet18)

End-to-end single-face bounding-box regression built with **PyTorch Transfer Learning (ResNet18)** on real-world **WIDER FACE** photographs, featuring bounding-box-aware data augmentation, combined **SmoothL1 + Generalized IoU (GIoU)** loss, a live **41.6 FPS** CPU inference engine, and an interactive **FastAPI** web inspector showing the exact `784 × 4` spatial matrix multiplication and Sigmoid coordinate mapping.

---

## Ablation & Validation Results (128 Held-Out WIDER FACE Images)

| Model Variant | Mean IoU | Median IoU | IoU ≥ 0.50 | IoU ≥ 0.75 | R² Score | SmoothL1 Loss | CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet18 + Global Average Pooling (`512 × 4` head) | `0.5611` | `0.5913` | `69.5%` | `20.3%` | `0.6641` | `0.0025` | `50.2 FPS` |
| **ResNet18 + Spatial 1×1 Neck (`784 × 4` head)** | **`0.6654`** | **`0.7162`** | **`83.6%`** | **`39.8%`** | **`0.8008`** | **`0.0015`** | **`41.6 FPS`** |

### Key Computer Vision Insight
* **Why Spatial Preservation Matters:** Global Average Pooling collapses a `(512, 7, 7)` convolutional map into `(512,)`, discarding `(x, y)` spatial coordinates. Replacing it with a `1×1 Conv (512 → 16)` bottleneck over the `7 × 7` spatial grid (`16 × 7 × 7 = 784` features) directly maps grid locations to `[x1, y1, x2, y2]`, boosting **Mean IoU by +0.104**, **IoU@0.50 by +14.1%**, and **R² from 0.664 → 0.801**.
* **Two-Stage Transfer Learning:** Stage 1 freezes ImageNet ResNet18 layers (3 epochs) to stabilize the `784 × 4` head; Stage 2 unfreezes `layer3` + `layer4` (9 epochs, cosine annealing) with box-aware augmentations (horizontal flip, safe position crop, photometric jitter) across **6,096 augmented face views**.
* **Combined SmoothL1 + GIoU Loss:** Directly optimizes geometric box overlap alongside coordinate accuracy.

---

## Architecture

```text
Input RGB Image (3, 224, 224)
  └── Pretrained ResNet18 Backbone (layer1..layer4) → (512, 7, 7)
  └── Spatial Bottleneck Conv2d(512 → 16, 1×1) + BN + ReLU → (16, 7, 7)
  └── Flatten → 784 spatial grid features f (1 × 784)
  └── Dropout(0.2) → Linear(784 → 4) [learned 784 × 4 matrix W + bias b]
  └── Sigmoid → normalized [x1, y1, x2, y2] ∈ [0, 1]
```

---

## Project Structure

```text
face-localization/
├── download_data.py       # Downloads WIDER FACE & extracts clean single-face bounding boxes
├── train.py               # 2-stage ResNet18 Transfer Learning + IoU/R2 eval + plots
├── web_server.py          # FastAPI backend (sample, upload, webcam inference + 784x4 math)
├── webcam_demo.py         # Standalone OpenCV live webcam detector
├── src/
│   ├── dataset.py         # Box-aware Data Augmentation, Dataset, IoU, GIoU loss
│   └── model.py           # FaceLocalizerResNet18 + spatial feature/matrix inspector
├── web/                   # Full designed interactive web interface (HTML/CSS/JS)
├── saved_models/          # Trained face_resnet18.pt checkpoint + metrics.json
└── assets/                # training_curves.png, augmentation_preview.png, val_predictions_grid.png
```

---

## How to Run

```bash
pip install -r requirements.txt

# 1. Download and prepare WIDER FACE single-face dataset
python3 download_data.py

# 2. Train 2-stage ResNet18 face localizer
python3 train.py --stage1-epochs 3 --stage2-epochs 9

# 3. Launch the interactive FaceScope web app (http://127.0.0.1:8502)
python3 web_server.py

# 4. Optional: run standalone OpenCV webcam detector
python3 webcam_demo.py
```
