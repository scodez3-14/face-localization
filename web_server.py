"""
FastAPI web server for FaceScope — Real-Time Face Localization with Transfer Learning.
Serves the designed landing page + interactive 512x4 matrix inspector and handles
held-out sample evaluation, custom image uploads, and webcam frame inference.
"""

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.dataset import compute_iou_batch, pil_to_tensor
from src.model import FaceLocalizerResNet18

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
MODELS_DIR = ROOT_DIR / "saved_models"
ASSETS_DIR = ROOT_DIR / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"

COORD_LABELS = [
    {"key": "x1", "label": "x1 left"},
    {"key": "y1", "label": "y1 top"},
    {"key": "x2", "label": "x2 right"},
    {"key": "y2", "label": "y2 bottom"},
]

app = FastAPI(title="FaceScope · Transfer Learning Face Localization Inspector")


class SampleRequest(BaseModel):
    sample_id: str


class FaceRegistry:
    def __init__(self) -> None:
        ckpt = torch.load(MODELS_DIR / "face_resnet18.pt", map_location="cpu", weights_only=True)
        self.model = FaceLocalizerResNet18(pretrained=False, dropout=ckpt.get("dropout", 0.2))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
        self.samples: List[Dict[str, Any]] = json.loads(
            (SAMPLES_DIR / "samples_meta.json").read_text(encoding="utf-8")
        )
        self.samples_by_id = {s["id"]: s for s in self.samples}

    def inspect_image(
        self,
        img: Image.Image,
        ground_truth: Optional[List[float]] = None,
        source_label: str = "Uploaded image",
        image_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        tensor = pil_to_tensor(rgb).unsqueeze(0)

        out = self.model.forward_with_inspector(tensor)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        feats = out["features"].numpy()       # (512,)
        W = out["weights"].numpy()            # (512, 4)
        b = out["bias"].numpy()               # (4,)
        logits = out["logits"].numpy()        # (4,)
        coords = out["coords"].numpy()        # (4,)
        spatial_map = out["spatial_map"].numpy()  # (7, 7)

        # Ensure ordered corners for box display while preserving exact raw Sigmoid outputs
        x1, y1, x2, y2 = [float(v) for v in coords]
        ordered_box = [
            round(min(x1, x2), 4),
            round(min(y1, y2), 4),
            round(max(x1, x2), 4),
            round(max(y1, y2), 4),
        ]

        # Exact per-spatial-feature contributions f_i * W[i, 0..3] over 784 (16 ch x 7x7 grid)
        feat_dim = int(W.shape[0])
        contribs = feats[:, None] * W  # (784, 4)
        importance = np.max(np.abs(contribs), axis=1)
        top_idx = np.argsort(importance)[::-1][:8]
        top_set = set(int(i) for i in top_idx)

        top_features = []
        for idx in top_idx:
            i = int(idx)
            ch = i // 49
            rem = i % 49
            grid_r, grid_c = rem // 7, rem % 7
            top_features.append({
                "channel": i,
                "label": f"Grid ({grid_r},{grid_c}) · Ch {ch}",
                "activation": round(float(feats[i]), 4),
                "weights": [round(float(W[i, c]), 4) for c in range(4)],
                "contributions": [round(float(contribs[i, c]), 4) for c in range(4)],
            })

        rem_mask = np.array([i not in top_set for i in range(feat_dim)], dtype=bool)
        rem_contribs = [round(float(contribs[rem_mask, c].sum()), 4) for c in range(4)]

        iou_val = None
        if ground_truth is not None:
            p_t = torch.tensor([ordered_box], dtype=torch.float32)
            g_t = torch.tensor([ground_truth], dtype=torch.float32)
            iou_val = round(float(compute_iou_batch(p_t, g_t).item()), 4)

        return {
            "source_label": source_label,
            "image_url": image_url,
            "image_size": [orig_w, orig_h],
            "latency_ms": latency_ms,
            "matrix_shape": [feat_dim, 4],
            "coord_labels": COORD_LABELS,
            "coords": [round(float(v), 4) for v in coords],
            "box": ordered_box,
            "ground_truth": ground_truth,
            "iou": iou_val,
            "biases": [round(float(v), 4) for v in b],
            "logits": [round(float(v), 4) for v in logits],
            "top_features": top_features,
            "remaining_feature_count": int(rem_mask.sum()),
            "remaining_contributions": rem_contribs,
            "spatial_map": [[round(float(cell), 3) for cell in row] for row in spatial_map],
        }


registry: Optional[FaceRegistry] = None


def get_registry() -> FaceRegistry:
    global registry
    if registry is None:
        registry = FaceRegistry()
    return registry


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health():
    reg = get_registry()
    return {"status": "ok", "model": reg.metrics["model"], "val_mean_iou": reg.metrics["best_val"]["mean_iou"]}


@app.get("/api/metrics")
def metrics():
    return get_registry().metrics


@app.get("/api/samples")
def samples():
    return get_registry().samples


@app.post("/api/predict/sample")
def predict_sample(req: SampleRequest):
    reg = get_registry()
    meta = reg.samples_by_id.get(req.sample_id)
    if not meta:
        return JSONResponse(status_code=404, content={"detail": "Sample image not found."})
    img_path = SAMPLES_DIR / meta["filename"]
    img = Image.open(img_path).convert("RGB")
    return reg.inspect_image(
        img,
        ground_truth=meta["ground_truth"],
        source_label=meta["label"],
        image_url=meta["url"],
    )


@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        return JSONResponse(status_code=400, content={"detail": "Uploaded file is empty. Select a valid JPG or PNG image."})
    if len(raw) > 12 * 1024 * 1024:
        return JSONResponse(status_code=400, content={"detail": "Upload failed. The image is over 12 MB."})
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return JSONResponse(status_code=400, content={"detail": "Could not decode image file. Upload a JPG, PNG, or WebP photo."})

    return get_registry().inspect_image(img, ground_truth=None, source_label=file.filename or "Uploaded photo")


@app.exception_handler(404)
async def custom_404(_request: Request, _exc):
    return HTMLResponse(
        status_code=404,
        content="""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Page not found · FaceScope</title>
  <link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    body { margin: 0; background: #000000; color: #FFFFFF; font-family: 'Geist', sans-serif; display: grid; place-items: center; min-height: 100vh; padding: 24px; }
    .card { max-width: 480px; background: #181818; border: 1px solid #313131; border-radius: 16px; padding: 32px; }
    .code { font-family: 'Geist Mono', monospace; font-size: 12px; color: #9B9B9B; margin-bottom: 12px; }
    h1 { font-size: 30px; line-height: 36px; font-weight: 600; margin: 0 0 12px; }
    p { font-size: 14px; line-height: 20px; color: #B5B5B5; margin: 0 0 24px; }
    a { display: inline-block; background: #FFFFFF; color: #000000; text-decoration: none; font-size: 14px; font-weight: 600; padding: 8px 12px; border-radius: 8px; }
  </style>
</head>
<body>
  <main class="card">
    <div class="code">ERROR 404</div>
    <h1>This route does not exist</h1>
    <p>Return to FaceScope to localize faces and inspect the 512 by 4 regression weights.</p>
    <a href="/">Back to FaceScope</a>
  </main>
</body>
</html>""",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8502)
