"""
Download real human face bounding-box data from WIDER FACE (CUHK-CSE/wider_face on Hugging Face),
filter clean single-face photographs, normalize coordinates to [0, 1], and save into data/.
"""

import io
from pathlib import Path
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
import requests

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
IMG_DIR = DATA_DIR / "images"
SAMPLES_DIR = ROOT_DIR / "assets" / "samples"
PARQUET_PATH = DATA_DIR / "wider_face_val.parquet"
ANNOTATIONS_CSV = DATA_DIR / "annotations.csv"

PARQUET_URL = (
    "https://huggingface.co/datasets/CUHK-CSE/wider_face/"
    "resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
)


def download_and_prepare(max_images: int = 1200, keep_parquet: bool = False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    if ANNOTATIONS_CSV.exists() and len(list(IMG_DIR.glob("*.jpg"))) >= 500:
        df = pd.read_csv(ANNOTATIONS_CSV)
        print(f"Prepared dataset already exists: {len(df)} single-face images in {IMG_DIR}")
        return df

    if not PARQUET_PATH.exists():
        print(f"Downloading WIDER FACE parquet (~365 MB) from {PARQUET_URL}...")
        with requests.get(PARQUET_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            downloaded = 0
            with open(PARQUET_PATH, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
        print(f"Downloaded {downloaded / 1e6:.1f} MB -> {PARQUET_PATH}")

    print("Reading parquet and filtering clean single-face images...")
    table = pq.read_table(PARQUET_PATH)
    rows = table.to_pylist()
    print(f"Total raw WIDER FACE rows: {len(rows)}")

    records = []
    for idx, row in enumerate(rows):
        faces = row.get("faces") or {}
        bboxes = faces.get("bbox") or []
        invalid = faces.get("invalid") or []

        # Keep clean single-face photos where the face is clearly visible
        if len(bboxes) != 1:
            continue
        if invalid and invalid[0] == 1:
            continue

        img_obj = row.get("image") or {}
        img_bytes = img_obj.get("bytes")
        if not img_bytes:
            continue

        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            continue

        w, h = img.size
        if w < 100 or h < 100:
            continue

        # WIDER FACE bbox format is [x, y, bw, bh] in pixels
        bx, by, bw, bh = bboxes[0]
        if bw <= 20 or bh <= 20:
            continue

        area_ratio = (bw * bh) / float(w * h)
        # Skip tiny distant background faces (< 2% area) or corrupted full-frame boxes (> 92%)
        if area_ratio < 0.02 or area_ratio > 0.92:
            continue

        x1 = max(0.0, min(1.0, bx / w))
        y1 = max(0.0, min(1.0, by / h))
        x2 = max(0.0, min(1.0, (bx + bw) / w))
        y2 = max(0.0, min(1.0, (by + bh) / h))

        if (x2 - x1) < 0.08 or (y2 - y1) < 0.08:
            continue

        # Save moderately sized JPEG (max side 384px) for fast disk reads & crisp web preview
        img.thumbnail((384, 384), Image.Resampling.LANCZOS)
        fname = f"face_{len(records):04d}.jpg"
        img.save(IMG_DIR / fname, format="JPEG", quality=90)

        records.append({
            "filename": fname,
            "orig_w": w,
            "orig_h": h,
            "x1": round(x1, 5),
            "y1": round(y1, 5),
            "x2": round(x2, 5),
            "y2": round(y2, 5),
            "area_ratio": round(area_ratio, 4),
        })

        if len(records) >= max_images:
            break

    df = pd.DataFrame(records)
    df.to_csv(ANNOTATIONS_CSV, index=False)
    print(f"Saved {len(df)} clean single-face images -> {ANNOTATIONS_CSV}")

    if not keep_parquet and PARQUET_PATH.exists():
        PARQUET_PATH.unlink()
        print("Cleaned up raw parquet file to save disk space.")

    return df


if __name__ == "__main__":
    download_and_prepare()
