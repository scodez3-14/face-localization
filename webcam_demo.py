"""
Optional live OpenCV webcam demo for Real-Time Face Localization.
Press 'q' to quit.
"""

import time
import cv2
from PIL import Image
import torch

from src.dataset import pil_to_tensor
from src.model import FaceLocalizerResNet18
from train import MODELS_DIR


def run_webcam():
    ckpt = torch.load(MODELS_DIR / "face_resnet18.pt", map_location="cpu", weights_only=True)
    model = FaceLocalizerResNet18(pretrained=False, dropout=ckpt.get("dropout", 0.2))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No webcam detected on index 0.")
        return

    print("Webcam active. Press 'q' to quit.")
    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = pil_to_tensor(Image.fromarray(rgb)).unsqueeze(0)

        with torch.no_grad():
            box = model(tensor)[0].numpy()

        x1, y1 = int(min(box[0], box[2]) * w), int(min(box[1], box[3]) * h)
        x2, y2 = int(max(box[0], box[2]) * w), int(max(box[1], box[3]) * h)
        fps = 1.0 / max(1e-4, time.time() - t0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (11, 158, 245), 2)
        cv2.putText(
            frame,
            f"ResNet18 Box | {fps:.1f} FPS",
            (max(8, x1), max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (11, 158, 245),
            2,
        )
        cv2.imshow("FaceScope — Real-Time Face Localization", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()
