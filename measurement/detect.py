"""YOLO11-seg detection of the flask (reuses the project's trained model)."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "runs" / "glassware" / "expanded_54" / "weights" / "best.pt"


@lru_cache(maxsize=2)
def load_model(model_path: str = str(DEFAULT_MODEL)):
    from ultralytics import YOLO

    if not Path(model_path).exists():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    return YOLO(model_path)


def detect_flask(image_bgr: np.ndarray, model_path: str = str(DEFAULT_MODEL),
                 conf: float = 0.25, imgsz: int = 640):
    """Return (mask uint8 0/255 at full image resolution, confidence, box xyxy).

    Returns (None, 0.0, None) if no flask is found.
    """
    model = load_model(model_path)
    res = model.predict(image_bgr, imgsz=imgsz, conf=conf, max_det=1,
                        retina_masks=True, device="cpu", verbose=False)[0]
    if res.masks is None or len(res.boxes) == 0:
        return None, 0.0, None

    h, w = image_bgr.shape[:2]
    m = res.masks.data[0].cpu().numpy()
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = (m > 0.5).astype(np.uint8) * 255

    # Keep the largest connected component only (drop speckles / reflections).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 2:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == big, 255, 0).astype(np.uint8)
    # Fill internal holes (labels, printing) so the silhouette is solid.
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, cnts, -1, 255, thickness=cv2.FILLED)

    conf_val = float(res.boxes.conf[0])
    box = res.boxes.xyxy[0].cpu().numpy().astype(float)
    return solid, conf_val, box
