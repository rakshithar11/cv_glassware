from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "runs" / "glassware" /
    "expanded_54" / "weights" / "best.pt"
)

SOURCE = (
    ROOT / "yolo_dataset_54" /
    "images" / "val"
)

PROJECT = ROOT / "runs" / "glassware"

# ==========================================
# 2. VERIFY PATHS
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Validation images not found: {SOURCE}"
    )

images = list(SOURCE.glob("*"))

print("Model:", MODEL_PATH)
print("Validation images:", len(images))

# ==========================================
# 3. LOAD MODEL
# ==========================================

model = YOLO(str(MODEL_PATH))

# ==========================================
# 4. RUN PREDICTIONS
# ==========================================

results = model.predict(
    source=str(SOURCE),

    imgsz=640,

    conf=0.25,

    iou=0.7,

    device="cpu",

    save=True,

    save_txt=True,

    save_conf=True,

    show_labels=True,

    show_conf=True,

    show_boxes=True,

    retina_masks=True,

    max_det=1,

    project=str(PROJECT),

    name="expanded_54_predictions",

    exist_ok=False,

    verbose=True
)

# ==========================================
# 5. DISPLAY SUMMARY
# ==========================================

print("\n" + "=" * 45)
print("PREDICTION TESTING COMPLETED")
print("=" * 45)

for i, result in enumerate(results, start=1):

    boxes = result.boxes
    masks = result.masks

    detections = len(boxes) if boxes is not None else 0
    mask_count = len(masks) if masks is not None else 0

    print(
        f"Image {i}: "
        f"Detections = {detections}, "
        f"Masks = {mask_count}"
    )

print("\nPredictions saved at:")

print(
    PROJECT / "expanded_54_predictions"
)