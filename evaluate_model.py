
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

# Load the best trained segmentation model
model = YOLO(
    str(ROOT / "runs" / "segment" / "runs" / "weights" / "best.pt")
)

# Evaluate on the validation dataset
results = model.val(
    data=str(ROOT / "yolo_dataset" / "data.yaml"),
    split="val",
    imgsz=640,
    batch=4,
    device="cpu",
    plots=True,
    project=str(ROOT / "runs" / "segment"),
    name="val"
)

print("\nVALIDATION RESULTS")
print("Box mAP50:", results.box.map50)
print("Box mAP50-95:", results.box.map)
print("Mask mAP50:", results.seg.map50)
print("Mask mAP50-95:", results.seg.map)
