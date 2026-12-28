
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

# Load pretrained YOLO11 nano segmentation model
model = YOLO(str(ROOT / "yolo11n-seg.pt"))

# Train the model
results = model.train(
    data=str(ROOT / "yolo_dataset" / "data.yaml"),
    epochs=100,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    patience=20,
    project=str(ROOT / "runs" / "glassware"),
    name="pilot_segmentation",
    exist_ok=True,
    plots=True
)

print("Training completed!")
print("Best model saved at:")
print("runs/glassware/pilot_segmentation/weights/best.pt")
