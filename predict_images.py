
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

model = YOLO(
    str(ROOT / "runs" / "segment" / "runs" / "weights" / "best.pt")
)

results = model.predict(
    source=str(ROOT / "yolo_dataset" / "images" / "val"),
    imgsz=640,
    conf=0.60,
    max_det=1,
    device="cpu",
    save=True,
    show=False,
    project=str(ROOT / "runs" / "segment"),
    name="filtered_predictions",
    exist_ok=True
)

print("Filtered prediction completed!")

for result in results:
    print(
        result.path,
        "Detections:",
        len(result.boxes)
    )
