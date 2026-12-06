
from ultralytics import YOLO

model = YOLO(
    "runs/segment/runs/glassware/pilot_segmentation/weights/best.pt"
)

results = model.predict(
    source="yolo_dataset/images/val",
    imgsz=640,
    conf=0.60,
    max_det=1,
    device="cpu",
    save=True,
    show=False,
    project="runs/segment",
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
