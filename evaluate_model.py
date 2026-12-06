
from ultralytics import YOLO

# Load the best trained segmentation model
model = YOLO(
    "runs/segment/runs/glassware/pilot_segmentation/weights/best.pt"
)

# Evaluate on the validation dataset
results = model.val(
    data="yolo_dataset/data.yaml",
    split="val",
    imgsz=640,
    batch=4,
    device="cpu",
    plots=True
)

print("\nVALIDATION RESULTS")
print("Box mAP50:", results.box.map50)
print("Box mAP50-95:", results.box.map)
print("Mask mAP50:", results.seg.map50)
print("Mask mAP50-95:", results.seg.map)
