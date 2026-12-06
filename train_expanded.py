from pathlib import Path
from ultralytics import YOLO

# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

DATA_YAML = ROOT / "yolo_dataset_54" / "data.yaml"

MODEL_PATH = ROOT / "yolo11n-seg.pt"

PROJECT_PATH = ROOT / "runs" / "glassware"

RUN_NAME = "expanded_54"

# =====================================================
# 2. VERIFY DATASET AND MODEL
# =====================================================

print("\nChecking training configuration...")

if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"data.yaml not found: {DATA_YAML}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Pretrained model not found: {MODEL_PATH}"
    )

for folder, expected in [
    ("images/train", 43),
    ("images/val", 11),
    ("labels/train", 43),
    ("labels/val", 11)
]:

    path = ROOT / "yolo_dataset_54" / folder

    if not path.exists():
        raise FileNotFoundError(path)

    count = len(list(path.iterdir()))

    if count != expected:
        raise ValueError(
            f"{folder}: expected {expected}, found {count}"
        )

print("Dataset verification successful.")
print("Pretrained weights found.")
print("Starting YOLO11n-Seg training...")

# =====================================================
# 3. LOAD PRETRAINED MODEL
# =====================================================

model = YOLO(str(MODEL_PATH))

# =====================================================
# 4. TRAINING CONFIGURATION
# =====================================================

results = model.train(

    # Dataset
    data=str(DATA_YAML),

    # Model training
    epochs=100,
    imgsz=640,
    batch=4,

    # Hardware
    device="cpu",
    workers=2,

    # Training control
    patience=20,
    pretrained=True,

    # Reproducibility
    seed=42,
    deterministic=True,

    # Output
    project=str(PROJECT_PATH),
    name=RUN_NAME,
    exist_ok=False,

    # Save results
    save=True,
    save_period=10,
    plots=True,

    # Display
    verbose=True
)

# =====================================================
# 5. TRAINING COMPLETED
# =====================================================

print("\n" + "=" * 50)
print("EXPANDED YOLO TRAINING COMPLETED")
print("=" * 50)

print("\nBest model:")
print(PROJECT_PATH / RUN_NAME / "weights" / "best.pt")

print("\nLast model:")
print(PROJECT_PATH / RUN_NAME / "weights" / "last.pt")

print("\nTraining results:")
print(PROJECT_PATH / RUN_NAME / "results.csv")

print("\nTraining plots:")
print(PROJECT_PATH / RUN_NAME / "results.png")