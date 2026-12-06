import random
import shutil
from pathlib import Path

# =====================================================
# 1. PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "yolo_dataset_54" / "combined"

IMAGE_SOURCE = SOURCE / "images"
LABEL_SOURCE = SOURCE / "labels"

DATASET = ROOT / "yolo_dataset_54"

IMAGE_TRAIN = DATASET / "images" / "train"
IMAGE_VAL = DATASET / "images" / "val"

LABEL_TRAIN = DATASET / "labels" / "train"
LABEL_VAL = DATASET / "labels" / "val"

# =====================================================
# 2. CONFIGURATION
# =====================================================

TRAIN_COUNT = 43
VAL_COUNT = 11

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# =====================================================
# 3. READ DATASET
# =====================================================

print("\nReading combined dataset...")

images = [
    f for f in IMAGE_SOURCE.iterdir()
    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
]

images = sorted(images)

if len(images) != 54:
    raise ValueError(
        f"Expected 54 images, found {len(images)}"
    )

# Check corresponding labels
for image in images:

    label = LABEL_SOURCE / (image.stem + ".txt")

    if not label.exists():
        raise FileNotFoundError(
            f"Missing label for {image.name}"
        )

print("Images verified:", len(images))
print("Labels verified: 54")

# =====================================================
# 4. RANDOM TRAIN-VALIDATION SPLIT
# =====================================================

random.seed(RANDOM_SEED)

random.shuffle(images)

train_images = images[:TRAIN_COUNT]
val_images = images[TRAIN_COUNT:]

if len(train_images) != 43 or len(val_images) != 11:
    raise ValueError("Incorrect split count.")

print("\nDataset split:")
print("Training:", len(train_images))
print("Validation:", len(val_images))

# =====================================================
# 5. CREATE DIRECTORIES
# =====================================================

directories = [
    IMAGE_TRAIN,
    IMAGE_VAL,
    LABEL_TRAIN,
    LABEL_VAL
]

for directory in directories:

    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(
            f"Directory is not empty: {directory}. "
            "Inspect existing files before proceeding."
        )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

# =====================================================
# 6. COPY TRAINING DATA
# =====================================================

print("\nCopying training data...")

for image in train_images:

    label = LABEL_SOURCE / (image.stem + ".txt")

    shutil.copy2(
        image,
        IMAGE_TRAIN / image.name
    )

    shutil.copy2(
        label,
        LABEL_TRAIN / label.name
    )

# =====================================================
# 7. COPY VALIDATION DATA
# =====================================================

print("Copying validation data...")

for image in val_images:

    label = LABEL_SOURCE / (image.stem + ".txt")

    shutil.copy2(
        image,
        IMAGE_VAL / image.name
    )

    shutil.copy2(
        label,
        LABEL_VAL / label.name
    )

# =====================================================
# 8. FINAL VERIFICATION
# =====================================================

train_img_count = len(list(IMAGE_TRAIN.iterdir()))
val_img_count = len(list(IMAGE_VAL.iterdir()))

train_label_count = len(list(LABEL_TRAIN.glob("*.txt")))
val_label_count = len(list(LABEL_VAL.glob("*.txt")))

if (
    train_img_count != 43
    or val_img_count != 11
    or train_label_count != 43
    or val_label_count != 11
):
    raise ValueError("Final dataset verification failed.")

print("\n" + "=" * 45)
print("DATASET SPLIT COMPLETED")
print("=" * 45)

print("Training images:    ", train_img_count)
print("Training labels:    ", train_label_count)

print("Validation images:  ", val_img_count)
print("Validation labels:  ", val_label_count)

print("\nRandom seed:", RANDOM_SEED)

print("\nOriginal combined dataset remains unchanged.")