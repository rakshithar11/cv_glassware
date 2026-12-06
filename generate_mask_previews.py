import cv2
import numpy as np
from pathlib import Path

# =====================================================
# 1. PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "yolo_dataset_54" / "combined" / "images"
LABEL_DIR = ROOT / "yolo_dataset_54" / "combined" / "labels"

OUTPUT_DIR = (
    ROOT / "yolo_dataset_54" / "combined" / "mask_previews"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# 2. IMAGE EXTENSIONS
# =====================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# =====================================================
# 3. GENERATE MASK PREVIEWS
# =====================================================

image_files = [
    f for f in IMAGE_DIR.iterdir()
    if f.suffix.lower() in IMAGE_EXTENSIONS
]

print("Total images found:", len(image_files))

success_count = 0
error_count = 0

for image_path in sorted(image_files):

    label_path = LABEL_DIR / (image_path.stem + ".txt")

    # Check label existence
    if not label_path.exists():
        print("Missing label:", image_path.name)
        error_count += 1
        continue

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to read:", image_path.name)
        error_count += 1
        continue

    height, width = image.shape[:2]

    # Create blank mask
    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    # Read YOLO segmentation annotation
    with open(label_path, "r") as file:
        lines = file.readlines()

    valid_polygon = False

    for line in lines:

        values = line.strip().split()

        if len(values) < 7:
            continue

        class_id = int(float(values[0]))

        if class_id != 0:
            continue

        coordinates = list(
            map(float, values[1:])
        )

        points = []

        for i in range(0, len(coordinates), 2):

            x = int(coordinates[i] * width)
            y = int(coordinates[i + 1] * height)

            # Keep coordinates within image boundaries
            x = np.clip(x, 0, width - 1)
            y = np.clip(y, 0, height - 1)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        # Fill polygon
        cv2.fillPoly(
            mask,
            [points],
            255
        )

        valid_polygon = True

    if not valid_polygon:
        print("No valid polygon:", image_path.name)
        error_count += 1
        continue

    # =================================================
    # 4. CREATE COLOURED OVERLAY
    # =================================================

    overlay = image.copy()

    # Green mask
    overlay[mask == 255] = (0, 255, 0)

    # Blend original image and mask
    result = cv2.addWeighted(
        image,
        0.65,
        overlay,
        0.35,
        0
    )

    # Draw polygon boundary in red
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        result,
        contours,
        -1,
        (0, 0, 255),
        2
    )

    # =================================================
    # 5. SAVE PREVIEW
    # =================================================

    output_path = (
        OUTPUT_DIR /
        f"{image_path.stem}_preview.jpg"
    )

    cv2.imwrite(
        str(output_path),
        result
    )

    success_count += 1

    print("Generated:", image_path.name)

# =====================================================
# 6. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 45)
print("MASK PREVIEW GENERATION COMPLETE")
print("=" * 45)

print("Total images:", len(image_files))
print("Successful previews:", success_count)
print("Errors:", error_count)

print("\nOutput folder:")
print(OUTPUT_DIR)