
from pathlib import Path
import cv2
import random

# Dataset directories
dataset = Path("yolo_dataset")

# Preview training and validation images
for split in ["train", "val"]:

    image_dir = dataset / "images" / split
    label_dir = dataset / "labels" / split

    image_files = sorted(image_dir.glob("*"))

    # Display up to 5 images per split
    selected_images = image_files[:5]

    for image_path in selected_images:

        label_path = label_dir / f"{image_path.stem}.txt"

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path}")
            continue

        height, width = image.shape[:2]

        if not label_path.exists():
            print(f"Missing label: {image_path.name}")
            continue

        lines = label_path.read_text().strip().splitlines()

        for line in lines:
            values = [float(x) for x in line.split()]

            # Skip class ID and extract polygon coordinates
            coords = values[1:]

            points = []
            for i in range(0, len(coords), 2):
                x = int(coords[i] * width)
                y = int(coords[i + 1] * height)
                points.append([x, y])

            polygon = __import__("numpy").array(points, dtype="int32")

            # Draw polygon outline
            cv2.polylines(
                image,
                [polygon],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2
            )

        # Save preview
        output_dir = dataset / "mask_previews" / split
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / image_path.name
        cv2.imwrite(str(output_path), image)

        print(f"Saved: {output_path}")

print("\nPreview generation complete!")
