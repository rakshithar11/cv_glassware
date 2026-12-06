import os
import shutil
from pathlib import Path
from zipfile import ZipFile
import csv

# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

PILOT_IMAGES = ROOT / "dataset" / "flask_pilot"

PILOT_LABELS = (
    ROOT / "glassware_dataset" /
    "pilot_annotations" / "labels" / "initial_pilot"
)

SEGMENTATION_IMAGES = (
    ROOT / "glassware_dataset" / "segmentation_images"
)

STAGING = ROOT / "yolo_dataset_54" / "staging"

TEAM_ANNOTATIONS = (
    ROOT / "glassware_dataset" /
    "glassware_teammate_annotation_sets_44_images"
)

OUTPUT = ROOT / "yolo_dataset_54" / "combined"

TEAM_ZIPS = [
    "task_2786287_annotations_t1.zip",
    "task_2786431_annotations_t2.zip",
    "task_2789137_annotations_t3.zip",
    "task_2787499_annotations_t4.zip"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def get_images(folder):

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    images = {}

    for file in folder.iterdir():

        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:

            key = file.stem.lower()

            if key in images:
                raise ValueError(
                    f"Duplicate image filename: {file.name}"
                )

            images[key] = file

    return images


def validate_annotation(filename, content):

    text = content.decode("utf-8-sig").strip()

    if not text:
        raise ValueError(f"Empty annotation: {filename}")

    lines = text.splitlines()

    for line_number, line in enumerate(lines, start=1):

        values = line.split()

        try:
            values = [float(x) for x in values]

        except ValueError:
            raise ValueError(
                f"Non-numeric annotation: {filename}, line {line_number}"
            )

        # Class ID + coordinate pairs
        if len(values) < 7 or (len(values) - 1) % 2 != 0:
            raise ValueError(
                f"Invalid polygon structure: {filename}"
            )

        # Only one class: flask = 0
        if values[0] != 0:
            raise ValueError(
                f"Incorrect class ID in {filename}"
            )

        coordinates = values[1:]

        # Normalised coordinates
        if any(x < 0 or x > 1 for x in coordinates):
            raise ValueError(
                f"Coordinates outside 0-1 range: {filename}"
            )

        points = list(zip(
            coordinates[0::2],
            coordinates[1::2]
        ))

        if len(set(points)) < 3:
            raise ValueError(
                f"Invalid polygon points: {filename}"
            )

    return len(lines)


# =====================================================
# 3. READ PILOT IMAGE-LABEL PAIRS
# =====================================================

print("\nReading pilot dataset...")

pilot_images = get_images(PILOT_IMAGES)

pilot_labels = {
    file.stem.lower(): file
    for file in PILOT_LABELS.glob("*.txt")
}

if len(pilot_images) != 10:
    raise ValueError(
        f"Expected 10 pilot images, found {len(pilot_images)}"
    )

if len(pilot_labels) != 10:
    raise ValueError(
        f"Expected 10 pilot labels, found {len(pilot_labels)}"
    )

if set(pilot_images) != set(pilot_labels):
    raise ValueError("Pilot image-label filenames do not match.")

pilot_pairs = []

for key in pilot_images:

    pilot_pairs.append({
        "image": pilot_images[key],
        "label_name": pilot_labels[key].name,
        "label_content": pilot_labels[key].read_bytes(),
        "source": "pilot"
    })

print("Pilot pairs verified:", len(pilot_pairs))


# =====================================================
# 4. READ 44 TEAMMATE ANNOTATIONS
# =====================================================

print("\nReading teammate annotations...")

team_labels = {}

# First try extracted staging folders
if STAGING.exists():

    for label in STAGING.rglob("*.txt"):

        if "labels" not in [
            part.lower() for part in label.parts
        ]:
            continue

        key = label.stem.lower()

        if key in team_labels:
            raise ValueError(
                f"Duplicate teammate annotation: {label.name}"
            )

        team_labels[key] = (
            label.name,
            label.read_bytes()
        )

# If staging does not contain all 44 labels, read original ZIPs
if len(team_labels) != 44:

    team_labels = {}

    for zip_name in TEAM_ZIPS:

        zip_path = TEAM_ANNOTATIONS / zip_name

        if not zip_path.exists():
            raise FileNotFoundError(
                f"Missing ZIP: {zip_path}"
            )

        with ZipFile(zip_path, "r") as archive:

            entries = [
                name for name in archive.namelist()
                if name.lower().startswith("labels/")
                and name.lower().endswith(".txt")
            ]

            if len(entries) != 11:
                raise ValueError(
                    f"{zip_name}: expected 11 labels, "
                    f"found {len(entries)}"
                )

            for entry in entries:

                filename = Path(entry).name
                key = Path(filename).stem.lower()

                if key in team_labels:
                    raise ValueError(
                        f"Duplicate annotation: {filename}"
                    )

                team_labels[key] = (
                    filename,
                    archive.read(entry)
                )

if len(team_labels) != 44:
    raise ValueError(
        f"Expected 44 teammate labels, found {len(team_labels)}"
    )

print("Teammate annotations found:", len(team_labels))


# =====================================================
# 5. MATCH TEAMMATE LABELS WITH IMAGES
# =====================================================

print("\nMatching teammate images...")

segmentation_images = get_images(SEGMENTATION_IMAGES)

if len(segmentation_images) != 125:
    raise ValueError(
        f"Expected 125 segmentation images, "
        f"found {len(segmentation_images)}"
    )

teammate_pairs = []

for key, (filename, content) in team_labels.items():

    if key not in segmentation_images:

        raise ValueError(
            f"No matching image found for: {filename}"
        )

    teammate_pairs.append({
        "image": segmentation_images[key],
        "label_name": filename,
        "label_content": content,
        "source": "teammate"
    })

print("Teammate image-label pairs:", len(teammate_pairs))


# =====================================================
# 6. COMBINE ALL 54 PAIRS
# =====================================================

all_pairs = pilot_pairs + teammate_pairs

if len(all_pairs) != 54:
    raise ValueError(
        f"Expected 54 pairs, found {len(all_pairs)}"
    )

# Check duplicate filenames across both datasets
seen = set()

for pair in all_pairs:

    key = pair["image"].stem.lower()

    if key in seen:
        raise ValueError(
            f"Duplicate filename across datasets: "
            f"{pair['image'].name}"
        )

    seen.add(key)

print("Total unique image-label pairs:", len(all_pairs))


# =====================================================
# 7. VALIDATE ALL ANNOTATIONS
# =====================================================

print("\nValidating polygon annotations...")

manifest = []

for pair in all_pairs:

    polygon_count = validate_annotation(
        pair["label_name"],
        pair["label_content"]
    )

    manifest.append({
        "image": pair["image"].name,
        "label": pair["image"].stem + ".txt",
        "source": pair["source"],
        "polygon_count": polygon_count
    })

print("All 54 annotations passed validation.")


# =====================================================
# 8. CREATE OUTPUT DIRECTORIES
# =====================================================

if OUTPUT.exists():

    raise FileExistsError(
        f"{OUTPUT} already exists. "
        "Rename or inspect it before running again."
    )

IMAGE_OUT = OUTPUT / "images"
LABEL_OUT = OUTPUT / "labels"

IMAGE_OUT.mkdir(parents=True)
LABEL_OUT.mkdir(parents=True)


# =====================================================
# 9. COPY IMAGE-LABEL PAIRS
# =====================================================

print("\nCopying files...")

try:

    for pair in all_pairs:

        image = pair["image"]

        label_name = image.stem + ".txt"

        shutil.copy2(
            image,
            IMAGE_OUT / image.name
        )

        with open(
            LABEL_OUT / label_name,
            "wb"
        ) as file:

            file.write(pair["label_content"])

    # Save manifest
    with open(
        OUTPUT / "pair_manifest.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "label",
                "source",
                "polygon_count"
            ]
        )

        writer.writeheader()
        writer.writerows(manifest)

except Exception:

    shutil.rmtree(OUTPUT, ignore_errors=True)
    raise


# =====================================================
# 10. FINAL VERIFICATION
# =====================================================

final_images = [
    f for f in IMAGE_OUT.iterdir()
    if f.suffix.lower() in IMAGE_EXTENSIONS
]

final_labels = list(LABEL_OUT.glob("*.txt"))

if len(final_images) != 54:
    raise ValueError("Final image count is incorrect.")

if len(final_labels) != 54:
    raise ValueError("Final label count is incorrect.")

image_names = {f.stem.lower() for f in final_images}
label_names = {f.stem.lower() for f in final_labels}

if image_names != label_names:
    raise ValueError("Final image-label matching failed.")


# =====================================================
# 11. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 50)
print("54-IMAGE DATASET CREATED SUCCESSFULLY")
print("=" * 50)

print("Pilot pairs:       ", len(pilot_pairs))
print("Teammate pairs:    ", len(teammate_pairs))
print("Total images:      ", len(final_images))
print("Total labels:      ", len(final_labels))
print("Unique pairs:      ", len(seen))
print("Annotation checks:  PASSED")

print("\nOutput location:")
print(OUTPUT)

print("\nFolder structure:")
print("combined/")
print("    images/          54 images")
print("    labels/          54 TXT files")
print("    pair_manifest.csv")

print("\nOriginal pilot dataset remains unchanged.")
print("No training or train-validation split performed.")

print("\nNEXT STEP: Generate mask previews.")