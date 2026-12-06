from pathlib import Path

dataset = Path("yolo_dataset")

for split in ["train", "val"]:
    label_dir = dataset / "labels" / split
    valid = 0
    invalid = []

    for file in label_dir.glob("*.txt"):
        try:
            lines = file.read_text().strip().splitlines()

            for line in lines:
                values = [float(x) for x in line.split()]

                # Class ID + at least 3 coordinate pairs
                if len(values) < 7 or (len(values) - 1) % 2 != 0:
                    raise ValueError("Invalid polygon structure")

                if values[0] != 0:
                    raise ValueError("Unexpected class ID")

                coords = values[1:]

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError("Coordinates outside 0–1")

            valid += 1

        except Exception as e:
            invalid.append((file.name, str(e)))

    print(f"\n{split.upper()}")
    print("Valid annotation files:", valid)
    print("Invalid files:", invalid)