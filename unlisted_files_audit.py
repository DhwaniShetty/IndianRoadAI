
from pathlib import Path

# 1. Dataset directories
DATASET_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

IMAGES_DIR = DATASET_DIR / "JPEGImages"
ANNOTATIONS_DIR = DATASET_DIR / "Annotations"

# 2. Read all official split entries
split_entries = set()

for split_name in ["train.txt", "val.txt", "test.txt"]:

    split_path = DATASET_DIR / split_name

    with split_path.open("r", encoding="utf-8") as file:
        for line in file:
            entry = line.strip()

            if entry:
                split_entries.add(entry)

# 3. Collect all actual image paths
actual_images = set()

for path in IMAGES_DIR.rglob("*"):

    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:

        relative_path = (
            path.relative_to(IMAGES_DIR)
            .with_suffix("")
            .as_posix()
        )

        actual_images.add(relative_path)

# 4. Collect all actual XML paths
actual_xml = set()

for path in ANNOTATIONS_DIR.rglob("*.xml"):

    relative_path = (
        path.relative_to(ANNOTATIONS_DIR)
        .with_suffix("")
        .as_posix()
    )

    actual_xml.add(relative_path)

# 5. Find unlisted files
unlisted_images = actual_images - split_entries
unlisted_xml = actual_xml - split_entries

# 6. Find split entries without corresponding files
missing_images = split_entries - actual_images
missing_xml = split_entries - actual_xml

# 7. Display results
print("\nUNLISTED FILE AUDIT")
print("=" * 45)

print("\nUnlisted images:", len(unlisted_images))

for item in sorted(unlisted_images)[:20]:
    print(item)

print("\nUnlisted XML annotations:", len(unlisted_xml))

for item in sorted(unlisted_xml)[:20]:
    print(item)

print("\nSplit entries without images:", len(missing_images))

print("\nSplit entries without XML:", len(missing_xml))

print("\nAUDIT COMPLETE")
