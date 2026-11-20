
from pathlib import Path
from collections import Counter

# ==========================================
# 1. DATASET PATHS
# ==========================================

DATASET_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

IMAGES_DIR = DATASET_DIR / "JPEGImages"
ANNOTATIONS_DIR = DATASET_DIR / "Annotations"

SPLITS = ["train.txt", "val.txt", "test.txt"]

# ==========================================
# 2. INITIALIZE RESULTS
# ==========================================

results = {}

all_split_entries = set()

# ==========================================
# 3. VALIDATE EACH SPLIT
# ==========================================

for split_name in SPLITS:

    split_path = DATASET_DIR / split_name

    if not split_path.is_file():
        print("Missing split file:", split_name)
        continue

    with split_path.open("r", encoding="utf-8") as file:
        entries = [
            line.strip()
            for line in file
            if line.strip()
        ]

    missing_images = []
    missing_annotations = []
    duplicate_entries = []

    seen = set()

    for entry in entries:

        if entry in seen:
            duplicate_entries.append(entry)

        seen.add(entry)
        all_split_entries.add(entry)

        # Official split entry becomes an image path
        image_path = IMAGES_DIR / f"{entry}.jpg"

        # Official split entry becomes an XML path
        xml_path = ANNOTATIONS_DIR / f"{entry}.xml"

        if not image_path.is_file():
            missing_images.append(entry)

        if not xml_path.is_file():
            missing_annotations.append(entry)

    results[split_name] = {
        "total": len(entries),
        "missing_images": missing_images,
        "missing_annotations": missing_annotations,
        "duplicates": duplicate_entries
    }

# ==========================================
# 4. PRINT SPLIT RESULTS
# ==========================================

print("\nFULL SPLIT VALIDATION REPORT")
print("=" * 50)

for split_name, data in results.items():

    print("\nSPLIT:", split_name)
    print("-" * 40)

    print("Total entries:", data["total"])
    print("Missing images:", len(data["missing_images"]))
    print("Missing XML:", len(data["missing_annotations"]))
    print("Duplicate entries:", len(data["duplicates"]))

    if data["missing_images"]:
        print("First missing images:")
        for item in data["missing_images"][:5]:
            print(" ", item)

    if data["missing_annotations"]:
        print("First missing annotations:")
        for item in data["missing_annotations"][:5]:
            print(" ", item)

# ==========================================
# 5. COMPARE ALL ACTUAL FILES WITH SPLITS
# ==========================================

print("\nDATASET FILE INVENTORY")
print("=" * 50)

actual_images = {
    path.relative_to(IMAGES_DIR).with_suffix("").as_posix()
    for path in IMAGES_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in {".jpg", ".jpeg"}
}

actual_xml = {
    path.relative_to(ANNOTATIONS_DIR).with_suffix("").as_posix()
    for path in ANNOTATIONS_DIR.rglob("*.xml")
    if path.is_file()
}

unlisted_images = actual_images - all_split_entries

print("Actual image files:", len(actual_images))
print("Unique split entries:", len(all_split_entries))
print("Images not listed in splits:", len(unlisted_images))
print("Actual XML files:", len(actual_xml))

# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\nVALIDATION COMPLETE")
print("=" * 50)
