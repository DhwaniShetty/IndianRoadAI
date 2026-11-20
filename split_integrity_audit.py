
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

SPLIT_FILES = ["train.txt", "val.txt", "test.txt"]

# ==========================================
# 2. STORE SPLIT INFORMATION
# ==========================================

split_entries = {}
all_entries = {}

for split_name in SPLIT_FILES:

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

    split_entries[split_name] = entries

    for entry in entries:
        all_entries.setdefault(entry, []).append(split_name)

# ==========================================
# 3. CHECK DUPLICATES ACROSS SPLITS
# ==========================================

print("\nSPLIT OVERLAP AUDIT")
print("=" * 40)

overlapping_entries = {
    entry: splits
    for entry, splits in all_entries.items()
    if len(splits) > 1
}

print("Unique split entries:", len(all_entries))
print("Overlapping entries:", len(overlapping_entries))

for entry, splits in list(overlapping_entries.items())[:10]:
    print(entry, "appears in:", splits)

# ==========================================
# 4. INSPECT FIRST 10 ENTRIES PER SPLIT
# ==========================================

print("\nPATH MAPPING DIAGNOSTICS")
print("=" * 40)

for split_name, entries in split_entries.items():

    print("\nSPLIT:", split_name)

    for entry in entries[:10]:

        relative_path = Path(entry)

        image_dir = (
            IMAGES_DIR / relative_path.parent
        )

        annotation_dir = (
            ANNOTATIONS_DIR / relative_path.parent
        )

        image_candidates = []

        if image_dir.is_dir():
            image_candidates = [
                path.name
                for path in image_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in {".jpg", ".jpeg"}
                and (
                    path.stem == relative_path.name
                    or path.stem.startswith(relative_path.name)
                    or relative_path.name.startswith(path.stem)
                )
            ]

        xml_candidates = []

        if annotation_dir.is_dir():
            xml_candidates = [
                path.name
                for path in annotation_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() == ".xml"
                and (
                    path.stem == relative_path.name
                    or path.stem.startswith(relative_path.name)
                    or relative_path.name.startswith(path.stem)
                )
            ]

        print("\nSplit entry:", entry)
        print("Image folder exists:", image_dir.is_dir())
        print("Annotation folder exists:", annotation_dir.is_dir())
        print("Image candidates:", image_candidates[:5])
        print("XML candidates:", xml_candidates[:5])

# ==========================================
# 5. SUMMARY
# ==========================================

print("\n" + "=" * 40)
print("SPLIT INTEGRITY DIAGNOSTICS COMPLETE")
print("=" * 40)
