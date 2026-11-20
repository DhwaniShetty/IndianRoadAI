
from pathlib import Path

# 1. Dataset directories
DATASET_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

IMAGES_DIR = DATASET_DIR / "JPEGImages"
ANNOTATIONS_DIR = DATASET_DIR / "Annotations"

# 2. Read official split entries
split_entries = set()

for split_name in ["train.txt", "val.txt", "test.txt"]:

    with (DATASET_DIR / split_name).open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            entry = line.strip()

            if entry:
                split_entries.add(entry)

# 3. Collect image paths
actual_images = {
    path.relative_to(IMAGES_DIR).with_suffix("").as_posix()
    for path in IMAGES_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in {".jpg", ".jpeg"}
}

# 4. Collect XML paths
actual_xml = {
    path.relative_to(ANNOTATIONS_DIR).with_suffix("").as_posix()
    for path in ANNOTATIONS_DIR.rglob("*.xml")
    if path.is_file()
}

# 5. Identify unlisted files
unlisted_images = actual_images - split_entries
unlisted_xml = actual_xml - split_entries

# 6. Compare unlisted images and XML annotations
matched_unlisted = unlisted_images & unlisted_xml

images_without_xml = unlisted_images - unlisted_xml
xml_without_image = unlisted_xml - unlisted_images

# 7. Print results
print("\nUNLISTED IMAGE-ANNOTATION ANALYSIS")
print("=" * 50)

print("Unlisted images:", len(unlisted_images))
print("Unlisted XML:", len(unlisted_xml))
print("Matching unlisted pairs:", len(matched_unlisted))

print("\nImages without XML:", len(images_without_xml))

for item in sorted(images_without_xml):
    print(item)

print("\nXML without image:", len(xml_without_image))

for item in sorted(xml_without_image):
    print(item)

print("\nANALYSIS COMPLETE")
