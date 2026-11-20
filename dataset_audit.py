
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

# ==========================================
# 1. DATASET PATHS
# ==========================================

DATASET_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

ANNOTATIONS_DIR = DATASET_DIR / "Annotations"
IMAGES_DIR = DATASET_DIR / "JPEGImages"

# ==========================================
# 2. INITIALIZE COUNTERS
# ==========================================

total_images = 0
total_xml = 0
total_objects = 0

class_distribution = Counter()

invalid_boxes = 0
unreadable_xml = 0
missing_bbox = 0
dimension_mismatches = 0

# ==========================================
# 3. CHECK DATASET DIRECTORIES
# ==========================================

if not DATASET_DIR.is_dir():
    raise FileNotFoundError("Dataset directory not found.")

if not ANNOTATIONS_DIR.is_dir():
    raise FileNotFoundError("Annotations directory not found.")

if not IMAGES_DIR.is_dir():
    raise FileNotFoundError("JPEGImages directory not found.")

print("Dataset directories verified.")

# ==========================================
# 4. COUNT ALL IMAGES
# ==========================================

print("\nScanning images...")

image_extensions = {".jpg", ".jpeg"}

for image_path in IMAGES_DIR.rglob("*"):
    if image_path.is_file() and image_path.suffix.lower() in image_extensions:
        total_images += 1

# ==========================================
# 5. INSPECT XML ANNOTATIONS
# ==========================================

print("Scanning XML annotations...")

for xml_path in ANNOTATIONS_DIR.rglob("*.xml"):

    total_xml += 1

    try:
        root = ET.parse(xml_path).getroot()

    except (ET.ParseError, OSError):
        unreadable_xml += 1
        continue

    # Read dimensions declared in XML
    size = root.find("size")

    xml_width = None
    xml_height = None

    if size is not None:
        xml_width = size.findtext("width")
        xml_height = size.findtext("height")

    # Inspect every annotated object
    for obj in root.findall("object"):

        total_objects += 1

        class_name = obj.findtext("name")

        if class_name:
            class_distribution[class_name] += 1

        box = obj.find("bndbox")

        if box is None:
            missing_bbox += 1
            continue

        try:
            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))

        except (TypeError, ValueError):
            invalid_boxes += 1
            continue

        # Check coordinate ordering
        if xmin >= xmax or ymin >= ymax:
            invalid_boxes += 1

        # Check coordinates against XML dimensions
        if xml_width and xml_height:
            try:
                width = float(xml_width)
                height = float(xml_height)

                if (
                    xmin < 0
                    or ymin < 0
                    or xmax > width
                    or ymax > height
                ):
                    dimension_mismatches += 1

            except ValueError:
                pass

# ==========================================
# 6. INSPECT TRAIN / VAL / TEST FILES
# ==========================================

print("\nChecking dataset splits...")

split_names = ["train.txt", "val.txt", "test.txt"]

for split_name in split_names:

    split_path = DATASET_DIR / split_name

    if not split_path.is_file():
        print(f"{split_name}: NOT FOUND")
        continue

    with split_path.open("r", encoding="utf-8") as file:
        entries = [
            line.strip()
            for line in file
            if line.strip()
        ]

    print(f"\n{split_name}")
    print("Number of entries:", len(entries))
    print("First 5 entries:")

    for entry in entries[:5]:
        print(" ", entry)

# ==========================================
# 7. PRINT DATASET AUDIT REPORT
# ==========================================

print("\n" + "=" * 45)
print("          IDD DATASET AUDIT REPORT")
print("=" * 45)

print("\nDATASET COUNTS")
print("-" * 30)

print("Total images:", total_images)
print("Total XML annotations:", total_xml)
print("Total annotated objects:", total_objects)

print("\nANNOTATION QUALITY")
print("-" * 30)

print("Unreadable XML files:", unreadable_xml)
print("Invalid bounding boxes:", invalid_boxes)
print("Objects missing bounding boxes:", missing_bbox)
print("Boxes outside XML dimensions:", dimension_mismatches)

print("\nCLASS DISTRIBUTION")
print("-" * 30)

for class_name, count in class_distribution.most_common():
    print(f"{class_name}: {count}")

print("\n" + "=" * 45)
print("             AUDIT COMPLETE")
print("=" * 45)
