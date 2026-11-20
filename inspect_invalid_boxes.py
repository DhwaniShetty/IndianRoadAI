
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2

# 1. Dataset locations
DATASET_ROOT = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

ANNOTATIONS_DIR = DATASET_ROOT / "Annotations"
IMAGES_DIR = DATASET_ROOT / "JPEGImages"

# 2. Store only annotations that need further inspection
suspicious_boxes = []
xml_dimension_mismatches = []
unreadable_xmls = 0

print("PASS 1: Inspecting XML annotations...")

# 3. Read every XML file without loading its image
for xml_path in ANNOTATIONS_DIR.rglob("*.xml"):
    try:
        root = ET.parse(xml_path).getroot()

        size = root.find("size")
        if size is None:
            continue

        xml_width = int(size.findtext("width", "0"))
        xml_height = int(size.findtext("height", "0"))

        relative_path = xml_path.relative_to(ANNOTATIONS_DIR)
        image_path = (IMAGES_DIR / relative_path).with_suffix(".jpg")

        for obj in root.findall("object"):
            box = obj.find("bndbox")
            if box is None:
                continue

            xmin = int(float(box.findtext("xmin", "0")))
            ymin = int(float(box.findtext("ymin", "0")))
            xmax = int(float(box.findtext("xmax", "0")))
            ymax = int(float(box.findtext("ymax", "0")))

            invalid_order = xmin >= xmax or ymin >= ymax

            outside_xml = (
                xmin < 0 or ymin < 0
                or xmax > xml_width or ymax > xml_height
            )

            if invalid_order or outside_xml:
                suspicious_boxes.append({
                    "xml": xml_path,
                    "image": image_path,
                    "box": (xmin, ymin, xmax, ymax),
                    "xml_size": (xml_width, xml_height),
                    "invalid_order": invalid_order,
                    "outside_xml": outside_xml
                })

    except Exception as error:
        unreadable_xmls += 1

print(f"XML files with unreadable errors: {unreadable_xmls}")
print(f"Suspicious bounding boxes found: {len(suspicious_boxes)}")

# 4. Load only images associated with suspicious annotations
print("\nPASS 2: Checking actual image dimensions...")

checked_images = {}
actual_dimension_mismatches = []
boxes_outside_actual_images = []

for item in suspicious_boxes:
    image_path = item["image"]

    if image_path not in checked_images:
        image = cv2.imread(str(image_path))

        if image is None:
            checked_images[image_path] = None
        else:
            height, width = image.shape[:2]
            checked_images[image_path] = (width, height)

    actual_size = checked_images[image_path]

    if actual_size is None:
        continue

    actual_width, actual_height = actual_size
    xml_width, xml_height = item["xml_size"]
    xmin, ymin, xmax, ymax = item["box"]

    if (xml_width, xml_height) != (actual_width, actual_height):
        actual_dimension_mismatches.append(item)

    if (
        xmin < 0 or ymin < 0
        or xmax > actual_width or ymax > actual_height
        or xmin >= xmax or ymin >= ymax
    ):
        boxes_outside_actual_images.append(item)

# 5. Print the final results
print("\n" + "=" * 55)
print("BOUNDING BOX INVESTIGATION RESULTS")
print("=" * 55)

print(f"Suspicious boxes from XML dimensions: {len(suspicious_boxes)}")
print(f"Images checked: {len(checked_images)}")
print(f"XML vs actual image dimension mismatches: {len(actual_dimension_mismatches)}")
print(f"Boxes invalid against actual image dimensions: {len(boxes_outside_actual_images)}")

print("\nFirst 20 boxes invalid against actual image dimensions:")

for item in boxes_outside_actual_images[:20]:
    print(f"\nXML: {item['xml']}")
    print(f"Image: {item['image']}")
    print(f"Bounding box: {item['box']}")
    print(f"XML dimensions: {item['xml_size']}")
    print(f"Actual dimensions: {checked_images[item['image']]}")

print("\nAUDIT COMPLETE")
