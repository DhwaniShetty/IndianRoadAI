
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

# Dataset annotation directory
ANNOTATION_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection\Annotations"
)

# Store the results
class_counts = Counter()
total_xml_files = 0
total_objects = 0
invalid_boxes = 0
unreadable_files = 0

# Find all XML annotation files
xml_files = list(ANNOTATION_DIR.rglob("*.xml"))

print("Total XML files found:", len(xml_files))

# Process each XML file
for xml_file in xml_files:
    total_xml_files += 1

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Read every annotated object
        for obj in root.findall("object"):
            name = obj.findtext("name")

            if name is None:
                continue

            name = name.strip()
            class_counts[name] += 1
            total_objects += 1

            # Read bounding box coordinates
            box = obj.find("bndbox")

            if box is None:
                invalid_boxes += 1
                continue

            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))

            # Check bounding box validity
            if xmin >= xmax or ymin >= ymax:
                invalid_boxes += 1

    except Exception as error:
        unreadable_files += 1
        print("Could not read:", xml_file, error)

# Display the final report
print("\n========== DATASET REPORT ==========")

print("XML files processed:", total_xml_files)
print("Total annotated objects:", total_objects)
print("Invalid bounding boxes:", invalid_boxes)
print("Unreadable XML files:", unreadable_files)

print("\n========== CLASS DISTRIBUTION ==========")

for class_name, count in class_counts.most_common():
    print(class_name, ":", count)

print("\nDataset inspection complete!")
