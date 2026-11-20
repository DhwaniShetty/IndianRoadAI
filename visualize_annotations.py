
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2

# ==================================================
# 1. DATASET PATHS
# ==================================================

DATASET_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

ANNOTATIONS_DIR = DATASET_DIR / "Annotations"
IMAGES_DIR = DATASET_DIR / "JPEGImages"

# ==================================================
# 2. SELECT IMAGE AND SEQUENCE
# ==================================================

target_filename = "0017760.jpg"

target_sequence = "BLR-2018-04-19_17-06-55_frontFar"

image_path = (
    IMAGES_DIR
    / "frontFar"
    / target_sequence
    / target_filename
)

annotation_dir = (
    ANNOTATIONS_DIR
    / "frontFar"
    / target_sequence
)

# ==================================================
# 3. CHECK IMAGE EXISTS
# ==================================================

if not image_path.is_file():
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Could not load image.")

print("\nIMAGE INFORMATION")
print("------------------------------")
print("Image path:", image_path)
print("Image dimensions:", image.shape)

# ==================================================
# 4. FIND AND COMPARE XML ANNOTATIONS
# ==================================================

xml_files = list(annotation_dir.glob("*.xml"))

if not xml_files:
    raise FileNotFoundError(
        f"No XML files found in {annotation_dir}"
    )

matching_annotations = []

print("\nANNOTATION COMPARISON")
print("==============================")

for xml_path in xml_files:

    try:
        root = ET.parse(xml_path).getroot()

    except ET.ParseError:
        print("Invalid XML:", xml_path.name)
        continue

    xml_filename = root.findtext("filename")

    if xml_filename != target_filename:
        continue

    matching_annotations.append((xml_path, root))

    print("\nXML FILE:", xml_path.name)
    print("XML FOLDER:", root.findtext("folder"))
    print("XML FILENAME:", xml_filename)

    size = root.find("size")

    if size is not None:
        print(
            "XML DIMENSIONS:",
            size.findtext("width"),
            "x",
            size.findtext("height")
        )

    objects = root.findall("object")

    print("TOTAL OBJECTS:", len(objects))

    for obj in objects:

        class_name = obj.findtext("name")
        box = obj.find("bndbox")

        if box is None:
            continue

        xmin = int(float(box.findtext("xmin")))
        ymin = int(float(box.findtext("ymin")))
        xmax = int(float(box.findtext("xmax")))
        ymax = int(float(box.findtext("ymax")))

        print("\nClass:", class_name)
        print(
            "Bounding box:",
            (xmin, ymin, xmax, ymax)
        )

# ==================================================
# 5. CHECK NUMBER OF MATCHING ANNOTATIONS
# ==================================================

print("\nTOTAL MATCHING ANNOTATIONS:",
      len(matching_annotations))

if not matching_annotations:
    raise FileNotFoundError(
        "No XML annotation references the selected image."
    )

# ==================================================
# 6. GENERATE SEPARATE VISUALIZATIONS
# ==================================================

for index, (xml_path, root) in enumerate(
    matching_annotations,
    start=1
):

    annotated_image = image.copy()

    for obj in root.findall("object"):

        class_name = obj.findtext("name")
        box = obj.find("bndbox")

        if box is None:
            continue

        xmin = int(float(box.findtext("xmin")))
        ymin = int(float(box.findtext("ymin")))
        xmax = int(float(box.findtext("xmax")))
        ymax = int(float(box.findtext("ymax")))

        # Validate bounding box coordinates
        height, width = annotated_image.shape[:2]

        if not (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            print(
                "Invalid bounding box in:",
                xml_path.name
            )
            continue

        # Draw bounding box
        cv2.rectangle(
            annotated_image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        # Draw class label
        cv2.putText(
            annotated_image,
            class_name,
            (xmin, max(ymin - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Save each annotation separately
    output_path = Path(
        f"comparison_{index}_{xml_path.stem}.jpg"
    )

    cv2.imwrite(
        str(output_path),
        annotated_image
    )

    print(
        "\nSaved visualization:",
        output_path.resolve()
    )

    # Display the visualization
    cv2.imshow(
        f"Annotation {index}: {xml_path.name}",
        annotated_image
    )

print("\nPress any key on an image window to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()

