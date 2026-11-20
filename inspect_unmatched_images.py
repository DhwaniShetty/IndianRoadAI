
from pathlib import Path
import cv2

DATASET_DIR = Path(
    r"C:\Users\Dhwani Shetty\Downloads\idd-detection\IDD_Detection"
)

IMAGES_DIR = DATASET_DIR / "JPEGImages"
ANNOTATIONS_DIR = DATASET_DIR / "Annotations"

unmatched_entries = [
    "highquality_16k/BLR-2018-05-03_14-15-50_sideRight_left/0001860",
    "highquality_16k/BLR-2018-05-03_14-26-52_rearNear_left/0003345",
    "highquality_16k/BLR-2018-06-19-06-21-44_part_59/0001424",
    "highquality_16k/BLR-2018-06-19-06-21-44_part_8/0001450",
    "sideLeft/BLR-2018-04-26_13-40-01_sideLeft/0008100",
    "sideLeft/BLR-2018-05-22_11-44-09_sideLeft/000645_r",
    "sideRight/BLR-2018-05-17_15-32-49_sideRight/000324_r",
    "sideRight/BLR-2018-05-23_13-06-51_sideRight/0010680",
]

print("\nUNMATCHED IMAGE INSPECTION")
print("=" * 50)

for entry in unmatched_entries:

    relative_path = Path(entry)

    image_path = IMAGES_DIR / relative_path.with_suffix(".jpg")

    xml_path = ANNOTATIONS_DIR / relative_path.with_suffix(".xml")

    print("\nImage:", image_path)
    print("Image exists:", image_path.is_file())
    print("XML exists:", xml_path.is_file())

    if not image_path.is_file():
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print("Image could not be decoded.")
        continue

    height, width = image.shape[:2]

    print("Image dimensions:", width, "x", height)

print("\nINSPECTION COMPLETE")
