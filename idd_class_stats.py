"""Count object classes in IDD Detection annotations (Pascal VOC XML)."""
import argparse, csv, collections
import xml.etree.ElementTree as ET
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--ann_dir", required=True, help="Path to IDD_Detection/Annotations")
p.add_argument("--out", default="results/idd_class_counts.csv")
args = p.parse_args()

counts, n_files = collections.Counter(), 0
for xml_file in Path(args.ann_dir).rglob("*.xml"):
    n_files += 1
    for obj in ET.parse(xml_file).getroot().iter("object"):
        counts[obj.findtext("name", "unknown").strip()] += 1

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "count"])
    w.writerows(counts.most_common())

print(f"{n_files} annotation files, {sum(counts.values())} objects, {len(counts)} classes")
for c, n in counts.most_common():
    print(f"{c:20s} {n}")