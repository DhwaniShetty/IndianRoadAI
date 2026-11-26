"""
Milestone 2 - IDD Detection: data cleaning & split finalization.
Runs on CPU (laptop is fine). Never modifies the original dataset.

Usage:
    python m2_clean.py --root "D:/IDD_Detection" --out "D:/idd_m2"

Expected layout (standard IDD Detection):
    root/
      JPEGImages/<...>/<id>.jpg
      Annotations/<...>/<id>.xml
      train.txt  val.txt  test.txt     (ids relative to JPEGImages, no extension)

Outputs (in --out):
    report.txt                 summary of everything found
    box_fixes.csv              every box that was clipped or dropped
    Annotations_clean/         cleaned copy of all XMLs (same folder structure)
    splits/train.txt val.txt test.txt   final locked splits
"""
import argparse
import csv
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

MIN_SIDE = 4  # boxes smaller than this (px) in width or height are dropped


def read_split(path):
    if not path.exists():
        return []
    ids = []
    for line in path.read_text().splitlines():
        line = line.strip().replace("\\", "/")
        if not line:
            continue
        for ext in (".jpg", ".png", ".xml"):
            if line.endswith(ext):
                line = line[: -len(ext)]
        ids.append(line)
    return ids


def image_size(xml_root, img_path):
    size = xml_root.find("size")
    if size is not None:
        try:
            w = int(float(size.findtext("width")))
            h = int(float(size.findtext("height")))
            if w > 0 and h > 0:
                return w, h
        except (TypeError, ValueError):
            pass
    try:  # fallback: read the image header
        from PIL import Image
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return None


def clean_xml(xml_path, img_path, out_path, fixes, class_counts):
    """Returns number of objects kept, or None if XML is unreadable."""
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return None
    root = tree.getroot()
    wh = image_size(root, img_path)
    kept = 0
    for i, obj in enumerate(list(root.findall("object"))):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError):
            fixes.append([str(xml_path), i, name, "", "", "dropped", "missing/invalid coords"])
            root.remove(obj)
            continue
        old = (x1, y1, x2, y2)
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        if wh:
            w, h = wh
            x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
            y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
        new = (x1, y1, x2, y2)
        if (x2 - x1) < MIN_SIDE or (y2 - y1) < MIN_SIDE:
            fixes.append([str(xml_path), i, name, old, new, "dropped",
                          f"smaller than {MIN_SIDE}px after fix"])
            root.remove(obj)
            continue
        if new != old:
            reason = "swapped/outside image" if wh else "swapped"
            fixes.append([str(xml_path), i, name, old, new, "fixed", reason])
            for k, v in zip(("xmin", "ymin", "xmax", "ymax"), new):
                bb.find(k).text = str(int(round(v)))
        class_counts[name] += 1
        kept += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path)
    return kept


def sequence_of(img_id):
    # frames from the same drive sequence share a parent folder
    return str(Path(img_id).parent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="IDD_Detection folder")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    img_dir, ann_dir = root / "JPEGImages", root / "Annotations"
    clean_dir = out / "Annotations_clean"
    out.mkdir(parents=True, exist_ok=True)

    splits = {s: read_split(root / f"{s}.txt") for s in ("train", "val", "test")}
    report = []
    log = lambda s="": (print(s), report.append(s))

    # ---------- 1. where are the images without XML? ----------
    log("=== 1. Split check ===")
    status = {}
    for s, ids in splits.items():
        no_img = [i for i in ids if not (img_dir / f"{i}.jpg").exists()
                  and not (img_dir / f"{i}.png").exists()]
        no_xml = [i for i in ids if not (ann_dir / f"{i}.xml").exists()]
        status[s] = (len(ids), len(no_img), len(no_xml))
        log(f"{s:5s}: {len(ids):6d} ids | missing image: {len(no_img):5d} | missing XML: {len(no_xml):5d}")

    all_split_ids = {i for ids in splits.values() for i in ids}
    all_imgs = {str(p.relative_to(img_dir).with_suffix("")).replace("\\", "/")
                for p in img_dir.rglob("*") if p.suffix.lower() in (".jpg", ".png")}
    log(f"Images on disk: {len(all_imgs)} | not listed in any split: {len(all_imgs - all_split_ids)}")

    test_unlabeled = splits["test"] and status["test"][2] == status["test"][0]
    log()

    # ---------- 2. clean boxes ----------
    log("=== 2. Box cleaning ===")
    fixes, class_counts = [], Counter()
    empty, unreadable, objs_per_split = [], [], defaultdict(int)
    labeled = {}
    for s in ("train", "val", "test"):
        labeled[s] = []
        for i in splits[s]:
            xml = ann_dir / f"{i}.xml"
            if not xml.exists():
                continue
            img = img_dir / f"{i}.jpg"
            n = clean_xml(xml, img, clean_dir / f"{i}.xml", fixes, class_counts)
            if n is None:
                unreadable.append(i)
                continue
            if n == 0:
                empty.append(i)
            objs_per_split[s] += n
            labeled[s].append(i)

    with open(out / "box_fixes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["xml", "obj_index", "class", "old_box", "new_box", "action", "reason"])
        w.writerows(fixes)
    acts = Counter(r[5] for r in fixes)
    log(f"Boxes fixed: {acts['fixed']} | dropped: {acts['dropped']}  (details in box_fixes.csv)")
    log(f"Unreadable XML: {len(unreadable)}")
    log(f"XMLs with zero objects after cleaning: {len(empty)}  (kept as background images)")
    log(f"Objects kept: {sum(class_counts.values())}  per split: {dict(objs_per_split)}")
    log("Classes:")
    for c, n in class_counts.most_common():
        log(f"  {c:20s} {n}")
    log()

    # ---------- 3. final splits ----------
    log("=== 3. Final splits ===")
    if test_unlabeled:
        log("Official test has no labels -> official val becomes TEST, "
            f"{args.val_frac:.0%} of train (by drive sequence) becomes VAL.")
        seqs = sorted({sequence_of(i) for i in labeled["train"]})
        random.Random(args.seed).shuffle(seqs)
        val_seqs = set(seqs[: max(1, int(len(seqs) * args.val_frac))])
        final = {
            "train": [i for i in labeled["train"] if sequence_of(i) not in val_seqs],
            "val": [i for i in labeled["train"] if sequence_of(i) in val_seqs],
            "test": labeled["val"],
        }
    else:
        log("Test split has labels -> keeping official splits.")
        final = labeled

    (out / "splits").mkdir(exist_ok=True)
    for s, ids in final.items():
        (out / "splits" / f"{s}.txt").write_text("\n".join(ids) + "\n")
        log(f"{s:5s}: {len(ids)} images")

    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nDone. Outputs in {out}")


if __name__ == "__main__":
    main()
