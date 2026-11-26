"""
Milestone 2 (part 2) - resize images, convert VOC -> YOLO, visual check, normalization stats.
Runs on CPU. Run AFTER m2_clean.py. Never modifies the original dataset.

Usage:
    python m2_prepare.py --root "D:/IDD_Detection" --m2 "D:/idd_m2" --out "D:/idd_yolo"

Inputs:
    --root   original IDD folder (for JPEGImages)
    --m2     output folder of m2_clean.py (Annotations_clean/ + splits/)

Outputs (in --out):
    images/{train,val,test}/*.jpg     resized, long side = --max-side
    labels/{train,val,test}/*.txt     YOLO format: class cx cy w h (normalized 0-1)
    classes.txt                       class id order (fixed, alphabetical)
    idd.yaml                          dataset config for Ultralytics YOLO
    check/*.jpg                       random images with boxes drawn, check by eye
    stats.txt                         per-split counts, class counts, mean/std
"""
import argparse
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val", "test")


def flat_name(img_id):
    # frontFar/BLR-xxx/000431 -> frontFar__BLR-xxx__000431
    return img_id.replace("/", "__")


def parse_xml(xml_path, merge_map=None):
    root = ET.parse(xml_path).getroot()
    objs = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        name = (obj.findtext("name") or "").strip()
        if merge_map:
            name = merge_map.get(name, name)
        objs.append((
            name,
            *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")),
        ))
    return objs


def process_one(task):
    """Resize one image and write its YOLO label. Returns (ok, class names) ."""
    img_id, split, root, m2, out, max_side, class_to_id, merge_map = task
    src = Path(root) / "JPEGImages" / f"{img_id}.jpg"
    if not src.exists():
        src = src.with_suffix(".png")
    img = cv2.imread(str(src))
    if img is None:
        return False, []
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    name = flat_name(img_id)
    cv2.imwrite(str(Path(out) / "images" / split / f"{name}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, 95])

    lines, names = [], []
    for cls, x1, y1, x2, y2 in parse_xml(Path(m2) / "Annotations_clean" / f"{img_id}.xml", merge_map):
        if cls not in class_to_id:
            continue
        # normalized against ORIGINAL size -> unaffected by resizing
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{class_to_id[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        names.append(cls)
    (Path(out) / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return True, names


def draw_check(out, classes, n, seed):
    """Draw YOLO labels back onto random resized images -> proves conversion is right."""
    check = out / "check"
    check.mkdir(exist_ok=True)
    imgs = sorted((out / "images" / "train").glob("*.jpg"))
    rng = random.Random(seed)
    colors = {i: tuple(int(c) for c in rng.sample(range(60, 256), 3)) for i in range(len(classes))}
    for p in rng.sample(imgs, min(n, len(imgs))):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        lbl = out / "labels" / "train" / f"{p.stem}.txt"
        for line in lbl.read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            c, cx, cy, bw, bh = int(c), float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            x1, y1, x2, y2 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[c], 2)
            cv2.putText(img, classes[c], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, colors[c], 1, cv2.LINE_AA)
        cv2.imwrite(str(check / p.name), img)


def mean_std(out, n, seed):
    """Per-channel mean/std (RGB, 0-1) on a sample of train images."""
    imgs = sorted((out / "images" / "train").glob("*.jpg"))
    s, s2, count = np.zeros(3), np.zeros(3), 0
    for p in random.Random(seed).sample(imgs, min(n, len(imgs))):
        x = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        x = x.reshape(-1, 3)
        s += x.sum(0)
        s2 += (x ** 2).sum(0)
        count += len(x)
    mean = s / count
    return mean, np.sqrt(s2 / count - mean ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--check", type=int, default=20, help="images to draw for visual check")
    ap.add_argument("--stats-sample", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge", default="",
                    help='merge rare classes, e.g. "caravan,train,trailer=vehicle fallback"')
    args = ap.parse_args()
    merge_map = {}
    if args.merge:
        src, dst = args.merge.split("=")
        merge_map = {s.strip(): dst.strip() for s in src.split(",")}
        print(f"Merging {list(merge_map)} -> '{dst.strip()}'")

    root, m2, out = Path(args.root), Path(args.m2), Path(args.out)
    splits = {s: [l for l in (m2 / "splits" / f"{s}.txt").read_text().split("\n") if l.strip()]
              for s in SPLITS}

    # fixed class order: every class seen in the cleaned labels, alphabetical
    classes = sorted({o[0] for ids in splits.values() for i in ids
                      for o in parse_xml(m2 / "Annotations_clean" / f"{i}.xml", merge_map)})
    class_to_id = {c: k for k, c in enumerate(classes)}
    print(f"{len(classes)} classes: {classes}")

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    report, counts = [], {}
    for s in SPLITS:
        tasks = [(i, s, str(root), str(m2), str(out), args.max_side, class_to_id, merge_map)
                 for i in splits[s]]
        ok, cls_count = 0, Counter()
        with ProcessPoolExecutor(args.workers) as ex:
            for k, (good, names) in enumerate(ex.map(process_one, tasks, chunksize=64), 1):
                ok += good
                cls_count.update(names)
                if k % 2000 == 0:
                    print(f"  {s}: {k}/{len(tasks)}")
        counts[s] = cls_count
        report.append(f"{s:5s}: {ok}/{len(tasks)} images written, {sum(cls_count.values())} boxes")
        print(report[-1])

    (out / "classes.txt").write_text("\n".join(classes) + "\n")
    names_yaml = "\n".join(f"  {k}: {c}" for k, c in enumerate(classes))
    (out / "idd.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names_yaml}\n")

    draw_check(out, classes, args.check, args.seed)
    mean, std = mean_std(out, args.stats_sample, args.seed)

    report.append("\nBoxes per class (train / val / test):")
    for c in sorted(classes, key=lambda c: -counts["train"][c]):
        report.append(f"  {c:16s} {counts['train'][c]:7d} {counts['val'][c]:7d} {counts['test'][c]:7d}")
    report.append(f"\nRGB mean (0-1): {np.round(mean, 4).tolist()}")
    report.append(f"RGB std  (0-1): {np.round(std, 4).tolist()}")
    (out / "stats.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report[3:]))
    print(f"\nDone. Open {out / 'check'} and confirm the boxes sit on the objects.")


if __name__ == "__main__":
    main()
    