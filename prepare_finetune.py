"""
Build the fine-tuning set from the corrected CVAT export (college frames) + a slice of IDD.

- College frames that are in the TEST set (data/college_test/images) are never used for training.
- Every other labelled college frame goes to training (class ids remapped CVAT -> IDD order).
- A random slice of IDD train images is mixed in so the model does not forget IDD
  (catastrophic forgetting); a slice of IDD val images is the validation set.
  The college test set stays untouched for the final, honest comparison.

Usage (C3, from ~/dhwani/IndianRoadAI):
    python prepare_finetune.py --export data/cvat_export2
    yolo train model=runs/idd_s960/weights/best.pt data=college_ft.yaml imgsz=960 epochs=30 \
         lr0=0.001 batch=8 workers=3 patience=8 project=$PWD/runs name=college_ft device=0
    yolo val model=runs/college_ft/weights/best.pt data=college.yaml imgsz=960 \
         project=$PWD/results name=m5_college_ft device=0
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import yaml


def idd_split(cfg, key):
    base = Path(cfg.get("path", "."))
    p = Path(cfg[key])
    return p if p.is_absolute() else base / p


def label_of(img):
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="unzipped CVAT YOLO 1.1 export with corrected labels")
    ap.add_argument("--frames", default="data/college_frames")
    ap.add_argument("--test", default="data/college_test/images")
    ap.add_argument("--idd", default="data/idd_yolo/idd.yaml")
    ap.add_argument("--idd-train", type=int, default=1500, help="IDD train images mixed in")
    ap.add_argument("--idd-val", type=int, default=500, help="IDD val images used for validation")
    ap.add_argument("--out", default="data/college_ft")
    a = ap.parse_args()
    random.seed(0)

    z = Path(a.export)
    cvat = [l.strip() for l in next(z.rglob("obj.names")).read_text().splitlines() if l.strip()]
    cfg = yaml.safe_load(open(a.idd))
    names = cfg["names"]
    idd = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    missing = [c for c in cvat if c not in idd]
    if missing:
        print("WARNING: CVAT classes not in IDD, their boxes are dropped:", missing)
    remap = {i: idd.index(c) for i, c in enumerate(cvat) if c in idd}

    test = {p.stem for p in Path(a.test).iterdir()} if Path(a.test).exists() else set()
    frames = {p.stem: p for p in Path(a.frames).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)

    n_college = boxes = skipped_test = empty = 0
    for lab in sorted(z.rglob("*.txt")):
        if lab.name in ("obj.names", "obj.data", "train.txt") or lab.stem not in frames:
            continue
        if lab.stem in test:
            skipped_test += 1
            continue
        lines = []
        for l in lab.read_text().splitlines():
            p = l.split()
            if p and int(p[0]) in remap:
                lines.append(" ".join([str(remap[int(p[0])])] + p[1:]))
        if not lines:
            empty += 1
        img = frames[lab.stem]
        (out / "images/train").mkdir(parents=True, exist_ok=True)
        (out / "labels/train").mkdir(parents=True, exist_ok=True)
        shutil.copy(img, out / "images/train" / img.name)
        (out / "labels/train" / (lab.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_college += 1
        boxes += len(lines)

    for key, n, split in (("train", a.idd_train, "train"), ("val", a.idd_val, "val")):
        imgs = sorted(p for p in idd_split(cfg, key).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        for img in random.sample(imgs, min(n, len(imgs))):
            name = "idd_" + img.name
            link(img, out / "images" / split / name)
            lab = label_of(img)
            dst = out / "labels" / split / ("idd_" + img.stem + ".txt")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(lab, dst) if lab.exists() else dst.write_text("")

    Path("college_ft.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(idd)))
    print(f"College train frames: {n_college} ({boxes} boxes, {empty} empty) | "
          f"test frames kept out: {skipped_test}")
    print(f"IDD mixed in: {a.idd_train} train, {a.idd_val} val -> {out}, college_ft.yaml")


if __name__ == "__main__":
    main()
