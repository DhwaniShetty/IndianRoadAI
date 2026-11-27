"""
Milestone 5 - model evaluation & error analysis.

Part A (official metrics): Ultralytics validation on the test split
        -> mAP@50, mAP@50-95, precision, recall, per class + confusion matrix and PR curves.
Part B (error analysis): our own matching on a sample of test images
        -> true positives, false positives and false negatives per class,
           recall by object size (small / medium / large) and by scene crowding,
           and images of the worst failures with boxes drawn, to study difficult Indian road scenes.

Usage (on C3, after training):
    python m5_evaluate.py --weights runs/idd_s640/weights/best.pt --out results/m5_s640
    # college video frames labeled in CVAT (images/ and labels/ side by side):
    python m5_evaluate.py --weights runs/idd_s640/weights/best.pt --images data/college_eval/images --out results/m5_college

Outputs (in --out):
    metrics.csv / metrics.txt     per-class P, R, mAP@50, mAP@50-95 and overall numbers + speed
    val/                          Ultralytics plots (confusion matrix, PR curve, ...)
    errors.csv / errors.txt       TP / FP / FN per class, recall by size and by crowding
    worst/                        images with most missed objects. green = found, red = missed, orange = false alarm
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

SIZE_BINS = [("small (<32px)", 0, 32 ** 2), ("medium (32-96px)", 32 ** 2, 96 ** 2),
             ("large (>96px)", 96 ** 2, float("inf"))]
CROWD_BINS = [("sparse (<10 objects)", 0, 10), ("normal (10-30)", 10, 31), ("crowded (>30)", 31, 10 ** 9)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gts, preds, thr=0.5):
    """gts: [(cls, box)], preds: [(cls, conf, box)]. Greedy by confidence, same class, IoU >= thr.
    Returns (tp_pairs, fp_preds, fn_gts) as index lists."""
    used, tp, fp = set(), [], []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        pc, _, pb = preds[pi]
        best, bj = thr, None
        for gi, (gc, gb) in enumerate(gts):
            if gi in used or gc != pc:
                continue
            v = iou(pb, gb)
            if v >= best:
                best, bj = v, gi
        if bj is None:
            fp.append(pi)
        else:
            used.add(bj)
            tp.append((pi, bj))
    fn = [gi for gi in range(len(gts)) if gi not in used]
    return tp, fp, fn


def read_yolo_labels(path, w, h):
    out = []
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                c, cx, cy, bw, bh = int(p[0]), *(float(v) for v in p[1:])
                out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def bin_of(value, bins):
    for name, lo, hi in bins:
        if lo <= value < hi:
            return name
    return bins[-1][0]


def label_path(img_path):
    parts = list(img_path.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/idd_yolo/idd.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--images", default=None, help="evaluate a folder instead (e.g. college frames)")
    ap.add_argument("--names", default="data/idd_yolo/classes.txt")
    ap.add_argument("--out", default="results/m5")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--sample", type=int, default=1000, help="images for error analysis")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence for error analysis")
    ap.add_argument("--worst", type=int, default=15)
    args = ap.parse_args()

    import cv2
    import yaml
    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    # ---------- dataset ----------
    if args.images:
        names = [l.strip() for l in Path(args.names).read_text().split("\n") if l.strip()]
        img_dir = Path(args.images).resolve()
        data_yaml = out / "eval_data.yaml"
        data_yaml.write_text(yaml.safe_dump({"path": str(img_dir.parent), "train": img_dir.name,
                                             "val": img_dir.name, "test": img_dir.name,
                                             "names": dict(enumerate(names))}))
        split = "test"
    else:
        data_yaml, split = Path(args.data), args.split
        cfg = yaml.safe_load(data_yaml.read_text())
        img_dir = Path(cfg["path"]) / cfg[split]
        names = [cfg["names"][k] for k in sorted(cfg["names"])]

    # ---------- Part A: official metrics ----------
    m = model.val(data=str(data_yaml), split=split, imgsz=args.imgsz, batch=16, device=args.device,
                  conf=0.001, iou=0.6, plots=True, project=str(out), name="val", exist_ok=True,
                  verbose=False)
    rows = []
    for i, c in enumerate(m.ap_class_index):
        rows.append([names[c], f"{m.box.p[i]:.3f}", f"{m.box.r[i]:.3f}",
                     f"{m.box.ap50[i]:.3f}", f"{m.box.ap[i]:.3f}"])
    rows.sort(key=lambda r: -float(r[3]))
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "mAP50", "mAP50-95"])
        w.writerows(rows)
        w.writerow(["ALL", f"{m.box.mp:.3f}", f"{m.box.mr:.3f}", f"{m.box.map50:.3f}", f"{m.box.map:.3f}"])
    sp = m.speed
    txt = [f"Model: {args.weights}", f"Data: {img_dir}  (split: {split})", "",
           f"mAP@50     : {m.box.map50:.3f}", f"mAP@50-95  : {m.box.map:.3f}",
           f"Precision  : {m.box.mp:.3f}", f"Recall     : {m.box.mr:.3f}",
           f"Speed      : {sp['preprocess']:.1f} ms pre + {sp['inference']:.1f} ms inference + "
           f"{sp['postprocess']:.1f} ms post per image", "",
           f"{'class':18s} {'P':>6s} {'R':>6s} {'mAP50':>7s} {'mAP50-95':>9s}"]
    txt += [f"{r[0]:18s} {r[1]:>6s} {r[2]:>6s} {r[3]:>7s} {r[4]:>9s}" for r in rows]
    (out / "metrics.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))

    # ---------- Part B: error analysis ----------
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(0).shuffle(imgs)
    imgs = imgs[:args.sample]
    per = defaultdict(Counter)                      # class -> tp/fp/fn
    size_hit, size_all = Counter(), Counter()
    crowd_hit, crowd_all = Counter(), Counter()
    worst = []
    for k in range(0, len(imgs), 32):
        chunk = imgs[k:k + 32]
        for path, r in zip(chunk, model.predict([str(p) for p in chunk], imgsz=args.imgsz,
                                                conf=args.conf, device=args.device, verbose=False)):
            h, w = r.orig_shape
            gts = read_yolo_labels(label_path(path), w, h)
            preds = [(int(c), float(s), tuple(b)) for b, c, s in
                     zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
            tp, fp, fn = match(gts, preds)
            crowd = bin_of(len(gts), CROWD_BINS)
            for _, gi in tp:
                c, b = gts[gi]
                per[names[c]]["TP"] += 1
                sb = bin_of((b[2] - b[0]) * (b[3] - b[1]), SIZE_BINS)
                size_hit[sb] += 1; size_all[sb] += 1
                crowd_hit[crowd] += 1; crowd_all[crowd] += 1
            for gi in fn:
                c, b = gts[gi]
                per[names[c]]["FN"] += 1
                size_all[bin_of((b[2] - b[0]) * (b[3] - b[1]), SIZE_BINS)] += 1
                crowd_all[crowd] += 1
            for pi in fp:
                per[names[preds[pi][0]]]["FP"] += 1
            worst.append((len(fn), path, gts, preds, tp, fp, fn))

    lines = [f"Error analysis on {len(imgs)} images (conf >= {args.conf}, IoU >= 0.5)", "",
             f"{'class':18s} {'TP':>6s} {'FP':>6s} {'FN':>6s} {'recall':>7s} {'precision':>9s}"]
    with open(out / "errors.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "TP", "FP", "FN", "recall", "precision"])
        for c in sorted(per, key=lambda c: -(per[c]["TP"] + per[c]["FN"])):
            tp_, fp_, fn_ = per[c]["TP"], per[c]["FP"], per[c]["FN"]
            rec = tp_ / (tp_ + fn_) if tp_ + fn_ else 0
            pre = tp_ / (tp_ + fp_) if tp_ + fp_ else 0
            wr.writerow([c, tp_, fp_, fn_, f"{rec:.3f}", f"{pre:.3f}"])
            lines.append(f"{c:18s} {tp_:6d} {fp_:6d} {fn_:6d} {rec:7.3f} {pre:9.3f}")
    lines += ["", "Recall by object size:"]
    lines += [f"  {n:22s} {size_hit[n] / size_all[n]:.3f}  ({size_all[n]} objects)"
              for n, _, _ in SIZE_BINS if size_all[n]]
    lines += ["", "Recall by scene crowding:"]
    lines += [f"  {n:22s} {crowd_hit[n] / crowd_all[n]:.3f}  ({crowd_all[n]} objects)"
              for n, _, _ in CROWD_BINS if crowd_all[n]]
    (out / "errors.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    wdir = out / "worst"
    wdir.mkdir(exist_ok=True)
    worst.sort(key=lambda x: -x[0])
    for nfn, path, gts, preds, tp, fp, fn in worst[:args.worst]:
        img = cv2.imread(str(path))
        for _, gi in tp:
            x1, y1, x2, y2 = map(int, gts[gi][1]); cv2.rectangle(img, (x1, y1), (x2, y2), (60, 180, 75), 2)
        for gi in fn:
            c, b = gts[gi]; x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 230), 2)
            cv2.putText(img, f"MISS {names[c]}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 230), 1)
        for pi in fp:
            c, _, b = preds[pi]; x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(img, f"FP {names[c]}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
        cv2.imwrite(str(wdir / f"{nfn:03d}miss_{path.name}"), img)
    print(f"\nSaved metrics, error analysis and {min(args.worst, len(worst))} worst images in {out}")


if __name__ == "__main__":
    main()
