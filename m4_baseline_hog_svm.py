"""
Milestone 4 (ML part) - classical baseline: HOG features + linear SVM.
Runs on CPU (laptop). Gives the "ML way" result to compare against YOLO (the "DL way").

Task: classify image patches from IDD into road-user classes + background.
    Classes: car, motorcycle, person, autorickshaw, background
    Patches are cut from the CLEANED annotations (m2_clean.py output), same splits as YOLO.

Usage:
    pip install scikit-learn matplotlib
    python m4_baseline_hog_svm.py --root "data\\idd-detection\\IDD_Detection" --m2 "data\\idd_m2" --out "results\\m4_hog_svm"

Outputs (in --out):
    report.txt              accuracy, per-class precision/recall/F1, speed
    confusion_matrix.png    for the report
    samples.png             example patches per class (check by eye)
"""
import argparse
import random
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["car", "motorcycle", "person", "autorickshaw"]
BG = "background"
PATCH = 64          # every patch is resized to 64x64 before HOG
MIN_SIDE = 24       # skip objects smaller than this (too blurry for HOG)


def hog_numpy(img, cell=8, bins=9, block=2, eps=1e-6):
    """HOG written out in NumPy (same settings as OpenCV's default-style HOG):
    8x8-pixel cells, 9 unsigned orientation bins (0-180 deg), 2x2-cell blocks with
    stride 1 cell, L2-Hys normalisation. 64x64 patch -> 7*7 blocks * 36 = 1764 features."""
    img = img.astype(np.float32)
    gx = np.zeros_like(img); gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    # soft-assign each pixel's magnitude to its two nearest orientation bins
    pos = ang / (180.0 / bins) - 0.5
    lo = np.floor(pos).astype(int)
    w_hi = pos - lo
    lo %= bins
    hi = (lo + 1) % bins
    ch, cw = img.shape[0] // cell, img.shape[1] // cell
    hist = np.zeros((ch, cw, bins), np.float32)
    cy = (np.arange(img.shape[0]) // cell)[:, None].repeat(img.shape[1], 1)
    cx = (np.arange(img.shape[1]) // cell)[None, :].repeat(img.shape[0], 0)
    np.add.at(hist, (cy, cx, lo), mag * (1 - w_hi))
    np.add.at(hist, (cy, cx, hi), mag * w_hi)
    feats = []
    for by in range(ch - block + 1):
        for bx in range(cw - block + 1):
            v = hist[by:by + block, bx:bx + block].ravel()
            v = v / np.sqrt((v ** 2).sum() + eps)
            v = np.minimum(v, 0.2)                       # L2-Hys clipping
            feats.append(v / np.sqrt((v ** 2).sum() + eps))
    return np.concatenate(feats)


def read_boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    out = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        out.append(((obj.findtext("name") or "").strip(),
                    *(int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def collect(ids, root, m2, per_class, rng):
    """Cut up to per_class patches per class (+ background) from the given image ids."""
    patches, labels = defaultdict(list), []
    rng.shuffle(ids)
    need = {c: per_class for c in CLASSES + [BG]}
    for img_id in ids:
        if all(v <= 0 for v in need.values()):
            break
        boxes = read_boxes(m2 / "Annotations_clean" / f"{img_id}.xml")
        wanted = [b for b in boxes if b[0] in CLASSES and need[b[0]] > 0
                  and (b[3] - b[1]) >= MIN_SIDE and (b[4] - b[2]) >= MIN_SIDE]
        if not wanted and need[BG] <= 0:
            continue
        img = cv2.imread(str(root / "JPEGImages" / f"{img_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        H, W = img.shape
        for cls, x1, y1, x2, y2 in wanted:
            if need[cls] <= 0:
                continue
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size:
                patches[cls].append(cv2.resize(crop, (PATCH, PATCH), interpolation=cv2.INTER_AREA))
                need[cls] -= 1
        # one or two background patches per image, not overlapping any object
        for _ in range(2):
            if need[BG] <= 0:
                break
            s = rng.randint(48, 192)
            if W <= s or H <= s:
                continue
            x, y = rng.randint(0, W - s), rng.randint(int(H * 0.3), H - s)
            cand = (x, y, x + s, y + s)
            if all(iou(cand, b[1:]) < 0.05 for b in boxes):
                patches[BG].append(cv2.resize(img[y:y + s, x:x + s], (PATCH, PATCH)))
                need[BG] -= 1
    X, y = [], []
    for k, cls in enumerate(CLASSES + [BG]):
        X += patches[cls]
        y += [k] * len(patches[cls])
    return X, np.array(y), {c: len(patches[c]) for c in CLASSES + [BG]}


def features(patches):
    return np.array([hog_numpy(p) for p in patches], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", default="results/m4_hog_svm")
    ap.add_argument("--train-per-class", type=int, default=3000)
    ap.add_argument("--test-per-class", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root, m2, out = Path(args.root), Path(args.m2), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    read = lambda s: [l for l in (m2 / "splits" / f"{s}.txt").read_text().split("\n") if l.strip()]
    rng = random.Random(args.seed)
    names = CLASSES + [BG]

    print("Cutting train patches...")
    Xtr_img, ytr, ntr = collect(read("train"), root, m2, args.train_per_class, rng)
    print(f"  {ntr}")
    print("Cutting test patches...")
    Xte_img, yte, nte = collect(read("test"), root, m2, args.test_per_class, rng)
    print(f"  {nte}")

    print("Computing HOG features...")
    Xtr, Xte = features(Xtr_img), features(Xte_img)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    print("Training linear SVM...")
    t = time.time()
    clf = LinearSVC(C=0.01, max_iter=5000, class_weight="balanced").fit(Xtr, ytr)
    train_s = time.time() - t

    t = time.time()
    feats = features(Xte_img[:500])
    clf.predict(scaler.transform(feats))
    ms_per_patch = (time.time() - t) / len(feats) * 1000

    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    labels = list(range(len(names)))
    rep = classification_report(yte, pred, labels=labels, target_names=names, digits=3,
                                zero_division=0)
    cm = confusion_matrix(yte, pred, labels=labels)

    lines = ["HOG + Linear SVM baseline (patch classification, IDD)",
             f"Train patches: {ntr}", f"Test patches:  {nte}",
             f"HOG features per patch: {Xtr.shape[1]}",
             f"Training time: {train_s:.1f} s", f"Speed (HOG + SVM): {ms_per_patch:.2f} ms per patch",
             f"\nAccuracy: {acc:.3f}\n", rep,
             "Note: this classifies already-cropped patches. It does not find objects in a full",
             "frame; doing that with sliding windows needs thousands of patches per frame, which",
             "is the main reason a deep detector (YOLO) is used for the real pipeline."]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 6))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"HOG + SVM on IDD patches (accuracy {acc:.1%})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    fig, axes = plt.subplots(len(names), 8, figsize=(10, 7))
    for i, cls in enumerate(names):
        idx = [k for k, v in enumerate(ytr) if v == i][:8]
        for j in range(8):
            axes[i, j].axis("off")
            if j < len(idx):
                axes[i, j].imshow(Xtr_img[idx[j]], cmap="gray")
        axes[i, 0].set_title(cls, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=120)
    print(f"\nSaved report, confusion matrix and samples in {out}")


if __name__ == "__main__":
    main()
