"""
Dataset report - charts and Indian-road statistics for the cleaned IDD (YOLO format).
Runs on the laptop (CPU, a few minutes). For the guide review: "dataset and classification".

Usage:
    python dataset_report.py --data "data\\idd_yolo" --out "results\\dataset_report"

Outputs (in --out):
    1_class_distribution.png   objects per class (train / val / test)
    2_objects_per_image.png    how crowded the scenes are
    3_object_sizes.png         small / medium / large objects per class
    4_class_samples.png        example crops of every class
    summary.txt                all numbers, incl. Indian-road scenario statistics
"""
import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val", "test")
TWO_WHEELER = {"motorcycle", "bicycle", "rider"}
VULNERABLE = {"person", "rider", "bicycle", "animal"}


def load(data):
    classes = [l.strip() for l in (data / "classes.txt").read_text().split("\n") if l.strip()]
    per_img = {}   # (split, stem) -> list of (cls_name, w_px, h_px, cx, cy, bw, bh)
    for s in SPLITS:
        for lbl in sorted((data / "labels" / s).glob("*.txt")):
            objs = []
            for line in lbl.read_text().split("\n"):
                p = line.split()
                if len(p) == 5:
                    objs.append((classes[int(p[0])], *(float(v) for v in p[1:])))
            per_img[(s, lbl.stem)] = objs
    return classes, per_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="idd_yolo folder")
    ap.add_argument("--out", default="results/dataset_report")
    ap.add_argument("--size-sample", type=int, default=3000, help="images read to get pixel sizes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    classes, per_img = load(data)
    print(f"{len(per_img)} label files, {len(classes)} classes")

    # ---------- counts ----------
    cls_split = {s: Counter() for s in SPLITS}
    imgs_with = Counter()
    n_objs = []
    for (s, _), objs in per_img.items():
        cls_split[s].update(o[0] for o in objs)
        imgs_with.update(set(o[0] for o in objs))
        n_objs.append(len(objs))
    total = Counter()
    for s in SPLITS:
        total.update(cls_split[s])
    n_img, n_box = len(per_img), sum(total.values())
    order = [c for c, _ in total.most_common()]

    # 1. class distribution
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    colors = {"train": "#2a6f97", "val": "#f4a259", "test": "#8cb369"}
    for s in SPLITS:
        v = np.array([cls_split[s][c] for c in order])
        ax.bar(x, v, bottom=bottom, label=s, color=colors[s])
        bottom += v
    for i, c in enumerate(order):
        ax.text(i, bottom[i], f"{int(bottom[i]):,}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, order, rotation=35, ha="right")
    ax.set_ylabel("Number of objects")
    ax.set_title(f"IDD objects per class ({n_box:,} objects, {n_img:,} images)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "1_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. objects per image
    arr = np.array(n_objs)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(arr, bins=range(0, min(arr.max(), 100) + 2), color="#2a6f97")
    ax.axvline(arr.mean(), color="#c0392b", ls="--", label=f"mean {arr.mean():.1f}")
    ax.set_xlabel("Objects in one image")
    ax.set_ylabel("Number of images")
    ax.set_title("How crowded are Indian road scenes?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "2_objects_per_image.png", dpi=150)
    plt.close(fig)

    # 3. object sizes (needs image size -> read a sample of image headers)
    keys = list(per_img)
    rng.shuffle(keys)
    size_bins = defaultdict(Counter)
    for s, stem in keys[:args.size_sample]:
        img = cv2.imread(str(data / "images" / s / f"{stem}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        for c, cx, cy, bw, bh in per_img[(s, stem)]:
            area = bw * W * bh * H
            size_bins[c]["small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"] += 1
    fig, ax = plt.subplots(figsize=(11, 5))
    left = np.zeros(len(order))
    for b, col in (("small", "#c0392b"), ("medium", "#f4a259"), ("large", "#2a6f97")):
        frac = np.array([size_bins[c][b] / max(1, sum(size_bins[c].values())) for c in order])
        ax.barh(order, frac, left=left, color=col, label=b)
        left += frac
    ax.invert_yaxis()
    ax.set_xlabel("Share of objects")
    ax.set_title("Object size per class (small < 32 px, large > 96 px, at 1280 px image width)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "3_object_sizes.png", dpi=150)
    plt.close(fig)

    # 4. sample crops per class
    n_show = 8
    crops = defaultdict(list)
    for s, stem in keys:
        if all(len(crops[c]) >= n_show for c in order):
            break
        objs = [o for o in per_img[(s, stem)] if len(crops[o[0]]) < n_show]
        if not objs:
            continue
        img = cv2.imread(str(data / "images" / s / f"{stem}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        for c, cx, cy, bw, bh in objs:
            if bw * W < 28 or bh * H < 28 or len(crops[c]) >= n_show:
                continue
            x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
            x2, y2 = int((cx + bw / 2) * W), int((cy + bh / 2) * H)
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size:
                crops[c].append(cv2.cvtColor(cv2.resize(crop, (96, 96)), cv2.COLOR_BGR2RGB))
    fig, axes = plt.subplots(len(order), n_show, figsize=(n_show * 1.3, len(order) * 1.35))
    for i, c in enumerate(order):
        for j in range(n_show):
            a = axes[i, j]
            a.axis("off")
            if j < len(crops[c]):
                a.imshow(crops[c][j])
        axes[i, 0].text(-10, 48, c, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(left=0.16, wspace=0.05, hspace=0.08)
    fig.savefig(out / "4_class_samples.png", dpi=130)
    plt.close(fig)

    # ---------- summary ----------
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    two_w = sum(total[c] for c in TWO_WHEELER)
    vru = sum(total[c] for c in VULNERABLE)
    crowded = int((arr > 30).sum())
    sm = sum(size_bins[c]["small"] for c in size_bins)
    all_sz = sum(sum(v.values()) for v in size_bins.values())
    lines = [
        "IDD dataset report (after cleaning, YOLO format)", "",
        f"Images: {n_img:,}   Objects: {n_box:,}   Classes: {len(classes)}",
        "Split (images): " + ", ".join(f"{s} {sum(1 for k in per_img if k[0] == s):,}" for s in SPLITS),
        "", "Objects per class (all splits) and share of images containing it:",
    ]
    lines += [f"  {c:18s} {total[c]:8,d}  ({pct(total[c], n_box):>6s} of objects, in {pct(imgs_with[c], n_img):>6s} of images)"
              for c in order]
    lines += ["", "Scene crowding:",
              f"  Average objects per image: {arr.mean():.1f}  (median {np.median(arr):.0f}, max {arr.max()})",
              f"  Crowded images (> 30 objects): {crowded:,} ({pct(crowded, n_img)})",
              f"  Small objects (< 32 px, sample of {min(args.size_sample, n_img):,} images): {pct(sm, all_sz)}",
              "", "Indian road scenario statistics:",
              f"  Two-wheelers + riders (motorcycle, bicycle, rider): {pct(two_w, n_box)} of all objects",
              f"  Vulnerable road users (person, rider, bicycle, animal): {pct(vru, n_box)} of all objects",
              f"  Images with an autorickshaw: {pct(imgs_with['autorickshaw'], n_img)}",
              f"  Images with an animal on/near the road: {pct(imgs_with['animal'], n_img)}",
              f"  Images with a pedestrian: {pct(imgs_with['person'], n_img)}",
              f"  'vehicle fallback' (unusual vehicles: tractors, carts, ...): {pct(total['vehicle fallback'], n_box)} of objects",
              "", "Class imbalance:",
              f"  Largest class {order[0]} ({total[order[0]]:,}) vs smallest {order[-1]} ({total[order[-1]]:,}): "
              f"{total[order[0]] / max(1, total[order[-1]]):.0f}x"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved 4 charts and summary.txt in {out}")


if __name__ == "__main__":
    main()
