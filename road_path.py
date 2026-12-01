"""
Road-following ego path (replaces the fixed trapezoid lane).

1. A segmentation model (SegFormer trained on Cityscapes, class 0 = road) labels every pixel.
2. Keep the road region connected to the area just in front of the car (bottom centre).
3. Walk up the image row by row, following the road: each row's road centre gives a curved
   centre-line that bends with the road.
4. The ego path starts at the car (image centre at the bottom) and follows that centre-line,
   with a lane width that narrows with distance (perspective). Result: a curved polygon + mask.

Usage (C3):
    uv pip install transformers          # once
    python road_path.py --source data/env_videos/own_drive_part.mp4
        -> results/road_path/<clip>_road_path.mp4   (road in green, ego path in blue)
    Options: --model nvidia/segformer-b2-finetuned-cityscapes-1024-1024  (slower, more accurate)
             --every 2   (segment every 2nd frame, reuse in between: faster)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROAD = 0                     # Cityscapes train id for "road"


class RoadSegmenter:
    def __init__(self, model_name="nvidia/segformer-b0-finetuned-cityscapes-1024-1024", device="cuda",
                 width=768):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.proc = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.width = width

    def road_mask(self, bgr):
        """bgr frame -> uint8 mask (1 = road) at the frame's own size."""
        h, w = bgr.shape[:2]
        sh = round(h * self.width / w)
        small = cv2.cvtColor(cv2.resize(bgr, (self.width, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        inp = self.proc(images=small, return_tensors="pt", do_resize=False)["pixel_values"].to(self.device)
        if self.device == "cuda":
            inp = inp.half()
        with self.torch.no_grad():
            logits = self.model(pixel_values=inp).logits            # (1, 19, sh/4, w/4)
        lab = logits.argmax(1)[0].byte().cpu().numpy()
        mask = (lab == ROAD).astype(np.uint8)
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def ego_path(mask, lane_bottom=0.20, min_width=0.02, step=4, smooth=9):
    """
    mask: road mask (1 = road), HxW.  Returns (polygon Nx2 int, path mask HxW) or (None, None).
    lane_bottom: half-width of the ego path at the image bottom, as a fraction of W.
    """
    h, w = mask.shape
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, comp = cv2.connectedComponents(m)
    if n <= 1:
        return None, None
    band = comp[int(0.85 * h):, int(0.35 * w):int(0.65 * w)]       # area just in front of the car
    ids, counts = np.unique(band[band > 0], return_counts=True)
    if len(ids) == 0:
        return None, None
    road = (comp == ids[np.argmax(counts)])

    # follow the road upwards: in each row take the road run that contains the previous centre
    rows, centres = [], []
    x = w // 2
    for y in range(h - 1, 0, -step):
        xs = np.flatnonzero(road[y])
        if len(xs) < min_width * w:
            break
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        best = min(runs, key=lambda r: 0 if r[0] <= x <= r[-1] else min(abs(r[0] - x), abs(r[-1] - x)))
        if len(best) < min_width * w or (not best[0] <= x <= best[-1] and
                                         min(abs(best[0] - x), abs(best[-1] - x)) > 0.1 * w):
            break
        x = int((best[0] + best[-1]) / 2)
        rows.append(y)
        centres.append(x)
    if len(rows) < 6:
        return None, None
    rows, centres = np.array(rows), np.array(centres, float)
    if len(centres) >= smooth:                                       # smooth the centre-line
        k = np.ones(smooth) / smooth
        centres = np.convolve(np.pad(centres, smooth // 2, mode="edge"), k, mode="valid")

    y_top, y_bot = rows[-1], rows[0]
    t = (rows - y_top) / max(1, (y_bot - y_top))                     # 1 at bottom, 0 at the far end
    offset = w / 2 - centres[0]                                       # the car is at the image centre
    path_c = centres + offset * t                                     # start at the car, follow the road
    half = np.maximum(2, lane_bottom * w * t)                         # narrows with distance
    left = np.stack([path_c - half, rows], 1)
    right = np.stack([path_c + half, rows], 1)
    poly = np.vstack([left, right[::-1]]).astype(np.int32)
    pmask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(pmask, [poly], 1)
    pmask &= road.astype(np.uint8)                                    # never leave the road
    return poly, pmask


def draw(frame, mask, poly):
    out = frame.copy()
    green = np.zeros_like(frame)
    green[mask > 0] = (60, 200, 60)
    out = cv2.addWeighted(out, 1.0, green, 0.25, 0)
    if poly is not None:
        layer = out.copy()
        cv2.fillPoly(layer, [poly], (255, 200, 80))
        out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
        cv2.polylines(out, [poly], True, (255, 200, 80), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")
    ap.add_argument("--every", type=int, default=1, help="segment every Nth frame")
    ap.add_argument("--out", default="results/road_path")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    src = Path(a.source)
    if not src.exists():
        raise SystemExit(f"Video file not found: {src}")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0
    seg = RoadSegmenter(a.model)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer, n, found = None, 0, 0
    mask = poly = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])))
        if n % a.every == 0:
            mask = seg.road_mask(frame)
            poly, _ = ego_path(mask)
        found += poly is not None
        view = draw(frame, mask, poly)
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / f"{src.stem}_road_path.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, view.shape[1::-1])
        writer.write(view)
        if a.show:
            cv2.imshow("road path", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    writer.release()
    print(f"Frames: {n} | ego path found in {found} ({found / max(1, n):.0%})")
    print(f"Saved {out_dir / (src.stem + '_road_path.mp4')}")


if __name__ == "__main__":
    main()
