"""
Milestone 5 helper - extract frames from the college road video for labeling in CVAT.

Usage:
    python extract_frames.py --video college_road.mp4 --out data/college_frames --every 1.0
    python extract_frames.py --video college_road.mp4 --out data/college_frames --every 0.5 --max 500

--every   seconds between saved frames (1.0 = one frame per second)
--max     stop after this many frames (300-500 is enough for evaluation)

Saves JPGs named <video>_<frame number>.jpg, ready to upload as one CVAT task.
Label them in CVAT with the SAME 12 class names as data/idd_yolo/classes.txt and
export as "YOLO 1.1" -> that export can be evaluated directly with m5_evaluate.py.
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--max", type=int, default=500)
    ap.add_argument("--max-side", type=int, default=1280, help="resize like the IDD training data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * args.every))
    stem = Path(args.video).stem
    print(f"{args.video}: {total} frames at {fps:.1f} fps -> saving every {step}th frame")

    saved, n = 0, 0
    while saved < args.max:
        ok, frame = cap.read()
        if not ok:
            break
        if n % step == 0:
            h, w = frame.shape[:2]
            s = min(1.0, args.max_side / max(h, w))
            if s < 1.0:
                frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{stem}_{n:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        n += 1
    cap.release()
    print(f"Saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
