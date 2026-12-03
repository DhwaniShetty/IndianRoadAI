"""
Stop-alert audit: are the STOP decisions real dangers or false alarms?

Reads a live_risk output video, finds every separate STOP episode (from the red decision banner
in the right panel), samples up to N of them, and saves a numbered grid of the frame in the
MIDDLE of each episode. You then mark each number as real (y) or false alarm (n).

Usage (C3):
    python stop_audit.py --video results/live_risk_trapezoid/own_drive_part_live.mp4 --name trapezoid
    python stop_audit.py --video results/live_risk/own_drive_part_live.mp4 --name roadpath
    -> results/stop_audit/<name>_grid.jpg  and  <name>_episodes.csv (number, start s, end s)

Then score:
    python stop_audit.py --score results/stop_audit/trapezoid_episodes.csv --marks "1y 2n 3y ..."
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np


def is_stop(frame):
    """Decision banner in the right panel is red for STOP (BGR ~ (40,40,230))."""
    h, w = frame.shape[:2]
    patch = frame[int(0.11 * h):int(0.17 * h), w - 500:w - 300].reshape(-1, 3).astype(int)
    b, g, r = np.median(patch, axis=0)
    return r > 150 and g < 110 and b < 110


def episodes(video, step=3):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    eps, start, i = [], None, 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            s = is_stop(f)
            if s and start is None:
                start = i
            elif not s and start is not None:
                eps.append((start, i))
                start = None
        i += 1
    if start is not None:
        eps.append((start, i))
    cap.release()
    return eps, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--name", default="run")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="results/stop_audit")
    ap.add_argument("--score")
    ap.add_argument("--marks", help='e.g. "1y 2n 3y"')
    a = ap.parse_args()

    if a.score:
        rows = list(csv.DictReader(open(a.score)))
        marks = {int(m[:-1]): m[-1].lower() for m in a.marks.split()}
        real = sum(1 for v in marks.values() if v == "y")
        false = sum(1 for v in marks.values() if v == "n")
        total = len(rows)
        print(f"Checked {len(marks)} of {total} sampled episodes: real {real}, false alarm {false}")
        if real + false:
            print(f"Precision of STOP alerts: {real / (real + false):.0%}")
        return

    eps, fps = episodes(a.video)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    pick = sorted(random.sample(eps, min(a.n, len(eps))))
    cap = cv2.VideoCapture(str(a.video))
    tiles = []
    with open(out / f"{a.name}_episodes.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["number", "start_s", "end_s", "duration_s"])
        for k, (s, e) in enumerate(pick, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, (s + e) // 2)
            ok, f = cap.read()
            if not ok:
                continue
            t = cv2.resize(f, (920, round(f.shape[0] * 920 / f.shape[1])))
            cv2.rectangle(t, (0, 0), (90, 60), (0, 0, 0), -1)
            cv2.putText(t, str(k), (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            cv2.putText(t, f"{s / fps:.1f}s", (10, t.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(t)
            wr.writerow([k, f"{s / fps:.1f}", f"{e / fps:.1f}", f"{(e - s) / fps:.1f}"])
    cap.release()
    if not tiles:
        print("No STOP episodes found")
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(out / f"{a.name}_grid.jpg"), grid)
    total_s = sum(e - s for s, e in eps) / fps
    print(f"{a.name}: {len(eps)} STOP episodes ({total_s:.0f} s in total); sampled {len(pick)}")
    print(f"Saved {out / (a.name + '_grid.jpg')} and {out / (a.name + '_episodes.csv')}")


if __name__ == "__main__":
    main()
