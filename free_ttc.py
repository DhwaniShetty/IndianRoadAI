"""
Class-agnostic collision warning: time-to-contact for ANY obstacle (wall, pillar, gate, barrier),
not only the 12 classes the detector knows.

Idea (Lee 1976, "tau"): when the camera moves towards a surface, the surface's image EXPANDS.
If points spread out from each other by a factor (1 + k) per frame, then
    time to contact  tau = 1 / k   frames      ->  tau / fps   seconds
This needs no class and no training: only how fast the texture in front of us grows.

How it works per frame:
  1. Pick corner points inside a region straight ahead (around the horizon, where walls and
     obstacles stand; the road surface below is left out).
  2. Track them into the next frame with Lucas-Kanade optical flow.
  3. Fit:  movement = shift + k * (position - centre)  ->  k is the expansion rate.
  4. tau = 1 / k.  k <= 0 means nothing is getting closer.

Usage (C3):
    python free_ttc.py --selftest                      # checks YOUR expansion_ttc() on synthetic zooms
    python free_ttc.py --source data/env_videos/own_parking.mp4
        -> results/free_ttc/<clip>_free_ttc.mp4  (video with the region and free TTC)
        -> results/free_ttc/<clip>_free_ttc.png  (TTC over time)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def expansion_ttc(p0, p1):
    """
    p0: (N, 2) point positions in the previous frame (x, y)
    p1: (N, 2) the same points in the current frame
    Returns time-to-contact in FRAMES, or None if nothing is approaching.

    TODO (Dhwani): write this function. About 5 lines.
      1. c = each point's position relative to the points' centre:  p0 - mean of p0
      2. d = each point's movement:  p1 - p0, minus the average movement (removes the shift)
      3. k = how much d grows with c (least squares, one number for both x and y):
             k = sum(c * d) / sum(c * c)
      4. if k is tiny or negative (<= 1e-4) -> return None, else return 1 / k
    Hints: numpy works on whole arrays at once: p0.mean(axis=0), np.sum(...).
    Run  python free_ttc.py --selftest  until all lines say PASS.
    """
    c = p0 - p0.mean(axis=0)
    d = (p1 - p0) - (p1 - p0).mean(axis=0)
    k = np.sum(c * d) / np.sum(c * c)
    return None if k <= 1e-4 else 1.0 / k


class FreeSpaceTTC:
    """Tracks points in a region ahead of the car and reports a smoothed free-space TTC (seconds)."""

    def __init__(self, w, h, fps, horizon=0.45, half_width=0.18, above=0.12, below=0.18,
                 min_points=25, smooth=5):
        self.fps, self.min_points = fps, min_points
        cx = w / 2
        self.roi = (int(cx - half_width * w), int((horizon - above) * h),
                    int(cx + half_width * w), int((horizon + below) * h))
        self.prev, self.hist, self.points = None, [], None
        self.smooth = smooth

    def step(self, gray):
        """gray: current frame in grayscale. Returns (ttc_seconds or None, tracked points)."""
        ttc, pts = None, None
        if self.prev is not None:
            x0, y0, x1, y1 = self.roi
            mask = np.zeros_like(gray)
            mask[y0:y1, x0:x1] = 255
            p0 = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 7, mask=mask)
            if p0 is not None and len(p0) >= self.min_points:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None,
                                                     winSize=(21, 21), maxLevel=4)
                ok = st.ravel() == 1
                p0, p1 = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
                if len(p0) >= self.min_points:
                    tau = expansion_ttc(p0, p1)
                    ttc = tau / self.fps if tau is not None else None
                    pts = p1
        self.prev = gray
        self.hist = (self.hist + [ttc])[-self.smooth:]
        vals = [t for t in self.hist if t is not None]
        # report only when most recent frames agree that something is approaching
        if len(vals) > self.smooth // 2:
            return float(np.median(vals)), pts
        return None, pts


def selftest():
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((720, 1280)) * 255).astype(np.uint8), (0, 0), 3)

    def zoom(img, s):
        hh, ww = img.shape
        return cv2.warpAffine(img, cv2.getRotationMatrix2D((ww / 2, hh / 2), 0, s), (ww, hh))

    roi = (440, 200, 840, 520)
    mask = np.zeros_like(base)
    mask[roi[1]:roi[3], roi[0]:roi[2]] = 255
    for s, expected in [(1.02, 50), (1.05, 20), (1.10, 10), (1.0, None), (0.98, None)]:
        a, b = zoom(base, 1.0), zoom(base, s)
        p0 = cv2.goodFeaturesToTrack(a, 300, 0.01, 7, mask=mask)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=4)
        ok = st.ravel() == 1
        got = expansion_ttc(p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok])
        if expected is None:
            good = got is None
        else:
            good = got is not None and abs(got - expected) < 0.1 * expected
        what = "approaching" if s > 1 else ("still" if s == 1 else "moving away")
        print(f"{'PASS' if good else 'FAIL'}  {what:12s} zoom {s}: expected {expected}, got {got}")


def run(src, out_dir, horizon):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Video not found or unreadable: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = 640 / W                                   # track on a 640-px copy: fast and stable
    w, h = 640, round(H * scale)
    fs = FreeSpaceTTC(w, h, fps, horizon=horizon)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_dir / f"{src.stem}_free_ttc.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    times, ttcs = [], []
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        ttc, pts = fs.step(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        times.append(n / fps)
        ttcs.append(ttc)
        risk = "HIGH" if ttc is not None and ttc < 1.5 else "MEDIUM" if ttc is not None and ttc < 3 else "LOW"
        col = {"HIGH": (40, 40, 230), "MEDIUM": (0, 165, 255), "LOW": (80, 200, 80)}[risk]
        x0, y0, x1, y1 = fs.roi
        cv2.rectangle(small, (x0, y0), (x1, y1), col, 2)
        if pts is not None:
            for x, y in pts.astype(int):
                cv2.circle(small, (x, y), 2, (255, 200, 80), -1)
        label = f"FREE-SPACE TTC: {ttc:.1f}s  {risk}" if ttc is not None else "FREE-SPACE TTC: -  (nothing approaching)"
        cv2.rectangle(small, (0, 0), (w, 30), (25, 25, 25), -1)
        cv2.putText(small, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        writer.write(small)
        n += 1
    writer.release()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = [t if t is not None and t < 10 else np.nan for t in ttcs]
    plt.figure(figsize=(10, 3.5))
    plt.plot(times, y, lw=1.5)
    plt.axhline(1.5, color="red", ls="--", lw=1, label="high risk (1.5 s)")
    plt.axhline(3.0, color="orange", ls="--", lw=1, label="medium risk (3 s)")
    plt.ylim(0, 10)
    plt.xlabel("time (s)")
    plt.ylabel("free-space TTC (s)")
    plt.title(f"Class-agnostic time-to-contact: {src.name}")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / f"{src.stem}_free_ttc.png", dpi=120)
    valid = [t for t in ttcs if t is not None]
    print(f"Frames: {n}   with an approaching surface: {len(valid)}   "
          f"high-risk frames (<1.5 s): {sum(t < 1.5 for t in valid)}   "
          f"min TTC: {min(valid):.2f} s" if valid else f"Frames: {n}   nothing approaching")
    print(f"Saved {out_dir / (src.stem + '_free_ttc.mp4')} and the TTC plot")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--source")
    ap.add_argument("--out", default="results/free_ttc")
    ap.add_argument("--horizon", type=float, default=0.45, help="horizon height as a fraction of the image")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.source:
        run(Path(a.source), Path(a.out), a.horizon)
    else:
        ap.print_help()
