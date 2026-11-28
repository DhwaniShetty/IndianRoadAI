"""
Live demo for the guide review: the full working system in one window.

Two modes:
  video  : college dashcam clip -> detect -> track -> distance/TTC -> risk -> decision, live.
  images : a folder of images (IDD test or college frames) -> detection + classification,
           one image at a time, with a per-class count.

Usage (on C3, from ~/dhwani/IndianRoadAI):
    python live_demo.py video  --source "data/college/CH1-20261006-120707.TS"
    python live_demo.py video  --source data/college            # plays every clip in the folder
    python live_demo.py images --source data/college_frames

Keys:
    SPACE pause/resume   N next clip/image   P previous image   S save screenshot   Q quit

If the window cannot open (no display), add --save: the demo is written to results/live_demo/
and you can play it in VLC.
"""
import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from m6_track_risk import RiskEstimator, draw, REAL_HEIGHT, COLOR

VIDEO_EXT = {".mp4", ".ts", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
TWO_WHEELERS = {"motorcycle", "bicycle", "rider"}
VRU = {"person", "rider", "bicycle", "animal"}
PANEL_W = 420
DISP_W = 1280
DEC_COLOR = {"MAINTAIN SPEED": COLOR["LOW"], "SLOW DOWN": COLOR["MEDIUM"], "STOP": COLOR["HIGH"]}


def files_in(src, exts):
    p = Path(src)
    if p.is_file():
        return [p]
    return sorted(f for f in p.iterdir() if f.suffix.lower() in exts)


def text(img, s, x, y, scale=0.7, color=(235, 235, 235), th=2):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def panel(h, title, lines, decision=None, counts=None):
    """Right-side info panel: decision banner, live stats, class counts."""
    p = np.full((h, PANEL_W, 3), (40, 28, 20), np.uint8)  # dark navy (BGR)
    text(p, "IndianRoadAI", 20, 40, 0.9, (90, 166, 242), 2)
    text(p, title, 20, 72, 0.55, (200, 200, 200), 1)
    y = 100
    if decision:
        c = DEC_COLOR.get(decision, (200, 200, 200))
        cv2.rectangle(p, (20, y), (PANEL_W - 20, y + 80), c, -1)
        text(p, decision, 34, y + 52, 1.0, (20, 20, 20), 3)
        y += 110
    for s in lines:
        text(p, s, 20, y, 0.6)
        y += 32
    if counts:
        y += 10
        text(p, "Objects in view", 20, y, 0.65, (90, 166, 242))
        y += 32
        for cls, n in counts.most_common(10):
            text(p, f"{cls:16s} {n:3d}", 20, y, 0.6)
            y += 28
    text(p, "SPACE pause  N next  S save  Q quit", 20, h - 20, 0.5, (160, 160, 160), 1)
    return p


def fit(frame):
    h, w = frame.shape[:2]
    if w != DISP_W:
        frame = cv2.resize(frame, (DISP_W, round(h * DISP_W / w)), interpolation=cv2.INTER_AREA)
    return frame


class Screen:
    """Shows frames in a window, or writes them to a video when --save is given."""

    def __init__(self, save, out_dir, fps=30):
        self.save, self.out_dir, self.fps, self.writer = save, Path(out_dir), fps, None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if not save:
            cv2.namedWindow("IndianRoadAI live demo", cv2.WINDOW_NORMAL)

    def show(self, img, wait=1):
        if self.save:
            if self.writer is None:
                h, w = img.shape[:2]
                self.writer = cv2.VideoWriter(str(self.out_dir / "live_demo.mp4"),
                                              cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self.writer.write(img)
            return -1
        cv2.imshow("IndianRoadAI live demo", img)
        return cv2.waitKey(wait) & 0xFF

    def snap(self, img):
        f = self.out_dir / f"snap_{time.strftime('%H%M%S')}.jpg"
        cv2.imwrite(str(f), img)
        print("saved", f)

    def close(self):
        if self.writer:
            self.writer.release()
            print("Saved", self.out_dir / "live_demo.mp4")
        else:
            cv2.destroyAllWindows()


def run_video(model, args, screen):
    names = model.names
    for clip in files_in(args.source, VIDEO_EXT):
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        est = RiskEstimator(W, H, fps, hfov_deg=args.hfov)
        decisions, times = Counter(), deque(maxlen=30)
        print(f"Playing {clip.name} ({W}x{H}, {fps:.0f} fps)")
        stream = model.track(source=str(clip), stream=True, persist=True, tracker="bytetrack.yaml",
                             conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
        skip = False
        for n, r in enumerate(stream):
            times.append(time.time())
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.tolist(),
                                                     r.boxes.id.int().tolist(),
                                                     r.boxes.cls.int().tolist()):
                    dets.append((tid, names[c], x1, y1, x2, y2))
            decision, risk, objs, raw = est.step(n / fps, dets)
            decisions[decision] += 1
            frame = fit(draw(r.orig_img.copy(), objs, decision, risk, est))
            seen = Counter(o["cls"] for o in objs if o["cls"] in REAL_HEIGHT)
            close = [o for o in objs if o["corridor"] and o["ttc"] is not None]
            min_ttc = min((o["ttc"] for o in close), default=None)
            live_fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
            total = sum(decisions.values())
            lines = [f"Processing: {live_fps:4.1f} FPS",
                     f"Frame {n}   t = {n / fps:5.1f} s",
                     f"Risk level: {risk}",
                     f"Nearest TTC: {min_ttc:.1f} s" if min_ttc else "Nearest TTC: -",
                     f"Two-wheelers: {sum(seen[c] for c in TWO_WHEELERS)}",
                     f"Autorickshaws: {seen['autorickshaw']}",
                     f"Vulnerable users: {sum(seen[c] for c in VRU)}",
                     f"Stop {decisions['STOP'] / total:.0%}  Slow {decisions['SLOW DOWN'] / total:.0%}"]
            img = np.hstack([frame, panel(frame.shape[0], clip.name[:34], lines, decision, seen)])
            key = screen.show(img)
            if key == ord(" "):
                while True:                      # paused: wait for SPACE again
                    key = screen.show(img, 0)
                    if key in (ord(" "), ord("q"), ord("n")):
                        break
                    if key == ord("s"):
                        screen.snap(img)
            if key == ord("s"):
                screen.snap(img)
            if key == ord("n"):
                skip = True
                break
            if key == ord("q"):
                return
        total = max(1, sum(decisions.values()))
        print("  " + "  ".join(f"{k}: {v / total:.1%}" for k, v in decisions.most_common()))
        if skip:
            continue


def run_images(model, args, screen):
    imgs = files_in(args.source, IMAGE_EXT)
    if not imgs:
        print("No images in", args.source)
        return
    i = 0
    while 0 <= i < len(imgs):
        r = model.predict(str(imgs[i]), conf=args.conf, imgsz=args.imgsz, device=args.device,
                          verbose=False)[0]
        t_ms = sum(r.speed.values())
        frame = fit(r.plot(line_width=2))
        counts = Counter(r.names[c] for c in r.boxes.cls.int().tolist())
        lines = [f"Image {i + 1} / {len(imgs)}",
                 f"Objects found: {sum(counts.values())}",
                 f"Time: {t_ms:.1f} ms per image",
                 f"Two-wheelers: {sum(counts[c] for c in TWO_WHEELERS)}",
                 f"Autorickshaws: {counts['autorickshaw']}"]
        img = np.hstack([frame, panel(frame.shape[0], imgs[i].name[:34], lines, None, counts)])
        key = screen.show(img, 0 if not args.save else 1)
        if args.save:
            for _ in range(int(args.seconds * 30) - 1):
                screen.show(img)
            i += 1
            continue
        if key == ord("q"):
            break
        if key == ord("s"):
            screen.snap(img)
            continue
        i = i - 1 if key == ord("p") else i + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["video", "images"])
    ap.add_argument("--source", required=True, help="a file or a folder")
    ap.add_argument("--model", default="runs/idd_s640_v2/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--save", action="store_true", help="no window: write results/live_demo/live_demo.mp4")
    ap.add_argument("--seconds", type=float, default=3, help="images mode with --save: seconds per image")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    screen = Screen(args.save, "results/live_demo")
    try:
        (run_video if args.mode == "video" else run_images)(model, args, screen)
    finally:
        screen.close()


if __name__ == "__main__":
    main()
