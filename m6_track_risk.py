"""
Milestone 6 + 7 - tracking, Time-to-Collision (TTC), risk level and driving decision.

Works with ANY Ultralytics YOLO detection model:
  - now:   a ready-made COCO model (yolo11n.pt) to build and test the logic
  - later: your IDD-trained model (runs/detect/<name>/weights/best.pt)

Usage:
    python m6_track_risk.py --model yolo11n.pt --source road.mp4 --out out_m6
    python m6_track_risk.py --model best.pt   --source college_video.mp4 --out out_m6 --show

Outputs (in --out):
    <video>_risk.mp4    video with boxes, track ids, distance, TTC, risk and decision drawn on
    <video>_log.csv     one row per tracked object per frame (for M5/M8 analysis and graphs)
    <video>_summary.txt counts of each decision + processing FPS

How it works (one camera, no depth sensor):
    Tracking  : ByteTrack (built into Ultralytics) keeps the same id on an object across frames.
    Distance  : pinhole camera model, d = f * H_real / h_box  (H_real = typical height of the class).
    TTC       : if an object's box height grows, it is getting closer. TTC = h / (dh/dt),
                with dh/dt fitted over the last N frames (Lee, 1976: TTC from image expansion).
    Risk      : only objects in the ego "corridor" (ahead of the car) count.
                HIGH   : TTC < ttc_high  or d < d_high
                MEDIUM : TTC < ttc_med   or d < d_med
                LOW    : otherwise
                Vulnerable road users (person, rider, bicycle, animal) use 1.5x thresholds.
    Decision  : worst risk in the corridor -> HIGH: STOP, MEDIUM: SLOW DOWN, LOW: MAINTAIN SPEED.
M7 tuning (after testing on college dashcam video):
    - only known road users count (insects, birds, kites etc. are ignored: a butterfly near the
      lens grows very fast in the image and gave a false STOP)
    - boxes covering most of the frame (windscreen dirt, wipers, bonnet) are ignored
    - TTC is not computed for tiny boxes (too noisy)
    - "being close" alone gives at most SLOW DOWN unless VERY close (d_high); dense Indian traffic
      keeps bikes a few metres away all the time without being a collision threat
    - decision smoothing: STOP only after HIGH risk persists for --hold frames, and the decision
      steps down only after --release calm frames (no flicker)
All thresholds are arguments, so they can be tuned in M7 and reported.
"""
import argparse
import csv
import math
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

# Typical real-world heights in metres (approximate; documented as an assumption in the report).
# Names cover both COCO and IDD class names.
REAL_HEIGHT = {
    "car": 1.5, "autorickshaw": 1.7, "truck": 3.0, "bus": 3.2, "vehicle fallback": 1.8,
    "motorcycle": 1.4, "motorbike": 1.4, "rider": 1.6, "person": 1.7, "bicycle": 1.6,
    "animal": 1.4, "cow": 1.4, "dog": 0.6, "horse": 1.6,
    "train": 3.5, "caravan": 2.8, "trailer": 3.0,
}
VULNERABLE = {"person", "rider", "bicycle", "animal", "cow", "dog", "horse"}
IGNORE = {"traffic sign", "traffic light", "stop sign", "parking meter", "bench"}
RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
DECISION = {"LOW": "MAINTAIN SPEED", "MEDIUM": "SLOW DOWN", "HIGH": "STOP"}
COLOR = {"LOW": (60, 180, 75), "MEDIUM": (0, 165, 255), "HIGH": (40, 40, 230)}  # BGR


class RiskEstimator:
    """Pure logic (no model, no video) so it can be unit-tested and reused in M8."""

    def __init__(self, img_w, img_h, fps, hfov_deg=70.0, window=10, corridor=0.25,
                 ttc_high=1.5, ttc_med=3.0, d_high=4.0, d_med=15.0, vru_factor=1.5,
                 hold=5, release=10, min_ttc_h=0.015, max_box_w=0.6):
        self.w, self.h, self.fps = img_w, img_h, fps
        self.focal = (img_w / 2) / math.tan(math.radians(hfov_deg) / 2)  # focal length in px
        self.window, self.corridor = window, corridor
        self.ttc_high, self.ttc_med = ttc_high, ttc_med
        self.d_high, self.d_med, self.vru = d_high, d_med, vru_factor
        self.hist = defaultdict(lambda: deque(maxlen=window))  # track id -> (t, box height)
        self.hold, self.release = hold, release
        self.min_ttc_h, self.max_box_w = min_ttc_h, max_box_w
        self.state, self.pending, self.streak = "LOW", None, 0

    def distance(self, cls, box_h):
        H = REAL_HEIGHT.get(cls)
        return None if H is None or box_h <= 0 else self.focal * H / box_h

    def ttc(self, tid, t, box_h):
        """Least-squares slope of box height over the window -> TTC = h / (dh/dt)."""
        hist = self.hist[tid]
        hist.append((t, box_h))
        if len(hist) < max(4, self.window // 2):
            return None
        ts = [p[0] for p in hist]
        hs = [p[1] for p in hist]
        tm, hm = sum(ts) / len(ts), sum(hs) / len(hs)
        den = sum((x - tm) ** 2 for x in ts)
        if den == 0:
            return None
        slope = sum((x - tm) * (y - hm) for x, y in zip(ts, hs)) / den  # px per second
        if slope <= 0:  # not growing -> not approaching
            return None
        return hs[-1] / slope

    def in_corridor(self, x1, y1, x2, y2):
        cx = (x1 + x2) / 2
        return abs(cx - self.w / 2) < self.corridor * self.w and y2 > 0.45 * self.h

    def relevant(self, cls, x1, y1, x2, y2):
        """Known road user, and not a box filling most of the frame (dirt, wiper, insect, bonnet)."""
        return cls in REAL_HEIGHT and (x2 - x1) < self.max_box_w * self.w

    def assess(self, cls, d, ttc, corridor):
        if not corridor or cls in IGNORE or cls not in REAL_HEIGHT:
            return "LOW"
        k = self.vru if cls in VULNERABLE else 1.0
        if (ttc is not None and ttc < self.ttc_high * k) or (d is not None and d < self.d_high * k):
            return "HIGH"
        if (ttc is not None and ttc < self.ttc_med * k) or (d is not None and d < self.d_med * k):
            return "MEDIUM"
        return "LOW"

    def smooth(self, raw):
        """Go up to a higher risk only after it lasts `hold` frames; come down after `release`."""
        if raw == self.state:
            self.pending, self.streak = None, 0
            return self.state
        need = self.hold if RISK_ORDER[raw] > RISK_ORDER[self.state] else self.release
        if raw == self.pending:
            self.streak += 1
        else:
            self.pending, self.streak = raw, 1
        if self.streak >= need:
            self.state, self.pending, self.streak = raw, None, 0
        return self.state

    def step(self, t, detections):
        """detections: list of (track_id, class_name, x1, y1, x2, y2).
        Returns (frame_decision, frame_risk, per-object list, raw_frame_risk)."""
        objs, worst = [], "LOW"
        seen = set()
        for tid, cls, x1, y1, x2, y2 in detections:
            rel = self.relevant(cls, x1, y1, x2, y2)
            bh = y2 - y1
            d = self.distance(cls, bh) if rel else None
            ttc = None
            if rel:
                seen.add(tid)
                ttc = self.ttc(tid, t, bh) if bh >= self.min_ttc_h * self.h else None
            cor = self.in_corridor(x1, y1, x2, y2)
            risk = self.assess(cls, d, ttc, cor) if rel else "LOW"
            if RISK_ORDER[risk] > RISK_ORDER[worst]:
                worst = risk
            objs.append(dict(id=tid, cls=cls, box=(x1, y1, x2, y2), dist=d, ttc=ttc,
                             corridor=cor and rel, risk=risk))
        for tid in list(self.hist):  # forget tracks that disappeared
            if tid not in seen:
                del self.hist[tid]
        state = self.smooth(worst)
        return DECISION[state], state, objs, worst


def draw(frame, objs, decision, risk, est):
    import cv2
    h, w = frame.shape[:2]
    k = w / 1280.0                       # scale text/lines so 4K frames stay readable
    th = max(1, round(2 * k))
    # corridor guide lines
    cx, half = w // 2, int(est.corridor * w)
    for x in (cx - half, cx + half):
        cv2.line(frame, (x, int(0.45 * h)), (x, h), (200, 200, 200), max(1, round(k)))
    for o in objs:
        if o["cls"] not in REAL_HEIGHT:
            continue                     # ignored detections (insects, birds, ...) are not drawn
        x1, y1, x2, y2 = map(int, o["box"])
        c = COLOR[o["risk"]] if o["corridor"] else (160, 160, 160)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, th)
        parts = [f'#{o["id"]} {o["cls"]}']
        if o["dist"] is not None:
            parts.append(f'{o["dist"]:.0f}m')
        if o["ttc"] is not None:
            parts.append(f'TTC {o["ttc"]:.1f}s')
        cv2.putText(frame, " ".join(parts), (x1, max(int(14 * k), y1 - int(5 * k))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, c, max(1, round(k)), cv2.LINE_AA)
    bar = int(46 * k)
    cv2.rectangle(frame, (0, 0), (w, bar), (25, 25, 25), -1)
    cv2.putText(frame, f"RISK: {risk}   DECISION: {decision}", (int(12 * k), int(32 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * k, COLOR[risk], th, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--source", required=True, help="video file")
    ap.add_argument("--out", default="out_m6")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    ap.add_argument("--hfov", type=float, default=70.0, help="camera horizontal field of view (deg)")
    ap.add_argument("--ttc-high", type=float, default=1.5)
    ap.add_argument("--ttc-med", type=float, default=3.0)
    ap.add_argument("--d-high", type=float, default=4.0, help="very close: HIGH on distance alone")
    ap.add_argument("--d-med", type=float, default=15.0)
    ap.add_argument("--hold", type=int, default=5, help="frames HIGH/MEDIUM must last before acting")
    ap.add_argument("--release", type=int, default=10, help="calm frames before stepping down")
    ap.add_argument("--out-width", type=int, default=1280, help="width of the saved video (4K input is downscaled)")
    ap.add_argument("--show", action="store_true", help="show live window")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    src = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    est = RiskEstimator(W, H, fps, hfov_deg=args.hfov, ttc_high=args.ttc_high,
                        ttc_med=args.ttc_med, d_high=args.d_high, d_med=args.d_med,
                        hold=args.hold, release=args.release)
    model = YOLO(args.model)
    names = model.names
    ow = min(args.out_width, W)
    oh = round(H * ow / W)
    writer = cv2.VideoWriter(str(out / f"{src.stem}_risk.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    log = open(out / f"{src.stem}_log.csv", "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["frame", "time_s", "track_id", "class", "x1", "y1", "x2", "y2",
                 "distance_m", "ttc_s", "in_corridor", "object_risk", "raw_frame_risk", "frame_risk",
                 "decision"])

    decisions, n, t0 = Counter(), 0, time.time()
    for n, r in enumerate(model.track(source=str(src), stream=True, persist=True,
                                      tracker="bytetrack.yaml", conf=args.conf,
                                      imgsz=args.imgsz, device=args.device, verbose=False)):
        t = n / fps
        dets = []
        if r.boxes is not None and r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.tolist(),
                                                 r.boxes.id.int().tolist(),
                                                 r.boxes.cls.int().tolist()):
                dets.append((tid, names[c], x1, y1, x2, y2))
        decision, risk, objs, raw = est.step(t, dets)
        decisions[decision] += 1
        for o in objs:
            lw.writerow([n, f"{t:.3f}", o["id"], o["cls"], *[f"{v:.1f}" for v in o["box"]],
                         "" if o["dist"] is None else f'{o["dist"]:.2f}',
                         "" if o["ttc"] is None else f'{o["ttc"]:.2f}',
                         int(o["corridor"]), o["risk"], raw, risk, decision])
        frame = draw(r.orig_img.copy(), objs, decision, risk, est)
        if ow != W:
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        writer.write(frame)
        if args.show:
            if n == 0: cv2.namedWindow("M6 risk", cv2.WINDOW_NORMAL); cv2.resizeWindow("M6 risk", 1100, 620)
            cv2.imshow("M6 risk", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    writer.release()
    log.close()
    if args.show:
        cv2.destroyAllWindows()

    frames = n + 1
    speed = frames / (time.time() - t0)
    lines = [f"Video: {src.name}  ({W}x{H}, {fps:.1f} fps, {frames} frames)",
             f"Model: {args.model}",
             f"Processing speed: {speed:.1f} FPS",
             "Decisions (frames):"]
    lines += [f"  {k:15s} {v:6d}  ({v / frames:.1%})" for k, v in decisions.most_common()]
    (out / f"{src.stem}_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved video, log and summary in {out}")


if __name__ == "__main__":
    main()
