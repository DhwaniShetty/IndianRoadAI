"""
Live risk management + driving recommendations (Milestone 7/8 demo).

Runs the trained detector on a dashcam video and shows, in one window, frame by frame:
  left  : video with boxes, track ids, distance, TTC, corridor
  right : DECISION banner, risk level, WHY (the most dangerous objects with distance/TTC),
          RECOMMENDATIONS for the driver, live scene stats, and a 10-second risk timeline.

Usage (C3, from ~/dhwani/IndianRoadAI, venv active):
    python live_risk.py --source data/college_videos/CH1-20261006-120707.TS
Lane tuning: --shift -0.05 (lane to the left)  --lane-bottom 0.18 (narrower)  --min-age 6
Keys: SPACE pause/resume   S screenshot   Q quit
Saves the same view to results/live_risk/<clip>_live.mp4 plus a summary of recommendations.
"""
import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from m6_track_risk import RiskEstimator, REAL_HEIGHT, VULNERABLE, COLOR, RISK_ORDER, DECISION
from free_ttc import FreeSpaceTTC

PANEL_W = 560
DISP_W = 1280
WIN = "IndianRoadAI - live risk management"
NAVY, ORANGE, WHITE, GREY = (61, 33, 20), (90, 166, 242), (240, 240, 240), (165, 165, 165)
DEC_COLOR = {"MAINTAIN SPEED": COLOR["LOW"], "SLOW DOWN": COLOR["MEDIUM"], "STOP": COLOR["HIGH"]}
TWO_WHEELERS = {"motorcycle", "bicycle", "rider", "motorbike"}
PRETTY = {"autorickshaw": "autorickshaw", "vehicle fallback": "vehicle", "motorcycle": "bike",
          "rider": "rider", "person": "pedestrian", "animal": "animal"}


class LaneRisk(RiskEstimator):
    """RiskEstimator with a perspective (trapezoid) ego lane and a track-confirmation filter.
    - Lane: half-width lane_bottom*W at the image bottom, narrowing to lane_top*W at the horizon,
      centred at W/2 + shift*W. An object counts only if >=40% of its box width (at its bottom
      edge) is inside the lane, so vehicles beyond the divider / in the next lane are ignored.
    - Confirmation: a track raises risk only after being detected in >= min_age of the last 10
      frames, so flickering one-off detections cannot trigger an alert."""

    def __init__(self, *a, lane_bottom=0.20, lane_top=0.02, horizon=0.45, shift=0.0,
                 min_age=6, **k):
        super().__init__(*a, **k)
        self.lane_bottom, self.lane_top, self.horizon = lane_bottom, lane_top, horizon
        self.shift, self.min_age = shift, min_age
        self.seen, self.frame = {}, 0
        self.path_mask, self.path_poly, self.path_scale = None, None, 1.0   # road-following path

    def lane_at(self, y):
        top = self.horizon * self.h
        t = min(1.0, max(0.0, (y - top) / (self.h - top)))
        half = (self.lane_top + (self.lane_bottom - self.lane_top) * t) * self.w
        cx = self.w / 2 + self.shift * self.w
        return cx - half, cx + half

    def in_corridor(self, x1, y1, x2, y2):
        if self.path_mask is not None:                 # road-following path from segmentation
            k = self.path_scale
            pm = self.path_mask
            yy = min(pm.shape[0] - 1, max(0, int(y2 * k) - 2))
            xa, xb = max(0, int(x1 * k)), min(pm.shape[1], int(x2 * k) + 1)
            if xb <= xa:
                return False
            return pm[yy, xa:xb].mean() >= 0.3       # >= 30% of the box's bottom edge on the path
        if y2 < self.horizon * self.h:
            return False
        l, r = self.lane_at(y2)
        overlap = min(x2, r) - max(x1, l)
        return overlap > 0.4 * max(1.0, x2 - x1)

    def confirmed(self, tid):
        return sum(f > self.frame - 10 for f in self.seen.get(tid, ())) >= self.min_age

    def step(self, t, detections, extra_risk="LOW"):
        self.frame += 1
        objs, worst, seen = [], "LOW", set()
        for tid, cls, x1, y1, x2, y2 in detections:
            self.seen.setdefault(tid, deque(maxlen=10)).append(self.frame)
            rel = self.relevant(cls, x1, y1, x2, y2)
            bh = y2 - y1
            d = self.distance(cls, bh) if rel else None
            ttc = None
            if rel:
                seen.add(tid)
                ttc = self.ttc(tid, t, bh) if bh >= self.min_ttc_h * self.h else None
            ok = self.confirmed(tid)
            cor = self.in_corridor(x1, y1, x2, y2) and rel
            risk = self.assess(cls, d, ttc, cor) if (rel and ok) else "LOW"
            worst = max(worst, risk, key=RISK_ORDER.get)
            objs.append(dict(id=tid, cls=cls, box=(x1, y1, x2, y2), dist=d, ttc=ttc,
                             corridor=cor and ok, risk=risk, confirmed=ok))
        for tid in list(self.hist):
            if tid not in seen:
                del self.hist[tid]
        for tid in [k for k, v in self.seen.items() if v[-1] < self.frame - 30]:
            del self.seen[tid]
        worst = max(worst, extra_risk, key=RISK_ORDER.get)
        state = self.smooth(worst)
        return DECISION[state], state, objs, worst


def draw_lane(frame, objs, decision, risk, est):
    """Boxes + perspective lane (filled) + top bar. Grey = outside lane or not yet confirmed."""
    h, w = frame.shape[:2]
    k = w / 1280.0
    th = max(1, round(2 * k))
    if est.path_poly is not None:
        poly = (est.path_poly / est.path_scale).astype(np.int32)
    else:
        top, bot = int(est.horizon * h), h - 1
        lt, rt = est.lane_at(top)
        lb, rb = est.lane_at(bot)
        poly = np.array([[lb, bot], [lt, top], [rt, top], [rb, bot]], np.int32)
    over = frame.copy()
    cv2.fillPoly(over, [poly], (255, 200, 80))
    cv2.addWeighted(over, 0.18, frame, 0.82, 0, frame)
    cv2.polylines(frame, [poly], True, (255, 200, 80), th)
    for o in objs:
        if o["cls"] not in REAL_HEIGHT:
            continue
        x1, y1, x2, y2 = map(int, o["box"])
        c = COLOR[o["risk"]] if o["corridor"] else (160, 160, 160)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, th)
        parts = [f'#{o["id"]} {o["cls"]}']
        if o["dist"] is not None:
            parts.append(f'{o["dist"]:.0f}m')
        if o["ttc"] is not None:
            parts.append(f'TTC {o["ttc"]:.1f}s')
        if not o["confirmed"]:
            parts.append("?")
        cv2.putText(frame, " ".join(parts), (x1, max(int(14 * k), y1 - int(5 * k))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, c, max(1, round(k)), cv2.LINE_AA)
    bar = int(46 * k)
    cv2.rectangle(frame, (0, 0), (w, bar), (25, 25, 25), -1)
    cv2.putText(frame, f"RISK: {risk}   DECISION: {decision}", (int(12 * k), int(32 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * k, COLOR[risk], th, cv2.LINE_AA)
    return frame


def name(cls):
    return PRETTY.get(cls, cls)


def danger_key(o):
    """Most dangerous first: higher risk, then smaller TTC, then nearer."""
    return (-RISK_ORDER[o["risk"]],
            o["ttc"] if o["ttc"] is not None else 99,
            o["dist"] if o["dist"] is not None else 999)


def recommend(objs, risk, est, free=None):
    """Rule-based driver recommendations from the current scene (most important first).
    free: (ttc_seconds, free_risk) from the class-agnostic free-space TTC, or None."""
    road = [o for o in objs if o["cls"] in REAL_HEIGHT]
    ahead = sorted([o for o in road if o["corridor"]], key=danger_key)
    recs = []
    top = ahead[0] if ahead else None
    obj_risk = top["risk"] if top else "LOW"
    free_reason = free is not None and risk != "LOW" and (
        (free[1] != "LOW" and RISK_ORDER[free[1]] >= RISK_ORDER[obj_risk])
        or RISK_ORDER[obj_risk] < RISK_ORDER[risk])      # decision held by smoothing, no object explains it
    if free_reason:
        verb = "BRAKE NOW" if risk == "HIGH" else "Slow down"
        when = f"contact in {free[0]:.1f} s" if free[0] is not None else "seen just now"
        recs.append(f"{verb}: obstacle ahead (wall / barrier / unknown object), {when}")
    elif risk == "HIGH" and top:
        k = est.vru if top["cls"] in VULNERABLE else 1.0
        if top["ttc"] is not None and top["ttc"] < est.ttc_high * k:
            why = f"possible collision in {top['ttc']:.1f} s"
        elif top["dist"] is not None:
            why = f"only {top['dist']:.0f} m away"
        else:
            why = "too close"
        recs.append(f"BRAKE NOW: {name(top['cls'])} ahead, {why}")
    elif risk == "MEDIUM" and top:
        d = f"{top['dist']:.0f} m" if top["dist"] is not None else "close"
        recs.append(f"Slow down: {name(top['cls'])} {d} ahead, increase gap")
    else:
        recs.append("Road ahead clear: maintain speed, keep 2-second gap")

    near = [o for o in road if o["dist"] is not None and o["dist"] < est.d_med]
    classes = {o["cls"] for o in near}
    if classes & {"person"}:
        recs.append("Pedestrian nearby: be ready to stop, may cross without warning")
    if classes & {"animal", "cow", "dog", "horse"}:
        recs.append("Animal on road: slow down, movement is unpredictable")
    if classes & {"autorickshaw"}:
        recs.append("Autorickshaw nearby: may stop or turn suddenly")
    if classes & TWO_WHEELERS:
        recs.append("Two-wheeler close: check mirrors before changing lane")
    side = [o for o in near if not o["corridor"] and o.get("confirmed") and o["cls"] in VULNERABLE]
    if side:
        recs.append(f"Watch the side: {len(side)} vulnerable road user(s) beside the lane")
    if len(road) >= 12:
        recs.append(f"Dense traffic ({len(road)} road users): keep low speed")
    if any(o["cls"] in ("bus", "truck") and o["corridor"] for o in road):
        recs.append("Heavy vehicle ahead: keep extra distance, limited view")
    return recs[:5], ahead[:3]


def text(img, s, x, y, scale=0.62, color=WHITE, th=1):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def wrap(s, scale, width):
    chars = max(10, int(width / (19 * scale)))
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur] if cur else lines


def panel(h, clip, decision, risk, top, recs, stats, timeline, free=None):
    p = np.full((h, PANEL_W, 3), NAVY, np.uint8)
    x, y = 22, 36
    text(p, "LIVE RISK MANAGEMENT", x, y, 0.75, ORANGE, 2)
    text(p, clip[:44], x, y + 24, 0.45, GREY)
    y += 40
    cv2.rectangle(p, (x, y), (PANEL_W - x, y + 64), DEC_COLOR[decision], -1)
    text(p, decision, x + 14, y + 44, 1.05, (20, 20, 20), 3)
    text(p, f"risk {risk}", PANEL_W - x - 130, y + 42, 0.7, (20, 20, 20), 2)
    y += 92

    text(p, "WHY", x, y, 0.62, ORANGE, 2)
    y += 26
    if free is not None:
        ft, fr = free
        cv2.circle(p, (x + 7, y - 6), 6, COLOR[fr], -1)
        text(p, f"Free space: any obstacle  TTC {ft:.1f} s" if ft is not None else
             "Free space: nothing approaching", x + 20, y, 0.55)
        y += 24
    if not top:
        text(p, "No road user in the driving corridor", x, y, 0.55, GREY)
        y += 24
    for o in top:
        d = f"{o['dist']:.0f} m" if o["dist"] is not None else "-"
        t = f"TTC {o['ttc']:.1f} s" if o["ttc"] is not None else "not approaching"
        vru = "  VRU" if o["cls"] in VULNERABLE else ""
        cv2.circle(p, (x + 7, y - 6), 6, COLOR[o["risk"]], -1)
        text(p, f"#{o['id']} {name(o['cls'])}  {d}  {t}{vru}", x + 20, y, 0.55)
        y += 24
    y += 10

    text(p, "RECOMMENDATIONS", x, y, 0.62, ORANGE, 2)
    y += 26
    for i, r in enumerate(recs):
        col = DEC_COLOR[decision] if i == 0 else WHITE
        for j, line in enumerate(wrap(r, 0.55, PANEL_W - 2 * x - 20)):
            text(p, ("- " if j == 0 else "  ") + line, x, y, 0.55, col, 2 if i == 0 else 1)
            y += 23
        y += 3
    y += 8

    text(p, "SCENE", x, y, 0.62, ORANGE, 2)
    y += 26
    for s in stats:
        text(p, s, x, y, 0.52, GREY)
        y += 22

    # 10-second risk timeline at the bottom
    th, ty = 26, h - 64
    text(p, "Risk, last 10 s", x, ty - 8, 0.45, GREY)
    tw = PANEL_W - 2 * x
    n = timeline.maxlen
    for i, r in enumerate(timeline):
        x0 = x + int(i * tw / n)
        x1 = x + int((i + 1) * tw / n)
        cv2.rectangle(p, (x0, ty), (max(x0 + 1, x1), ty + th), COLOR[r], -1)
    text(p, "SPACE pause   S screenshot   Q quit", x, h - 14, 0.45, GREY)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file")
    ap.add_argument("--model", default="runs/idd_s640_v2/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--out", default="results/live_risk")
    ap.add_argument("--lane-bottom", type=float, default=0.20, help="lane half-width at bottom (x image width)")
    ap.add_argument("--lane-top", type=float, default=0.02, help="lane half-width at horizon")
    ap.add_argument("--horizon", type=float, default=0.45, help="horizon height (x image height)")
    ap.add_argument("--shift", type=float, default=0.0, help="move lane: -0.05 = left, +0.05 = right")
    ap.add_argument("--no-half", action="store_true", help="turn off FP16 on the GPU (FP16 is ~2x faster)")
    ap.add_argument("--road-seg", action="store_true", help="road-following path from SegFormer road segmentation")
    ap.add_argument("--seg-model", default="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")
    ap.add_argument("--seg-every", type=int, default=2, help="segment every Nth frame (reuse in between)")
    ap.add_argument("--no-free-space", action="store_true", help="turn off the class-agnostic wall/obstacle TTC")
    ap.add_argument("--free-high", type=float, default=1.0, help="free-space TTC (s) for HIGH risk")
    ap.add_argument("--free-med", type=float, default=2.0, help="free-space TTC (s) for MEDIUM risk")
    ap.add_argument("--free-drop", type=float, default=0.6,
                    help="free-space alarm only if TTC < this x its recent normal (adapts to speed)")
    ap.add_argument("--min-age", type=int, default=6, help="detections in last 10 frames before an object counts")
    ap.add_argument("--no-window", action="store_true", help="only save the video (no display)")
    args = ap.parse_args()

    from ultralytics import YOLO
    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise SystemExit(f"Video file not found: {src}")
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    model = YOLO(args.model)
    names = model.names
    est = LaneRisk(W, H, fps, hfov_deg=args.hfov, lane_bottom=args.lane_bottom,
                   lane_top=args.lane_top, horizon=args.horizon, shift=args.shift,
                   min_age=args.min_age)
    timeline = deque(maxlen=max(1, int(10 * fps)))
    fs_w = 640
    fs_h = round(H * fs_w / W)
    fspace = None if args.no_free_space else FreeSpaceTTC(fs_w, fs_h, fps, horizon=args.horizon)
    free_counts = Counter()
    free_hist = deque(maxlen=max(30, int(10 * fps)))    # last 10 s of free-space TTC = the normal at this speed
    free_win = deque(maxlen=max(5, int(0.5 * fps)))     # last 0.5 s of instant free-space levels (vote)
    seg = None
    if args.road_seg:
        from road_path import RoadSegmenter, ego_path
        seg = RoadSegmenter(args.seg_model)
        est.path_scale = DISP_W / W
    path_found = 0
    ticks = deque(maxlen=30)
    decisions, first_recs, writer = Counter(), Counter(), None
    if not args.no_window:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 1300, 560)

    n = -1
    for n, r in enumerate(model.track(source=str(src), stream=True, persist=True,
                                      tracker="bytetrack.yaml", conf=args.conf, imgsz=args.imgsz,
                                      device=args.device, verbose=False,
                                      half=(not args.no_half and str(args.device) != "cpu"))):
        ticks.append(time.time())
        dets = []
        if r.boxes is not None and r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                                 r.boxes.cls.int().tolist()):
                dets.append((tid, names[c], x1, y1, x2, y2))
        free = None
        if fspace is not None:
            g = cv2.cvtColor(cv2.resize(r.orig_img, (fs_w, fs_h), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            ft, _ = fspace.step(g)
            # alarm only when TTC falls well below its own recent normal (adapts to speed: the ground
            # itself "expands" faster on a highway), and only when most of the last 0.5 s agree
            base = float(np.median(free_hist)) if len(free_hist) >= free_hist.maxlen // 2 else None
            sudden = ft is not None and base is not None and ft < args.free_drop * base
            inst = ("HIGH" if sudden and ft < args.free_high else
                    "MEDIUM" if sudden and ft < args.free_med else "LOW")
            if ft is not None:
                free_hist.append(min(ft, 10.0))
            free_win.append(inst)
            votes = Counter(free_win)
            fr = ("HIGH" if votes["HIGH"] >= 0.4 * len(free_win) else
                  "MEDIUM" if votes["HIGH"] + votes["MEDIUM"] >= 0.4 * len(free_win) else "LOW")
            free = (ft, fr)
            free_counts[fr] += 1
        if seg is not None:
            if n % args.seg_every == 0:
                small = cv2.resize(r.orig_img, (DISP_W, round(H * DISP_W / W)), interpolation=cv2.INTER_AREA)
                est.path_poly, est.path_mask = ego_path(seg.road_mask(small))
            path_found += est.path_poly is not None
        decision, risk, objs, raw = est.step(n / fps, dets, free[1] if free else "LOW")
        recs, top = recommend(objs, risk, est, free)
        decisions[decision] += 1
        first_recs[recs[0].split(":")[0]] += 1
        timeline.append(risk)

        frame = draw_lane(r.orig_img.copy(), objs, decision, risk, est)
        frame = cv2.resize(frame, (DISP_W, round(H * DISP_W / W)), interpolation=cv2.INTER_AREA)
        if fspace is not None:
            k = DISP_W / fs_w
            x0, y0, x1, y1 = (int(v * k) for v in fspace.roi)
            fc = COLOR[free[1]] if free[1] != "LOW" else (200, 200, 200)
            cv2.rectangle(frame, (x0, y0), (x1, y1), fc, 1)
            cv2.putText(frame, "free space", (x0 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fc, 1,
                        cv2.LINE_AA)
        road = [o for o in objs if o["cls"] in REAL_HEIGHT]
        live = (len(ticks) - 1) / (ticks[-1] - ticks[0]) if len(ticks) > 1 else 0
        tot = sum(decisions.values())
        stats = [f"Time {n / fps:5.1f} s   processing {live:4.1f} FPS",
                 f"Road users {len(road)}   two-wheelers {sum(o['cls'] in TWO_WHEELERS for o in road)}"
                 f"   autos {sum(o['cls'] == 'autorickshaw' for o in road)}",
                 f"Vulnerable users {sum(o['cls'] in VULNERABLE for o in road)}",
                 f"So far: maintain {decisions['MAINTAIN SPEED'] / tot:.0%}  slow "
                 f"{decisions['SLOW DOWN'] / tot:.0%}  stop {decisions['STOP'] / tot:.0%}"]
        view = np.hstack([frame, panel(frame.shape[0], src.name, decision, risk, top, recs,
                                       stats, timeline, free)])
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{src.stem}_live.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, view.shape[1::-1])
        writer.write(view)
        if args.no_window:
            continue
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            key = 0
            while key not in (ord(" "), ord("q")):
                key = cv2.waitKey(0) & 0xFF
                if key == ord("s"):
                    cv2.imwrite(str(out / f"snap_{n}.jpg"), view)
        if key == ord("s"):
            cv2.imwrite(str(out / f"snap_{n}.jpg"), view)
            print("screenshot saved")
        if key == ord("q"):
            break

    if writer:
        writer.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    frames = max(1, n + 1)
    lines = [f"Video: {src.name}  ({W}x{H}, {fps:.0f} fps, {frames} frames)",
             f"Model: {args.model}", "Decisions:"]
    lines += [f"  {k:15s} {v:6d} ({v / frames:.1%})" for k, v in decisions.most_common()]
    if seg is not None:
        lines += [f"Road-following path found in {path_found / frames:.0%} of frames (trapezoid used otherwise)"]
    if free_counts:
        lines += ["Free-space (any obstacle) risk frames: " +
                  "  ".join(f"{k} {free_counts[k]}" for k in ("HIGH", "MEDIUM", "LOW"))]
    lines += ["Main recommendation shown:"]
    lines += [f"  {k:40s} {v:6d} frames" for k, v in first_recs.most_common()]
    (out / f"{src.stem}_live_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Saved {out / (src.stem + '_live.mp4')}")


if __name__ == "__main__":
    main()
