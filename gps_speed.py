"""
GPS from the college dashcam (.NMEA files next to each .TS clip): vehicle speed, route, distance.
CPU only, runs in seconds. Used for: Indian-road context in the report, and speed-aware risk (M7).

Usage:
    python gps_speed.py --videos data/college_videos --out results/gps

Reads the $GPRMC sentence (time, position, speed over ground in knots).
Outputs (in --out):
    gps_all.csv          one row per GPS fix: clip, time, lat, lon, speed_kmh
    clip_summary.csv     per clip: start time, duration, avg / max speed, distance
    speed_profile.png    speed over the whole drive
    route.png            the driven route (lat/lon), coloured by speed
    summary.txt          totals for the report
"""
import argparse
import csv
import math
from pathlib import Path

KNOT_TO_KMH = 1.852


def nmea_ok(line):
    """Validate the *XX checksum of an NMEA sentence."""
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, cs = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cs[:2], 16)
    except ValueError:
        return False


def to_deg(value, hemi):
    if not value:
        return None
    dot = value.index(".")
    deg = float(value[:dot - 2]) + float(value[dot - 2:]) / 60.0
    return -deg if hemi in ("S", "W") else deg


def parse_rmc(path):
    fixes = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line.startswith(("$GPRMC", "$GNRMC")) or not nmea_ok(line):
            continue
        p = line.split(",")
        if len(p) < 10 or p[2] != "A":          # A = valid fix
            continue
        t = p[1]
        secs = int(t[0:2]) * 3600 + int(t[2:4]) * 60 + float(t[4:])
        fixes.append(dict(utc=f"{t[0:2]}:{t[2:4]}:{t[4:6]}", secs=secs,
                          lat=to_deg(p[3], p[4]), lon=to_deg(p[5], p[6]),
                          kmh=float(p[7] or 0) * KNOT_TO_KMH))
    return fixes


def haversine(a, b):
    R = 6371000.0
    la1, la2 = math.radians(a["lat"]), math.radians(b["lat"])
    dla, dlo = la2 - la1, math.radians(b["lon"] - a["lon"])
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/college_videos")
    ap.add_argument("--out", default="results/gps")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.videos).glob("*.NMEA"))
    if not files:
        raise SystemExit(f"No .NMEA files in {args.videos}")

    rows, summary, allfix = [], [], []
    for f in files:
        fx = parse_rmc(f)
        if not fx:
            summary.append([f.stem, "", 0, "", "", 0])
            continue
        dist = sum(haversine(fx[i - 1], fx[i]) for i in range(1, len(fx)))
        sp = [x["kmh"] for x in fx]
        summary.append([f.stem, fx[0]["utc"], round(fx[-1]["secs"] - fx[0]["secs"]),
                        f"{sum(sp) / len(sp):.1f}", f"{max(sp):.1f}", f"{dist / 1000:.2f}"])
        for x in fx:
            rows.append([f.stem, x["utc"], f"{x['lat']:.6f}", f"{x['lon']:.6f}", f"{x['kmh']:.1f}"])
            allfix.append(x)

    with open(out / "gps_all.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "utc_time", "lat", "lon", "speed_kmh"])
        w.writerows(rows)
    with open(out / "clip_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "start_utc", "duration_s", "avg_kmh", "max_kmh", "distance_km"])
        w.writerows(summary)

    sp = [x["kmh"] for x in allfix]
    total_km = sum(float(s[5]) for s in summary)
    bands = [("stopped / crawling (< 10 km/h)", 0, 10), ("city (10-40)", 10, 40),
             ("fast road (40-70)", 40, 70), ("highway (> 70)", 70, 1e9)]
    lines = [f"GPS summary: {len(files)} clips, {len(allfix):,} fixes",
             f"Total distance: {total_km:.1f} km",
             f"Average speed: {sum(sp) / len(sp):.1f} km/h   Max: {max(sp):.1f} km/h", "",
             "Time spent in each speed band:"]
    lines += [f"  {n:32s} {100 * sum(lo <= v < hi for v in sp) / len(sp):5.1f}%" for n, lo, hi in bands]
    lines += ["", "Note: GPS time is UTC (add 5:30 for IST)."]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # speed profile
    t0 = allfix[0]["secs"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot([(x["secs"] - t0) / 60 for x in allfix], sp, lw=1, color="#2a6f97")
    ax.set_xlabel("Minutes from start of drive")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(f"College dashcam drive: speed from GPS ({total_km:.1f} km)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "speed_profile.png", dpi=150)
    plt.close(fig)

    # route coloured by speed
    fig, ax = plt.subplots(figsize=(6, 7))
    sc = ax.scatter([x["lon"] for x in allfix], [x["lat"] for x in allfix], c=sp, s=4, cmap="viridis")
    fig.colorbar(sc, label="Speed (km/h)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Driven route (GPS)")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(out / "route.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved CSVs, charts and summary in {out}")


if __name__ == "__main__":
    main()
