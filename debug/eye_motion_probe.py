#!/usr/bin/env python3
"""Does the eye know when it moves? A read-only probe on the running machine.

    python debug/eye_motion_probe.py                     # record 20 min, then summarise
    python debug/eye_motion_probe.py --minutes 60 --save-frames
    python debug/eye_motion_probe.py --analyze event_log/eye_probe_20261218_1730.jsonl

Dec 18. Today's clips: 44% of the frames sent to the model were blurred, the
head was flagged as moving on 4-6 of 6 buffer frames in nearly every window,
and near-still views alternated sharp/blurred frame to frame. Before touching
the gaze code this separates the candidates: breathing sway, Perlin drift,
glances, servo hunting, or wobble no command explains.

It records, side by side, from the machine API on 127.0.0.1:8801 (machine.py
must be running; nothing is written to the machine):
  - every frame-buffer JPEG (/cam/pov, ~2 fps, the frames the clips are cut
    from): sharpness, the axis of any blur, and the optical whole-view shift
    fitted from tracked corners (the method of vision/scene_motion.py), plus
    that estimator's own verdict;
  - the commanded head pose (/state gaze, whole degrees) at --pose-hz, so each
    frame interval carries the commanded change and the commanded path length
    (an oscillation that returns to where it started has zero net change but
    a path).

Limits: frames are timed on arrival (up to ~0.3 s after capture); the pose is
the gaze module's command, not a measured servo angle, rounded to degrees.
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

API = os.getenv("MACHINE_API", "http://127.0.0.1:8801")


class PosePoller(threading.Thread):
    def __init__(self, hz: float, sink):
        super().__init__(daemon=True)
        self.period = 1.0 / hz
        self.sink = sink
        self.samples = []  # (ts, pan, tilt, state)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self._last_caption_ts = None

    def run(self):
        while not self.stop.is_set():
            t0 = time.time()
            try:
                with urllib.request.urlopen(f"{API}/state", timeout=2) as r:
                    s = json.load(r)
                g = s.get("gaze") or {}
                ts = time.time()
                if g.get("pan") is not None:
                    row = (ts, float(g["pan"]), float(g["tilt"]), g.get("state"))
                    with self.lock:
                        self.samples.append(row)
                    self.sink({"kind": "pose", "ts": ts, "pan": row[1], "tilt": row[2], "state": row[3]})
                cts = s.get("caption_ts")
                if cts and cts != self._last_caption_ts:
                    if self._last_caption_ts is not None:
                        self.sink({"kind": "caption", "ts": cts, "caption": (s.get("caption") or "")[:200]})
                    self._last_caption_ts = cts
            except Exception as e:
                self.sink({"kind": "pose_error", "ts": time.time(), "error": str(e)[:120]})
            self.stop.wait(max(0.0, self.period - (time.time() - t0)))

    def window(self, t0: float, t1: float):
        """Commanded pose at t0 and t1, path length between, the state at t1."""
        with self.lock:
            pts = [p for p in self.samples if t0 - 1.0 <= p[0] <= t1]
        if not pts:
            return None
        before = [p for p in pts if p[0] <= t0]
        start = before[-1] if before else pts[0]
        inside = [start] + [p for p in pts if t0 < p[0] <= t1]
        end = inside[-1]
        path = sum(abs(b[1] - a[1]) + abs(b[2] - a[2]) for a, b in zip(inside, inside[1:]))
        return {"d_pan": end[1] - start[1], "d_tilt": end[2] - start[2], "path_deg": path, "pan": end[1], "tilt": end[2], "state": end[3]}


def mjpeg_frames(url: str):
    """Yield (arrival_ts, jpeg_bytes) from a multipart/x-mixed-replace stream."""
    with urllib.request.urlopen(url, timeout=10) as r:
        while True:
            line = r.readline()
            if not line:
                return
            if not line.startswith(b"--frame"):
                continue
            length = None
            while True:
                h = r.readline().strip()
                if not h:
                    break
                if h.lower().startswith(b"content-length:"):
                    length = int(h.split(b":", 1)[1])
            if length:
                yield time.time(), r.read(length)


def sharpness(gray: np.ndarray) -> dict:
    g = cv2.resize(gray, (640, int(gray.shape[0] * 640 / gray.shape[1])), interpolation=cv2.INTER_AREA)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx = float(np.mean(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2))
    gy = float(np.mean(cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2))
    # Motion blur along an axis removes gradients ACROSS it: a pan smears
    # vertical edges, so gx falls relative to gy.
    return {"sharp": lap, "grad_x_over_y": gx / max(gy, 1e-6), "brightness": float(g.mean())}


def whole_view_shift(prev: np.ndarray, cur: np.ndarray):
    """Fit one rigid transform to tracked corners (as vision/scene_motion.py),
    but report its parts and the share of points that disagree with it."""
    corners = cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.01, minDistance=8)
    if corners is None or len(corners) < 20:
        return {"fit": "few_features"}
    moved, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, corners, None)
    ok = status.ravel() == 1
    src, dst = corners[ok], moved[ok]
    if len(src) < 20:
        return {"fit": "few_tracked", "tracked": int(len(src))}
    m, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if m is None:
        return {"fit": "no_transform", "tracked": int(len(src))}
    inl = inliers.ravel().astype(bool)
    out = {
        "fit": "ok",
        "dx": float(m[0, 2]),
        "dy": float(m[1, 2]),
        "shift_px": float(np.hypot(m[0, 2], m[1, 2])),
        "rot_deg": float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))),
        "tracked": int(len(src)),
        "outlier_frac": float(1.0 - inl.mean()),
    }
    if (~inl).sum() >= 4:
        cx = float(dst[~inl][:, 0, 0].mean()) / cur.shape[1]
        out["outlier_where"] = "left" if cx < 0.33 else "right" if cx > 0.66 else "middle"
    return out


def record(args) -> str:
    from vision.scene_motion import SceneMotionEstimator

    out_path = args.out or os.path.join(ROOT, "event_log", f"eye_probe_{time.strftime('%Y%m%d_%H%M')}.jsonl")
    frame_dir = out_path[:-6] + "_frames" if args.save_frames else None
    if frame_dir:
        os.makedirs(frame_dir, exist_ok=True)
    fh = open(out_path, "a", buffering=1)
    lock = threading.Lock()

    def sink(row):
        with lock:
            fh.write(json.dumps(row) + "\n")

    try:
        with urllib.request.urlopen(f"{API}/state", timeout=3) as r:
            run_id = json.load(r).get("run_id")
    except Exception as e:
        sys.exit(f"machine API not reachable at {API} ({e}) — is machine.py running?")
    sink({"kind": "meta", "ts": time.time(), "run_id": run_id, "pose_hz": args.pose_hz, "api": API})
    print(f"[probe] run {run_id} → {out_path}")

    poller = PosePoller(args.pose_hz, sink)
    poller.start()
    estimator = SceneMotionEstimator()
    prev_small, prev_ts, n = None, None, 0
    deadline = time.time() + args.minutes * 60
    try:
        for ts, jpg in mjpeg_frames(f"{API}/cam/pov"):
            gray = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
            if gray is None:
                continue
            small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
            row = {"kind": "frame", "ts": ts, "w": int(gray.shape[1] * 2), **sharpness(gray)}
            if prev_small is not None:
                row["dt"] = ts - prev_ts
                row.update(whole_view_shift(prev_small, small))
                cmd = poller.window(prev_ts, ts)
                if cmd:
                    row.update(cmd)
            machine = estimator.update(small)
            row["machine_valid"] = machine["valid"]
            row["machine_reason"] = machine["reason"]
            row["machine_residual"] = machine["residual_fraction"] if machine["valid"] else None
            if frame_dir:
                cv2.imwrite(os.path.join(frame_dir, f"{ts:.2f}.jpg"), cv2.resize(gray, (480, 270)), [cv2.IMWRITE_JPEG_QUALITY, 80])
            sink(row)
            prev_small, prev_ts = small, ts
            n += 1
            if n % 60 == 0:
                print(f"[probe] {n} frames, {(deadline - time.time()) / 60:.1f} min left")
            if time.time() > deadline:
                break
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"[probe] stream ended: {e}")
    finally:
        poller.stop.set()
        poller.join(timeout=2)
        fh.close()
    return out_path


def _pct(x):
    return f"{100.0 * x:.0f}%"


def analyze(path: str) -> None:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    frames = [r for r in rows if r["kind"] == "frame"]
    poses = [r for r in rows if r["kind"] == "pose"]
    captions = [r for r in rows if r["kind"] == "caption"]
    meta = next((r for r in rows if r["kind"] == "meta"), {})
    if len(frames) < 10:
        print("too few frames")
        return
    span = frames[-1]["ts"] - frames[0]["ts"]
    print(f"run {meta.get('run_id')}  {len(frames)} frames over {span / 60:.1f} min, {len(poses)} pose samples, {len(captions)} captions")

    sharp = np.array([f["sharp"] for f in frames])
    p90 = np.percentile(sharp, 90)
    blurred = sharp < 0.4 * p90
    print(f"\nSHARPNESS  p10/p50/p90 {np.percentile(sharp, [10, 50, 90]).round(0)}  blurred (<40% of p90): {_pct(blurred.mean())}")
    s = sharp / np.maximum(1e-6, np.convolve(sharp, np.ones(9) / 9, mode="same"))
    ac1 = float(np.corrcoef(s[:-1], s[1:])[0, 1])
    print(f"  frame-to-frame alternation: lag-1 autocorrelation of local sharpness {ac1:+.2f} (negative = sharp/blur/sharp)")

    gaps = [f for f in frames if f.get("dt", 0) > 0.8]
    print(f"  intervals > 0.8 s (a buffer frame missed): {len(gaps)}")

    fit = [f for f in frames[1:] if f.get("fit") == "ok"]
    nofit = [f for f in frames[1:] if f.get("fit") != "ok"]
    print(f"\nOPTICAL WHOLE-VIEW SHIFT  fitted on {len(fit)}/{len(frames) - 1} intervals; no fit: {len(nofit)}")
    bins = [(0, 1), (1, 3), (3, 10), (10, 25), (25, 1e9)]
    idx = {id(f): i for i, f in enumerate(frames)}
    for lo, hi in bins:
        sel = [f for f in fit if lo <= f["shift_px"] < hi]
        if not sel:
            continue
        b = np.mean([blurred[idx[id(f)]] for f in sel])
        cmd = np.mean([f.get("path_deg", 0) > 0 for f in sel])
        print(
            f"  {lo:>4}-{hi if hi < 1e9 else 'inf':>4} px  {len(sel):5d} ({_pct(len(sel) / len(fit))})  blurred {_pct(b):>4}  commanded move in interval {_pct(cmd):>4}"
        )
    nb = [f for f in nofit]
    if nb:
        print(f"  no fit: blurred {_pct(np.mean([blurred[idx[id(f)]] for f in nb]))}")

    with_cmd = [f for f in fit if "path_deg" in f]
    if with_cmd:
        still_cmd = [f for f in with_cmd if f["path_deg"] == 0]
        moved_cmd = [f for f in with_cmd if f["path_deg"] > 0]
        print("\nCOMMAND vs EYE")
        if still_cmd:
            wob = [f for f in still_cmd if f["shift_px"] > 2]
            print(
                f"  no command in the interval: {len(still_cmd)}; view moved >2 px anyway: {len(wob)} ({_pct(len(wob) / len(still_cmd))}),"
                f" blurred {_pct(np.mean([blurred[idx[id(f)]] for f in still_cmd]))}"
            )
        if moved_cmd:
            quiet = [f for f in moved_cmd if f["shift_px"] < 0.7]
            print(
                f"  commanded move: {len(moved_cmd)}; view did not move (<0.7 px): {len(quiet)} ({_pct(len(quiet) / len(moved_cmd))}),"
                f" blurred {_pct(np.mean([blurred[idx[id(f)]] for f in moved_cmd]))}"
            )
            ret = [f for f in moved_cmd if f["path_deg"] > 0 and abs(f["d_pan"]) + abs(f["d_tilt"]) == 0]
            print(f"  commanded path that returned to its start within one interval (oscillation): {len(ret)} ({_pct(len(ret) / len(moved_cmd))})")
        seq = [f for f in frames[1:] if "d_pan" in f]
        for axis, px, deg in (("pan", "dx", "d_pan"), ("tilt", "dy", "d_tilt")):
            for lag in (0, 1):
                pairs = np.array(
                    [(a[deg], b[px]) for a, b in zip(seq, seq[lag:]) if a[deg] != 0 and b.get("fit") == "ok" and b["ts"] - a["ts"] < 0.8 * lag + 0.1]
                )
                if len(pairs) >= 8:
                    k = float(np.sum(pairs[:, 0] * pairs[:, 1]) / np.sum(pairs[:, 0] ** 2))
                    r = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
                    print(
                        f"  {axis}, eye {lag} interval(s) after command: {k:+.1f} px per commanded degree at 320 px wide (r={r:+.2f}, n={len(pairs)})"
                    )
        print("  (a 60-degree lens at 320 px is ~5.3 px per degree; a weak r means the command is not what the camera did)")

    states = {}
    for f in with_cmd:
        states.setdefault(f.get("state"), []).append(f)
    if states:
        print("\nBY GAZE STATE")
        for st, sel in sorted(states.items(), key=lambda kv: -len(kv[1])):
            print(
                f"  {str(st):9s} {len(sel):5d}  blurred {_pct(np.mean([blurred[idx[id(f)]] for f in sel])):>4}"
                f"  median shift {np.median([f['shift_px'] for f in sel]):.1f} px  median path {np.median([f['path_deg'] for f in sel]):.1f} deg"
            )

    if len(poses) > 50:
        t = np.array([p["ts"] for p in poses])
        hz = float(meta.get("pose_hz") or (len(t) - 1) / (t[-1] - t[0]))
        print(f"\nCOMMANDED POSE  ({hz:.0f} Hz samples, whole degrees; Nyquist {hz / 2:.1f} Hz)")
        for axis in ("pan", "tilt"):
            v = np.array([p[axis] for p in poses])
            grid = np.arange(t[0], t[-1], 1.0 / hz)
            g = np.interp(grid, t, v)
            g = g - np.convolve(g, np.ones(int(hz * 20)) / int(hz * 20), mode="same")
            spec = np.abs(np.fft.rfft(g * np.hanning(len(g)))) ** 2
            freq = np.fft.rfftfreq(len(g), 1.0 / hz)
            keep = freq > 0.03
            top = np.argsort(spec[keep])[-3:][::-1]
            share = spec[keep][top] / spec[keep].sum()
            peaks = ", ".join(f"{freq[keep][i]:.2f} Hz ({_pct(sh)})" for i, sh in zip(top, share))
            print(f"  {axis}: range {v.min():.0f}-{v.max():.0f}, strongest periods {peaks}")
        still, run_start = [], t[0]
        for a, b in zip(poses, poses[1:]):
            if (a["pan"], a["tilt"]) != (b["pan"], b["tilt"]):
                still.append(b["ts"] - run_start)
                run_start = b["ts"]
        still.append(t[-1] - run_start)
        still = np.array(still)
        print(
            f"  holds (pose unchanged): median {np.median(still):.1f} s, longest {still.max():.0f} s;"
            f" time spent in holds >= 1.5 s: {_pct(still[still >= 1.5].sum() / (t[-1] - t[0]))}"
        )

    res = [f["machine_residual"] for f in frames if f.get("machine_residual") is not None]
    reasons = {}
    for f in frames:
        if not f.get("machine_valid"):
            reasons[f.get("machine_reason")] = reasons.get(f.get("machine_reason"), 0) + 1
    print(f"\nMACHINE'S OWN ESTIMATOR  valid {len(res)}/{len(frames)}; refused: {reasons}")
    if res:
        print(f"  residual (world motion) p50/p90/max {np.percentile(res, [50, 90, 100]).round(3)}")

    if captions:
        near = []
        for c in captions:
            win = [i for i, f in enumerate(frames) if c["ts"] - 12 <= f["ts"] <= c["ts"]]
            if win:
                near.append(np.mean(blurred[win]))
        if near:
            print(f"\nIn the ~12 s before each caption landed: blurred share mean {_pct(np.mean(near))} over {len(near)} captions")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--pose-hz", type=float, default=8.0)
    ap.add_argument("--out", help="JSONL path (default event_log/eye_probe_<time>.jsonl)")
    ap.add_argument("--save-frames", action="store_true", help="also keep each frame, 480 px grey, next to the JSONL")
    ap.add_argument("--analyze", metavar="JSONL", help="summarise an earlier recording instead of recording")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
        return
    analyze(record(args))


if __name__ == "__main__":
    main()
