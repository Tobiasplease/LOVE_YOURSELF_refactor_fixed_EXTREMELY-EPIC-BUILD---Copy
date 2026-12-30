#!/usr/bin/env python3
"""
The head stops when asked and starts again when released (gaze rework stage 1,
Dec 21 2026); it coasts to rest instead of halting, and a held gaze sways
(Dec 21, late). Drives vision.gaze.update_gaze with an empty room and no servos.

    python debug/test_gaze_hold.py
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import config
from vision import gaze

FRAME = np.zeros((720, 1280, 3), np.uint8)
EMOTION = "calm_observant"


def run(seconds: float, until_moving: bool = False) -> list:
    poses = []
    end = time.time() + seconds
    while time.time() < end or (until_moving and math.hypot(*gaze._recent_velocity(time.time())) < 1.0 and time.time() < end + 20):
        gaze.update_gaze(FRAME, None, EMOTION)
        poses.append((time.time(), gaze.physics_state.pan, gaze.physics_state.tilt, gaze.settled_for()))
        time.sleep(1 / 30)
    return poses


def travel(poses: list) -> float:
    return sum(abs(b[1] - a[1]) + abs(b[2] - a[2]) for a, b in zip(poses, poses[1:]))


def peak_speed(poses: list) -> float:
    return max(math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(poses, poses[1:]))


def sway_numbers(emotion: str) -> tuple:
    """Pan peak in degrees and the fastest the sway ever moves, in deg/s, worked out from the curve itself."""
    share, period = gaze.HOLD_SWAY[emotion]
    amp = config.GAZE_HOLD_SWAY_DEG * share

    def at(t):
        r = min(1.0, t / gaze.HOLD_SWAY_RAMP_S)
        g = amp * r * r * (3 - 2 * r)
        ph = 2 * math.pi * t / period
        return g * math.sin(ph), g * gaze.HOLD_SWAY_TILT_SHARE * math.sin(ph / gaze.HOLD_SWAY_TILT_PERIOD_MULT + math.pi / 2)

    h = 0.002
    return amp, max(math.hypot(at(i * h + h)[0] - at(i * h)[0], at(i * h + h)[1] - at(i * h)[1]) / h for i in range(int(120 / h)))


def eased_and_swaying() -> None:
    ease, quiet = config.GAZE_HOLD_EASE_S, config.GAZE_SETTLE_QUIET_S
    free = run(6.0, until_moving=True)
    before = (gaze.physics_state.pan, gaze.physics_state.tilt)
    gaze.hold(40.0)
    t_hold = time.time()
    vel, rest = gaze._hold_vel, (gaze._hold_pan, gaze._hold_tilt)
    held = run(18.0)
    past = gaze.pose_at(time.time() - 0.5)
    gaze.release_hold()
    after = run(6.0)

    coast = [(t_hold, before[0], before[1], 0.0)] + [p for p in held if p[0] - t_hold <= ease]
    left = [math.hypot(rest[0] - p[1], rest[1] - p[2]) for p in coast]
    speed0 = math.hypot(*vel)
    print(f"free: {travel(free):.1f} deg of travel, {speed0:.2f} deg/s when asked to stop")
    print(f"coast: {travel(coast):.2f} deg over {ease:.1f} s; distance to rest {left[0]:.2f} -> {left[-1]:.3f} deg, largest step back {max(b - a for a, b in zip(left, left[1:])):.4f} deg")
    assert all(b <= a + 1e-6 for a, b in zip(left, left[1:])), "the coast only ever closes on its rest point"
    assert left[0] <= speed0 * ease / 3 + 0.01 and left[-1] < 0.05, "the coast is a third of speed x ease and ends at rest"

    first_rest = next(t - t_hold for t, _, _, s in held if s > 0)
    first_settled = next(t - t_hold for t, _, _, s in held if s >= quiet)
    late = [p for p in held if p[0] - t_hold > ease + quiet + 0.1]
    print(f"settled: at rest {first_rest:.2f} s after hold(), counted stopped (quiet {quiet} s) at {first_settled:.2f} s, still counted {len(late)} of {len(late)} samples into the sway")
    assert abs(first_rest - ease) < 0.12 and abs(first_settled - ease - quiet) < 0.12, "at rest when the coast ends"
    assert all(p[3] >= quiet for p in late), "the sway does not unsettle it"

    amp, fastest = sway_numbers(EMOTION)
    sway = [p for p in held if p[0] - t_hold > ease]
    off_pan = max(abs(p[1] - rest[0]) for p in sway)
    off_tilt = max(abs(p[2] - rest[1]) for p in sway)
    seen = peak_speed(sway)
    print(f"sway ({EMOTION}): pan within {off_pan:.2f} deg of rest (limit {amp:.2f}), tilt within {off_tilt:.2f} (limit {amp * gaze.HOLD_SWAY_TILT_SHARE:.2f}), {travel(sway):.1f} deg of travel")
    print(f"sway speed: fastest seen {seen:.3f} deg/s, fastest the curve allows {fastest:.3f} deg/s = {fastest / 30:.4f} deg in a 1/30 s exposure = {fastest:.2f} px at 2560 wide, {fastest / 30 * 4:.2f} px at 320 wide")
    assert off_pan <= amp + 0.01 and off_tilt <= amp * gaze.HOLD_SWAY_TILT_SHARE + 0.01, "the sway stays inside its amplitude"
    assert off_pan > 0.5 * amp, "the sway is there"
    assert seen <= fastest * 1.15 + 0.02, "the sway is as slow as computed"
    assert abs(past[0] - held[-1][1]) < 0.5, "pose_at reads the held pose, sway included"
    print(f"released 6 s: {travel(after):.1f} deg of travel")
    assert travel(after) > 2.0 and gaze.settled_for() < 1.0, "the head moves again once released"


def dead_halt() -> None:
    config.GAZE_HOLD_EASE_S, config.GAZE_HOLD_SWAY_DEG = 0.0, 0.0
    run(4.0)
    gaze.hold(30.0)
    t_hold = time.time()
    held = run(5.0)
    tail = [p for p in held if p[0] - t_hold > 2.0]
    past = gaze.pose_at(time.time() - 0.5)
    gaze.release_hold()
    after = run(6.0)
    print(f"ease and sway off, held 5 s: {travel(held):.1f} deg in all, {travel(tail):.3f} deg after the first 2 s, settled for {tail[-1][3]:.1f} s at the end")
    print(f"released 6 s: {travel(after):.1f} deg of travel")
    assert travel(tail) < 0.05, "the head keeps still while held"
    assert tail[-1][3] > 2.0, "and counts as stopped"
    assert abs(past[0] - tail[-1][1]) < 0.5, "pose_at reads the held pose"
    assert travel(after) > 2.0 and gaze.settled_for() < 1.0, "the head moves again once released"


def main() -> None:
    eased_and_swaying()
    dead_halt()
    print("ok")


if __name__ == "__main__":
    main()
