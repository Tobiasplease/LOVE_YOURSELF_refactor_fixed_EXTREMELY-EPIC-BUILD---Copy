#!/usr/bin/env python3
"""
The head stops when asked and starts again when released (gaze rework stage 1,
Dec 21 2026). Drives vision.gaze.update_gaze with an empty room and no servos.

    python debug/test_gaze_hold.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vision import gaze

FRAME = np.zeros((720, 1280, 3), np.uint8)


def run(seconds: float) -> list:
    poses = []
    end = time.time() + seconds
    while time.time() < end:
        gaze.update_gaze(FRAME, None)
        poses.append((time.time(), gaze.physics_state.pan, gaze.physics_state.tilt))
        time.sleep(1 / 30)
    return poses


def travel(poses: list) -> float:
    return sum(abs(b[1] - a[1]) + abs(b[2] - a[2]) for a, b in zip(poses, poses[1:]))


def main() -> None:
    free = run(6.0)
    gaze.hold(30.0)
    t_hold = time.time()
    held = run(5.0)
    stop_after = next((t - t_hold for t, _, _ in held if gaze.settled_for() and t - t_hold > 0 and travel([p for p in held if p[0] >= t]) < 0.2), None)
    tail = [p for p in held if p[0] - t_hold > 2.0]
    past = gaze.pose_at(time.time() - 0.5)
    gaze.release_hold()
    after = run(6.0)
    print(f"free 6 s: {travel(free):.1f} deg of travel")
    print(f"held 5 s: {travel(held):.1f} deg in all, {travel(tail):.2f} deg after the first 2 s; within 0.2 deg of rest after {stop_after:.2f} s")
    print(f"released 6 s: {travel(after):.1f} deg of travel")
    assert gaze.settled_for() < 1.0, "it is moving again after release"
    assert travel(tail) < 0.5, "the head keeps still while held"
    assert travel(after) > 2.0, "the head moves again once released"
    assert abs(past[0] - tail[-1][1]) < 0.5, "pose_at reads the held pose"
    print("ok")


if __name__ == "__main__":
    main()
