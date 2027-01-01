"""Gaze rework stage 2 offline: GAZE_MODE=fixation in a simulated room.

The picture is computed from the head's lagged pose, so the loop is closed the
way the rig closes it. Checks the face reflex, the fade to body and to rest,
body capture, the model looking away and back, sudden movement, rest + sway,
the follow-up question, and the caption's gaze lines. No servos, no server.

    python debug/test_fixation.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from config import config as cfg

cfg.GAZE_MODE = "fixation"
cfg.GAZE_FOLLOWUP = "act"
STANDING_N = cfg.GAZE_STANDING_EVERY_N
cfg.GAZE_STANDING_EVERY_N = 0  # run() asks for a line every frame; the real loop asks once per caption
cfg.GAZE_MICRO_GLANCES = False  # random glances would disturb the deterministic checks; tested on their own below

_clock = [time.time()]
time.time = lambda: _clock[0]

from vision import fixation, gaze  # noqa: E402

W, H, FPS = 1280, 720, 30
DW, DH = cfg.GAZE_DEG_PER_FRAME_W, cfg.GAZE_DEG_PER_FRAME_H


def to_picture(world_pan, world_tilt, pose):
    """Where a thing at (world_pan, world_tilt) appears, in pixels, seen from pose."""
    return W * (0.5 - (world_pan - pose[0]) / DW), H * (0.5 - (world_tilt - pose[1]) / DH)


def frame_with(spots, pose):
    img = np.full((H, W, 3), 90, np.uint8)
    for wp, wt, r in spots:
        x, y = to_picture(wp, wt, pose)
        if 0 <= x < W and 0 <= y < H:
            img[max(0, int(y - r)) : int(y + r), max(0, int(x - r)) : int(x + r)] = 230
    return img


def run(seconds, face_at=None, body_at=None, spots=(), held=False):
    lines = []
    for _ in range(int(seconds * FPS)):
        _clock[0] += 1.0 / FPS
        gaze._hold_until = _clock[0] + 60 if held else 0.0
        seen_from = gaze.pose_at(_clock[0] - cfg.GAZE_POSE_LAG_S)
        face = body = None
        if face_at:
            x, y = to_picture(*face_at, seen_from)
            if 0 < x < W and 0 < y < H:
                face = (x - 40, y - 50, x + 40, y + 50)
        if body_at:
            x, y = to_picture(*body_at, seen_from)
            if 0 < x < W and 0 < y < H:
                body = (x - 120, y - 60, x + 120, y + 500)
        gaze.update_gaze(frame_with(spots, seen_from), face, "calm_observant", person_bbox=body)
        item = fixation.take_line()
        if item and (not lines or lines[-1] != item["text"]):
            lines.append(item["text"])
            fixation.mark_said(item)
    return lines


def pose():
    return gaze.servo_x, gaze.servo_y


ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'ok  ' if cond else 'FAIL'} {name}  {detail}")


# settle somewhere quiet first
fixation._set("place", 90, 100, "test", _clock[0])
gaze.physics_state.pan, gaze.physics_state.tilt = 90.0, 100.0
run(4)
check("rests at its place", abs(pose()[0] - 90) < 1.5 and abs(pose()[1] - 100) < 1.5, f"pose {pose()}")
check("rest counts as settled though it sways", gaze.settled_for() > 0.5, f"settled_for {gaze.settled_for():.1f}")

# a face appears at the picture's left (world pan 110), during a caption
lines = run(3, face_at=(110, 105), held=True)
check("face takes the head even while held", fixation.current()["kind"] == "face", fixation.current()["kind"])
check("face is centred", abs(pose()[0] - 110) < 3 and abs(pose()[1] - 105) < 3, f"pose {tuple(round(v, 1) for v in pose())}")
check("face line said once", len(lines) == 1 and "face" in lines[0], lines)

# the face walks right; the head follows
run(4, face_at=(80, 105))
check("face followed", abs(pose()[0] - 80) < 3, f"pan {pose()[0]:.1f}")

# face lost, body still seen: falls back to the body after the grace
run(cfg.GAZE_FACE_GRACE_S + 1, body_at=(80, 120))
check("lost face falls back to the body", fixation.current()["kind"] == "body", fixation.current()["kind"])

# the model looks away from them
fixation.on_followup("upper left", {"ms": 1})
run(0.2, body_at=(80, 120), held=True)
check("a choice waits for release", fixation.current()["kind"] == "body")
lines = run(4, body_at=(80, 120))
cur = fixation.current()
check("looking away leaves them", cur["kind"] == "place" and cur["by"] == "model", cur)
check("upper left is higher pan and tilt", cur["pan"] > 85 and cur["tilt"] > 110, f"{cur['pan']:.1f}, {cur['tilt']:.1f}")
check("the look-away is said", any("looked away" in s for s in lines), lines)
run(10, body_at=(80, 120))
check("they are not recaptured while ignored", fixation.current()["kind"] == "place")
spec = fixation.followup_spec()
check("'them' is offered while someone is in view", "them" in spec["options"], spec["options"])
fixation.on_followup("them", {"ms": 1})
run(3, body_at=(80, 120))
check("'them' takes the head back", fixation.current()["kind"] == "body", fixation.current()["kind"])

# they leave
lines = run(cfg.GAZE_BODY_LINGER_S + 1)
check("lost body comes to rest", fixation.current()["kind"] == "place", fixation.current()["kind"])
check("loss is said", any("lost sight" in s for s in lines), lines)
lines = run(3, body_at=(80, 120))
check("back within minutes: followed, not announced", fixation.current()["kind"] == "body" and not lines, lines)
lines = run(cfg.GAZE_BODY_LINGER_S + 1)
check("and its loss is not announced either", fixation.current()["kind"] == "place" and not lines, lines)
fixation._motion_last = 0.0
lines = run(4, body_at=(75, 115), spots=[(70, 100, 40)])
check("no movement reflex while a person is in view", fixation.current()["kind"] != "motion", fixation.current())
run(cfg.GAZE_BODY_LINGER_S + 1)

# a still view, then something moves at the picture's lower right
here = pose()
cfg.GAZE_MOTION_REFLEX = False  # the first spot appearing is itself a movement; set the scene without it
run(3, spots=[(here[0] + 30, here[1] + 30, 30)])
cfg.GAZE_MOTION_REFLEX = True
fixation._motion_last = 0.0
lines = run(2, spots=[(here[0] + 30, here[1] + 30, 30), (here[0] - 20, here[1] - 25, 40)])
cur = fixation.current()
check("sudden movement takes the head", cur["kind"] == "motion" or cur["by"] == "reflex", cur)
check("toward it: lower right is lower pan and tilt", cur["pan"] < here[0] - 5 and cur["tilt"] < here[1] - 5, f"{cur['pan']:.1f}, {cur['tilt']:.1f}")
run(cfg.GAZE_MOTION_LOOK_S + 1)
check("a motion look becomes a resting place", fixation.current()["kind"] == "place")

# rest long enough for a duration edge
fixation._fix["since"] = _clock[0] - 125
item = fixation.take_line()
check("duration edge while resting", item and "looking here for" in item["text"], item)
fixation.mark_said(item)
check("an edge is said once", fixation.take_line() is None)

fixation.on_followup("stay", {"ms": 1})
fixation.on_followup("stay", {"ms": 1})
spec = fixation.followup_spec()
check("the question knows how long and what came before", "for " in spec["question"] and "Lately:" in spec["question"], spec["question"])
check("the question counts its own stays", "stay 2 times in a row" in spec["question"], spec["question"])
fixation._line = None
fixation._quiet_calls = 0
cfg.GAZE_STANDING_EVERY_N = STANDING_N or 5
quiet = [fixation.take_line() for _ in range(cfg.GAZE_STANDING_EVERY_N)]
check(
    "a standing line comes only after several quiet captions", all(q is None for q in quiet[:-1]) and quiet[-1] and quiet[-1].get("standing"), quiet
)
fixation.mark_said(quiet[-1])
check("and then waits again", fixation.take_line() is None)

# someone in the room but out of view: 'them' is offered and turns the head back to them
fixation.set_presence(True)
fixation._person_pose = (80.0, 120.0, _clock[0] - 30)
spec = fixation.followup_spec()
check("out of view, 'them' is still offered", "them" in spec["options"] and "out of view" in spec["question"], spec["question"])
fixation.on_followup("them", {"ms": 1})
lines = run(6)
check("'them' turns back to where they were", abs(pose()[0] - 80) < 3 and abs(pose()[1] - 120) < 3, pose())
check("and says so once", any("back to where they were" in l for l in lines), lines)
fixation.set_presence(False)
check("no belief, no 'them' out of view", "them" not in fixation.followup_spec()["options"])

# micro-glances: sparse, only while free between looks, never while held
fixation._set("place", 95, 105, "test", _clock[0])
cfg.GAZE_MICRO_GLANCES = True
cfg.GAZE_MICRO_RATE_MULT = 20.0
run(4)
held_max = 0.0
for i in range(int(20 * FPS)):
    _clock[0] += 1.0 / FPS
    gaze._hold_until = _clock[0] + 60
    gaze.update_gaze(frame_with([], gaze.pose_at(_clock[0])), None, "energized_engaged")
    if i > 1.5 * FPS:  # a glance under way when the hold began is pulled back first
        held_max = max(held_max, abs(gaze._micro["off"][0]) + abs(gaze._micro["off"][1]))
check("no glance while a look is held", held_max < 0.05, held_max)
free_max, glanced_at = 0.0, None
for _ in range(int(20 * FPS)):
    _clock[0] += 1.0 / FPS
    gaze._hold_until = 0.0
    gaze.update_gaze(frame_with([], gaze.pose_at(_clock[0])), None, "energized_engaged")
    off = abs(gaze._micro["off"][0]) + abs(gaze._micro["off"][1])
    if off > free_max:
        free_max = off
    if off > 1.0 and glanced_at is None:
        glanced_at = _clock[0]
check("glances happen while free", free_max > 1.0, free_max)
gaze._micro.update(target=(3.0, 1.0), until=_clock[0] + 5, off=(3.0, 1.0), moved_ts=_clock[0])
gaze._hold_until = _clock[0] + 60
settled = []
for _ in range(int(3 * FPS)):
    _clock[0] += 1.0 / FPS
    gaze.update_gaze(frame_with([], gaze.pose_at(_clock[0])), None, "energized_engaged")
    settled.append((gaze.settled_for(), abs(gaze._micro["off"][0]) + abs(gaze._micro["off"][1])))
check("a look pulls a glance back, and counts as settled only after it", all(off < 0.05 for sf, off in settled if sf > 0.3), settled[:3])
cfg.GAZE_MICRO_RATE_MULT = 1.0
gaze._hold_until = 0.0

spec = fixation.followup_spec()
print("\nquestion:", spec["question"])
print("grammar: ", spec["grammar"])
print("\nall ok" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
