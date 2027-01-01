"""One owner for where the head points (gaze rework stage 2, Dec 30 2026).

With GAZE_MODE=fixation, vision/gaze.py follows the single fixation held here
and nothing else: no drift, no lottery, no aware cap, no search sweep. A
fixation is where the head should point, since when, and who chose it.

Who can take the head:
- a face, at once, even during a caption (the reflex). Followed by error from
  the picture's centre. When the face is lost the head keeps looking where it
  was for FACE_GRACE_S, falls back to the body if one is seen, and otherwise
  lingers FACE_LINGER_S before the place becomes an ordinary resting place.
- a body without a face: captured after BODY_CAPTURE_S of continuous sight,
  followed more loosely (wider dead zone, softer spring), and let go sooner.
- sudden movement in a still view: a short turn to it, then it rests there.
- the model, after each caption (GAZE_FOLLOWUP=act): stay, them, or a part of
  the picture. Choosing a part of the picture while following someone means
  leaving them be: faces are not recaptured for GAZE_IGNORE_FACE_S, bodies for
  GAZE_IGNORE_BODY_S.
- a fallback wander when the model has not moved the head for a while and the
  follow-up is not acting.

Directions are in the picture's terms, measured on the Dec 18 eye probe: a
positive pan step moves the picture right, so what is on the picture's left
is at higher pan; a positive tilt step moves the picture down, so what is
above is at higher tilt. One frame width is GAZE_DEG_PER_FRAME_W commanded
degrees of pan, one frame height GAZE_DEG_PER_FRAME_H of tilt.

Every change is logged (action "fixation") and leaves one literal line for
the next caption; staying leaves a line only at duration edges.
"""

import random
import threading
import time
from collections import deque

import cv2
import numpy as np

from config import config as cfg

_lock = threading.Lock()

_fix = {"kind": "place", "pan": 90.0, "tilt": 100.0, "since": 0.0, "by": "start", "label": ""}
_ignore_face_until = 0.0
_ignore_body_until = 0.0
_face_last_seen = 0.0
_body_last_seen = 0.0
_body_seen_since = 0.0
_aim_pan = None
_aim_tilt = None
_pending = None  # a decision waiting for the head to be released
_line = None  # {"id", "text", "ts"} — the next caption's gaze line
_edges_said = set()
_motion_ring = deque()
_motion_hits = 0
_motion_last = 0.0
_wander_after = 45.0
_announced = False  # a capture line was said and its loss line has not been
_history = deque(maxlen=6)  # (ts, kind, by, label) of past fixations, for the private question
_stays = 0  # "stay" answers since the last change
_quiet_calls = 0  # captions since one carried a gaze line
_believed = False  # the presence belief, handed in by the captioner before each follow-up
_person_pose = None  # (pan, tilt, ts) where the head last followed someone

_EDGES_MIN = (1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240)

REGIONS = {
    "upper left": (-1, -1),
    "up": (0, -1),
    "upper right": (1, -1),
    "left": (-1, 0),
    "right": (1, 0),
    "lower left": (-1, 1),
    "down": (0, 1),
    "lower right": (1, 1),
}
FURTHER = {"further left": (-1, 0), "further right": (1, 0), "further up": (0, -1), "further down": (0, 1)}


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _picture_to_pose(base_pan: float, base_tilt: float, dx: float, dy: float) -> tuple:
    """Where to point to centre a spot dx, dy (fractions of the frame from its
    centre, right and down positive) seen from base_pan, base_tilt."""
    pan = base_pan - dx * cfg.GAZE_DEG_PER_FRAME_W
    tilt = base_tilt - dy * cfg.GAZE_DEG_PER_FRAME_H
    return _clamp(pan, cfg.PAN_MIN, cfg.PAN_MAX), _clamp(tilt, cfg.TILT_MIN, cfg.TILT_MAX)


def _direction_words(dpan: float, dtilt: float) -> str:
    h = "left" if dpan > 3 else "right" if dpan < -3 else ""
    v = "up" if dtilt > 3 else "down" if dtilt < -3 else ""
    if h and v:
        return f"{'upper' if v == 'up' else 'lower'} {h}"
    return h or v or ""


def _log(event: dict) -> None:
    try:
        from event_logging.event_logger import log_json_entry
        from event_logging.log_type import LogType

        log_json_entry(LogType.DEBUG, {"message": "Fixation", "action": "fixation", **event})
    except Exception:
        pass


def _say(line_id: str, **fmt) -> None:
    global _line
    try:
        from captioner.prompt_registry import P

        text = P(line_id).format(**fmt)
    except Exception:
        return
    if text:
        _line = {"id": line_id, "text": text, "ts": time.time()}


def _set(kind: str, pan: float, tilt: float, by: str, now: float, label: str = "") -> None:
    global _fix, _edges_said, _aim_pan, _aim_tilt
    global _stays
    old = _fix
    _history.append((old["since"], old["kind"], old["by"], old["label"]))
    _stays = 0
    _fix = {"kind": kind, "pan": float(pan), "tilt": float(tilt), "since": now, "by": by, "label": label}
    _edges_said = set()
    if kind not in ("face", "body"):
        _aim_pan = _aim_tilt = None
    _log({"kind": kind, "by": by, "label": label, "pan": round(pan, 1), "tilt": round(tilt, 1), "from_kind": old["kind"], "from_by": old["by"]})


def current() -> dict:
    with _lock:
        return dict(_fix)


def person_in_view(now: float = None) -> bool:
    now = now or time.time()
    return now - _face_last_seen < 1.0 or now - _body_last_seen < 1.0


# ---- the reflexes ----------------------------------------------------------


def _bbox_offset(box, w: int, h: int, aim_y: float = 0.5) -> tuple:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + (y2 - y1) * aim_y) / h
    return cx - 0.5, cy - 0.5, (x2 - x1) / w


def _follow(dx: float, dy: float, dead: float, smooth: float, pose_then: tuple) -> None:
    """Aim at the person's angle: the pose the frame was taken from plus their
    offset in it. Not cumulative, so detection jitter cannot wind it up."""
    global _aim_pan, _aim_tilt
    if abs(dx) < dead and abs(dy) < dead and _aim_pan is not None:
        return
    pan, tilt = _picture_to_pose(pose_then[0], pose_then[1], dx, dy)
    if _aim_pan is None:
        _aim_pan, _aim_tilt = pan, tilt
    else:
        _aim_pan += (pan - _aim_pan) * smooth
        _aim_tilt += (tilt - _aim_tilt) * smooth
    _fix["pan"], _fix["tilt"] = _aim_pan, _aim_tilt


def _sudden_motion(frame, now: float, head_quiet: bool):
    """A spot of change in a still view: (dx, dy) of its centre, or None.
    Compares with the view about a third of a second ago, needs the head quiet
    for that long, a change confined to part of the picture (a light switching
    or the exposure moving changes all of it), and two hits in a row."""
    global _motion_hits
    if frame is None:
        return None
    small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if not head_quiet:
        _motion_ring.clear()
        _motion_hits = 0
        return None
    _motion_ring.append((now, small))
    while _motion_ring and now - _motion_ring[0][0] > 0.6:
        _motion_ring.popleft()
    ref = next((g for t, g in _motion_ring if now - t >= 0.3), None)
    if ref is None:
        return None
    mask = (cv2.absdiff(small, ref) > cfg.GAZE_MOTION_DIFF).astype(np.uint8)
    share = float(mask.mean())
    if not (cfg.GAZE_MOTION_MIN_SHARE <= share <= cfg.GAZE_MOTION_MAX_SHARE):
        _motion_hits = 0
        return None
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _motion_hits += 1
    if _motion_hits < 2:
        return None
    _motion_hits = 0
    _motion_ring.clear()
    return float(cents[big][0] / 96.0 - 0.5), float(cents[big][1] / 54.0 - 0.5)


def step(now: float, frame, face_box, person_bbox, held: bool, pose_then: tuple, head_quiet: bool) -> dict:
    """One frame. Returns the fixation to steer toward."""
    global _face_last_seen, _body_last_seen, _body_seen_since, _pending, _motion_last, _wander_after, _announced, _person_pose
    with _lock:
        h, w = frame.shape[:2] if frame is not None else (720, 1280)
        kind = _fix["kind"]
        # Dec 30: a capture is announced only when nobody has been seen for
        # GAZE_PERSON_QUIET_S; a face dropping to the body and back, or the
        # head returning to someone it looked away from, stays silent.
        fresh = now - max(_face_last_seen, _body_last_seen) > cfg.GAZE_PERSON_QUIET_S
        face_ok = face_box is not None and now >= _ignore_face_until
        body_ok = person_bbox is not None and now >= _ignore_body_until
        if face_box is not None:
            _face_last_seen = now
        if person_bbox is not None:
            _body_last_seen = now
            _body_seen_since = _body_seen_since or now
        elif now - _body_last_seen > 1.0:
            _body_seen_since = 0.0

        if face_ok:
            dx, dy, fw = _bbox_offset(face_box, w, h)
            if kind != "face":
                _set("face", *_picture_to_pose(pose_then[0], pose_then[1], dx, dy), "reflex", now)
                if kind != "body" and fresh:
                    _say("gaze.face-found")
                    _announced = True
            _follow(dx, dy, cfg.GAZE_FACE_DEAD_ZONE + 0.4 * fw, 0.5, pose_then)
            _person_pose = (_fix["pan"], _fix["tilt"], now)
        elif kind == "face":
            lost = now - _face_last_seen
            if body_ok and lost > cfg.GAZE_FACE_GRACE_S:
                _set("body", _fix["pan"], _fix["tilt"], "reflex", now)
            elif lost > cfg.GAZE_FACE_GRACE_S + cfg.GAZE_FACE_LINGER_S:
                _set("place", _fix["pan"], _fix["tilt"], "lost", now)
                if _announced:
                    _say("gaze.face-lost")
                    _announced = False
        elif body_ok and kind != "body" and now - _body_seen_since >= cfg.GAZE_BODY_CAPTURE_S:
            dx, dy, _ = _bbox_offset(person_bbox, w, h, aim_y=0.25)
            _set("body", *_picture_to_pose(pose_then[0], pose_then[1], dx, dy), "reflex", now)
            if fresh:
                _say("gaze.body-found")
                _announced = True
        if _fix["kind"] == "body":
            if body_ok:
                dx, dy, _ = _bbox_offset(person_bbox, w, h, aim_y=0.25)
                _follow(dx, dy, cfg.GAZE_BODY_DEAD_ZONE, 0.15, pose_then)
                _person_pose = (_fix["pan"], _fix["tilt"], now)
            elif now - _body_last_seen > cfg.GAZE_BODY_LINGER_S:
                _set("place", _fix["pan"], _fix["tilt"], "lost", now)
                if _announced:
                    _say("gaze.person-lost")
                    _announced = False

        # People have their own reflex: while one is in view (followed or
        # looked away from), their movement does not count as sudden.
        if (
            _fix["kind"] in ("place", "motion")
            and now - _motion_last > cfg.GAZE_MOTION_REFRACTORY_S
            and cfg.GAZE_MOTION_REFLEX
            and not person_in_view(now)
        ):
            spot = _sudden_motion(frame, now, head_quiet)
            if spot is not None:
                _motion_last = now
                _set("motion", *_picture_to_pose(pose_then[0], pose_then[1], *spot), "reflex", now)
                _say("gaze.motion")
        elif frame is not None:
            _sudden_motion(frame, now, False)
        if _fix["kind"] == "motion" and now - _fix["since"] > cfg.GAZE_MOTION_LOOK_S:
            _fix["kind"] = "place"

        if not held and _pending is not None:
            _apply(_pending, now)
            _pending = None
        if not held and _fix["kind"] == "place" and cfg.GAZE_FOLLOWUP != "act" and now - _fix["since"] > _wander_after and not person_in_view(now):
            _wander_after = random.uniform(cfg.GAZE_WANDER_MIN_S, cfg.GAZE_WANDER_MAX_S)
            pan = _clamp(_fix["pan"] + random.uniform(-35, 35), cfg.PAN_MIN + 5, cfg.PAN_MAX - 5)
            tilt = _clamp(_fix["tilt"] + random.uniform(-15, 15), cfg.TILT_MIN + 15, cfg.TILT_MAX - 10)
            where = _direction_words(pan - _fix["pan"], tilt - _fix["tilt"])
            _set("place", pan, tilt, "wander", now)
            if where:
                _say("gaze.wander", where=where)
        return dict(_fix)


# ---- the model's choice ----------------------------------------------------


def set_presence(believed: bool) -> None:
    """Dec 30: the presence belief reaches the private question, so 'them'
    stays a real option while the head looks elsewhere (it looked down on 54%
    of looks on Jan 1 and never saw the artist's face)."""
    global _believed
    _believed = bool(believed)


def _out_of_view(now: float) -> bool:
    return _believed and not person_in_view(now) and _person_pose is not None


def _options(now: float) -> list:
    opts = ["stay"]
    if (person_in_view(now) or _out_of_view(now)) and _fix["kind"] not in ("face", "body"):
        opts.append("them")
    return opts + list(REGIONS) + list(FURTHER)


def followup_spec() -> dict:
    """The private question asked after a caption, or None. Nothing it
    answers reaches the stream."""
    if cfg.GAZE_MODE != "fixation" or cfg.GAZE_FOLLOWUP not in ("shadow", "act"):
        return None
    try:
        from captioner.prompt_registry import P
    except Exception:
        return None
    now = time.time()
    with _lock:
        kind = _fix["kind"]
        opts = _options(now)
    where = P({"face": "gaze.q-face", "body": "gaze.q-body"}.get(kind, "gaze.q-place"))
    if cfg.GAZE_FOLLOWUP_MEMORY:
        where = " ".join(x for x in (where, _awareness(now)) if x)
    if _out_of_view(now) and kind not in ("face", "body"):
        where = " ".join((where, P("gaze.q-someone-out-of-view")))
    question = P("gaze.followup-question").format(where=where, options=", ".join(opts))
    grammar = "root ::= " + " | ".join(f'"{o}"' for o in opts)
    return {"question": question, "grammar": grammar, "options": opts, "kind": kind}


def _event_words(kind: str, by: str, label: str) -> str:
    if by == "model" and label:
        if label == "them":
            return "you turned back to where they were"
        if label.startswith("further "):
            return f"you turned {label}, past what you were seeing"
        return f"you turned toward the {dict(up='top', down='bottom').get(label, label)}"
    if kind == "face":
        return "your eyes went to someone's face"
    if kind == "body":
        return "your eyes went to someone"
    if kind == "motion":
        return "something moved and your eyes went to it"
    if by == "lost":
        return "you lost sight of them"
    if by == "wander":
        return "your eyes drifted"
    return ""


def _awareness(now: float) -> str:
    """Dec 30: what the private question knows beyond the current state, so
    the choice can be a plan rather than a reflex — how long the eyes have been
    where they are, its own recent turns, how often it has chosen to stay.
    Literal, never in the stream."""
    try:
        from captioner.prompts import casual_time_string
    except Exception:
        return ""
    with _lock:
        held_s = now - _fix["since"]
        kind, by, label = _fix["kind"], _fix["by"], _fix["label"]
        past = [h for h in list(_history)[-3:] if h[0] > 0]
        stays = _stays
    parts = []
    how = casual_time_string(held_s / 60.0) if held_s >= 60 else "less than a minute"
    if kind in ("face", "body"):
        parts.append(f"You have been following them for {how}.")
    else:
        parts.append(f"Your eyes have been here for {how}.")
    recent = [w for w in (_event_words(*h[1:]) for h in past) if w]
    now_words = _event_words(kind, by, label)
    if now_words:
        recent.append(now_words)
    if len(recent) >= 2:
        parts.append("Lately: " + "; then ".join(recent[-4:]) + ".")
    if stays >= 2:
        parts.append(f"You have chosen to stay {stays} times in a row.")
    return " ".join(parts)


def on_followup(answer: str, meta: dict) -> None:
    """Called with the follow-up's answer. Logged always; acted on with
    GAZE_FOLLOWUP=act once the head is released."""
    global _pending, _stays
    answer = (answer or "").strip().lower()
    with _lock:
        kind = _fix["kind"]
    _log({"followup": answer, "kind_then": kind, **{k: v for k, v in meta.items() if k in ("ms", "cached", "prompt", "error")}})
    if cfg.GAZE_FOLLOWUP != "act" or not answer:
        return
    with _lock:
        if answer == "stay":
            _stays += 1
        _pending = answer


def _apply(answer: str, now: float) -> None:
    global _ignore_face_until, _ignore_body_until, _body_seen_since
    kind = _fix["kind"]
    if answer == "stay" or answer not in ("them", *REGIONS, *FURTHER):
        return
    if answer == "them":
        _ignore_face_until = _ignore_body_until = 0.0
        _body_seen_since = now - cfg.GAZE_BODY_CAPTURE_S  # the next frame with them in it takes the head
        if not person_in_view(now) and _person_pose is not None:
            _set("place", _person_pose[0], _person_pose[1], "model", now, label="them")
            _say("gaze.chosen-them")
        return
    sx, sy = REGIONS.get(answer) or FURTHER[answer]
    reach = 1 / 3 if answer in REGIONS else 0.7
    pan, tilt = _picture_to_pose(_fix["pan"], _fix["tilt"], sx * reach, sy * reach)
    if kind in ("face", "body"):
        _ignore_face_until = now + cfg.GAZE_IGNORE_FACE_S
        _ignore_body_until = now + cfg.GAZE_IGNORE_BODY_S
        _set("place", pan, tilt, "model", now, label=answer)
        _say("gaze.left-them")
        return
    _set("place", pan, tilt, "model", now, label=answer)
    if answer in FURTHER:
        _say("gaze.chosen-further", where=answer.replace("further ", ""))
    else:
        _say("gaze.chosen-region", where={"up": "top", "down": "bottom"}.get(answer, answer))


# ---- what the next caption is told ----------------------------------------


def take_line() -> dict:
    """The gaze line for the next caption: the latest change, or a duration
    edge while nothing changes. Returned without clearing; mark_said() clears
    it once a caption carrying it was kept."""
    global _quiet_calls
    now = time.time()
    with _lock:
        if _line is not None and now - _line["ts"] < 120:
            return dict(_line)
        held_min = (now - _fix["since"]) / 60.0
        edge = max((m for m in _EDGES_MIN if m <= held_min), default=None)
        if edge is None or edge in _edges_said:
            # Dec 30: now and then, a plain line about where the eyes are, so
            # the voice is never blind about its own eyes (left untold, it
            # invents: angles on Oct 18, seconds on Dec 30) but is not handed
            # its gaze on every call to narrate. No duration in it.
            _quiet_calls += 1
            n = cfg.GAZE_STANDING_EVERY_N
            if n <= 0 or _quiet_calls < n:
                return None
            try:
                from captioner.prompt_registry import P

                line_id = {"face": "gaze.q-face", "body": "gaze.q-body"}.get(_fix["kind"], "gaze.q-place")
                return {"id": line_id, "text": P(line_id), "ts": now, "standing": True}
            except Exception:
                return None
        try:
            from captioner.prompt_registry import P
            from captioner.prompts import casual_time_string

            line_id = "gaze.following-for" if _fix["kind"] in ("face", "body") else "gaze.looking-for"
            return {"id": line_id, "text": P(line_id).format(held=casual_time_string(held_min)), "ts": now, "edge": edge}
        except Exception:
            return None


def mark_said(item: dict) -> None:
    global _line, _quiet_calls
    if not item:
        return
    with _lock:
        _quiet_calls = 0
        if "edge" in item:
            _edges_said.update(m for m in _EDGES_MIN if m <= item["edge"])
        elif _line is not None and _line["ts"] == item["ts"]:
            _line = None
