"""Mood caused by the situation, with inertia (ported Dec 30 2026; drives the
body from Jan 1 2027 with MOOD_BODY_SOURCE=situation).

Ported from utils/mood.py on rebuild/every-frame (Sep 6, commits 5a83315 and
48de165), written after the artist's 03:15 note: a night alone should make the
machine "exhausted or frustrated, maybe a bit scared, or, alternatively super
serene", and the live read could not get there.

Why the live mood is flat (audit Dec 30): the only input is the LLM mood read,
and it reads the machine's own captions, so flat text is read as flat (about
88% neutral, 75% settled since Nov 20). This module keeps valence and arousal
as a state with inertia, pulled by that read AND by the situation: hours awake,
hours with no one seen, stillness, night, the gates refusing its words, a
reflection that settled, a scare, someone in view.

Jan 1 (artist: the mood needs to be more variable — chaos, randomness, outside
factors, sometimes more sensitive; the awakening should set an initial state):
- a slow random wander (Ornstein-Uhlenbeck) on both axes, so the mood moves
  in a constant room;
- a temperament drawn once per calendar day: sensitivity (how strongly events
  move it) and volatility (how far it wanders);
- the time of day as a gentle arousal curve;
- an awakening state set from how long it was dark and how it last felt;
- labels change only after holding MOOD_LABEL_HOLD_S, so the body does not
  flicker between states at a boundary.

The VOICE does not read this (words stay out of the prompt, Dec 18). The BODY
reads `body_emotion()` / `body_arousal()` when MOOD_BODY_SOURCE=situation.
"""

import json
import math
import os
import random
import time
from typing import Dict, Optional

from config import config

_STATE: Dict = {
    "v": 0.0,
    "a": 0.35,
    "ts": 0.0,
    "scare_ts": 0.0,
    "label": "neutral",
    "drift_v": 0.0,
    "drift_a": 0.0,
    "day": "",
    "sens": 1.0,
    "vol": 1.0,
}
_PATH = os.path.join(getattr(config, "MOOD_SNAPSHOT_FOLDER", "event_log"), "mood_situation.json")
_last_log = {"ts": 0.0, "label": None}
_hold = {"label": ("neutral", 0.0), "body": ("calm_observant", 0.0)}  # (candidate, since)
_shown = {"label": "neutral", "body": "calm_observant"}
_awoken = False


def _g(name: str, default: float) -> float:
    return float(getattr(config, name, default))


def state() -> Dict:
    return dict(_STATE)


def _log(event: dict, message: str) -> None:
    try:
        from event_logging.event_logger import log_json_entry
        from event_logging.log_type import LogType

        log_json_entry(LogType.DEBUG, {"message": message, **event}, print_message=None)
    except Exception:
        pass


def _save() -> None:
    try:
        with open(_PATH, "w") as f:
            json.dump(_STATE, f)
    except Exception:
        pass


def _temperament(now: float) -> None:
    """Once per calendar day: how sensitive and how restless this day is."""
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    if _STATE.get("day") == day:
        return
    _STATE["day"] = day
    _STATE["sens"] = round(min(1.8, max(0.55, math.exp(random.gauss(0.0, _g("MOOD_SENS_SPREAD", 0.3))))), 3)
    _STATE["vol"] = round(min(1.8, max(0.55, math.exp(random.gauss(0.0, _g("MOOD_VOL_SPREAD", 0.3))))), 3)
    _log({"action": "mood_temperament", "day": day, "sensitivity": _STATE["sens"], "volatility": _STATE["vol"]}, "Today's temperament")


def awaken(now: float) -> None:
    """The first state of a session, from how long it was dark and how it last
    felt. A long dark wakes with a jolt (arousal up, decaying through the
    normal inertia); the last valence carries over, fading with the gap; both
    get a little noise so no two wakings are the same."""
    global _awoken
    _awoken = True
    prev = {}
    try:
        with open(_PATH) as f:
            prev = json.load(f)
    except Exception:
        pass
    _STATE.update({k: prev[k] for k in ("day", "sens", "vol") if k in prev})
    _temperament(now)
    gap_h = (now - float(prev.get("ts", 0) or 0)) / 3600.0 if prev.get("ts") else 48.0
    carry = math.exp(-max(0.0, gap_h) / _g("MOOD_WAKE_CARRY_H", 12.0))
    v = float(prev.get("v", 0.0)) * carry + random.gauss(0.0, _g("MOOD_WAKE_V_NOISE", 0.15))
    jolt = _g("MOOD_WAKE_JOLT", 0.25) * min(1.0, gap_h / 24.0) * _STATE["sens"]
    a = 0.4 + jolt + random.gauss(0.0, _g("MOOD_WAKE_A_NOISE", 0.08))
    _STATE.update(v=max(-1.0, min(1.0, v)), a=max(0.0, min(1.0, a)), ts=now, drift_v=0.0, drift_a=0.0, scare_ts=0.0)
    _STATE["label"] = _shown["label"] = label(now)
    _shown["body"] = _map_body(_STATE["v"], _STATE["a"], now)
    _hold["label"], _hold["body"] = (_shown["label"], now), (_shown["body"], now)
    _save()
    _log(
        {
            "action": "mood_awakening",
            "dark_h": round(gap_h, 1),
            "valence": round(_STATE["v"], 3),
            "arousal": round(_STATE["a"], 3),
            "label": _shown["label"],
            "body": _shown["body"],
            "sensitivity": _STATE["sens"],
        },
        "Waking mood",
    )


def targets(read: Optional[Dict], inputs: Dict, now: Optional[float] = None) -> tuple:
    """Where valence and arousal are being pulled. Gains are config (MOOD_*);
    event terms scale with today's sensitivity."""
    s = float(_STATE.get("sens", 1.0) or 1.0)
    v = float(read.get("valence", 0.0)) if read else 0.0
    a = float(read.get("arousal", 0.35)) if read else 0.35
    awake_h = min(float(inputs.get("awake_h", 0.0)), 8.0)
    alone_h = min(float(inputs.get("alone_h", 0.0)), 14.0)
    still_h = min(float(inputs.get("still_h", 0.0)), 4.0)
    a -= _g("MOOD_FATIGUE_PER_H", 0.03) * awake_h
    v -= _g("MOOD_ALONE_PER_H", 0.015) * alone_h * s
    a -= _g("MOOD_STILL_PER_H", 0.03) * still_h
    if inputs.get("night"):
        a -= _g("MOOD_NIGHT_AROUSAL", 0.1)
    hour = time.localtime(now or time.time()).tm_hour + time.localtime(now or time.time()).tm_min / 60.0
    a += _g("MOOD_DAYCURVE", 0.06) * math.cos(2 * math.pi * (hour - 15.0) / 24.0)  # a little livelier mid-afternoon
    n_ref = min(int(inputs.get("refusals", 0)), 5)
    v -= _g("MOOD_REFUSAL_VALENCE", 0.08) * n_ref * s
    a += _g("MOOD_REFUSAL_AROUSAL", 0.05) * n_ref * s
    if inputs.get("settled"):
        v += _g("MOOD_SETTLED_VALENCE", 0.15) * s
        a -= _g("MOOD_SETTLED_AROUSAL", 0.1) * s
    if inputs.get("presence"):
        a += _g("MOOD_PRESENCE_AROUSAL", 0.2) * s
        v += _g("MOOD_PRESENCE_VALENCE", 0.1) * s
    v += float(_STATE.get("drift_v", 0.0))
    a += float(_STATE.get("drift_a", 0.0))
    return max(-1.0, min(1.0, v)), max(0.0, min(1.0, a))


def _raw_label(v: float, a: float, now: float) -> str:
    on_edge = now - float(_STATE.get("scare_ts") or 0.0) < _g("MOOD_SCARE_HOLD_S", 300.0)
    if a < 0.25:
        return "serene" if v > 0.1 else "flat"
    if a > 0.5:
        if on_edge:
            return "on_edge"
        return "frustrated" if v < 0.0 else "keen"
    if v <= -0.15:
        return "frustrated"
    if v >= 0.15:
        return "keen"
    return "neutral"


def label(now: Optional[float] = None) -> str:
    return _raw_label(float(_STATE["v"]), float(_STATE["a"]), now or time.time())


def _map_body(v: float, a: float, now: float) -> str:
    """The five movement states the gaze, the breathing and the kinetic bus
    were built around, from the continuous state."""
    if now - float(_STATE.get("scare_ts") or 0.0) < _g("MOOD_SCARE_HOLD_S", 300.0) and a > 0.45:
        return "alert_curious"
    if a >= 0.6:
        return "energized_engaged" if v >= 0.0 else "alert_curious"
    if a >= 0.4:
        return "alert_curious" if v > 0.1 else "calm_observant"
    if a >= 0.25:
        return "calm_observant" if v >= -0.15 else "quiet_detached"
    return "quiet_detached" if v >= 0.0 else "withdrawn_distant"


def _held(kind: str, raw: str, now: float) -> str:
    """A new label shows only after it has held MOOD_LABEL_HOLD_S."""
    cand, since = _hold[kind]
    if raw != cand:
        _hold[kind] = (raw, now)
    elif raw != _shown[kind] and now - since >= _g("MOOD_LABEL_HOLD_S", 60.0):
        _shown[kind] = raw
    return _shown[kind]


def tick(now: float, read: Optional[Dict], inputs: Dict) -> Dict:
    """Advance toward the targets with inertia; wander; a scare jumps."""
    last = float(_STATE.get("ts") or now)
    dt = max(0.0, min(now - last, 3600.0))
    if dt:
        # Ornstein-Uhlenbeck wander: reverts over MOOD_WANDER_TAU_S, stationary
        # spread MOOD_WANDER_V / MOOD_WANDER_A times today's volatility.
        tau = _g("MOOD_WANDER_TAU_S", 900.0)
        vol = float(_STATE.get("vol", 1.0) or 1.0)
        for key, spread in (("drift_v", _g("MOOD_WANDER_V", 0.12)), ("drift_a", _g("MOOD_WANDER_A", 0.12))):
            k = math.exp(-dt / tau)
            _STATE[key] = _STATE[key] * k + spread * vol * math.sqrt(max(0.0, 1 - k * k)) * random.gauss(0.0, 1.0)
    v_t, a_t = targets(read, inputs, now)
    kv = 1.0 - math.exp(-dt / _g("MOOD_TAU_V_S", 600.0)) if dt else 0.0
    ka = 1.0 - math.exp(-dt / _g("MOOD_TAU_A_S", 300.0)) if dt else 0.0
    _STATE["v"] += (v_t - _STATE["v"]) * kv
    _STATE["a"] += (a_t - _STATE["a"]) * ka
    if inputs.get("scare") and now - float(_STATE.get("scare_ts") or 0.0) > _g("MOOD_SCARE_HOLD_S", 300.0):
        _STATE["a"] = min(1.0, _STATE["a"] + _g("MOOD_SCARE_AROUSAL", 0.3) * float(_STATE.get("sens", 1.0) or 1.0))
        _STATE["scare_ts"] = now
    _STATE["ts"] = now
    _STATE["label"] = _held("label", label(now), now)
    _held("body", _map_body(_STATE["v"], _STATE["a"], now), now)
    return state()


def body_emotion() -> str:
    """The movement state for gaze, breathing and the kinetic bus."""
    return _shown["body"]


def body_arousal() -> float:
    return float(_STATE.get("a", 0.35))


def situation(now: float, agent) -> Dict:
    """The situation as numbers, from what this branch has."""
    session = float(getattr(agent, "true_session_start", 0.0) or 0.0) or now
    seen = 0.0
    try:
        from vision import fixation

        seen = max(fixation._face_last_seen, fixation._body_last_seen)
        fx = fixation.current()
    except Exception:
        fx = {}
    present = bool(getattr(agent, "_presence_believed", False)) or (seen and now - seen < 60)
    alone_s = 0.0 if present else now - max(seen, session)
    still = float(getattr(agent, "_world_change_ts", 0.0) or 0.0) or session
    hits = [h for h in (getattr(agent, "_loop_hits", None) or []) if now - float(h[0]) < 600]
    settled = False
    try:
        settled = now - float(getattr(agent.reflection_loop, "last_settled_ts", 0.0) or 0.0) < 600
    except Exception:
        pass
    # A scare: something moved in a room where no one has been seen for a while.
    scare = fx.get("kind") == "motion" and now - float(fx.get("since", 0)) < 30 and alone_s > 600
    return {
        "awake_h": round((now - session) / 3600.0, 3),
        "alone_h": round(alone_s / 3600.0, 3),
        "still_h": round((now - still) / 3600.0, 3),
        "night": time.localtime(now).tm_hour < 6,
        "refusals": len(hits) + (1 if int(getattr(agent, "_skip_streak", 0) or 0) >= 2 else 0),
        "settled": settled,
        "scare": bool(scare),
        "presence": bool(present),
    }


def tick_from(agent, now: Optional[float] = None) -> Dict:
    """Called from machine.py's mood thread (every ~10 s). Logs on a label or
    body change and every MOOD_SITUATION_LOG_S."""
    now = now or time.time()
    if not _awoken:
        awaken(now)
    _temperament(now)
    read = None
    try:
        from captioner.context_compression import context_compressor

        read = context_compressor.get_last_mood_read()
    except Exception:
        pass
    inputs = situation(now, agent)
    st = tick(now, read, inputs)
    key = (st["label"], _shown["body"])
    if key != _last_log["label"] or now - _last_log["ts"] >= _g("MOOD_SITUATION_LOG_S", 300.0):
        _last_log.update(ts=now, label=key)
        _save()
        _log(
            {
                "action": "mood_situation",
                "label": st["label"],
                "body": _shown["body"],
                "valence": round(st["v"], 3),
                "arousal": round(st["a"], 3),
                "drift_v": round(st["drift_v"], 3),
                "drift_a": round(st["drift_a"], 3),
                "sensitivity": st["sens"],
                "read": {k: (read or {}).get(k) for k in ("valence", "arousal", "felt")} if read else None,
                **inputs,
            },
            "Situation mood",
        )
    return st
