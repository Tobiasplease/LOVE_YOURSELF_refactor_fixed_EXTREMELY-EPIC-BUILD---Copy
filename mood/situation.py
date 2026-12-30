"""Mood caused by the situation, with inertia (ported Dec 30 2026, SHADOW).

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

SHADOW: it computes and logs (action "mood_situation") what it would feel and
why. Nothing reads it yet: no prompt, no sampler, no body. Whether and how it
reaches the voice is decided after a real day of logs.
"""

import json
import math
import os
import time
from typing import Dict, Optional

from config import config

_STATE: Dict = {"v": 0.0, "a": 0.35, "ts": 0.0, "scare_ts": 0.0, "label": "neutral"}
_PATH = os.path.join(getattr(config, "MOOD_SNAPSHOT_FOLDER", "event_log"), "mood_situation.json")
_last_log = {"ts": 0.0, "label": None}


def _g(name: str, default: float) -> float:
    return float(getattr(config, name, default))


def state() -> Dict:
    return dict(_STATE)


def load() -> None:
    try:
        with open(_PATH) as f:
            d = json.load(f)
        if time.time() - float(d.get("ts", 0)) < 6 * 3600:  # an older state is not this day's
            _STATE.update({k: d[k] for k in _STATE if k in d})
    except Exception:
        pass


def _save() -> None:
    try:
        with open(_PATH, "w") as f:
            json.dump(_STATE, f)
    except Exception:
        pass


def targets(read: Optional[Dict], inputs: Dict) -> tuple:
    """Where valence and arousal are being pulled. Gains are config (MOOD_*)."""
    v = float(read.get("valence", 0.0)) if read else 0.0
    a = float(read.get("arousal", 0.35)) if read else 0.35
    awake_h = min(float(inputs.get("awake_h", 0.0)), 8.0)
    alone_h = min(float(inputs.get("alone_h", 0.0)), 14.0)
    still_h = min(float(inputs.get("still_h", 0.0)), 4.0)
    a -= _g("MOOD_FATIGUE_PER_H", 0.03) * awake_h
    v -= _g("MOOD_ALONE_PER_H", 0.015) * alone_h
    a -= _g("MOOD_STILL_PER_H", 0.03) * still_h
    if inputs.get("night"):
        a -= _g("MOOD_NIGHT_AROUSAL", 0.1)
    n_ref = min(int(inputs.get("refusals", 0)), 5)
    v -= _g("MOOD_REFUSAL_VALENCE", 0.08) * n_ref
    a += _g("MOOD_REFUSAL_AROUSAL", 0.05) * n_ref
    if inputs.get("settled"):
        v += _g("MOOD_SETTLED_VALENCE", 0.15)
        a -= _g("MOOD_SETTLED_AROUSAL", 0.1)
    if inputs.get("presence"):
        a += _g("MOOD_PRESENCE_AROUSAL", 0.2)
        v += _g("MOOD_PRESENCE_VALENCE", 0.1)
    return max(-1.0, min(1.0, v)), max(0.0, min(1.0, a))


def label(now: Optional[float] = None) -> str:
    """Quadrant, structurally."""
    now = now or time.time()
    v, a = float(_STATE["v"]), float(_STATE["a"])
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


def tick(now: float, read: Optional[Dict], inputs: Dict) -> Dict:
    """Advance toward the targets with inertia; a scare jumps."""
    last = float(_STATE.get("ts") or now)
    dt = max(0.0, min(now - last, 3600.0))
    v_t, a_t = targets(read, inputs)
    kv = 1.0 - math.exp(-dt / _g("MOOD_TAU_V_S", 600.0)) if dt else 0.0
    ka = 1.0 - math.exp(-dt / _g("MOOD_TAU_A_S", 300.0)) if dt else 0.0
    _STATE["v"] += (v_t - _STATE["v"]) * kv
    _STATE["a"] += (a_t - _STATE["a"]) * ka
    if inputs.get("scare") and now - float(_STATE.get("scare_ts") or 0.0) > _g("MOOD_SCARE_HOLD_S", 300.0):
        _STATE["a"] = min(1.0, _STATE["a"] + _g("MOOD_SCARE_AROUSAL", 0.3))
        _STATE["scare_ts"] = now
    _STATE["ts"] = now
    _STATE["label"] = label(now)
    return state()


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
    """Called from machine.py's mood thread (every ~10 s). Logs on a label
    change and every MOOD_SITUATION_LOG_S."""
    now = now or time.time()
    if not _STATE["ts"]:
        load()
    read = None
    try:
        from captioner.context_compression import context_compressor

        read = context_compressor.get_last_mood_read()
    except Exception:
        pass
    inputs = situation(now, agent)
    st = tick(now, read, inputs)
    if st["label"] != _last_log["label"] or now - _last_log["ts"] >= _g("MOOD_SITUATION_LOG_S", 300.0):
        _last_log.update(ts=now, label=st["label"])
        _save()
        try:
            from event_logging.event_logger import log_json_entry
            from event_logging.log_type import LogType

            log_json_entry(
                LogType.DEBUG,
                {
                    "message": "Situation mood (shadow)",
                    "action": "mood_situation",
                    "label": st["label"],
                    "valence": round(st["v"], 3),
                    "arousal": round(st["a"], 3),
                    "read": {k: (read or {}).get(k) for k in ("valence", "arousal", "felt")} if read else None,
                    **inputs,
                },
                print_message=None,
            )
        except Exception:
            pass
    return st
