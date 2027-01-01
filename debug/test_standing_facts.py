#!/usr/bin/env python3
"""Sep 11 — standing facts (artist: "the appropriate data should reach every
single call"): the stillness, head and felt lines ride on every call with
their durations in words, not once at an edge. The felt line needs the live
compressor's history and is not exercised here. Importing the prompts module
mints no run log; the MOOD_SNAPSHOT_FOLDER line is belt-and-braces."""
import os
import sys
import tempfile
import time

os.environ["MOOD_SNAPSHOT_FOLDER"] = tempfile.mkdtemp(prefix="standing-")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils.episodic_log as _el  # noqa: E402
from captioner.prompts import _head_line_from, build_standing_facts, casual_time_string, get_unchanged_line  # noqa: E402

_el.episodic_log.get_last_event = lambda etype: None  # no real ledger events in the test

# Oct 18 ablation (docs/diary-memory-design-oct18.md, Phase 1): these lines are
# OFF in the live frame now — duration stamps rode 100% of caption calls at
# 2.93 per call, and the top October 6-gram was "days is a long time to". The
# MECHANISM is unchanged and still tested here; the flag restores it, and the
# default is asserted below so nobody re-enables it by accident.
from config import config as _abl_cfg  # noqa: E402

# The legacy head line is tested as an option: default since Jan 1 2027 is the fixation gaze (no head line) with quiet subtraction.
_abl_cfg.GAZE_MODE = "legacy"
_abl_cfg.QUIET_SUBTRACTION = False

_ABL_DURATION_OFF = _abl_cfg.CAPTION_DURATION_LINES is False
_abl_cfg.CAPTION_DURATION_LINES = True

fails = 0


def check(name, ok, got=""):
    global fails
    print(("PASS  " if ok else "FAIL  ") + name + (f"   → {got!r}" if not ok else ""))
    fails += 0 if ok else 1


check("Oct 18: duration lines OFF by default in the live frame", _ABL_DURATION_OFF)


class A:
    pass


def agent(still_s):
    a = A()
    a.true_session_start = time.time() - still_s
    return a


# --- words, never integers
check("6 min", casual_time_string(6) == "about six minutes", casual_time_string(6))
check("20 min", casual_time_string(20) == "about twenty minutes", casual_time_string(20))
check("45 min", casual_time_string(45) == "about three quarters of an hour", casual_time_string(45))
check("2 h", casual_time_string(120) == "about two hours", casual_time_string(120))
check("7 h", casual_time_string(7 * 60) == "about seven hours", casual_time_string(7 * 60))
check("3 days", casual_time_string(3 * 1440) == "about three days", casual_time_string(3 * 1440))
digits = [m for m in range(0, 3000) if any(ch.isdigit() for ch in casual_time_string(m))]
check("no digit anywhere, 0..3000 min", not digits, digits[:5])

# --- stillness: standing
check("90 s → nothing yet", get_unchanged_line(agent(90)) == "", get_unchanged_line(agent(90)))
check("3 min, nothing done yet → no line (Sep 13: the stretch, not the clock)", get_unchanged_line(agent(180)) == "", get_unchanged_line(agent(180)))
a2 = agent(2 * 3600); a2._acts = [(time.time() - 100, "look", ""), (time.time() - 50, "look", "")]
l1, l2 = get_unchanged_line(a2), get_unchanged_line(a2)
check("2 h with two looks → the stretch line, standing", l1 == l2 == "It's been a long time now since anything happened. In that time you've looked around a couple of times.", (l1, l2))

# --- the head: verdict right after a turn, posture once held
now = time.time()
a = A()
check("turn + verdict unchanged, no time known", _head_line_from(a, 90, 100, "looking left", "unchanged", now) == "You've just turned left.")
_t = A()
_t._last_view_away_s = 600
check("turn + verdict unchanged → how long since, never sameness", _head_line_from(_t, 90, 100, "looking left", "unchanged", now) == "You've just turned left. You last looked here about ten minutes ago.")
check("verdict new", _head_line_from(A(), 90, 100, "looking down-left", "baselined", now) == "You've just turned down-left.")
check("verdict changed", "Something here is different from when you last looked" in _head_line_from(A(), 90, 100, "looking straight ahead", "changed", now))
b = A()
b._expect_checked_at = now
check("expectation check spoke this call → yields", _head_line_from(b, 90, 100, "looking up", "unchanged", now) == "")
# Oct 19 supply fix (docs/stationarity-oct18.md): where there is no verdict to
# give, the bare direction is stated rather than left blank. The blank was a
# vacuum, and the machine filled it with invented angles — degrees in 52% of
# responses when the frame said nothing about direction against 26% when it did.
check("no verdict → the bare direction, not silence", _head_line_from(A(), 90, 100, "looking left", "off_center", now) == "You're looking left.")
check("past the verdict window → the bare direction", _head_line_from(a, 90, 100, "looking left", "unchanged", now + 60) == "You're looking left.")
_abl_cfg.CAPTION_DIRECTION_LINE = False
check("flag off restores the Oct 18 silence", _head_line_from(A(), 90, 100, "looking left", "off_center", now) == "")
_abl_cfg.CAPTION_DIRECTION_LINE = True
check("held 3 min → standing, in words", _head_line_from(a, 91, 101, "looking left", "unchanged", now + 180) == "You've been looking left for a few minutes.")
# Sep 14 (artist: "A person in isolation would not be able to experience the
# difference between 15 and 20 minutes") — felt durations are banded, not measured.
check("held 2 h → standing, felt not measured", _head_line_from(a, 90, 100, "looking left", "unchanged", now + 7200) == "You've been looking left for a long time now.")
check("fifteen and twenty minutes feel the same", _head_line_from(a, 90, 100, "looking left", "unchanged", now + 900) == _head_line_from(a, 90, 100, "looking left", "unchanged", now + 1200) == "You've been looking left for a while now.")
check("a big move resets the clock", _head_line_from(a, 140, 100, "looking right", "baselined", now + 7300) == "You've just turned right.")

# --- the block
a3 = agent(3600); a3._acts = [(time.time() - 30, "look", "")]
f = build_standing_facts(a3, include_felt=False)
check("facts block carries the stretch line", "It's been a good while since anything happened. In that time you've looked away once." in f, f)

print("\n" + ("ALL PASS" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
