"""mood/situation.py offline: does the situation move the mood where the read alone cannot?

Feeds the same flat read the live machine mostly gets (neutral, settled) and
changes only the situation, advancing a fake clock. No server, no hardware.

    python debug/test_situation_mood.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import config  # noqa: E402
from mood import situation as m  # noqa: E402

config.MOOD_DAYCURVE = 0.0
config.MOOD_WANDER_V = config.MOOD_WANDER_A = 0.0  # deterministic situation checks; the wander is checked on its own below

FLAT = {"valence": 0.0, "arousal": 0.3, "felt": "still"}
BASE = {"awake_h": 0.2, "alone_h": 0.0, "still_h": 0.0, "night": False, "refusals": 0, "settled": False, "scare": False, "presence": False}


def run(name, minutes, read=FLAT, **inputs):
    m._STATE.update(v=0.0, a=0.35, ts=1000.0, scare_ts=0.0, label="neutral")
    t = 1000.0
    for _ in range(int(minutes * 6)):
        t += 10
        st = m.tick(t, read, {**BASE, **inputs})
    print(f"{name:42s} v={st['v']:+.2f} a={st['a']:.2f} -> {m.label(t)}")
    return m.label(t)


ok = True
ok &= run("flat read, nothing else (today)", 30) == "neutral"
ok &= run("someone in view", 30, presence=True) in ("keen", "neutral")
ok &= run("5 h awake, 5 h alone, night, still 3 h", 60, awake_h=5, alone_h=5, night=True, still_h=3) == "flat"
ok &= run("words keep being refused (4)", 20, refusals=4) == "frustrated"
ok &= run("a reflection settled, after hours alone", 30, awake_h=3, alone_h=3, settled=True, read={**FLAT, "valence": 0.3}) == "serene"
m._STATE.update(v=-0.2, a=0.3, ts=1000.0, scare_ts=0.0)
st = m.tick(1010.0, FLAT, {**BASE, "scare": True, "alone_h": 2})
print(f"{'a scare in an empty room':42s} v={st['v']:+.2f} a={st['a']:.2f} -> {m.label(1010.0)}")
ok &= m.label(1010.0) == "on_edge"

# the wander: with a constant situation the mood still moves
config.MOOD_WANDER_V = config.MOOD_WANDER_A = 0.12
m._STATE.update(v=0.0, a=0.35, ts=1000.0, scare_ts=0.0, drift_v=0.0, drift_a=0.0, vol=1.0)
seen = []
t = 1000.0
for _ in range(6 * 60 * 4):  # four hours
    t += 10
    seen.append(m.tick(t, FLAT, BASE)["a"])
spread = max(seen) - min(seen)
print(f"{'four flat hours, arousal range':42s} {min(seen):.2f}..{max(seen):.2f}")
ok &= spread > 0.15

# hysteresis: a label shows only after holding
m._shown["label"], m._hold["label"] = "neutral", ("neutral", 0.0)
a1 = m._held("label", "keen", 5000.0)
a2 = m._held("label", "keen", 5030.0)
a3 = m._held("label", "keen", 5070.0)
print(f"{'label hysteresis':42s} {a1} -> {a2} -> {a3}")
ok &= (a1, a2, a3) == ("neutral", "neutral", "keen")

# waking: a long dark wakes with more arousal than a short one (same sensitivity)
import json, random, tempfile  # noqa: E401,E402

m._PATH = tempfile.mktemp()
wakes = {}
for dark_h in (0.2, 48.0):
    random.seed(7)
    json.dump({"v": 0.3, "a": 0.3, "ts": 100000.0 - dark_h * 3600, "day": "x", "sens": 1.0, "vol": 1.0}, open(m._PATH, "w"))
    m._awoken = False
    m._STATE["day"] = "x"
    m.time.strftime = lambda *a, **k: "x"  # keep the temperament fixed for the comparison
    m.awaken(100000.0)
    wakes[dark_h] = (m._STATE["v"], m._STATE["a"])
print(f"{'waking after 12 min vs 2 days (v, a)':42s} {tuple(round(x, 2) for x in wakes[0.2])} vs {tuple(round(x, 2) for x in wakes[48.0])}")
ok &= wakes[48.0][1] > wakes[0.2][1] + 0.15 and abs(wakes[0.2][0]) > abs(wakes[48.0][0]) - 0.2
print(f"{'body state when waking after 2 days':42s} {m.body_emotion()}")

print("all ok" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
