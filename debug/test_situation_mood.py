"""mood/situation.py offline: does the situation move the mood where the read alone cannot?

Feeds the same flat read the live machine mostly gets (neutral, settled) and
changes only the situation, advancing a fake clock. No server, no hardware.

    python debug/test_situation_mood.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mood import situation as m  # noqa: E402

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
print("all ok" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
