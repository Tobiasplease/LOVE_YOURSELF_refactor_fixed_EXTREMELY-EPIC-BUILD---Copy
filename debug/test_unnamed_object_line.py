"""Offline check of the perception -> voice return path (Dec 1 2026).

docs/perception-to-voice-dec1.md. The open-vocab detector's names reached only
the preview overlay (get_detections_for_drawing, capped at OPEN_VOCAB_MAX_BOXES,
one consumer in machine.py), so the circuit ran voice -> concept -> promoted
vocabulary -> detector -> registry -> gaze and never back. caption.unnamed is
the way a name the monologue has never produced can enter it.

Stubs the detector singleton; no YOLO, no camera, no server.
Run: python debug/test_unnamed_object_line.py
"""

import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MOOD_SNAPSHOT_FOLDER", tempfile.mkdtemp())

FAIL = 0


def check(name, cond, detail=""):
    global FAIL
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAIL += 1


def stub_detector(terms):
    """terms: list of (term, conf)."""
    import perception.open_vocab_detector as ovd

    det = types.SimpleNamespace(get_terms_in_view=lambda: [{"term": t, "conf": c} for t, c in terms])
    ovd._detector_singleton = det
    return det


def agent(stream=()):
    return types.SimpleNamespace(_stream=list(stream))


def main():
    import config.config as cfg
    from captioner.prompts import get_unnamed_object_line

    n = max(int(cfg.UNNAMED_OBJECT_EVERY_N), 1)

    print("\n[1] dosing")
    stub_detector([("wire basket", 0.8)])
    a = agent()
    fired = [bool(get_unnamed_object_line(a)) for _ in range(n * 2)]
    check("silent until the Nth cycle", not any(fired[: n - 1]), str(fired))
    check("fires on the Nth", fired[n - 1] is True, str(fired))
    check("the same term is not offered twice inside its cooldown", sum(fired) == 1, f"fired {sum(fired)}x")

    print("\n[2] it names something, and names it plainly")
    stub_detector([("wire basket", 0.8)])
    a = agent()
    line = ""
    for _ in range(n):
        line = get_unnamed_object_line(a) or line
    check("the term is in the line", "wire basket" in line, line)
    check("no instruction, no second person", not any(w in line.lower() for w in ("you ", "notice", "describe", "mention")), line)
    check("one sentence", line.count(".") == 1, line)

    print("\n[3] already named -> silent (the inventory guard)")
    stub_detector([("wire basket", 0.8)])
    a = agent(["the wire basket is still full of cable"])
    out = [get_unnamed_object_line(a) for _ in range(n * 3)]
    check("a term the stream has named is never offered", not any(out), str([o for o in out if o]))

    stub_detector([("wire basket", 0.8)])
    a = agent(["something about a basket over there"])
    out = [get_unnamed_object_line(a) for _ in range(n * 3)]
    check("a partial word match also suppresses it (under-fires on purpose)", not any(out))

    print("\n[4] confidence floor")
    stub_detector([("wire basket", float(cfg.UNNAMED_OBJECT_MIN_CONF) - 0.05)])
    a = agent()
    out = [get_unnamed_object_line(a) for _ in range(n * 3)]
    check("a faint detection is not a name", not any(out))

    print("\n[5] per-term cooldown, and the strongest unspoken term wins")
    stub_detector([("wire basket", 0.9), ("desk lamp", 0.5)])
    a = agent()
    said = [ln for ln in (get_unnamed_object_line(a) for _ in range(n * 4)) if ln]
    check("strongest first", "wire basket" in said[0], str(said))
    check("the second offer moves on rather than repeating", len(said) > 1 and "desk lamp" in said[1], str(said))
    check("and does not come back to the first inside the cooldown", not any("wire basket" in s for s in said[1:]), str(said))

    print("\n[6] fails quiet")
    import perception.open_vocab_detector as ovd

    ovd._detector_singleton = None
    a = agent()
    check("no detector -> empty, no raise", all(not get_unnamed_object_line(a) for _ in range(n * 2)))

    stub_detector([])
    a = agent()
    check("nothing in view -> empty", all(not get_unnamed_object_line(a) for _ in range(n * 2)))

    print("\n[7] it does not displace a louder fact")
    import inspect

    from captioner.prompts import build_situational_line

    src = inspect.getsource(build_situational_line)
    check("gated on `if not parts`", "if not parts:" in src and "get_unnamed_object_line" in src)

    print(f"\n{'ALL PASS' if FAIL == 0 else f'{FAIL} FAILURES'}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
