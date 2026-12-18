"""Standalone check of the view-time lines (Dec 18): visits in the spatial
registry, and what prompts.get_view_time_line says about them.

No camera, no threads, no event log: a scratch registry, a fake detector, a
fake clock, and log_json_entry captured instead of written.

Usage:
    python debug/test_view_time.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CAPTION_VIEW_TIME"] = "true"

SCRATCH_STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "view_time_test.json")
if os.path.exists(SCRATCH_STATE):
    os.remove(SCRATCH_STATE)

import event_logging.event_logger as event_logger  # noqa: E402
import perception.open_vocab_detector as ovd  # noqa: E402
import perception.spatial_registry as sr  # noqa: E402
from captioner import prompts  # noqa: E402

LOGGED = []
event_logger.log_json_entry = lambda *a, **k: LOGGED.append(a[1] if len(a) > 1 else k)

CLOCK = [time.time()]
sr.time.time = lambda: CLOCK[0]
prompts.time.time = lambda: CLOCK[0]

reg = sr.SpatialRegistry(state_path=SCRATCH_STATE)
sr.spatial_registry = reg
IN_VIEW = []


class FakeDetector:
    def get_terms_in_view(self):
        return [{"term": t, "conf": 0.8} for t in IN_VIEW]


ovd.get_detector = lambda: FakeDetector()


class Agent:
    pass


def see(*terms):
    IN_VIEW[:] = terms
    reg.update_from_detections([{"term": t, "box": (600, 320, 680, 400), "pan": 90.0, "tilt": 90.0, "conf": 0.8} for t in terms], (720, 1280, 3))


def advance(seconds, *terms, step=4.0):
    """Let time pass with `terms` in view, the detector passing every `step` s."""
    end = CLOCK[0] + seconds
    while CLOCK[0] < end:
        CLOCK[0] += step
        see(*terms)


def main():
    agent = Agent()
    failures = 0

    def check(label, got, want):
        nonlocal failures
        ok = got == want
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {label}: {got!r}" + ("" if ok else f"  (want {want!r})"))

    see("wooden chair")
    check("first sight says nothing", prompts.get_view_time_line(agent), "")
    advance(125, "wooden chair")
    check("two minutes on one thing", prompts.get_view_time_line(agent), "You have been looking at the wooden chair for a few minutes.")
    check("an edge is said once", prompts.get_view_time_line(agent), "")

    advance(30, "curtain")  # the chair is out of view
    IN_VIEW[:] = []
    CLOCK[0] += 3600
    see("wooden chair")
    check("again after an hour away", prompts.get_view_time_line(agent), "Looking at the wooden chair again after about an hour away.")
    check("a return is said once", prompts.get_view_time_line(agent), "")

    advance(60, "curtain")
    see("curtain")
    check("the curtain was out of view that hour too", prompts.get_view_time_line(agent), "Looking at the curtain again after about an hour away.")
    see("wooden chair")
    check("a minute away is not a return", prompts.get_view_time_line(agent), "")

    reg.entries["wooden chair"]["first_seen"] = CLOCK[0] - 20 * 86400
    advance(30, "curtain")
    IN_VIEW[:] = []
    CLOCK[0] += 600
    see("wooden chair")
    line = prompts.get_view_time_line(agent)
    check("first seen on an earlier day", line.startswith("Looking at the wooden chair again after about") and "You first saw it" in line, True)
    print("     ", line)

    IN_VIEW[:] = []
    CLOCK[0] += 600
    see("curtain")
    reg.entries["curtain"]["prev_visit_end"] = sr._BOOT_TS - 100
    check("a gap across a restart is not a return", prompts.get_view_time_line(agent).startswith("Looking at the curtain"), False)

    check("every fired line was logged", all(e.get("action") == "view_time" for e in LOGGED) and len(LOGGED) >= 3, True)
    for when in (0, 1, 3, 9, 25):
        print("      first seen", when, "days back ->", prompts._first_seen_words(CLOCK[0] - when * 86400, CLOCK[0]))

    os.remove(SCRATCH_STATE) if os.path.exists(SCRATCH_STATE) else None
    print("\nall passed" if not failures else f"\n{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
