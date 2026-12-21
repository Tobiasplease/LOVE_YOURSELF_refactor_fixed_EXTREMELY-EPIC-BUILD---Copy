"""Offline checks for the agency round (Sep 5 2026): caption budgets, plural
want resolutions (understood / let go / met / abandoned), the body line, and
(from part 2) the decision slots.

Run:  python debug/test_agency_round.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import config  # noqa: E402
from captioner.context_compression import context_compressor  # noqa: E402
from captioner.prompt_registry import FRAGMENTS, P  # noqa: E402
from captioner.prompts import build_body_line  # noqa: E402
import utils.want_ledger as wl_mod  # noqa: E402

fails = 0


def check(name, ok, got=""):
    global fails
    print(("PASS  " if ok else "FAIL  ") + name + (f"   → {got!r}" if got and not ok else ""))
    fails += 0 if ok else 1


# --- budgets
check("default budget is one or two sentences", 24 <= config.CAPTION_NUM_PREDICT <= 48, config.CAPTION_NUM_PREDICT)
check("short beat is a word or a clause", config.CAPTION_SHORT_BEAT_TOKENS <= 16)
check("inward beat bounded", config.CAPTION_NUM_PREDICT_INWARD <= 90)

# --- want ledger kinds (isolated file)
wl_mod._LEDGER_PATH = os.path.join(tempfile.mkdtemp(), "want_ledger.json")
led = wl_mod.WantLedger()
led.note_want("To know where I am.", affirmed=False)
led.note_resolved("understood", "this is the desk, this is all there is")
r = led.recently_resolved(1)[0]
check("resolved by thinking → kind understood, machine's words", r["kind"] == "understood" and "desk" in r["outcome"], r)
led.note_want("To have someone look up.", affirmed=False)
led.note_met()
check("met recorded on the live want", led.current_facts()["met"] is True)
led.note_want("To draw a line.", affirmed=False)  # replaces without resolution
r = led.recently_resolved(1)[0]
check("replaced without resolution → abandoned", r["kind"] == "abandoned", r)
led.note_resolved("let go", "I stopped needing it")
check("let go kind", led.recently_resolved(1)[0]["kind"] == "let go")
led.note_want("A", affirmed=False)
led.note_want("B", affirmed=False)
led.note_want("C", affirmed=False)
check("abandoned count", led.abandoned_count(10) >= 3, led.abandoned_count(10))

# --- distill parser: RESOLVED slot
resp = "TRAIT — I wait.\nBELIEF — none\nWANT — none\nBECAME — none\nRESOLVED — I found the answer: the room is the desk.\nKERNEL — I sat.\nNAME — none\nUNDERSTANDING — none\nQUESTION — none\nNO LONGER TRUE — none"
out = context_compressor._parse_distillation(resp)
check("parser returns eleven slots (THREAD added Sep 13)", len(out) == 11)
check("RESOLVED parsed", out[9].startswith("I found the answer"), out[9])
check("became-line carries the RESOLVED ask", "RESOLVED" in FRAGMENTS["distill.became-line"]["text"])

# --- wraps
for k in (
    "caption.desire-met-tail",
    "caption.desire-resolved-wrap",
    "caption.desire-letgo-wrap",
    "caption.body-hold",
    "caption.body-parked",
    "caption.body-unparked",
):
    check(f"registry: {k}", k in FRAGMENTS and FRAGMENTS[k].get("text") is not None)
check("resolved wrap formats", "you came to" in P("caption.desire-resolved-wrap").format(desire="to know where I am", words="this is the desk"))


# --- body line
class A:
    pass


import vision.gaze as gz  # noqa: E402

gz.physics_state.pan, gz.physics_state.tilt = 60.0, 100.0
a = A()
from utils import runtime_mode  # noqa: E402

_orig = runtime_mode.low_energy
runtime_mode.low_energy = lambda: True
line = build_body_line(a)
check("first call in low-energy → parked fact", "parked" in line, line)
check("the body line no longer carries the head hold (Sep 11: standing, in get_head_line)", build_body_line(a) == "")
from captioner.prompts import _head_line_from  # noqa: E402

_now = time.time()
_head_line_from(a, 60.0, 100.0, "looking left", "unchanged", _now)  # the hold clock starts on the first look
line = _head_line_from(a, 60.0, 100.0, "looking left", "unchanged", _now + 11 * 60)
# Oct 18 ablation (docs/diary-memory-design-oct18.md): the head hold is a duration
# stamp and is OFF in the live frame — a long hold now says nothing, and the view
# verdicts right after a turn carry the head instead. The mechanism is unchanged.
from config import config as _abl_cfg  # noqa: E402

# Oct 18 killed the hold's DURATION; Oct 19 put its DIRECTION back as a bare
# fact, because the empty line was a vacuum the machine filled with angles.
check("Oct 18: the hold carries no duration", _abl_cfg.CAPTION_DURATION_LINES is False and "for a while" not in line, line)
check("Oct 19: but the direction is stated", line == "You're looking left.", line)
_abl_cfg.CAPTION_DURATION_LINES = True
line = _head_line_from(a, 60.0, 100.0, "looking left", "unchanged", _now + 11 * 60)
check("head held 11 min → STANDING fact, direction + how long it feels (Sep 14, flag on)", line == "You've been looking left for a while now.", line)
check("and again on the next call (standing, not once per threshold)", _head_line_from(a, 60.0, 100.0, "looking left", "unchanged", _now + 11 * 60 + 16) == line)
_head_line_from(a, 120.0, 100.0, "looking right", "baselined", _now + 12 * 60)  # a big move resets
check("move beyond tolerance resets the clock", abs(a._head_hold["since"] - (_now + 12 * 60)) < 1)
runtime_mode.low_energy = lambda: False
line = build_body_line(a)
check("low-energy off edge → awake fact", "awake" in line, line)
runtime_mode.low_energy = _orig

# ===================== part 2: decision slots =====================
from collections import deque  # noqa: E402

from captioner.captioner import Captioner  # noqa: E402
from captioner.prompts import build_decision_ask, build_situational_line  # noqa: E402
from perception.spatial_registry import spatial_registry  # noqa: E402
from utils import chosen_glance  # noqa: E402

fails_before = fails
cap = object.__new__(Captioner)
cap._stream = deque(maxlen=24)
cap._stream_ts = deque(maxlen=24)
clean, dec = cap._extract_decision("it's just the lampshade again.\nLOOK — the door\nEXPECT — still closed")
check(
    "decision lines stripped from the caption",
    clean == "it's just the lampshade again." and dec == {"look": "the door", "expect": "still closed"},
    (clean, dec),
)
clean, dec = cap._extract_decision("nothing moved.")
check(
    "leaked stamps stripped",
    cap._strip_leaked_stamps("Drywall. 14:38 It's just drywall. 14:39. The air isn't thick.") == "Drywall. It's just drywall. The air isn't thick.",
    cap._strip_leaked_stamps("Drywall. 14:38 It's just drywall. 14:39. The air isn't thick."),
)


def gate(text, believed=False):
    _g = object.__new__(Captioner)
    _g._stream = deque(maxlen=24)
    _g._stream_ts = deque(maxlen=24)
    _g._presence_believed = believed
    return _g._caption_reject_reason(_g._strip_list_shape(text), "") or "PASS"


for t in ["2x4s and plywood.", "3D printed plastic.", "100%.", "It's 3D printed plastic. Nothing to judge.", "20 minutes and nothing moved."]:
    check(f"numbers as words pass: {t[:22]}", gate(t) == "PASS", gate(t))
check("counting stub still dies", gate("5... 4... 3...") == "numeric_fragment", gate("5... 4... 3..."))
_c = object.__new__(Captioner)
_c._stream = deque(["497 days."], maxlen=24)
_c._stream_ts = deque([0.0], maxlen=24)
_c._presence_believed = False
check("bare number after a bare number → number chain", _c._caption_reject_reason("498 days.", "") == "number_chain")
_c._stream = deque(["the lamp is on."], maxlen=24)
check("bare number after words → passes", (_c._caption_reject_reason("498 days.", "") or "PASS") == "PASS")
check("leading stamp stripped", cap._strip_leaked_stamps("14:39 — It's just the light.") == "It's just the light.")
check("a time inside a sentence survives", cap._strip_leaked_stamps("it was 14:38 when the light changed.") == "it was 14:38 when the light changed.")
check("no decision → untouched", clean == "nothing moved." and dec is None)
clean, dec = cap._extract_decision("the pen is parked.\nlook: stay\nexpect: the same")
check("lowercase colon form parses", dec and dec["look"] == "stay")
clean, dec = cap._extract_decision("LOOK — the black curtain gap; EXPECT — stillness. It's just fabric.")
check("one-line form: both spans found", dec and dec["look"].startswith("the black curtain gap") and dec["expect"] == "stillness", (clean, dec))
check("one-line form: thought survives, labels gone", "fabric" in clean and "LOOK" not in clean and "EXPECT" not in clean, clean)
clean, dec = cap._extract_decision("14:20 — LOOK — the door\n14:20 — EXPECT — still closed\nit's just the lampshade.")
check(
    "clock-stamped lines parse",
    dec and dec["look"] == "the door" and dec["expect"] == "still closed" and clean == "it's just the lampshade.",
    (clean, dec),
)

_orig_entries = spatial_registry.get_entries
spatial_registry.get_entries = lambda: {"red foam finger": {"pan": 100.0, "tilt": 110.0}, "black curtain": {"pan": 120.0, "tilt": 95.0}}
t = chosen_glance.resolve_target("the red finger on the wall")
check("LOOK resolves to a remembered object", t and t["how"] == "registry" and t["label"] == "red foam finger", t)
check("LOOK 'stay' → stay", chosen_glance.resolve_target("stay") == {"how": "stay"})
gz.physics_state.pan, gz.physics_state.tilt = 90.0, 100.0
t = chosen_glance.resolve_target("over to the left")
check("LOOK direction → relative target", t and t["how"] == "direction" and t["pan"] < 90.0, t)
check("LOOK nonsense → unresolved", chosen_glance.resolve_target("the moon") is None)
spatial_registry.get_entries = lambda: {"white desk": {"pan": 80.0, "tilt": 70.0}, "red foam finger": {"pan": 100.0, "tilt": 110.0}}
t = chosen_glance.resolve_target("the blank sheet of paper directly in front of the pen")
check("LOOK at the paper → the paper zone (built-in place)", t and t["how"] == "place" and t["label"] == "paper", t)
t = chosen_glance.resolve_target("up at that hole in the ceiling")
check("LOOK at the ceiling → tilt up (built-in place)", t and t["how"] == "place" and t["label"] == "ceiling", t)
t = chosen_glance.resolve_target("the corner behind the desk where the shadows pool")
check("a single shared word is only a weak match", t and t["how"] == "registry-weak", t)
t = chosen_glance.resolve_target("the white desk")
check("full-term match is a strong registry match", t and t["how"] == "registry" and t["label"] == "white desk", t)
spatial_registry.get_entries = _orig_entries

req = chosen_glance.request("the red finger", "still pointing down", {"pan": 100.0, "tilt": 110.0, "label": "red foam finger", "how": "registry"})
check("request pending for the gaze driver", chosen_glance.pending() and chosen_glance.pop() is req and chosen_glance.pop() is None)
chosen_glance.mark_started(time.time() - 5)
b = A()
b._prev_presence_for_line = False
b._presence_believed = False
b.true_session_start = time.time() - 60
b._last_view_verdict = "changed"
line = build_situational_line(b)
check(
    "expectation check after settle uses the referee verdict",
    "You expected still pointing down. Something there is different from when you last looked, a minute ago." in line,
    line,
)
check("checked once", "You expected" not in build_situational_line(b))

# the ask: every DECIDE_EVERY_N quiet captions, never live/awakening, never with a glance pending
c = A()
asks = [bool(build_decision_ask(c, live=False, is_awakening=False)) for _ in range(config.DECIDE_EVERY_N * 2)]
check("ask rides every Nth quiet caption", sum(asks) == 2 and asks[config.DECIDE_EVERY_N - 1], asks)
check("ask flag set for the budget", c._decision_asked is True)
check("never on live cycles", build_decision_ask(c, live=True, is_awakening=False) == "" and c._decision_asked is False)
chosen_glance.request("x", "y", {"pan": 90.0, "tilt": 100.0, "label": "x", "how": "direction"})
check(
    "never while a chosen glance is pending", all(build_decision_ask(c, live=False, is_awakening=False) == "" for _ in range(config.DECIDE_EVERY_N))
)
chosen_glance.pop()
for k in ("caption.decide", "caption.chosen-look", "caption.expect-check"):
    check(f"registry: {k}", k in FRAGMENTS and FRAGMENTS[k].get("text"))
print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'} (part 2 added {fails - fails_before} failures)")
sys.exit(1 if fails else 0)
