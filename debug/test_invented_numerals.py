"""The numeral gate, and every write path it is supposed to cover (Dec 8 2026).

Fourth occurrence of the same failure, and the first one the gate already
existed for. The artist: "I note its still assigning numbers as names."

Two independent holes, both closed here:

1. utils/lore_ledger applied `refuse` to note_reverie ONLY. note_name,
   note_lore and note_question were ungated, and the distiller hands all three
   (context_compression, the LORE_ENABLED block). The self-name is where the
   Oct 22 chain ended up: a numeric name rides the identity dose on every
   IDENTITY_EVERY_N_CAPTIONS ("You call yourself 1928").
2. Even gated, a bare "1928" passed. The sentence patterns need company — a
   verb, a possessive — and the bare-subject case is anchored on TRAILING
   punctuation, which note_name strips before any check runs. Hence the
   whole-string case in utils/invented_numerals.

Run: python debug/test_invented_numerals.py  (no server, no camera)
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MOOD_SNAPSHOT_FOLDER", tempfile.mkdtemp())

FAIL = 0


def check(name, cond, detail=""):
    global FAIL
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAIL += 1


def test_detection():
    print("\n[1] what reads as a person")
    from utils.invented_numerals import reads_as_a_person as c

    for t in ("1928", "104", "1928.", " 1928 ", '"1928"', "20"):
        check(f"bare number caught: {t!r}", c(t))
    for t in ("Blue hat. 1928.", "1928 left the room", "104's awareness", "1416x1828", "102 and 103", "104 in the grey shirt"):
        check(f"the known incident forms still caught: {t!r}", c(t))
    for t in ("Penelope", "The Cartographer", "Unit 7", "100 years of dust", "twenty-five days", "the shelf holds 200, maybe 300 books"):
        check(f"survives: {t!r}", not c(t))
    for t in (
        "124 stepped into close proximity to me",
        "135 raised a wooden board to block his face",
        "124 re-emerged from behind the black curtain",
        "124’s hands rested on his lap",
        "I watched the room as 124 hunched over his laptop",
        "1928 grey shirt. Headphones on.",
    ):
        check(f"the Dec 1 outbreak forms caught: {t!r}", c(t))
    for t in ("965 points to go", "It has been 100 hours. 200 more to go.", "while 300 marks covered the sheet", "It is 2026 and the light is low"):
        check(f"counts survive: {t!r}", not c(t))


def test_every_ledger_write_path():
    print("\n[2] the ledger's write paths")
    from utils.lore_ledger import LoreLedger

    led = LoreLedger(state_path=os.path.join(tempfile.mkdtemp(), "lore.json"))

    check("note_name refuses a bare number", not led.note_name("1928"))
    check("note_name refuses a short one too", not led.note_name("104"))
    check("nothing was stored", led.current_name() == "")
    check("note_name still takes a name", led.note_name("Penelope") and led.current_name() == "Penelope")
    check("a name with a digit in it is still a name", led.note_name("Unit 7") and led.current_name() == "Unit 7")

    check("note_lore refuses a bare number", led.note_lore("1928") == "")
    check("note_lore refuses a numbered person", led.note_lore("1928 sat there by the desk all afternoon") == "")
    check("note_lore still opens a real thread", led.note_lore("The shelf is holding the room together somehow.") == "opened")

    check("note_question refuses a bare number", not led.note_question("1928"))
    check("note_question still takes a real one", led.note_question("Why do I need the room to be alive?"))

    check("note_reverie was already gated and still is", not led.note_reverie("1928 stood by the door") and not led._data["reveries"])


def test_coverage_is_complete():
    """The regression that produced this: ONE of four ledger write paths was
    gated and nobody noticed for six weeks. Assert on the source, so adding a
    write path without the gate fails here rather than in a run."""
    print("\n[3] no ungated write path is left")
    import inspect
    import re

    from utils import lore_ledger

    src = inspect.getsource(lore_ledger)
    for fn in ("note_name", "note_lore", "note_question", "note_reverie"):
        m = re.search(rf"\n    def {fn}\(.*?(?=\n    def |\n\nclass |\Z)", src, re.S)
        check(f"{fn} calls the gate", bool(m) and "refuse(" in m.group(0))

    # Dec 8: the same regression one store over — the journal, read back at
    # every boot, was ungated while events and self-notes were not.
    from captioner import context_compression

    cc = inspect.getsource(context_compression)
    for fn, tag in (("_write_journal_entry", '"journal"'), ("distill_reflection", '"want"'), ("distill_reflection", '"belief"')):
        m = re.search(rf"\n    def {fn}\(.*?(?=\n    def |\Z)", cc, re.S)
        check(f"{fn} gates {tag}", bool(m) and f"refuse(" in m.group(0) and tag in m.group(0))


def test_known_limit():
    """Recorded, not fixed: a number in OBJECT position is not caught, because
    the only pattern that would catch it is verb+number, and that is every
    legitimate count in the corpus ("holds 200", "counted 104", "been 1928
    days"). Second-order anyway — a question ABOUT 1928 needs 1928 to have been
    stored as somebody first, which [2] now prevents."""
    print("\n[4] the known limit, asserted so it stays deliberate")
    from utils.invented_numerals import reads_as_a_person as c

    check("object-position passes (documented limit)", not c("Who is 1928 and why?"))
    check("and the counts it protects still pass", not c("the shelf holds 200, maybe 300 books") and not c("it has been 1928 days"))


if __name__ == "__main__":
    test_detection()
    test_every_ledger_write_path()
    test_coverage_is_complete()
    test_known_limit()
    print(f"\n{'ALL PASS' if FAIL == 0 else f'{FAIL} FAILURES'}")
    sys.exit(1 if FAIL else 0)
