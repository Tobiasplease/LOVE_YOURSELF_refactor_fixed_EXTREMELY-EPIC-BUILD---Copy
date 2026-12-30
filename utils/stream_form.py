"""The stored form of the machine's own lines (what later prompts are built from).

The window's surface form is copied by the next line, so a habit that enters
the store feeds itself. What is spoken and logged keeps what was said; only
the stored copy is normalised.

- Dec 21: runs of ? and ! collapse to one (a drawing's "?!" was still imitated
  ten minutes after a restart).
- Dec 30: counted seconds. "37 seconds since i last moved" appeared at 16:04
  with no seconds in any prompt (0 of 321 captions that morning) and became an
  opening template ("25 seconds. nobody stood up", "105 seconds ago i was
  asking", "45 seconds."). A short leading count sentence is dropped; a count
  elsewhere loses its numeral.
"""

import re

_LEADING_COUNT = re.compile(r"^\s*\d+\s*(?:seconds?|secs?)\b[^.!?]*[.!?]\s*", re.I)
_COUNT = re.compile(r"\b\d+\s*(seconds?|secs?)\b", re.I)


def stored_form(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"([?!])[?!]+", r"\1", t)
    m = _LEADING_COUNT.match(t)
    if m and len(m.group(0).split()) <= 8:
        t = t[m.end() :]
    t = _COUNT.sub(lambda m: m.group(1).lower() if m.group(1).lower().startswith("sec") else m.group(1), t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()
