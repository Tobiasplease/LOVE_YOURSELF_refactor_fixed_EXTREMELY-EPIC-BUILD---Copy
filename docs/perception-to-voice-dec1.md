# Perception reaches the voice — Dec 1 2026

The artist's report:

> the object detection is kind of half baked. It's interesting that it can
> assign its own labels to objects through yolov8, but we had big plans for
> this implementation and all it does is assign a select room of about 5 labels
> to objects that are adjacent

Traced against `rebuild/pre-mind`. The five labels are literal, and the cause is
not detection quality.

## The circuit is closed

Every arrow below exists and works:

```
the monologue says "pink shelf"
  → semantic_memory makes it a concept
  → vocab_promotion promotes it into the detector vocabulary (set_vocabulary)
  → YOLO-World can now find it
  → spatial_registry anchors it in servo angles
  → vision/gaze picks it as a glance target
  → the machine looks at it and says "pink shelf"
```

`perception/vocab_promotion.py` states the ambition exactly: *"what the machine
says shapes what it can see."* That half is built and live. What is missing is
the other direction — nothing carries a detected NAME back into the prompt.

Detections touch the caption frame in three places, and all three are meta
rather than naming:

| line | what it says |
|---|---|
| `spatial_registry.pop_absence_event` | "The X isn't where it was." |
| `caption.investigate` | "seen it many times without ever being sure of it" |
| `verified_recently_matching` | attests "still in the same spot" — on a label that came from a caption |

Meanwhile `get_familiarity_line` draws its labels from ChromaDB concepts, and
those are extracted from **caption text** (`captioner.py:3172`,
`_last_matched_concepts` ← `match_or_create_concepts(caption)`).

So the detector can only ever confirm words the monologue has already produced.
Seed vocabulary is 16 terms from the Phase 0 scan; promotion only adds nouns
the monologue already repeats; the monologue repeats what it has been told it
sees. The ceiling is the room as described in August, indefinitely.

## The five labels are the overlay cap

`get_detections_for_drawing()` had **one** consumer in the whole codebase:
`machine.py:1759`, the magenta-box loop in the preview window. It is capped at
`OPEN_VOCAB_MAX_BOXES = 4`, takes the best box per term, and hides every box
once the gaze drifts `OPEN_VOCAB_DRAW_MOVE_TOL` (6°) from capture.

Four boxes, best-per-term, current view only. That is the "about 5 labels to
objects that are adjacent", exactly. The detector itself stores everything —
hit counts, crops, registry anchors — and the display cap was its only reader
of names.

## The two eyes are inverted

Worth stating plainly because it is the deeper shape of the problem.

- **YOLO-World** runs its own CPU pass on the **full frame** every 4s. Spatially
  precise, and it told the voice nothing.
- **The VLM's caption image** follows room attention between
  `ATTENTION_IMAGE_TOKENS_MAX` (1024) and `ATTENTION_IMAGE_TOKENS_MIN` (**256**).
  Qwen-VL needs ≥1024 for grounding — spatial relations, who moved where
  (`run_38.sh`, Aug 17: *"room awareness was starved at the eye, not the mind"*).

In quiet stretches, which is most of the time, the model sees the room at a
quarter of what it needs to ground anything — and it does all the naming. The
accurate eye was mute; the talkative eye is squinting.

This was a deliberate trade (`attention.py`: *"The picture in the frame is not
the problem. Its size is"*) and the mind/room mass balance is a real concern.
But the cost is that discovery is hardest exactly when the machine has the most
time to look.

## What landed today

**`caption.unnamed` — the return path.** One term in view that the recent
stream has not named, stated plainly beside the other attested facts.

- Detector: `get_terms_in_view()`, uncapped, strongest first. Shares the
  overlay's attestation via a new `_best_per_term_in_view()` helper — the pass
  is fresh and the gaze has not turned away since capture — so no second
  validity rule exists to drift from the first.
- Prompt: `get_unnamed_object_line` in `prompts.py`, offered every
  `UNNAMED_OBJECT_EVERY_N` (5) cycles, above `UNNAMED_OBJECT_MIN_CONF` (0.30),
  per-term cooldown `UNNAMED_OBJECT_TERM_COOLDOWN` (900s).
- Placed in `build_situational_line` under `if not parts` — a new name is the
  quietest fact in that line and must never displace a person or a change.
- Tests: `debug/test_unnamed_object_line.py` (stubs the detector; no YOLO, no
  camera, no server).

Two deliberate choices:

**The wording is bare.** `"The {label} is in view."` The novelty lives in the
selection, not the sentence. Anything that points at the not-having-said-it
("you haven't mentioned it") invites compliance and turns the line into an
inventory — the north star's named object-listing failure.

**It under-fires.** A term counts as already named if ANY of its words (>3
chars) appears in the stream. So "basket" in the monologue suppresses "wire
basket". Telling the machine about something it just discussed is the failure
mode worth avoiding; silence costs nothing here.

Off with `UNNAMED_OBJECT_LINE_ENABLED=false`.

## Not done — the next two, in order

**1. Point `label_audit` at what it does NOT know.** It is the only organ that
can introduce a name the monologue never produced: it crops a region and asks
the model *"What is this object?"* in appearance language. But
`LABEL_AUDIT_MIN_HITS = 5` means it only audits terms already in the
vocabulary, so it refines names rather than finding objects. Aim it at a weak
box, or a region the registry has no anchor for, and the same one call per ten
minutes becomes a discovery channel. This is the bigger of the two.

**2. Decouple the 256-token floor from boredom,** or raise it when the gaze has
*committed* to a glance target. The moment the machine is deliberately looking
at something is the worst moment to be seeing it at quarter resolution. Needs
measuring against the mind/room balance that set the floor, so it is a
measurement rather than a tweak.

## Ruled out: baking text into the image

Raised by the artist, with both objections already correct. Recorded so it is
not re-proposed.

- **Imprinting.** The north star bans example phrases because the model copies
  them (the grid drawings, the dust motes). Text inside the thing being
  described is the strongest possible example phrase.
- **Frame break.** `runtime-map.md` describes 3.8 as a *stronger
  document-follower* than 3.6. It would transcribe rather than perceive —
  "a label reading 'pink shelf'" instead of the shelf, and the first-person
  frame the whole system rests on goes with it.
- **A third, not raised:** the camera frame passes through ControlNet into the
  drawing pipeline. Burned-in text would end up plotted on paper.

And it is unnecessary: the same information as **text in the prompt** costs none
of the three. That is what `caption.unnamed` is.

## Correction

An earlier note in this session claimed the seed vocabulary contained
`wooden mannequin torso` twice and wasted a slot against
`OPEN_VOCAB_MAX_TERMS`. That was wrong — the second occurrence is inside the
`rooster figurine` comment, which records the Aug 5 closed-world finding (the
rooster was claimed by "wooden mannequin torso" at 0.72 until it had its own
word). The list is 16 terms, no duplicates. A dedupe based on that misreading
deleted the rooster term and its comment; reverted, byte-identical.

## Not runtime-verified

Written in a cloud container with no YOLO weights, no camera, no chromadb and
no GPU. `debug/test_unnamed_object_line.py` passes with the detector stubbed,
and `test_absence_standing` / `test_event_memory` / `test_standing_facts` still
pass; `test_time_and_loop` and `test_agency_round` could not run here (no cv2).
The detector path itself — `get_terms_in_view` against real YOLO-World output —
has never executed. `black`/`isort` were not run.

First live run: watch for `The ... is in view.` in the caption frames, and check
it stays rare. If it reads as inventory, raise `UNNAMED_OBJECT_EVERY_N` before
touching the wording.
