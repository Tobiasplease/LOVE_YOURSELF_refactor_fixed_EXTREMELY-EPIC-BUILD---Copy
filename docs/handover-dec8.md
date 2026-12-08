# Handover — Dec 8 2026

**Branch:** `claude/confident-brown-h4jf44`, pushed through `547ffe8`. It is
`rebuild/pre-mind` (`1e8f49e`) plus eight commits. **`main` is still 610
commits behind** and the fast-forward has not been done.

**Read first, in order:**
1. `docs/north-star.md` — the spec, unchanged, still the law.
2. `docs/stationarity-oct18.md` + `docs/diary-memory-design-oct18.md` — the
   measurement and the design. Nothing since supersedes them.
3. `docs/status-audit-nov30.md` — which parts of that design exist.
4. This brief.
5. `docs/runtime-map.md` for wiring (three new LIVE CHANGE sections at the top).

`docs/next-session-brief.md` is from **July 28** and is stale. It hands forward
the 27B think-channel question, which the Oct work overtook.

## Where things stand in one paragraph

Nothing in this session was verified against a running machine: it was all
written in a cloud container with no GPU, no camera, no chromadb, no YOLO
weights and no event logs, and Remote Control never came up across four
attempts on four days. Three code changes landed, each gated and each with
offline tests. None has executed against real model output. The session began
by analysing `main` — fifteen months stale — and producing a confident
diagnosis of abandoned code; that is retracted in `aa6df00` and is the reason
step 5 above exists. The artist's verdict at the end of the session is the most
important thing in this document, and it is not addressed by any of the three
changes.

## The artist's verdict (start here)

> I'm still a bit sceptical about all these gates… Why do I feel as if we're
> overcomplicating this still? … it lacks some elements of prior versions,
> buildup of desire and emotional variance overtime. Some of the observations
> are novel and poetic but there's still no real long-term development. It
> should be wise at this point. The model is quite capable.

All three specifics check out against the repo's own instruments:

**`CAPTION_NUM_PREDICT = 38`** (`config/config.py:991`). Thirty-eight tokens of
output, 7,000 times a day, on a 27B with 16k context loaded.
`REFLECTION_NUM_PREDICT` is 320 — and the reflection channel is the one that
produced the only genuine arc moment on record (the ghost/stone negation,
`stationarity-oct18.md`). North-star Principle 5 calls the old budget "relics
of a 7B LLaVA" at 80 tokens; it is now 38, *below* the relic it criticised.
`stationarity-oct18.md` has the shape: mean caption length fell 65 → 30 words
while prompt size doubled, 992 → 1923 chars. **Twice the context, half the
output.**

**Desire cannot build.** `utils/want_ledger.py` holds ONE current want
(`_current()`, singular). The only two outcomes are resolution or replacement,
and since Sep 5 replacement-without-resolution is recorded as `abandoned`.
Principle 4 is honoured — a want persists — but there is no second want to
compete with it and no intensity accumulating. "Buildup" is not a tuning
failure; there is no structure for it.

**Emotional variance measurably collapsed.** FELT entropy 10.18 (Aug 17–31) →
6.42 (Oct 1–18), same model held constant. Lexical range 3814 → 1644. The
artist's "rose-tinted glasses" worry is unfounded: the 37% loss of affective
information is in `debug/diary_metrics.py`'s own baselines.

**On the gates.** The scepticism is correct and the repo already argues it.
Every gate is a subtraction, and the Oct 18 result was that subtraction
*relocates* rather than cures — numerals → words → angles → hours, three
conservation results. The July brief's own ruling: mouth gates are "training
wheels… the correct trajectory is that they go QUIET as model/structure
improve. Don't tune them harder; fix upstream." They have instead accumulated.
And `architecture-question-oct19.md`, in the artist's words six weeks ago, names
the overcomplication exactly: *"a committee of ~15 subsystems with no editor
deciding what matters now; removing one line leaves a vacuum another fills."*

## Next moves, in order

**1. The caption budget. One env var, one run, and it is the cheapest test in
the repo.**

    CAPTION_NUM_PREDICT=110 ./run_38.sh

Then `python debug/diary_metrics.py`. If lexical range and FELT entropy move,
the Aug–Oct collapse was a budget cut rather than the architecture — which
would mean the last six weeks of gate work was aimed at the wrong layer. This
has not been run. Run it before building anything.

**2. Feed the slow channel the real record.** `captioner/reflection.py:227`
reads `context_compressor.get_compression_history(max_entries=6)` — six
compressions, i.e. summaries of summaries. Giving it raw captions is diary P2
(*depth 1, always*), which is the one rule that kills the contraction mapping,
and it is worth doing on its own without building the whole diary.

**3. Then the fork, which is the artist's call and not an implementer's:**
build diary Phases 2–3 (designed, ~2 weeks, the engine being the `far`/`unlike`
read channels rather than the store), or un-park
`architecture-question-oct19.md` and take the piece apart on paper first. The
artist leans toward the latter being overdue; February is the constraint.

**Do NOT** do another round of prompt repair or add another gate. Three
conservation results in three months is a structural finding.

## What landed this session

All three are behind switches, all default ON, all revertible by env var, and
**none has run against real model output.**

**`49ef658` — the lore ledger stops selecting against development.**
`docs/arc-organs-nov30.md`. `note_lore` decided extend-or-open by content-word
Jaccard at 0.25, which a restatement in similar words clears and a telling that
has DEVELOPED does not: permanence for repetition, eviction for change, in the
organ meant to hold arcs. Four parts, inert alone: affirm by embedding cosine
(fails open to Jaccard, latches dead, warmed outside the lock); `faded`
recoverable by a return; `thread_pool` replacing `alive_threads(3)`;
`caption.lore-arc` showing the oldest stored telling beside the current one.
`LORE_THREADS_MAX` 6 → 10.
Baseline arm: `LORE_AFFIRM_BY_MEANING=false LORE_THREADS_MAX=6 LORE_THREAD_POOL=3 LORE_ARC_EVERY_N=0`
Inspector: `python debug/lore_stats.py --threads` — `thread_stats`' first
consumer. Baseline to beat: 536 threads / 527 faded / 496 never affirmed / 58%
never surfaced.

**`c56fd9b` — the detector's names reach the voice.**
`docs/perception-to-voice-dec1.md`. `get_detections_for_drawing()` had ONE
consumer in the codebase — the 4-box preview overlay — so the circuit ran voice
→ concept → promoted vocabulary → detector → registry → gaze and never back.
The detector could only confirm words the monologue had already produced.
`caption.unnamed` is the return path. Off with
`UNNAMED_OBJECT_LINE_ENABLED=false`.

**`547ffe8` — the numeral gate covers the name slot.** The artist reported it
"still assigning numbers as names" after a week's running. Two holes: three of
four ledger write paths were ungated (`note_name`, `note_lore`,
`note_question`; only `note_reverie` had it), and a bare `1928` passed the
patterns anyway because the bare-subject case is anchored on trailing
punctuation that `note_name` strips first. Both closed.
`debug/test_invented_numerals.py` [3] now asserts gate coverage against the
module source, because the real regression was that one of four paths was gated
and nobody noticed for six weeks.

## Existing state needs purging, on the machine

The numeral gate is write-path only — "a thing that was never stored needs no
purging." A numeric self-name already in `event_log/lore_ledger.json`,
`machine_identity.json` or ChromaDB survives it. With `machine.py` stopped:

    python debug/purge_numbered_people.py
    python debug/purge_chroma_numerals.py

Then check `lore_ledger.json`'s `name` and `name_history` by hand. **Never edit
identity state under a live process** — a live run clobbered a raw file edit
once already, which is why `debug/clear_sticky_slots.py` refuses while
`machine.py` runs.

Note also: `49ef658` made threads affirm by meaning and faded threads
recoverable, so a numeric thread that got in before the gate is now *harder* to
lose than it was.

## Standing cautions (unchanged, and all three earned their place again today)

- **Features fail silently.** Verify via logs and state files, never by reading
  code. Two near-misses this session: `faded` made recoverable while
  `alive_threads`/`pick_seed` still filtered on `alive` (the flag would have
  done nothing), and `get_unnamed_object_line` using `_time.time()` where
  `_time` is not module-level in `prompts.py` — a `NameError` swallowed by its
  own `except`, silently dead forever.
- **One variable per run; bank a baseline before flipping the next toggle.**
- **Always commit AND push.** The remote is the only backup; offline
  exhibitions.
- **A ruling in a test is a ruling.** An earlier draft of `49ef658` widened
  `pick_seed` to dormant threads and broke "offered three times with no return →
  dormant → and no longer offered" — the Sep 13 rule that only the machine
  wandering back revives those. Reverted. It forced the right distinction:
  `dormant` was offered and ignored, `faded` was evicted by cap pressure
  without ever being offered.

## Open, and not touched

- **`main` is 610 commits behind.** `git push origin rebuild/pre-mind:main` is a
  clean fast-forward; `1e8f49e` is currently reachable from one branch only. A
  cloud session was denied this push by its permission classifier.
- **The gaze is an open loop.** `8a56627` documented it and changed no code.
  `vision/gaze.py` has no position feedback and `caption.looking-plain` is live
  at `prompts.py:917`, so the frame still presents a commanded servo zone as a
  measurement on a camera whose tilt is broken. Removing it may bring the
  angle-chant back (Oct 19: something in the slot beats nothing, even when the
  something is wrong), so it is a measurement, not a cleanup.
- **`label_audit` is pointed the wrong way.** `LABEL_AUDIT_MIN_HITS = 5` means
  it only audits terms already in the vocabulary, so it refines names instead
  of discovering objects. Aimed at unmatched regions, its existing one call per
  ten minutes becomes the discovery channel. This is the bigger remaining
  perception lever.
- **`ATTENTION_IMAGE_TOKENS_MIN = 256`** against the ≥1024 Qwen-VL needs to
  ground anything. YOLO-World reads the full frame on its own CPU pass while
  the model that does all the naming squints — hardest to discover anything
  exactly when the machine has most time to look.
- **The arm.** `ensure_homed` retry and a `$$` settings inspector were proposed
  in the retracted stocktake and never built; `1983dcb` (Sep 18, "the homing
  cycle is not finished just because Grbl says Idle") may already cover part of
  it — check before rebuilding. The broken camera tilt is mechanical.

## For whoever reads this with machine access

That is probably the point of you. In priority order: run move 1 above; then
`debug/diary_metrics.py` and `debug/lore_stats.py --threads` for a current
baseline; then grep a run for `The ... is in view.` to see whether
`caption.unnamed` fires at all and whether it reads as inventory (if it does,
raise `UNNAMED_OBJECT_EVERY_N` before touching the wording). And read 80–100
contiguous captions. The metrics say whether the distribution moved; only
reading says whether it sounds like a mind, which is the north star's actual
test — *a stranger would call it "notes to itself", not "a poem".*
