# Status audit — Nov 30 2026

Where the work actually stands on `rebuild/pre-mind` (HEAD `1e8f49e`, Oct 23),
five weeks after the last commit, ahead of the February show.

Not a new diagnosis. `stationarity-oct18.md` measured the problem and
`diary-memory-design-oct18.md` designed the fix; this is an audit of **what of
that design is built**, because the answer turns out to be the most important
fact about the current state. Verified against the live tree, not from memory.

## One paragraph

The investigation reached a conclusion and the conclusion was not implemented.
Phase 0 (metrics) and Phase 1 (the ablation) landed Oct 18. Phase 2 (the store
and writer) and Phase 3 (the read channels) do not exist in the tree. The Oct
18–19 runs then demonstrated that the ablation alone **relocates** the
behaviour rather than curing it — duration-chanting fell 41%→17% and an
angle-chant rose 0%→36% to take up almost exactly the slack. The design's own
verdict was *"supply over subtraction"* and *"leave nothing in its place is the
thing to undo in Phase 2, not to preserve."* The machine is currently running
in the subtracted state with nothing supplied.

## Build status, item by item

| design item | file | status |
|---|---|---|
| Phase 0 metrics | `debug/diary_metrics.py` | **built** |
| Phase 1 ablation switches | `config/config.py:1211+` | **built**, all default off |
| `STREAM_LOG_CLOCK_STAMPS` | `config/config.py:1288` | **built**, default off |
| Invented-numeral write gate | `utils/invented_numerals.py` | **built** (Oct 23) |
| Caption spool | `utils/caption_spool.py` | **absent** |
| Diary store / writer | `utils/diary.py` | **absent** |
| day / episode / dark triggers | — | **absent** |
| `near` / `far` / `unlike` channels | `identity_material_lines()` `prompts.py:331` | **absent**, body unchanged |
| invert `max_distance = 0.6` | `semantic_memory.py:195` | **unchanged** |
| `lore_ledger` fade non-terminal | `lore_ledger.py:118`, `config.py:1442` | **unchanged**, `LORE_THREADS_MAX = 6` |
| journal uncapped / depth-1 | `context_compression.py:600` | **unchanged**, still `journal[-30:]` |
| Phase 1b stream shrink + dedupe | — | **not run**, `STREAM_WINDOW` still 24 |
| the 3.8 sampling arm | `run_38.sh:62` | **not run**, defaults still 3.6's |

So the five measured mechanisms stand as follows: mechanism 3 (`NEW ABOUT ME`
quota) and mechanism 4 (`REPEATING`/clock capture) are switched off; mechanisms
1 (fixed-width biography, ~148 FIFO slots), 2 (compression as contraction
mapping), and 5 (write-only lore ledger, 527/536 faded) are **untouched**.

Mechanism 2 is the one that matters most for the February question. The design
states it as a proof, not a complaint: `x(t+1) = f(x(t))` at constant output
dimension converges to a fixed point *by construction*. The journal is still
written from `compression_history[-6:]` — a summary of summaries, violating the
design's P2 (depth 1, always) — still capped at 30 entries, and still read back
in one place, one entry, 200 chars, at awakening. The machine's longest reach
into its own past is still fifteen hours.

## What that means against the north star

Every criterion under *How we'll know it's working* is longitudinal. One is
ticked — the earned persona, "I circle the same fracture on the pink shelf when
I hesitate", distilled from observed behaviour. The rest require the machine to
read something it wrote when it was different, and there is no mechanism for
that yet. The design's closing sentence is the honest statement of the position:

> The point is that right now there is no mechanism by which an arc *could*
> exist, and after this there is.

That is still true on Nov 30.

**But the capacity is demonstrated, in the slow channel.** The Oct 18 run's
final reflection negated one of the machine's own drawing titles, unprompted:

> "I assumed there was a distinction between the tool and the holder... I am
> not the ghost holding the stone; I am the stone, and the hand, and the pen."

A dated past statement being revised — the exact development mechanic the diary
is built around — arriving on its own. As the doc puts it: *the capacity is
there; it is the caption loop that cannot hold it.* The same asymmetry appears
in the Oct 19 note that the best output of the run came from the reflection
channel, not the 8-second loop.

Which is to say: dynamism is not missing from the machine. It is confined to
the channel that runs rarely, and absent from the one that runs 7,000 times a
day. Every repair of the last year went into the latter.

## Three cheap levers, none of them architectural, none of them run

In the order I'd run them, cheapest first. Each is one run under the
one-change-then-measure discipline, with `debug/diary_metrics.py` already in
place to attribute the result.

**1. The 3.8 sampling arm.** `run_38.sh:62` documents it and the Oct 18 doc
notes nobody has run it. The sampling defaults are still inherited verbatim
from the 3.6 arm so the August A/B could isolate the model — temp 0.9, top_p
1.0, min_p 0.05. Qwen's own non-thinking recommendation for 3.8 is temp 0.7 /
top_p 0.8 / presence_penalty 1.5, with the hint that 3.8 repeats more than 3.6
at low temperature. `CAPTION_PRESENCE_PENALTY` is already 0.6, so the untested
part is the triple together:

    CAPTION_TEMP=0.7 CAPTION_TOP_P=0.8 CAPTION_MIN_P=0 ./run_38.sh

One command, one 4–6 hour run (back-tested as sufficient). It tests a
hypothesis the repo has had written down since August against the number-chant
disposition, and it is the only lever here that costs no code at all.

**2. Phase 1b — shrink and de-duplicate the stream window.** `STREAM_WINDOW` is
still 24 and there is no dedupe on the stream path. The superseded-but-partly-
right Oct 18 note called the stream a flywheel with a ~50-minute time constant,
and the design asks whether the engine is the stream's *content* or merely its
*size*. Unanswered, and answerable in one run.

**3. Invert `max_distance = 0.6`.** `semantic_memory.py:195`. The design calls
this "the clearest single line of the pathology... configured to return only
what resembles the present and to refuse the unfamiliar", and inverting it
"the biggest change in character in this whole design, for the least code."
It is a precondition for `unlike` but can be tried on its own.

None of these is the diary. They are what to do while deciding whether the
diary is the February project, and two of the three would change what the diary
has to beat.

## Still open and show-relevant: the gaze is an open loop

`8a56627` ("the gaze reports what it asked for, not what happened") changed
**only** `docs/stationarity-oct18.md` — 74 lines added, no code. The loop is
diagnosed, not closed. `vision/gaze.py` has no position feedback and
`caption.looking-plain` is live at `prompts.py:917`, so the frame still carries
the *commanded* zone as though it were a measurement.

Measured consequence from the Oct 19 run: "up" reported 40% of the time and
"down" 4%, on a camera that can only look down. `you hadn't looked this way
before` fired 293 times on a direction that never physically changed. The doc's
own test is the right one:

> Could the machine be WRONG about this line in a way the world would correct?

"You're looking up" fails it — an intention wearing the costume of a
measurement. This is also the likely cause of the machine taking its own arm
for a dog, and it is the one item on the hardware list with a software half:
the broken tilt is mechanical, but the frame asserting a direction it cannot
verify is ours. For a show, a machine confidently narrating a view it isn't
looking at is a visible failure.

The cheapest honest fix is subtractive and against the grain of everything
above — stop asserting direction until there is feedback — so it needs the
Oct 19 caveat kept in view: *something in the slot beats nothing in the slot,
even when the something is wrong.* Removing it may bring the angle-chant back.
That makes it a measurement, not a cleanup.

## The parked question is the February question

`architecture-question-oct19.md` is the artist's own, raised mid-run and parked:
~7,000 utterances a day against roughly one drawing a month, and every fix so
far has only changed *what* it chants. "That is a ratio problem, not a prompt
problem."

Stated against this audit, the ratio problem and the stationarity problem are
one problem seen from two ends. Nothing accumulates because every moment is the
same size (Oct 19, complaint 4) and because the store that would hold
accumulation is a fixed-width contraction mapping (Oct 18, mechanisms 1–2). The
diary answers the second. Only "more action, more often" answers the first, and
that one changes what the piece *is* rather than how it is tuned — which is why
it was parked, and why it needs the artist, not an implementer.

## Recommended shape for February

1. Run the three levers above, one at a time, banking a baseline between each.
   Cheap, attributable, and they establish what the diary has to beat.
2. Decide the gaze question deliberately — it is a measurement with a show-
   reliability consequence, not a tidy-up.
3. Then the fork, which is the artist's call and not a technical one: build
   Phase 2/3 (the diary — a fix inside the current paradigm, designed, ~2 weeks
   of work, with the engine being `far`/`unlike` rather than the store), or
   un-park Oct 19 and take the piece apart on paper first.

What I would not do is another round of prompt repair. The record is
unambiguous that it relocates the symptom: numerals to words in September,
clock stamps to angles in October, duration to hours on Oct 19. Three
conservation results in three months is a structural finding, not a run of bad
luck.

## Audit note

Read for this: `north-star.md`, `stationarity-oct18.md`,
`diary-memory-design-oct18.md`, `architecture-question-oct19.md`,
`voice-analysis.md`, `next-session-brief.md`, and the tree at `1e8f49e`. Not
read: `runtime-map.md` (2,409 lines), the 218 files in `debug/`, and the live
event logs and state files — which, per the standing cautions, are the only
place a feature's real status can be confirmed. Everything above marked "built"
or "absent" is a claim about the tree, not about a running machine.
