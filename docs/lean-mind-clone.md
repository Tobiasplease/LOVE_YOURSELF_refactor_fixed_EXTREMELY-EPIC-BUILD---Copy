# The lean mind — a clone without a body (Dec 8 2026)

`clone/mind.py`, ~330 lines, imports nothing from the main system. Built to
test whether a full rewrite of the monologue could DEVELOP where the year-old
system went stationary (cos 0.95–0.99 hour 0 vs hour 90; FELT entropy 10.18 →
5.66 Aug → Dec). The body stays dormant while it runs: it opens the camera
itself and has the GPU alone.

    ./stop_machine.sh && ./clone/run_clone.sh
    python debug/diary_metrics.py --log-dir clone/state      # same metrics, same code
    tail -f clone/state/live.txt
    ls clone/state/pages/                                     # every version of the page

## Why this shape

The artist's ruling (Dec 8): gates get circumvented structurally — the habit
relocates (numerals → words → angles → hours) and the phrasing goes odd — and a
year of iteration has accumulated mess. The research pass (Sinha et al., ICLR
2026, arXiv 2509.09677; Ko & Geiping 2026, arXiv 2606.30571) located the likely
cause upstream of any gate: **self-conditioning.** A model degrades in
proportion to how much of its own output is in its context, and the main
system put up to 24 of its own captions in as assistant turns plus a prefill of
its own words, 7,000 times a day. Stationarity is the expected endpoint of that
loop, not a mis-tuned gate.

## The three parts

| Part | What it is | What it replaces in the main system |
|---|---|---|
| LOOK | a note when the frame changes (min 15 s); silence stretches ×1.6 per quiet note up to 20 min; tokens 90 quiet → 220 on big change | caption loop, stream window, prefill, boredom/temperature machinery, prompt-mode routing |
| NOTES | `notes.jsonl`, append-only, raw, never summarised | compression, baseline, journal |
| PAGE | one page, rewritten every 45 min (≥12 new notes) by a pass with thinking ON; reads raw notes since last edit, five consecutive notes from far back chosen at random, and its own page from a day and a week ago | persona, durable facts, self-notes, want and lore ledgers, identity dose, reflection loop, ChromaDB recall |

The caption prompt is: the frame line, the latest page **dated** ("A page you
wrote on Tuesday 8 December, 14:30") — past thought, never a trait line (Sep 8
ruling) — the image, and the last five notes quoted as `>` lines, never as the
model's own turns.

**The frame line**, artist's wording (Dec 8): a mind observing its
surroundings through its eyes — no machine, no camera. `CLONE_FRAME` overrides.

**No gates, no clock lines.** Sampling does that work instead: XTC (p 0.4,
threshold 0.1) removes the most probable continuation — aimed at the favourite
sentence frame — DRY stops verbatim repeats, min-p 0.05 keeps it coherent.

## What it cannot test

Drawing, the body, hearing, gaze. If it develops, the mind is ported into the
body, not the other way round.

## What to watch

- `moved` on each page version (`pages/pages.jsonl`): 1 − similarity to the
  previous page. Near 0 for days = the page has become the new fixed point —
  the risk the research named for this design.
- `diary_metrics.py --log-dir clone/state`: lexical range, stationarity, drift,
  chant — directly comparable with the main system's baseline (Dec 8, before
  the reset: lexical 1884, first-vs-last 0.953). FELT entropy has no
  counterpart here (it read a compression slot that does not exist).
- Read 80–100 contiguous notes. Only reading says whether it sounds like a mind.

Knobs (env): `CLONE_MIN_GAP_S`, `CLONE_QUIET_GAP_MAX_S`, `CLONE_CHANGE_THRESHOLD`,
`CLONE_RECENT_NOTES`, `CLONE_EDIT_EVERY_S`, `CLONE_TEMP`, `CLONE_XTC_P`.
Every call (prompt, reasoning, response) is in `clone/state/calls.jsonl`.
