# Why its ideas don't last — design note, Nov 30 2026

The artist's report, which is the brief for this note:

> At various points the machine has had more interesting ideas, for a while it
> did give itself various names, invent conspiracy theories, etc, but they
> never last and fold into a more meaningful long term narrative, they shift
> and disappear as something else breaks.

And on time:

> a growing number as an understanding of time passing is weak, really weak

This is a different failure from the one `stationarity-oct18.md` measured.
Stationarity is everything converging to grey. This is **distinctive material
appearing and then being lost** — and the causes are nearly opposite, so the
fixes are different. Traced against the live tree at `1e8f49e`.

## Part 1 — the lore ledger selects against development

`utils/lore_ledger.py` is the right organ and it is already built: reveries
(the imagination record), threads ("an ongoing story/theory in the machine's
own words"), and a self-name slot with history. The conspiracy theories and the
names are not accidents, they are this file working. The `monologue.name-wrap`
note in `runtime-map.md` calls it "the Penelope problem fixed".

So the question is only why they die. Three mechanisms, all in the write path.

### 1.1 The affirm test rewards restatement and punishes development

`note_lore` (`lore_ledger.py:92`) decides whether a new telling extends an
existing thread or opens a rival, by content-word Jaccard:

```python
if old_words and len(new_words & old_words) / max(1, len(new_words | old_words)) >= 0.25:
```

- A theory restated in *similar words* clears 0.25 → **affirmed**. It extends,
  gains `times_affirmed`, survives, compounds.
- A theory that has *developed* — new vocabulary, new implications, which is
  what development looks like — falls below 0.25 → **opens a new thread**,
  competing for the cap and evicting something.

The ledger therefore grants permanence to verbatim repetition and eviction to
change. That is one line, and it is both halves of the artist's report: the
repetition that cannot be shaken is being selected for, inside the organ meant
to carry arcs.

Measured consequence already on record (`stationarity-oct18.md` §5): 536
threads, 527 faded, 496 **never affirmed**.

### 1.2 Only the three most recently touched threads can reach a caption

`alive_threads()` (`:206`) filters `status == "alive"` and sorts `-last_ts`.
`get_lore_line` (`prompts.py:2149`) takes `alive_threads(3)`.

So the effective window for a thread reaching the monologue is *the three
most-recently-touched alive threads*. A theory left alone for a while drops out
of the top three, stops surfacing, therefore never acquires `returns`, and is
then pruned to `dormant` after `LORE_THREAD_PRUNE_OFFERS = 3` offers without a
return — or faded outright when `note_lore` overflows `LORE_THREADS_MAX = 6`
and picks the oldest `last_ts`.

Eviction is terminal: `faded` can never wake, only `dormant` can (`:151` vs
`:168`).

A theory's survival thus depends on being re-stated *soon* and in *similar
words*. Both conditions select for exactly the behaviour we are trying to stop.

### 1.3 The arc is stored and never read

Affirming overwrites `t["text"]` with the newest telling and pushes the
previous one into `history` (capped at 11). So a thread's current text is always
its latest state, and the development sits in `history`, which nothing surfaces.
Same for the name: `note_name` replaces the standing name and keeps the old in
`name_history`, read by nothing.

`caption.lore-advance` is the one place that reaches past the latest telling —
it carries `returns[-1].advance`, "where it got to last time" (Sep 13). That
registry key is the right shape and it only ever looks one step back.

### 1.4 What to change, and what it does to the output

| change | file | output consequence |
|---|---|---|
| affirm by embedding distance, not word overlap | `lore_ledger.py:92` | a developed restatement extends its thread instead of opening a rival; `opened` falls, `affirmed` rises |
| `faded` non-terminal and pickable | `lore_ledger.py:120,168` | 500+ dead threads become candidates — **but see below** |
| raise `LORE_THREADS_MAX` | `config.py:1442` | fewer evictions per new theory |
| widen/re-sort the caption pool | `prompts.py:2149` | an old thread can actually reach a caption |
| surface `history`, not just `returns[-1]` | `prompts.py:2160` | the lore line can read "you used to think X; lately Y" |

**The trap, and it is the thing to get right:** making `faded` pickable changes
nothing in the output on its own. `alive_threads()` filters to `alive`, and so
does `pick_seed` (`:219`). Both would still skip every revived thread. Changing
one without the other three leaves a flag that does nothing — the "new feature
silently dead for days" anti-pattern in the north star. The five rows above are
one change or none.

`_content_words` / `_STOP_WORDS` stay: `note_return_by_overlap` (`:156`) still
uses them, and that path is live from both `captioner.py:266` (returns detected
in captions) and `context_compression.py:961`. Only `note_lore`'s use of them
goes, so nothing is orphaned.

`thread_stats` (`:193`) currently has **zero consumers**. It is already the
right instrument for this change — alive/dormant/faded/offered/affirmed — so
this proposal gives existing dead code a purpose rather than adding a metric.

## Part 2 — time as difference, and the approach that is already retired

The artist's instinct is correct and the reason is in the measurements: a count
in the frame becomes a chant (`23 days` 289 times in October), and removing the
count relocates it (angles, then hours — conservation, three times).

The positive formulation: duration is not experienced as a magnitude but as a
**difference** — something reads differently now than it did. So duration should
arrive as a changed reading, not a number.

### 2.1 What must NOT be proposed

`build_memory_mode_prompt` (`prompts.py:2695`) states the retirement plainly:

> The old path quoted a stored caption verbatim, which replayed past prose as
> voice and re-poisoned the register (see `docs/memory-redesign-plan.md`).

So **quoting the machine's own past captions back into the caption frame is a
tried and retired approach.** It is also why memory mode surfaces a neutral
fact — label, qualitative band, coarse age — and lets the model re-voice the
remembering. "Re-express, don't replay."

Note the apparent conflict with the diary design, which does propose dated
verbatim quotation of entries. It is not a conflict: a diary entry is written
deliberately in a plain register and passes `_JOURNAL_POISON` at write time,
whereas a stored caption carries whatever register produced it. **Verbatim is
safe only for text that passed a register gate when it was written.** Worth
stating as doctrine, because it is the line between the two designs.

### 2.2 The actual gap: past frequencies are surfaced, past claims are not

Memory mode and the familiarity line both already surface *how often* and *how
long*:

- `get_familiarity_line` (`prompts.py`) — "That pink shelf again", gated on
  `times_seen >= 3`, every 3rd caption, person-excluded, decay-weighted
- `build_memory_mode_prompt` — "the pink shelf — you've noticed it again and
  again across more than one visit, first noticed about a month ago"

Neither surfaces *what the machine previously concluded about that object*. The
difference is the whole thing:

- "you've noticed the pink shelf again and again" → a frequency → invites
  re-description → the chant
- "a month ago you thought the pink shelf was the only thing holding the room
  together" → a **claim** → can be agreed with, revised, or negated → an arc

And a claim passes the artist's own test from `stationarity-oct18.md`: *could
the machine be wrong about this in a way the world would correct?* A past claim
about an object in frame — yes, the object is right there. "30 days" — no.
"You're looking up" — no.

This is also the mechanism behind the one real arc moment on record. The Oct 18
reflection negated "a ghost holding a stone" **because that drawing title was
in the provenance line** — a specific dated past claim sitting next to present
evidence. It worked by accident of provenance. The proposal is to make it the
mechanism.

### 2.3 Retrieval is the problem, not storage

Everything needed is stored. All three retrieval paths are recency- or
similarity-biased, so none of them can return "the claim you made about this
object five weeks ago":

| path | key | reach |
|---|---|---|
| `query_reflections` (`semantic_memory.py:195`) | similarity to current text, `max_distance = 0.6` | only what resembles the present |
| `identity_material_lines` (`prompts.py:331`) | most recent self-reflection | `IDENTITY_THOUGHT_MAX_AGE_S` = **3 days** |
| `get_lore_line` | 3 most recently touched threads | days |

So the deepest the self channel reaches is three days, and the journal reaches
fifteen hours. Nothing in the system is indexed by *object* or by *time*.

The change: match reflections and lore threads against the concept labels in
`_last_matched_concepts`, and host the result in the **familiarity slot** —
which already fires on what is in frame, is already dosed every 3rd caption,
already has the diversity and person guards, and already occupies one
memory-surface rotation source. Fall back to the existing frequency line when
no claim exists for that object.

Output consequence, bounded: at most one line per ~3 captions, in a slot that
already exists. The frame does not grow, and the other four rotation sources
are not diluted — both constraints the diary design sets.

### 2.4 The retention catch

If per-concept observations are ever used for this,
`MAX_OBSERVATIONS_PER_CONCEPT = 10` (`semantic_memory.py:35`) keeps the **ten
most recent**, so for a frequently-seen object every stored observation is from
today. A time-depth feature built on that store would silently have no depth.

Retention would have to become spread-based — first-ever plus log-spaced
samples — which is the same principle the diary writer uses for its input
("selected for spread, not recency"). Recording it because the watch list in
`runtime-map.md` says observations should "be given runtime", and the retention
policy will defeat that when they are.

`get_concept_observations` (`:912`) currently has **zero consumers** anywhere,
including `debug/`. It is a populated, pruned, write-only store.

## Part 3 — dead paths this touches, and one that is already live

Per the legibility doctrine, what gets retired alongside:

- `note_lore`'s Jaccard branch — replaced, not left as a fallback. `_content_words`
  survives for `note_return_by_overlap`.
- the `status == "alive"` filters in `alive_threads` and `pick_seed` — both
  change or neither does (§1.4).
- the frequency branch of `get_familiarity_line` — **kept** as the no-claim
  fallback, deliberately, not left dangling.
- `thread_stats` — goes from dead to the instrument for Part 1.
- `get_concept_observations` — stays unused under this design, because §2.1
  rules out replaying captions. Either give it the spread retention and a
  consumer, or retire it. Leaving it write-only is the status quo and the worst
  of the three.

### CLAUDE.md is describing a retired subsystem

Four of its pointers lead to files deleted in the Aug 30 trim and the Aug 30
activation-network retirement — the two passes whose purpose was removing dead
paths. The code went and the map stayed:

| CLAUDE.md says | reality |
|---|---|
| `captioner/activation_memory.py` | deleted Aug 30 (`runtime-map.md` dead register) |
| Key Architecture Pattern #2, "Activation Memory System... novelty drives prompt-mode selection" | the network is retired; boredom survives in `MemoryMixin.observe`, novelty end-to-end is gone |
| `config/model_settings.py` | deleted in the Aug 30 trim |
| `perception/spatial_memory.py` | deleted in the Aug 30 trim |
| `labs/warp-fix-lab/` | deleted in the Aug 30 trim |
| "a vision-language model (Qwen3.5...)" (Architecture Overview) | Qwen3.8-27B primary since Aug 19 — contradicts this file's own commands section |

This is the highest-leverage stale text in the repo: it is the first thing every
session reads, it is where a fresh collaborator forms their model of the system,
and it currently points five times at things that do not exist. `runtime-map.md`
is accurate and current by comparison. Fixing CLAUDE.md is ten minutes and it
is the cheapest available reduction in going-in-circles.

## Measurement

Existing instruments, so a change is attributable:

| what | instrument | now |
|---|---|---|
| threads opened vs affirmed | `thread_stats` (currently unused) | 536 stored / 527 faded / 496 never affirmed |
| thread read coverage | `times_surfaced` | 58% never surfaced once |
| lexical range | `debug/diary_metrics.py` | 1644 per 60k caption tokens |
| first-vs-last cosine | `debug/diary_metrics.py`, 4–6h run | 0.992 baseline / 0.870 ablated |
| number-bearing captions | `debug/diary_metrics.py` | 53–56%, conserved across three fixes |

The one to watch for Part 2 is **number-bearing captions**. Every previous
change emptied a channel and the rate held; this is the first that *supplies*
richer material into an occupied slot rather than removing one. If conservation
is a vacuum effect, as the Oct 18 analysis argues, this is the change that
should finally move it. If the rate holds at ~54% again, the disposition is not
about what is in the slot and the whole supply-over-subtraction thesis needs
re-examining.

## Risks

- **Part 1 widens what can be said, which is also what can be chanted.** A
  revived thread is new material to repeat. `times_surfaced` and prefer-the-
  unselected in `pick_seed` are already the guard; they must be extended to the
  revived pool rather than left applying only to `alive`.
- **Embedding on the write path.** `note_lore` runs in the compression thread,
  once per distill, so cost is fine — but it now depends on ChromaDB being up
  where it previously did not. Needs a fail-open path to the overlap test.
- **Part 2 can re-poison the register** if a "claim" is ever drawn from raw
  caption text. The gate is §2.1: claims come from reflections, lore and
  drawing provenance, all register-gated at write time. Never from captions.
- **Neither part addresses the ratio problem** (`architecture-question-oct19.md`).
  ~7,000 utterances a day against one drawing a month is untouched by both.
  These are fixes inside the current paradigm, which is the right scope for
  February and the wrong scope for the question the artist actually raised.
