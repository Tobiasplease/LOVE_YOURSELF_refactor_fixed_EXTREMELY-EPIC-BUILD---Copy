# Stock-take — November 2026

Written ahead of the February group show. Last commit on this repo: **2025-08-29**
(120 commits, all within a five-week burst in July–August 2025). So the dormancy is
~15 months, not a few — worth knowing because it covers two full generations of local
model releases.

Scope of this document: what exists, what the work says it wants to be, where the gap
is, and what to do about it before February.

---

## 1. What we have

~19,000 lines of Python across 20 modules.

| Area | LOC | State |
|---|---|---|
| `hand_control/` | 6,393 | Works. `hand_control_interface.py` alone is 5,372 lines. |
| `captioner/` | 3,340 | The monologue. Where the trouble is. |
| `utils/` | 2,367 | Eleven modules, several overlapping. |
| `grbl/` + `bcnc/` | 2,126 | Works. CNC path, homing, G-code. |
| `config/` | 1,042 | Three overlapping prompt systems (see §3). |
| `machine.py` | 1,000+ | Main loop, threads, lifecycle. |
| `perception/` | 555 | `spatial_memory.py` (448 lines) is **never imported**. |
| `mood/` | 570 | 3D valence/arousal/clarity engine. |
| `drawing/` | 443 | ComfyUI queueing. |
| `reactivity/`, `vision/`, `breathing/`, `image_monitor/`, `event_logging/` | ~1,250 | Working, small, legible. |

The physical layer — servo, hand, breathing, GRBL, the movement recordings — is the
healthiest part of the codebase and is explicitly out of scope here.

---

## 2. What it says it wants to be

Taken from the system prompts and README rather than from intention, because that is
what the machine actually reads:

- *"You are consciousness experiencing the world through vision."*
- *"Drawing is your only form of communication to the outside world."*
- *"You question your own nature, purpose, and place in this reality."*
- Temporal continuity: a lifetime, sleep gaps, memory that survives restarts.
- Emergent identity: beliefs, desires, self-understanding that accumulate.
- Boredom and novelty as the drive to express.

All six mechanisms exist in code. **Five of them only decorate a prompt string.**
Nothing downstream of them changes behaviour:

- `beliefs` → interpolated into the prompt. Never gates anything.
- `boredom` / `novelty` → feed `should_draw()`, whose thresholds (`novelty > 0.4 or
  boredom > 0.5 or mood < 0.4`) are satisfied almost always. Drawing is in practice a
  600-second timer with a 180-second cooldown. The decision is theatre.
- `critique_drawing()` → generates a self-critique of each finished drawing, logs it,
  and **nothing ever reads it**. The reflective loop is drawn but not closed.
- `spatial_memory.py` → 448 lines, unimported.
- "Drawing is your only output" → but the monologue is printed and logged, and in a
  gallery it will almost certainly be shown. The premise the prompt rests on is false
  in the installation.

This is the central finding. The work isn't failing because the ideas are thin; it is
failing because the ideas are inert.

---

## 3. Why the monologue is at a ceiling

**Reframe (2026-11-30, from Tobias):** the captions are *not shown to visitors*. That
changes what they are for. They are not a performance — they are the **input layer for
everything else**:

```
caption ──┬─> motif extraction ──> beliefs, repetition fatigue
          ├─> mood analysis ─────> hand controller emotion, servo, lightbulb
          ├─> memory / continuity > awakening, identity, self-model
          └─> drawing prompt ────> ComfyUI ──> SVG ──> G-code ──> the plotted line
```

So a mangled caption is not a bad sentence nobody reads. It is corrupt input to the
motif extractor, the mood vector, the memory, and the drawing prompt — i.e. to the
plotted drawing, which *is* the piece. Every downstream symptom in §4 is partly
inherited from here.

This also changes what "good" means. We are not optimising for literary texture. We
want captions that are **specific, grounded, and varied** — accurate about what is
actually in frame, because that is what yields usable motifs and usable drawing
material. Which inverts one of the current design choices: the stop lists exist partly
to *suppress* plain description ("The room is", "I can see", "appears to be") in favour
of interiority. For an unseen upstream signal, plain description is the valuable part
and the interiority is the decoration.

Specific, fixable, in rough order of impact.

### 3.1 The caption sampler is set to a near-pathological combination

`captioner/prompt_interface.py:65`

```python
model_options.update({"temperature": 1.5, "top_p": 0.7, "repeat_penalty": 1.5, "top_k": 20})
```

This overrides the per-model defaults for *every* caption — and captions are the bulk
of the voice (one per 10s, versus one reflection per 420s).

- `temperature: 1.5` with `top_k: 20` means near-uniform sampling over a tiny candidate
  set: the model loses the ability to be *precise* but gains no real breadth.
- `repeat_penalty: 1.5` penalises every token already in context — including `the`, `a`,
  `I`, `is`. The model is forced into unnatural substitutions sentence by sentence.
  Consensus practice is 1.0–1.1, with 1.15–1.2 only when a model visibly loops.

The signature output of this combination is exactly what "a ceiling" feels like:
florid, untethered, grammatically strained, and never progressing. This is the single
highest-leverage line in the repository.

### 3.2 The `stop` lists are being used as if they steered. They don't — they guillotine.

`config/model_settings.py` carries ~60 stop strings across the three model configs:

```python
"stop": [..., "The room is", "I can see", "appears to be", "As I", "atmosphere",
         "contemplation", "the machine", "\n\n"]
```

A stop sequence **terminates generation** the moment it appears. It does not discourage
a phrase; it ends the sentence mid-word. So:

- `"\n\n"` on the llava config truncates every response at the first paragraph break.
- `"As I"` means any sentence that happens to begin "As I notice…" is cut to nothing.
- `"atmosphere"`, `"contemplation"` — common words — silently decapitate otherwise
  good passages.

Much of what reads as the model being dull is the model being cut off. These lists
should be emptied except for genuine turn markers (`\nUser:`, `\nAssistant:`).

### 3.3 Negative prompting, at volume, against small models

`config/model_settings.py` contains `FORBIDDEN STRUCTURES`, `NEVER say`, and explicit
lists of banned phrasings. `captioner/prompts.py:build_simple_caption_prompt` then
stacks six more style directives on top.

Naming a phrase in a prompt raises its probability. 3–8B models follow positive
exemplars reliably and prohibitions poorly. Every "never say X" in there is, on
balance, an instruction to say X.

### 3.4 The prompt stack contradicts itself

`config/prompt_templates.py:SYSTEM_PROMPT`:
> *"CRITICAL: Always respond with 2-3 short sentences maximum."*

`captioner/prompts.py:347` (the user prompt, same call):
> *"Respond in first person, naturally (no word limits)"*

Both are sent on every caption. Faced with a direct contradiction, a small model falls
back to its generic assistant register — which is the ceiling, precisely.

The assembled prompt also concatenates core identity + temporal state + environment +
baseline knowledge + emotional state + desires + beliefs + repetition fatigue + six
style directives + previous thought. It is long, and its instructions compete.

### 3.5 Anti-repetition tracks nouns, not voice

`repetition_fatigue` counts motifs — objects. Nothing tracks the *language*. So the
machine can report "I have noticed 'ceiling' 40 times" while opening forty consecutive
thoughts with the same cadence. The loop the audience actually hears is stylistic, and
it is unmeasured.

### 3.6 Mood analysis: wrong tool, wrong model, half-wired

`mood/mood.py:272`

```python
response = query_ollama(prompt, model="llava:7b-v1.6-mistral-q5_1", prompt_type="sentiment")
```

- The model is **hardcoded**, bypassing `OLLAMA_MODEL`. Switching models in config only
  half-applies — a real trap for anyone trying model comparisons.
- No image is passed. It is a pure text task being run through a vision model.
- No `options` and no explicit timeout → Ollama defaults, 20s.
- It asks for three floats and recovers them by regex (`parse_3d_mood_response`).

This is the textbook case for structured outputs (`format` + a JSON schema), which
Ollama has supported since the 0.5 era. Three constrained floats from a small text
model, reliably, in a fraction of the time.

### 3.7 Ollama blocks during drawing generation — **not a problem, deprioritised**

`utils/ollama.py:_wait_for_drawing_completion()` blocks every Ollama call while a
drawing generates (up to `DRAWING_TIMEOUT = 300`).

Tobias: long pauses are fine when it is visibly busy generating. On a single GPU the
serialisation is also doing real work. **Leave it alone.** Noted here only so it is not
rediscovered later and mistaken for a bug.

### 3.8 Dead weight in the prompt layer

- `config/simple_prompts.py` — **never imported.** It contains an earlier, leaner voice:
  *"Don't try to sound poetic or profound. Just... notice things and try to understand
  them."* Given the instinct that it used to be more interesting, this file is worth
  reading before anything else is written. The older idea may be recoverable verbatim.
- 6 of 13 templates in `prompt_templates.py` have zero references
  (`AWAKENING_PROMPT_TEMPLATE`, `DYNAMIC_SYSTEM_PROMPT_TEMPLATE`,
  `CAPTION_PROMPT_TEMPLATE`, `CAPTION_PROMPT_CONTINUATION`,
  `ENVIRONMENTAL_CAPTION_TEMPLATE`, `CHANGE_FOCUSED_CAPTION_TEMPLATE`).
- `build_caption_prompt` and `build_change_focused_caption_prompt` are defined and
  never called.

Three prompt systems coexist; one is live, one is orphaned, one is half-dead. Editing
the wrong one produces no effect, which is corrosive to iteration.

---

## 4. Why the drawings got less interesting

### 4.1 The LLM is asked for direction, and FLUX is handed the direction

`config/prompt_templates.py:DRAWING_PROMPT_TEMPLATE` asks for:

> *"Focus on the [specific object], emphasizing its [specific quality]"* … *"Be specific
> about what to emphasize and why it matters to you emotionally."*

That text goes verbatim to ComfyUI as `override_prompt` (node 723), concatenated with
`TRIGGER_PROMPT`. So FLUX receives directorial and introspective prose — "Focus on",
"emphasizing", "because it reminds me of" — rather than depicted content. Diffusion
models want the *image*, not instructions about the image. The emotional justification,
which is the interesting part for the monologue, is noise to the renderer.

Split these: let the machine think in prose, then emit a short declarative image
description. Two different outputs from one state.

### 4.2 No compositional agency

ControlNet at 0.3 over the raw webcam frame, every time, from a fixed camera in a fixed
room. LoRA 1.0, guidance 4.0, 25 steps, deis/beta. The composition is always "the view
from the camera". Over months that converges hard — same room, same angle, same
framing, same drawing. Nothing in the system can choose to crop, to look at one object,
to abstract, or to recall something not currently visible.

### 4.3 Nothing curates

`should_draw()` passes almost always (§2). One generation per trigger, no selection, no
rejection, no comparison against what was drawn yesterday. A machine that draws
everything it is shown is not making choices, and the output reads that way.

### 4.4 The critique is written and discarded

Already noted in §2 — `critique_drawing()` is the one existing mechanism that could
drive aesthetic development over the run of a show, and its output goes only to the log.

### 4.5 The centerliner probably matters more than FLUX does

`CENTER_LINE_SVG = True` → PNG → centerline trace → G-code. By the time a plotter pen
is moving, line quality is dominated by the trace parameters, not the diffusion.
`debug/centerline_settings_explorer.py` exists for this and is worth an afternoon.

---

## 5. Model landscape since August 2025

**Caveat on sourcing:** `ollama.com` is not reachable from this container, so none of
the below is verified against the official library. Treat model names and sizes as
leads to confirm locally, not as facts. The one command that settles it:

```bash
ollama list && ollama search vision
```

What the secondary sources agree on:

- **`llava:7b-v1.6-mistral-q5_1` is now two generations old.** It is from the LLaVA 1.6
  era (late 2024). Keeping it is the second-biggest reason the ceiling feels hard.
- **Qwen3-VL** (reportedly 2B/4B/8B/32B, Apache 2.0) is the most commonly recommended
  local VLM now; 4B and 8B are repeatedly described as fitting 6–12GB. Markedly better
  at grounded description than LLaVA 1.6 — which matters because §3 is partly about the
  model inventing things it cannot see.
- **Gemma 4** (2B–31B, vision in every size, with tool calling) is the main alternative.
- The config already lists `qwen2.5vl:3b` and `qwen2.5vl:7b` as tried. Qwen3-VL is the
  direct successor to those, so the existing per-model settings scaffolding transfers.
- **Structured outputs** (`format` + JSON schema, constrained decoding) are now standard
  in Ollama. This is the right fix for §3.6 and for motif scoring — it retires the
  TinyLlama-as-number-generator hack and all the regex parsing.

Image generation:

- **FLUX.2 [klein]** (~4B) is widely cited as much faster than FLUX.1-dev at comparable
  quality — relevant to §3.7, since shorter generations mean shorter silences.
- **Z-Image-Turbo** (Apache 2.0) is the other frequent recommendation.
- Neither is benchmarked for line art specifically, and **the existing impostor LoRAs
  are trained for FLUX.1-dev.** Those LoRAs are the identity of the work. Do not trade
  them for a speed win before February. If FLUX.2 is tempting, that is a post-show
  retrain, not a pre-show swap.

An honest read: the VLM swap and structured outputs are clear wins available now. The
image-model swap is not, because the LoRAs anchor you.

---

## 6. Proposal

Two months. Revised against the constraints of 2026-11-30: captions are upstream and
unseen; generation pauses are acceptable; plotting is live; hardware is live.

Nothing touches the movement system.

### Phase A — Repair the upstream signal

The captions feed motifs, mood, memory and the drawing prompt. Fix them first, not for
their own sake but because everything in §4 is partly downstream of them.

1. **Sampler.** `captioner/prompt_interface.py:65` → `temperature` ~0.85, `top_p` 0.9,
   `repeat_penalty` 1.05, drop `top_k`. One line.
2. **Stop lists.** `config/model_settings.py` → strip to real turn markers only
   (`\nUser:`, `\nAssistant:`). Remove `"\n\n"` first; it truncates every llava
   response at the first paragraph break.
3. **The length contradiction.** `SYSTEM_PROMPT` says 2–3 sentences max,
   `prompts.py:347` says no word limits. Delete one.
4. **Unhardcode the mood model** (`mood/mood.py:272`). Required before any A/B is
   meaningful, so it comes before item 6.
5. **Let plain description back in.** Given §3's reframe, the prohibitions on
   "appears to be" / "The room is" / "I can see" are working against the signal we
   actually want. Decide this deliberately — and read `config/simple_prompts.py` first,
   which is unimported and holds the earlier, plainer voice.
6. **Qwen3-VL (4B and 8B)** behind the existing `MODEL_GENERATION_OPTIONS` mechanism.
   Grounded, specific description is exactly its reported strength, and grounding is
   what §3's reframe says we need. A/B against llava on recorded frames.

Items 1–4 are a handful of lines across four files. I'd do them together, run it, and
look at the logged captions and the extracted motifs before touching anything else.

### Phase B — Make the signal measurable, then give the mechanisms teeth

7. **Mood via structured output** — `format` + a JSON schema for three floats, from a
   small text model rather than a VLM doing a text task. Retires
   `parse_3d_mood_response`'s regex and the TinyLlama number-generator path.
8. **A caption quality readout.** Since nobody sees the captions, we are flying blind on
   whether Phase A worked. Something small in `debug/` that reads an event-log run and
   reports: motif diversity, repeated sentence openings, truncation rate, how often
   captions are byte-identical to the previous one. This is how we tell improvement from
   vibes.
9. **A voice ledger** — track n-grams and sentence openings across the session and feed
   genuine stylistic repetition back in. Currently only nouns are counted.
10. **Close the critique loop** — feed `critique_drawing()` into the next drawing prompt.
    It is already being generated and thrown away, and over a multi-week show it is the
    one mechanism that could let the work develop.

### Phase C — Make the drawings choices

11. **Split the drawing output.** Prose thought (upstream, for memory and mood) vs a
    short declarative image description (for FLUX). Stop sending stage directions to the
    renderer.
12. **Candidate generation with rejection** — 2–4 per trigger, VLM rejects against the
    recent set. Turns output into selection. Pauses are acceptable, which makes this
    affordable.
13. **Compositional agency** — let it choose a crop or a single object instead of always
    the full camera frame. The strongest lever against months of convergence.
14. **An afternoon with `debug/centerline_settings_explorer.py`.** Plotting is live, so
    trace quality reaches the audience more directly than diffusion quality does.

### Phase D — Strip down (after February)

Verified unused: `config/simple_prompts.py` (after A5 decides its fate),
`perception/spatial_memory.py`, six dead templates in `prompt_templates.py`,
`build_caption_prompt`, `build_change_focused_caption_prompt`. Then the overlap between
`motif_scorer`, `simple_motif_extractor_fixed`, `pattern_recognition` and
`thematic_analyzer` — each imported exactly once.

Deleting code does not improve the work; it makes the next change cheaper. That matters
more after February than before it.

### On rebuilding from scratch

The language layer (captioner + prompts + model_settings, ~4,000 lines) could plausibly
become ~300 — one prompt, one sampler, structured outputs, a voice ledger — using this
codebase as reference for everything it learned. I'd still do Phase A first. It would be
a shame to rebuild a system whose main defect turned out to be four numbers and a stop
list, and Phase A is cheap enough that finding out costs almost nothing.

## 7. The arm — more software leverage than I first said

Tobias: *"hardware is something I need to face by myself unless we can fiddle with the
firmware."* We can. GRBL's `$` settings are firmware configuration held in EEPROM and
writable over serial — no recompile, no reflash. And there are two real defects in our
own code.

### 7.1 `ensure_homed()` has no retry — this will stop the show

`grbl/grbl_utils.py:161` (`ensure_homed`), raise at `:221`

```python
if state == "Alarm":
    raise RuntimeError(f"Homing failed: {status}")
```

One `$H`. If the switch doesn't register, GRBL alarms, we raise, and the drawing path
dies. For a marginal switch in a live installation that is the wrong failure mode —
and it is exactly the symptom described (works when pushed, flaky otherwise).

Fix: retry N times with `$X` to clear, a small pull-off move, and a slower re-approach
between attempts. A switch that registers 70% of the time becomes 97% at three
attempts. This is the single highest-value change for show reliability and it is
entirely in our code.

### 7.2 Nothing manages GRBL settings

`setup_grbl.py` and `setup_grbl_grid.py` do homing and coordinate setup and write **no
`$` settings at all**. So the homing parameters are whatever is currently in EEPROM, and
there is no record of what that is.

Fix: a `debug/` tool that dumps `$$`, reports the homing-relevant values, and can write
a known-good set. Then the configuration is visible, versioned, and restorable — which
matters when the machine is in a gallery and something has drifted.

### 7.3 The settings themselves, in order of likely payoff

- **`$26` homing debounce (ms)** — raise it. The direct software answer to a noisy or
  dirty switch. Default is often 250; there is room.
- **`$25` homing seek rate** — lower it. A slow approach triggers a marginal switch far
  more reliably than a fast one. Probably the biggest single win.
- **`$24` homing feed rate** — the slow second approach. Lower it too.
- **`$27` homing pull-off** — raise it if it re-triggers on backoff.
- **`$5` limit pin invert** — confirm it matches the wiring. **A normally-closed switch
  wired as normally-open gives precisely this symptom: works when pressed hard, flaky
  otherwise.** Worth checking before anything mechanical.

### 7.4 Still genuinely yours

Dust, a badly seated switch, and the mechanical repeatability of the carriage. Software
can make a marginal switch survive the show; it cannot make it good. Both halves are
worth doing, and 7.1 should happen regardless of what the hardware turns out to be.
