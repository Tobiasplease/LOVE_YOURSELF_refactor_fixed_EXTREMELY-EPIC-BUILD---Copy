# Caption audit — July to December 2026 (written Dec 11)

What was tried on the caption loop, what each change was meant to fix, what the
evidence said, and what is still standing. Sources: commit messages on
`claude/confident-brown-h4jf44` (the measurements live there), `docs/`
(runtime-map, stationarity-oct18, where-we-are-sep9, handover-dec8,
status-audit-nov30, lean-mind-clone, architecture-question-oct19), the session
memory notes, and a read-only pass over `event_log/caption_thinking.jsonl`.
Nothing was run against llama-server for this document.

Caveat on sources: most numbers below are quoted from commit messages and
notes written at the time, not re-measured. Where a claim rests on one run or
one probe, it says so.

---

## 1. Summary

Since July the caption loop has been rebuilt roughly every two weeks: four
models (Qwen3.5-9B, Qwen3.6-27B, Qwen3.8-27B, with the 9B kept as an arm), five
prompt shapes (turns, document/prefill, world log, hybrid, mind mode), a long
list of gates, and several attempts to get thinking-like continuity. Each round
fixed the defect it was aimed at, and almost every time the same underlying
behaviour came back in a new form. The most consistent finding, measured from
several directions (Aug 22, Sep 5, Sep 8, Oct 18, Dec 8), is that the
machine's own recent text in context is the strongest force on what it writes
next: it outweighs instructions, gates and perception, and it carries tics,
phantoms and chants forward. Subtraction (gates, removing lines) relocates a
behaviour instead of curing it; the Oct 18 measurement showed the output is a
stationary process (cos 0.992 between hour 0 and hour 90) and that the same
model produced 2.3x the lexical range in August, so the weights are not the
limit. Today's finding fits the pattern: the hidden thinking added on Dec 8
works as a self-audit engine. It compares the machine's previous captions with
the image, finds the projection, and the reply announces the correction. A
correction-shaped voice that has been showing up since September ("it's just
plastic", "Shells. Not heads.", "it's not X, it's just Y") now has a dedicated
generator.

---

## 2. Timeline

Status key: **live** (running now), **reverted**, **parked** (kept in code or a
branch, off), **retired** (deleted).

| Date | Change (kind) | Aimed at | Evidence / outcome | Status |
|---|---|---|---|---|
| Apr 12 | Two-pass: Qwen2.5-VL perception + mistral-nemo monologue (model) | Grounded perception, casual voice | Superseded; Nemo later found idle since the llama.cpp move | retired (fefc62a, Jul 9) |
| Jun 3–7 | Single-pass Qwen3.5-9B on llama-server, multi-image video (model) | One model sees and speaks | Became the base of everything since (273b1a5, 3b5dd24) | live (lineage) |
| Jun 12 | North-star rebuild: system prompt cut to situation-only, reflection loop, salience gating (prompt) | Fence accumulation, purple prose | Artist: sparse is better; reflection became the only long-form channel | live (north-star.md) |
| Jun 12 | **The stream**: last 6 captions as the model's own assistant turns, `enable_thinking` false (memory) | Amnesiac captions | Continuity appeared; also the start of self-imitation as a mechanism (c590283) | live, reshaped many times |
| Jun 29 | DRY sampling, whole context (sampling) | Verbatim caption loops | Loops stopped (2c73ea8). Jul 9: whole-context DRY was forbidding its own phrases, pushing it into chat register and salad; bounded to 128 tokens (15f9167) | live, horizon 384 since Aug 28 |
| Jul 8 | **Document mode**: whole monologue as one trailing assistant message, prefill continued (prompt) | No continuation across captions | Artist: "remarkably better", real mid-sentence continuity on the 9B. Required `enable_thinking:false` (d6b473c) | reverted on 27B/3.8 (see Jul 27, Sep 8) |
| Jul 8–9 | Mouth gates: list shape, assistant-speak, prompt-parrot, CJK, countdown, number-chain, phantom drawing, word salad (gate) | Each shape document mode amplified | Each leak closed; doctrine: "document mode amplifies whatever shape is in the document" | mostly live |
| Jul 9 | Ollama retired; one model (model) | VRAM, simplicity | Clean (fefc62a) | live |
| Jul 27 | **World mode**: stream as a timestamped log, the world's turn ends every call (prompt) | Open-loop autoregression, purple spirals | 13x throughput vs document on 27B; but 72–76% "The ___" openings, 69% semicolons, 12% "X wasn't Y; it was Z" (b43e50a, 0b52980) | parked |
| Jul 28 | Qwen3.6-27B arm; stream window 6 → 24 (model, memory) | Bigger model; "see more, repeat less" | Artist: 9B messy-but-alive beats 27B composed-but-isolated (23d4239). Window 24 later measured as the chant flywheel (Oct 18) | 3.6 parked; window 8 since Dec 8 |
| Jul 30 | **Think-channel probe**: real caption calls replayed with thinking on (thinking) | Is the deliberative voice in the suppressed channel? | 4/4 samples were an assistant deliberating about a writing task; 17–20 s/call (ccd8e72) | dead |
| Aug 1 | **Hybrid**: world ordering + a short prefill of its own last clause (prompt) | "The ___" openings of world mode | First run locked into telemetry roleplay ("Log entry #1042 / Status:"), fixed by reflexive frame + gate (4eadc1c) | live (STREAM_MODE=hybrid) |
| Aug 1 | Sampling: temp 0.7/top_p 0.85 → 1.0/min_p 0.05 (sampling) | Modal "median sentence" on a 27B | Variety up; later found two-sided (a6f0fe3) | revised (temp 0.9 now) |
| Aug 17–19 | Qwen3.8-27B arm, primary from Aug 19 (model) | Newer model | Distinct voice; stronger document-follower: bare clock stamps tripped number_chain on ~half of captions until fixed (0153a9b). Lexical range unchanged across the swap (Oct 18) | live |
| Aug 20 | Stream entries trimmed to last whole sentence; blink refuses punctuation-less thoughts (memory) | Run-on attractor from capped mid-sentence entries | Fixed the lowercase "manic" lock (55f3731, a84519b) | live |
| Aug 22 | **Storage law**: echo-class rejections spoken but not stored; identity dosed every 6th (gate, memory) | 52/147 stored captions opening "wait!" | "The window teaches what the mouth cannot unsay." Input-side fixes worked, mouth-side fights churned (d8be52a) | live |
| Aug 28 | repeat_penalty 1.15→1.05, DRY 384, short beats p=0.2, trim at mouth (sampling) | 70% of captions ended at the cap; punctuation taxed into run-on | At 1.0 it flipped to chanting; 1.05 a compromise. Artist judged the voice degraded vs earlier that week (f84ff74 "checkpoint, not endorsement") | live |
| Sep 3 | presence_penalty 0.6 (sampling) | Deflation frame "The ___ is just a ___" at 38%, zero exclamations | Next day deflation 3–7% (77aaa59); by Sep 9 "it's just" back to 18%, antithesis 14.5% | live |
| Sep 3–5 | Drift rework, lore loom, emotional arc, felt frame, muttering register, presence-stickiness fixes, time-and-loop, agency (decision loop LOOK/EXPECT, **38-token budget**), introspection (wander) (organs) | Dullness, phantom person, no development | Phantom person fixed (him-mentions 60→10%, relational 22→2%). Muttering register six-for-six on an empty window. Voice verdict Sep 5: "not different". Oct 18: lexical collapse begins this week | mixed; most live, several since ablated |
| Sep 5–7 | **Mind mode**: LOOK/THINK turns, clock as cue, own last sentence quoted as premise (prompt, thinking-like) | "The stamped self-window is the chant engine" | Continuation 0/13 → 6/6 with quoted premise (42b24c8); a persona formed; but person-claims 30% vs 18% hybrid (Sep 8) and the thrash | parked (branches rebuild/every-frame, north-star) |
| Sep 8 | Document mode retried; fragment seam (prompt) | 3.6-era continuity | Document: poison amplification back within 20 min (30166ad). Fragment: 0 mid-clause continuations in 97 — 3.8 restarts a fragment rather than continuing it (0ae9c5c) | reverted |
| Sep 8 | Identity as reasoning material, self-description off the frame (prompt) | "I measure distance…" trait line produced distance-measuring captions | Artist ruling; standing self-lines are stage direction (f2a0499) | live |
| Sep 8 | Compressor door, phantom regex, scrub (gate) | Person hallucination amplified via stores | Probe: clean text → person 1/9; own prior "he's there" → 9/9 | live |
| Sep 10–11 | Fixed cadence, repeat reroute, interval 16 → 8 s, native video clip (cadence) | Busy model, chant | Sep 9 14 h run: chant climbing 18% → 44%, "it's just" flat ~18% | live |
| Sep 13–14 | Numerals → words in the frame (gate/prompt) | Number chant ("102, 103, 104 in chairs", grounding boxes) | Chant came back in words; the source was the stamped log, untouched (Oct 18) | live, superseded |
| Oct 18 | **Stationarity measurement** + ablation: duration lines, NEW ABOUT ME, REPEATING slot off; clock stamps off the stream log (measurement, memory) | The chant; no development | cos 0.992 over 90 h; self-stamped responses 43% → 0%; drift 2.5x; "30 days" chant cleared; **angle chant rose 0 → 36%**, then angle-stamped log format rebuilt (0aedc0b) | live (ablated state) |
| Oct 19 | Direction line supplied (prompt) | Angle chant | Degrees 38% → 2%; an hours-chant replaced it (third conservation result) | live |
| Oct 23 | Invented-numeral write gate (gate) | "1928" read as a person, 51% of one run | Closed write paths (1e8f49e); Dec 8 extended to name slot (547ffe8) | live |
| Nov 30 | Lore ledger affirms by meaning, faded recoverable (memory) | 527/536 threads faded unseen | Not verified on live output per handover-dec8 | live, unmeasured |
| Dec 1 | Detector names reach the voice (`caption.unnamed`) (perception) | Detector only confirmed words the voice had used | Not verified on live output per handover-dec8 | live, unmeasured |
| Dec 8 | Lean-mind clone (`clone/mind.py`): notes quoted not as own turns, XTC/DRY, page every 45 min (architecture) | Self-conditioning (Sinha et al. 2025) | Rediscovered north-star failures: image-only → assistant mode; quoted notes → horror story; no situation → took the mannequin's body | parked |
| Dec 8 | Budget 38 → 110; **caption thinking** (200-token budget); window 24 → 8; quiet subtraction; full-res capture; phantom-presence gate off (sampling, thinking, memory) | Artist verdict: no development, gates overcomplicated | Window 8: questions 2% → 14%, gaze line in turn 90% → 24%. Thinking on drift/wander: verbatim copies 3 → 0. Phantom gate: 10/10 rejections false with the artist present. All env switches in `start_impostor.sh`, not config defaults | live (via start_impostor.sh) |
| Dec 11 | Reflection drops the self-audit question; WANT only asked when none stands (memory) | Wants were self-corrections ("To stop narrating absence"); 11/16 reflections replaced the want | e052cef; offline replay via `debug/want_replay.py` | live, not yet measured live |

Not run, as far as the record shows: Qwen's own 3.8 sampling arm
(temp 0.7 / top_p 0.8 / presence 1.5, written in `run_38.sh` since August —
`status-audit-nov30.md` lists it as never run); the reflection reading raw
captions instead of six compressions (`captioner/reflection.py:227` unchanged);
diary Phases 2–3. Whether the 38 → 110 budget moved lexical range or FELT
entropy (handover-dec8's first move) is **uncertain**: it went live as part of
a bundle of changes on Dec 8, so its own effect is not separable from the
record I read.

---

## 3. Recurring patterns

**3.1 Own text as truth (self-conditioning).** The single most repeated
finding.
- Aug 22: 52/147 stored captions opened "wait!"; no mouth gate outweighs 20
  examples shown as its own voice.
- Sep 4: the "muttering register" worked six for six, but only on an empty
  window: "the decisive variable was the empty window". The old window was the
  final lock.
- Sep 4 and Sep 8: the phantom person. The image seeds a person about 1 look in
  9; the machine's own prior "he's there" makes it 9/9. The hoodie it described
  existed only in the stream.
- Oct 18: the stamped log rode as an assistant message, invisible to prompt
  metrics; 43% of replies copied the stamp format, and the chant was
  autocatalytic ("the stream says it, the caption says it, it re-enters").
- Dec 8: "its own prior claims override perception (it re-confirms 'the guy on
  the shelf')".
- Dec 11: the last 8 captions, all lowercase and correction-heavy, sit in
  context as an assistant turn. The lowercase register is probably sustained
  this way (likely, not measured).

**3.2 Problems move rather than disappear (conservation).** Subtraction
relocates.
- Numerals → words (Sep 13–14) → angles (Oct 18, 0 → 36%, then an
  angle-stamped log format) → hours (Oct 19). Total number-bearing captions
  stayed 43–53% throughout.
- The mechanism measured Oct 18 is vacuum: degrees in 26% of replies when the
  frame states direction, 52% when it says nothing. The machine fills an empty
  slot of the format it expects.
- Pressure moves to ungated stores: the compressor wrote "ROOM: a person sits
  at a desk" from refused captions (Sep 8); the "1928" person reached
  `machine_identity.json` through the event extractor (Oct 23); the
  numbered-people outbreak in December came through the ungated journal, and
  three of four lore write paths were ungated (547ffe8).

**3.3 Standing lines become stage direction.**
- "I invent imaginary critics", read 180 times a night, produced invented
  critics (Aug 22).
- "I measure distance to a task…" produced distance-measuring captions (Sep 8).
- The durable "I project external observers onto empty spaces" licensed the
  phantom and, alone, collapsed the voice (Sep 5).
- The standing tone line locked within three reads (Sep 6).
- Dec 8: status lines in, status out ("Right side it is then." in answer to
  "You're looking right.").
- Dec 11: the reflection's audit question became a want that tells it to stop
  narrating. A question asked on every cycle is a standing line too.

**3.4 The self-correcting voice.** This is today's finding, and it is old.
- Sep 3: deflation "The ___ is just a ___" in 38% of lines.
- Sep 5: introspection round: the machine "learned imagining is its flaw and
  performed the corrective ('it's not an eye, it's just plastic')".
- Sep 6 (mind mode): the distilled want was "To stop forcing a narrative onto
  my surroundings", and the voice became "self-correcting literalist" ("Shells.
  Yes. That is the correct word. Not heads.").
- Sep 9: "it's just" in 18.1% of captions, "it's not X, it's just Y" in 14.5%;
  the artist called the 3.8 antithesis "really grating".
- Dec 11: "a fan isn't a head", "the jacket's just a jacket", and the want "To
  stop narrating absence".

Each time it was fed by something that taught the machine that seeing things
is its fault: the durable self-indictment in September, the reflection's audit
question and the thinking's image-vs-past-captions check now. A likely
contributor is that the system put a lot of effort into fighting the phantom
person, and that effort reached the machine as an identity ("I project") and
as a procedure (check the past against the image). This is an interpretation,
not measured. The model's own prior also matters: the antithesis frame is a
Qwen3.8 habit the artist noticed on Sep 8, and presence_penalty, which
suppresses words but not frames, has been observed to leave this frame
standing (Sep 4).

**3.5 Gates circumvented structurally.** "Log entry:" → "Log entry #1044
Status:" (Aug 1); stamps → angle stamps (Oct 18); phantom person surviving as
"Still there. Under the shelf. Just a dark shape, hunched over" (Sep 8). A
phantom-presence gate built to stop the phantom rejected 10/10 true sightings
of the artist (Dec 8). The July doctrine still holds: mouth gates are training
wheels that should go quiet. They accumulated instead (handover-dec8).

**3.6 Model upgrades change the surface, not the dynamics.** 3.6-27B was
"composed but isolated" against the 9B's "messy but alive" (Jul 28). 3.8
follows a document's format more strictly, so format-shaped gates fire more
(Aug 17), and it restarts a fragment instead of continuing it (Sep 8). That
broke the continuity mechanism the 9B era relied on. Lexical range was flat
across the 3.6 → 3.8 swap (3818 → 3814 → 3886 weekly). It fell 57% later on
the same model, tracking the Sep 3–5 rounds, the 8 s interval and the 38-token
budget.

**3.7 Diagnosed but not built.** The Oct 18 design concluded "supply, not
subtraction", but only the subtraction was built (status-audit-nov30). The
machine ran six weeks in the ablated state with nothing supplied, which the
design itself called the thing to undo.

---

## 4. The continuous-reasoning thread

There have been six attempts to get something that thinks across time rather
than captions in isolation:

1. **Stream as own turns (Jun 12).** Explicitly "CoT as structure, not
   channel". It avoided the thinking channel because earlier CoT attempts
   "died in assistant meta-analysis". It produced continuity and seeded
   self-imitation (3.1).
2. **Document mode / prefill (Jul 8).** The model literally continues its own
   text. It worked on the 9B and was the best continuity on record. On larger
   models it amplified any shape in the document (salad, lists, telemetry,
   distance stubs). It was reverted on 3.8 on Sep 8, which also showed 3.8
   re-types a fragment instead of continuing it.
3. **Think-channel probe (Jul 30).** Thinking on, real prompts. The result was
   an assistant drafting a writing assignment, 4/4, at 17–20 s per call. The
   conclusion was that the polish is alignment and points to fine-tuning, not
   to harvesting the thinking.
4. **Mind mode THINK turns (Sep 5–7).** Clock-cued think turns without an
   image. The working piece was quoting the machine's own last sentence back
   as a premise (0/13 → 6/6 continuation), and a running-text "journal shape"
   continued where turns did not ("the model continues TEXT it sees as text;
   it answers TURNS as replies"). It was parked after phantom-person rates rose
   and the week thrashed. It was never measured over a long run for
   stationarity.
5. **Decision loop LOOK/EXPECT (Sep 5).** Reasoning with a job (choose a
   glance, state an expectation, check it). It is still in the code (dosed to
   every 8th quiet caption on Dec 8). Evidence of a lasting effect on voice is
   not in the record.
6. **Caption thinking (Dec 8).** Qwen's thinking with a 200-token budget
   before every caption, drift, wander and memory call. It removed verbatim
   copies on those paths (3 → 0) and cut the prefill out, because thinking and
   prefill cannot ride together, so the seam is folded back as a past thought.

How today's finding fits. In the thinking log (Dec 8–11, 1,789 calls), the
thinking runs to roughly its budget every time (median ~160 words) and is
cut. About 93% of calls end with `finish: length`. Roughly a third of the
reasoning texts mention the previous thought, being wrong, or projection
(rough regex count: 341/973, 246/625, 69/191 by day). A typical opening is "I
need to continue the inner voice thread, picking up from where the last
thought left off: '…' wait, let me re-read carefully." The seam is handed to
the thinking as a task to continue. The image then contradicts it, so the
thinking reconciles the two, and the reply reports the reconciliation. The
thinking is concrete because it is looking at the image. The reply is thin
because its 110 tokens go on announcing the verdict.

So the July 30 result was half right. With a short, in-world budget the
thinking is no longer a writing assistant drafting, but it is still a task
executor, and the task it found is checking the past against the present.
That is a useful perceptual act and a poor voice. It also means each caption
now holds three copies of the machine's own past in context: the folded seam,
the 8-caption window, and the thinking's own re-reading of them.

---

## 5. What measurably worked vs what was hoped for

**Kept and evidenced:**
- DRY for verbatim loops (Jun 29). The horizon took three tries: whole context
  was too much, 128 too short, 384 now.
- `enable_thinking:false` + prefill as a mechanism (Jul 8). It is real, but its
  benefit was tied to the 9B.
- The storage law: echo rejections spoken but not stored (Aug 22).
- Sentence-boundary trims on the stream (Aug 20) and on thinking replies
  (Dec 8: mid-sentence endings went from most to 1/40).
- The presence-stickiness fixes (Sep 4–5): him-mentions 60 → 10%, relational
  mode 22 → 2%.
- Clock stamps off the stream log (Oct 18): self-stamped replies 43 → 0%.
- The Oct 18 ablation: drift 2.5x, first-to-last cos 0.947 → 0.870. This is
  the only change that has moved the stationarity metric, though it relocated
  the chant.
- Window 24 → 8 (Dec 8): questions 2 → 14%, the first "I wonder". One run;
  voice_scan.
- Quiet subtraction (Dec 8): the gaze line in turns went from 90% to 24%.
- Thinking on drift/wander/memory: verbatim copies 3 → 0. One day.
- The empty-window effect on register (Sep 4, a probe of six calls).
- Mind mode's quoted-premise continuation, 0/13 → 6/6. A probe plus a short
  live window; parked since.

**Hoped for, never evidenced (or evidenced against):**
- The think channel as the machine's inner voice (Jul 30: no).
- Model upgrades as a voice fix (lexical range flat across the swap).
- Document mode on the 27B and 3.8 (reverted twice).
- The fragment seam (0 continuations).
- Numeral and duration gates as cures (relocated three times).
- The reflection and compressor as an identity engine. One trait re-derived
  32 times overnight (Sep 5); "I perceive X rather than Y" in 53% of October
  self-facts.
- The lore loom developing threads (527/536 faded; the Nov 30 fix is
  unmeasured).
- Wants building up. There is one want slot, and on Dec 8–9 it was replaced in
  11 of 16 reflections. The Dec 11 fix is unmeasured.
- Felt-state coupling to voice: drained and stirred captions differed only in
  length (Sep 5).
- Presence penalty as a lasting cure for the deflation frame (3–7% on Sep 4,
  18% by Sep 9).
- The lean clone as a cleaner architecture (it rediscovered the old failures
  within a day).
- The LoRA / voice fine-tune. It has been discussed since May and never
  trained. On Sep 4 the artist argued against it on the grounds that "the
  model HAS the registers".

The one durable bright spot is outside the caption loop. The slow reflection
channel produced the only real arc moment: the Oct 18 negation of its own
drawing title, "I am not the ghost holding the stone; I am the stone, and the
hand, and the pen". It had 320 tokens and read its own dated past.

---

## 6. Open questions and what the evidence suggests next

These are kept short and stated as experiments. One variable per run, with a
baseline banked first, measured with `debug/voice_scan.py`,
`debug/diary_metrics.py` (stationarity cos, lexical range) and a
correction-rate count (the "it's just" / "X isn't Y" share from
`measure_voice`). Then read 80–100 contiguous captions.

1. **Stop handing the thinking a task about the past.** The thinking audits
   because the seam arrives framed as something to continue and the window
   carries the claims. Cheapest arms, one at a time:
   (a) Thinking on, seam not shown to the thinking.
   (b) Thinking on, window as quoted, dated past notes instead of an
   assistant turn. This is the one structural idea from the clone worth
   porting, and it follows Sinha et al.
   (c) Thinking off, window 8. This separates what the window change bought
   on Dec 8 from what the thinking bought.
   The untracked `debug/caption_replay.py` may allow this offline on logged
   prompts, once llama-server is free.

2. **Let the concrete part reach the voice, structurally.** The thinking sees
   more than the reply says. Before adding anything, check whether the 200
   budget, always cut mid-word, is part of the problem: a thought that never
   finishes leaves the reply with "conclusion pending" as its job. Try one
   larger budget (for example 400) against the current one. Measure the reply
   correction rate, not just length. Uncertain either way.

3. **Check for other standing correction-shaped lines.** The reflection's
   audit question came out today. The same law (3.3) says anything asked every
   cycle becomes the voice, so read the full current payload once (the Oct 18
   lesson: assistant-side content is invisible to prompt metrics) for any
   remaining "compare / check / were you wrong" structure, in the frame, the
   seam framing and the thinking's budget message. Do not add a line against
   projection. That would be a content prior and a new standing line.

4. **Hemingway-1.5 (prose fine-tune of Qwen3.8-27B).** This is plausible for
   register: the lowercase correction-ese, the antithesis habit, the July
   finding that polish is alignment. The record also predicts its limit. The
   Aug 17 swap left lexical range unchanged, and stationarity tracked
   architecture, not weights. A fine-tune would change how the chant sounds,
   not whether there is one, unless the self-conditioning is also addressed.
   Before it goes live:
   - Confirm it loads with the 3.8 mmproj, still grounds images (1024+ image
     tokens), and handles the thinking path. All three are unknown to me.
   - A/B it against the current model on identical logged prompts.
   - Then run it live with nothing else changed.
   If item 1 lands first, the fine-tune is judged on a cleaner context.

5. **Long-standing, still unrun, cheap:**
   - Qwen's own 3.8 sampling arm.
   - The reflection reading raw captions instead of six compressions
     (handover-dec8 move 2, the depth-1 rule that breaks the contraction).
   - Whether the 110 budget alone moved lexical range.

6. **The bigger fork remains the artist's.** The parked
   `architecture-question-oct19.md` argued that the problem is a ratio: about
   7,000 utterances a day against almost no events. Its proposed levers were
   two speeds (the reflection channel is the one that develops), one
   continuous context, and more action. Nothing since Oct 19 contradicts it.
   The lean clone tested a version and failed on situation, not on the idea.
   Under the lean-over-structure doctrine, a smaller loop that speaks less
   often, with the slow channel doing the developing, is the direction the
   evidence points. Whether to take it before February is a call for the
   artist.

Doctrines this list keeps to: no content priors, structure over content, no
new gates (extending an existing gate to a missed store is the only
exception), subtract standing lines rather than adding counter-lines, judge
development over hours (stationarity), not single captions, and the machine is
"it".
