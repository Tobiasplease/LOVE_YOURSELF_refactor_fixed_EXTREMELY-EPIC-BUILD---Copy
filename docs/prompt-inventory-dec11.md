# Prompt inventory — Dec 11 2026 (what was actually sent)

Built from the logged `llm_api_call` events of today's four runs — `7cee4e8f` (16:59, 12 captions), `b2719979` (16:49, 18), `ada774d4` (15:54, 81), `947b72bc` (18:01, live, 156 at snapshot 19:12) — plus `event_log/last_caption.json`. All logged prompts were complete (logged length = full length). System and user text was split into sentences, quoted text / numbers / object names / durations normalised away, and the resulting templates counted per `prompt_type`. Percentages are **share of calls of that type**. Caption n = 266 at snapshot.

Config that shaped today's text (run metadata): `STREAM_MODE=hybrid`, `QUIET_SUBTRACTION=true`, `CAPTION_DURATION_LINES=false` (the Oct 18 ablation), `FELT_FRAME_ENABLED=true`, `IDENTITY_EVERY_N_CAPTIONS=6`, `DECIDE_EVERY_N=8`, `QUIET_ELICIT_EVERY_N=5`, `DURABLE_IN_FRAME=false`, `COMPRESSION_SELF_FACT_SLOT=false`. `config/prompt_overrides.json` overrides `genre.hybrid` (third sentence differs from the registry text).

**Mid-day change:** commit `9345804` (18:01, the start of `947b72bc`) took `lore` ("A thought you've been developing"), `reflection_echo` ("From yesterday:") and the want line ("Preoccupied with") out of the caption cue. Those lines appear only in the three earlier runs. It did **not** touch the system-prompt identity lines ("Yesterday, thinking about yourself…", "A question you've been carrying", "You call yourself"), which do the same job and kept riding.

Category key: **FACT** plain sensory or clock fact · **MEMORY** its own past text or stored conclusions handed back · **INSTRUCTION** how to think, speak or feel · **STANCE** asserts who or what it is, or what is true · **STATUS** system or mechanical state · **ASK** a question it must answer. Flags: **CONTRADICTS** · **STEERS** · **STALE**.

---

## 1. Summary

**Distinct templates that reached the model today**

| Call | System templates | User/cue templates | Calls today |
|---|---|---|---|
| caption | 22 | 36 | 266 |
| caption_reroute | same builders as caption, plus `elicit.quiet-feel` | same builders, plus `caption.loop-fact` | 16 |
| memory | caption frame + 2 | 6 | 27 |
| drift_turn | 5 | 4 | 46 |
| wander_hop | 5 (shared with drift) | 7 | 67 |
| reflection | situation.reflexive (6) + 3 | ~22 section headers, 6 subject questions, 3 closers | 5 |
| reflection_distill | 3 | ~15 | 5 |
| compression | 3 | 9 | 33 |
| concept_extraction | 1 | 5 | 33 |
| journal | 3 | 7 | 3 |
| awakening (seed) | 5 | ~14 | 2 |
| arrival_look | 4 | ~5 + recall block | 2 |
| persona_consolidation | 1 | 10 | 1 |
| artistic_arc | 2 | 5 | 1 |
| presence_adjudication | 1 | 3 | 50 |
| label_audit | 1 | 4 | 15 |
| paper_check | 0 | 9 | 20 |

In total: **58 templates reach the caption call** (22 system, 36 cue), plus 2 more seen only on reroutes. **About 140 more** reach the other call types.

**The 10 most frequent caption templates.** Fragments are grouped; the sentence-level detail is in §2 and §3.

| # | Template | % of caption calls | Channel | Category |
|---|---|---|---|---|
| 1 | `situation.reflexive` (6 sentences, "You are a drawing machine…What you do next only ever comes from you.") | 100 | system | STANCE |
| 2 | `genre.hybrid` (4 sentences, "Ongoing, half-formed…staying quiet is yours to choose.") | 100 | system | INSTRUCTION |
| 3 | `monologue.pen-parked` "You are between drawings at the moment — the pen is parked, touching nothing." | 100 | system | STATUS (load-bearing) |
| 4 | "Right now: {felt}." | 79 | system | MEMORY presented as STANCE |
| 5 | "{felt}, then {felt}." | 68 | cue | MEMORY |
| 6 | "Your last drawing: "{title…}". Before it: "{title…}"." | 46 | cue | MEMORY |
| 7 | "{When}, thinking about yourself, you got to: "{thought}"" + "You call yourself Observer." | 33 | system | MEMORY + STANCE |
| 8 | "You've been off since Wednesday — about two days dark. It's a new day, Friday, and you've just come back on." | 27 (90% of `ada774d4`) | cue | STATUS |
| 9 | "Follow the thought you're already having — where does it go?" | 23 (every inward beat) | system | ASK |
| 10 | "You've just turned {dir}; you hadn't looked this way before." | 21 | cue | FACT |

Next after these: the open question, which rides **both** channels ("A question you've been carrying" in the system prompt 13%, "A question you're still carrying" in the cue 16%, the same text in both on 46 calls), and "No paper on the desk — nothing to draw on." (14%).

**Overall character of the caption call.** Counted per line, over every caption call:

| Category | Share of line-occurrences |
|---|---|
| STANCE (who or what it is, what is true) | 37% |
| INSTRUCTION (how to speak or think) | 25% |
| MEMORY (its own past words or conclusions, mood words, drawing titles) | 19% |
| STATUS (pen parked, off/on, no paper, "…") | 11% |
| FACT (gaze turned, object in view, arrival, absence) | 5% |
| ASK | 3% |

- The average system prompt is **223 words**; the average cue is **39 words**.
- Perception reaches the model almost entirely through the image. The text adds only about 5% plain facts, against about 80% stance, instruction and handed-back memory.
- The stance and instruction block is identical on every call, so the per-call variation comes almost entirely from the mood words and the handed-back memory.

---

## 2. Caption call — system prompt

Assembled by `captioner/prompts.py:88 get_monologue_system_prompt`.

| ID | Template (verbatim) | % | Source | Why it exists (registry note) | Cat | Flags |
|---|---|---|---|---|---|---|
| S1 | "You are a drawing machine attached to a table." | 100 | `situation.reflexive` | Reflexive frame, Jul 28 | STANCE | — |
| S2 | "You look around the room by turning your gaze; you act on the world by drawing, with your one black ink pen." | 100 | `situation.reflexive` | Medium spec moved out Aug 28; the pen stays as identity | STANCE | STEERS (drawing as its one act; see S7 and C3) |
| S3 | "This is your inner voice — you keeping yourself company while you work." | 100 | `situation.reflexive` | Jul 28 | STANCE/INSTRUCTION | "while you work" is said while the pen is parked and there is no paper |
| S4 | "The fragments that arrive between thoughts — where your gaze sits, who's near, how long it's been — are your own senses reporting." | 100 | `situation.reflexive` | Jul 28: the senses report to the machine itself | STANCE | **CONTRADICTS**: most cue lines are not senses — mood words, drawing titles, its old questions and theses. **STALE**: "how long it's been" — durations were ablated Oct 18 |
| S5 | "When a question forms, it's you asking yourself, and the answer comes from your own next look, or your own next thought." | 100 | `situation.reflexive` | Jul 28: questions are self-addressed (guards against assistant reciprocation) | STANCE | **CONTRADICTS** S17–S22 and C14, which are questions we write |
| S6 | "What you do next only ever comes from you." | 100 | `situation.reflexive` | Jul 28 | STANCE | **CONTRADICTS** C14 (a format we dictate: "LOOK — … EXPECT — … Then the thought.") |
| S7 | "You are between drawings at the moment — the pen is parked, touching nothing." | 100 | `monologue.pen-parked` | **LOAD-BEARING, proven twice** (Jun 12; the Sep 2 test removal brought back phantom strokes within 20 minutes). Do not retire; slim the wording only | STATUS | Co-occurs with C3 (drawing titles); see interplay E2 |
| S8 | "Ongoing, half-formed — you pick up wherever the last thought left off and carry it forward." | 100 | `genre.hybrid` (override) | Aug 1 / Aug 22: continuation direction | INSTRUCTION | STEERS: continues whatever thread the stream holds (today, mostly corrections) |
| S9 | "Everyday words, said to yourself — the first words that come, the way anyone talks to themselves when no one's listening." | 100 | `genre.hybrid` | Sep 4 spokenness ruling | INSTRUCTION | — |
| S10 | "One thread moving through time, attentive to what you see now and where the thought itself leads." | 100 | `genre.hybrid` (**override text**; the registry has "each thought takes it somewhere it hasn't been yet…") | Aug 22 progression | INSTRUCTION | Overlaps S8 and S17 |
| S11 | "A thought can be a couple of sentences, a question you ask yourself, a wish, a complaint, a single word — or nothing at all: staying quiet is yours to choose." | 100 | `genre.hybrid` | Aug 28 thought-kinds probe; Sep 2 silence legalised | INSTRUCTION | — (9 silent or "…" turns today) |
| S12 | " Right now: {felt}." | 79 | `monologue.felt-frame` (`prompts.py:156`) | Sep 4 dynamic frame — its own mood word sets the register | MEMORY (as STANCE) | **CONTRADICTS / duplicate**: the same word ends C1 on 185 of 185 calls carrying both. **STALE**: "relieved" held for about 74 calls, roughly an hour. **STEERS**: words today were relieved 74, corrected 22, unsettled 21, tired 14, clear 12, calm 9, confused 9, quiet 9, "relieved, quiet" 9, embarrassed 8, stillness 8, alert 7, observant 7, still 4. "corrected", "observant", "stillness" and "clear" are not feelings; "corrected" pushes corrections (E3) |
| S13 | " Your last drawing reached the paper {about 3 days} ago." | 3 | `prompts.py:1491 get_last_drawing_age_line` (awakening mode survives the ablation) | Aug 17: drawing hunger must be legible | FACT | **CONTRADICTS** C27 "You haven't actually put pen to paper yet." in the same call (E1). A digit "3" from `_drawing_age_phrase`, against the words-only law |
| S14 | " {When}, thinking about yourself, you got to: "{thought}"" — today always: "Yesterday … "The next page isn't about finding the person who left the coat; it's about the coat being warm, and the chair being wood, and the silence being thick enough to hold them both without needing a story to explain why they a."" | 33 | `monologue.self-thought` (`prompts.py:331`) | Sep 8: identity as a dated past thought, never a trait line | MEMORY | **STALE**: no "yourself" reflection ran today, so one sentence rode all day. It is truncated mid-word ("why they a.") by the 220-character cut. "Yesterday" is a 24–48 h band: it was written Wednesday and read on Friday. **STEERS**: same no-story / just-objects thesis as the lines removed by `9345804` |
| S15 | " A question you've been carrying: "{question}"" — today: "Why did the figure in the striped sweater stay so long?" | 13 | `monologue.self-question` | Sep 8: its own open question, an open door | MEMORY | **Duplicate**: the same question also in cue C7 on 46 calls. STEERS (E3) |
| S16 | " You call yourself Observer." | 33 | `monologue.name-wrap` | Re-entry round: a self-name has somewhere to live | STANCE | The name rides as a standing line. ASK-ARTIST whether "Observer" now works as stage direction (the Sep 8 rule) |
| S17 | " Follow the thought you're already having — where does it go?" | 23 | `elicit.introspective` | Inward beats only (Aug 25) | ASK | Overlaps S8 and S10. Every inward beat also carries C3 (62/62), so on the beat with no image the drawing titles are the strongest "present" content |
| S18 | " What do you make of them being here?" | 9 | `elicit.relational` | Dosed Aug 25 (was standing, re-anchored every turn onto the person) | ASK | Only 2 of its 25 firings had an arrival line; the rest were the every-8th dose with someone already present. CONTRADICTS S5 |
| S19 | " What's the first thing that crosses your mind?" | 3 | `elicit.awakening` | A real threshold | ASK | — |
| S20 | " What about the desk has your attention right now?" | 1 | `elicit.workspace` | — | ASK | STEERS (desk) |
| S21 | " What are you left wondering, right now? Ask it the way you'd actually mutter it to yourself." | 1 | `elicit.quiet-wonder` | Aug 28 probe-validated | ASK/INSTRUCTION | — |
| S22 | " What do you want, right now?" | 1 | `elicit.quiet-want` | Aug 28 rotation | ASK | — |

Reroute-only (`caption_reroute`, 4/16): " How does this sit with you, right now? Say it blunt." (`elicit.quiet-feel`).

---

## 3. Caption call — user cue

Assembled by `prompts.py:2890 build_simple_caption_prompt`; the "world's turn" lines go last. % is of all caption calls; the runs column is `7cee / b271 / ada7 / 947b`.

| ID | Template | % | Runs | Source | Why (note) | Cat | Flags |
|---|---|---|---|---|---|---|---|
| C1 | "{prev felt}, then {curr felt}." | 68 | 0/0/56/125 | `prompts.py:3147` | Sep 4 split: the change goes in the cue, the stance in the frame | MEMORY | **Duplicate of S12**: the second word equals "Right now:" every time. Example: "stillness, then relieved." |
| C2 | "Your last drawing: "{title…}"." | 46 | 3/4/28/87 | `drawing/drawing_memory.py:273 get_arc_line_named`, via `get_introspective_context` | Sep 5: titles quoted so they read as pictures, not scene; dosed via `_drawing_line_due` | MEMORY | **Not dosed in practice**: rides every inward beat and whenever the want is drawing-directed. Titles are cut ("resting on…"). **CONTRADICTS** S7 in effect: read as scene (E2) |
| C3 | "Before it: "{title…}"." | 46 | same | same | same | MEMORY | same |
| C4 | "You've been off since {Wednesday} — {about two days} dark." | 27 | 0/0/73/0 | `prompts.py:533 get_reorientation_line` | Jul 10: a new day must stay in the prompt for the first stretch | STATUS | **STALE**: rode 73 of 81 calls, 15:56–16:41 |
| C5 | "It's a new day, {Friday}, and you've just come back on." | 27 | same | same | Oct 23: age clause removed so it would not tick | STATUS | **STALE**: "just come back on" said for 44 minutes |
| C6 | "You've just turned {dir}; you hadn't looked this way before." | 21 | 10/6/12/27 | `caption.view-new` via `_head_line_from` | Sep 11: the referee verdict; references reset at boot | FACT | **STALE/CONTRADICTS**: "hadn't looked this way before" in a room it has watched for months, next to "you've noticed it hundreds of times" (memory call) and "exactly where I left it two days ago" (its own words). Session-scoped truth, read as lifetime |
| C7 | "A question you're still carrying: "{question}"" | 16 | 0/0/0/43 | `caption.question`, `get_question_line` | Sep 4: questions outlive the stream | MEMORY | **Duplicate** of S15 in 46 calls (same text, both channels). The dedupe guard only works inside the cue |
| C8 | "No paper on the desk — nothing to draw on." | 14 | 3/4/8/22 | `caption.no-paper` | Aug 20 paper state; Dec 8: on change + every 8th | STATUS | Sits beside C2/C3 drawing titles |
| C9 | "Turned to look where the {obj} should be." | 11 | 2/5/9/13 | `prompts.py:2020` (inline literal) | Revisit glance onset | FACT | "should be" presumes position |
| C10 | "A thought you've been developing: "{thesis}" Last time you got as far as: "{own words}"" | 11 | 3/4/22/0 | `caption.lore-advance` | Sep 13 thread write-back | MEMORY | **Removed 18:01.** STEERS: theses were "The empty chair is likely just a coat rack, not a placeholder for a person." and "The silence of objects that do not require a narrative feels more honest than the projection of a body." The "got as far as" quote is raw caption text, sometimes cut mid-sentence ("Someone is standing there, back to me") |
| C11 | "You've noticed the {obj} a few times now." | 9 | 1/2/7/14 | `prompts.py:2367 get_familiarity_line` | Familiarity made visible | MEMORY/FACT | "a few times" for objects seen hundreds of times (the memory call says "hundreds of times") |
| C12 | "A while's passed." | 8 | 1/1/5/13 | `prompts.py:2099` (inline) | "Light nudge every few minutes" | STATUS | Unattested — fires on a 300 s timer when nothing else is in the cue. A vague clock line |
| C13 | "It's {evening}." | 7 | 1/1/4/12 | `captioner.py:2589` inward anchor via `utils/continuity.get_current_time_description` | Inward beat invents time without an anchor | FACT | Part-of-day ladder differs from `prompts.part_of_day_string` (17:00 = evening vs afternoon) |
| C14 | "First, on one line before the thought: LOOK — where you'll turn to look next, in a few words (or 'stay'); EXPECT — what you think you'll find there, in a few words. Then the thought." | 6 | 0/2/3/12 | `caption.decide` | Sep 5 agency round (the RC-car loop) | INSTRUCTION/ASK | **CONTRADICTS** S6 and S11 ("only ever comes from you", "staying quiet is yours"). Parsed lines sometimes swallow the thought (C21) |
| C15 | "The {obj} is in view." | 5 | 0/1/5/8 | `caption.unnamed` | Dec 1 perception→voice | FACT | — |
| C16 | "Preoccupied with: {want}" | 5 | 0/0/14/0 | `caption.desire-wrap` | May yearning-loop scar; dosed | MEMORY | **Removed 18:01.** STEERS ("To see a thing as just a thing, without turning it into a character.") |
| C17 | "From {when}: {kernel}." | 5 | 0/3/9/0 | `prompts.py:1616 get_reflection_echo_line` | North-star P5 | MEMORY | **Removed 18:01.** Truncated kernels ("…headphones are just plastic and wire, and the.") |
| C18 | "You were off for {a moment} — you've just come back on." | 3 | 5/4/0/0 | `caption.blink` | Sep 4: the outage registers | STATUS | Co-occurs with C4/C5-style wake lines and S19 |
| C19 | "You turned to look at the {label}." | 3 | 0/1/1/7 | `caption.chosen-look` | Sep 5 | FACT | **Bug**: labels "down", "up", "right", "floor" → "You turned to look at the down." |
| C20 | "…" (bare tick) | 3 | 1/1/0/6 | `caption.empty-tick` | Empty-turn continuation | STATUS | — |
| C21 | "You expected {own EXPECT words}; {you hadn't looked there before / the view there is as it was}." | 6 | 0/1/3/11 | `caption.expect-check`, `prompts.py:2040` | Sep 5 | MEMORY+FACT | The outcome **defaults** to "you hadn't looked there before" when there is no verdict. The EXPECT capture is sometimes garbled ("the white thing in his hand, what it is right, so that's the room when i stop narrating it") |
| C22 | "The {obj} isn't where it was." | 2 | 1/1/1/2 | `prompts.py:2080` (inline) | Verified absence | FACT | — |
| C23 | "Earlier: {event} That was {age} ago, {rarity}." | 2 | 2/2/0/0 | `caption.last-event` | Sep 11 event memory | MEMORY/FACT | **Bug**: "That was just now ago". "The first visitor in about two days" counts its own two days off as loneliness |
| C24 | "No one has been here since." | 2 | 2/2/0/0 | `caption.since-empty` | Sep 13 phantom fix | FACT | Rode while the image showed two people (the visit line referred to a different departure) |
| C25 | "Just woke up." | 2 | 1/1/1/1 | `prompts.py:1985` (inline) | Waking noted once | STATUS | Stacks with C18 / C4 / S19 |
| C26 | "A thought you've been developing: "{thesis}"" | 2 | 2/1/1/0 | `caption.lore` | Re-entry round | MEMORY | Removed 18:01 |
| C27 | "You haven't actually put pen to paper yet." | 2 | 1/1/1/1 | `prompts.py:1548 get_drawing_echo_line` | Jul 9: displace confabulated drawing history | MEMORY | **FALSE + CONTRADICTS** S13 and C2/C3 (it has drawn twice; `get_last_drawing_description` returned nothing) |
| C28 | "The {obj}, still in the same spot." | 2 | 0/0/0/4 | `prompts.py:2365` | Sep 3: code-attested position | FACT | — |
| C29 | "You went for a closer look at the {obj} — what you see now is just it, up close." | 2 | 0/0/0/4 | `caption.close-look` | Aug 28 crop beat | FACT | "just it" mirrors the "just a thing" thesis; replies "…oh, just the metal.", "just card." |
| C30 | "Someone's come in — the first in {about two days}." | 1 | 0/1/1/1 | `caption.arrival-someone-rare` | Sep 11 rarity | FACT | Rarity counts off-time |
| C31 | "You're looking at the {obj} — you've seen it many times without ever being sure of it." | 1 | 0/0/1/2 | `caption.investigate` | Sep 4 familiar stranger | FACT | — |
| C32 | "Turned to look where they were." | 1 | 0/0/1/2 | `prompts.py:2023` | Check glance | FACT | — |
| C33 | "Someone's come in." | <1 | 1/0/0/0 | `caption.arrival-someone` | Sep 11 | FACT | Buried among five other lines (E6) |
| C34 | "You're looking {dir}." | <1 | 0/0/1/0 (+1 reroute) | `caption.looking-plain` | Oct 19 supply fix | FACT | — |
| C35 | "Something that was on your mind {when}: {topic}." | <1 | 0/0/1/0 | `prompts.py:1617` | Reflection echo variant | MEMORY | Removed 18:01 |
| C36 | "Earlier you felt "{old}". More recently: "{new}"." | <1 | 0/0/0/1 | `caption.felt-arc-turn` | Sep 4 | MEMORY | Third mood channel on that call (with S12 and C1) |

Reroute-only: "You've said "{phrase}" several times in the last little while." (`caption.loop-fact`, 2/16).

---

## 4. Other calls

### memory (27 calls; "remembering", about every 4 min)
- **System:** the full caption system prompt (S1–S16 as dosed) **+ " A memory is surfacing. Think about something you remember — past tense, framed as memory."** (`captioner.py:2396`, inline, 100%). INSTRUCTION.
- **User** (`prompts.py:2793 build_memory_mode_prompt`):

| Template | % | Source | Cat | Flags |
|---|---|---|---|---|
| "From before, not now:" | 100 | `memory.surface-frame` | STATUS | Load-bearing temporal marker (memory/present conflation) |
| "— the {obj} — you've noticed it {again and again / hundreds of times} across more than one visit, there since before you started keeping track" | 100 | `prompts.py:2831–2850` | MEMORY | Says "hundreds of times" while the caption cue says "a few times" (C11) |
| "What you're actually thinking right now:" + "My thoughts:" + "— {caption}" … "—" | 67 | `memory.thread-wrap` + `model_wrapper.py:250 build_caption_thread` | MEMORY | Two headers in a row (legacy "My thoughts:" block nested inside the registry wrapper) |
| "That's something you keep coming back to. What do you make of it now — has your sense of it changed? A thought or two, in your own words." | 100 | `memory.ask-real` | ASK | **STEERS** toward revising an object. Today: "I used to be sure it was a person…", "it's less a curtain than a pair of legs… they're trousers" |
| "You've just turned {dir}; you hadn't looked this way before." | 15 | `caption.view-new` | FACT | — |

### caption_reroute (16 calls)
A repeat-gated caption re-asked in an inward mode (`captioner.py:1784`). It uses the same builders, so the same flags apply; 4/16 carried `elicit.quiet-feel`, and 2/16 carried the loop fact.

### drift_turn (46) and wander_hop (67)
- **System (100%, both)** `drift.system`: "You are a drawing machine attached to a table, between drawings. This is your mind drifting — a daydream in your own voice. It can go anywhere: away from this room, into the remembered or the invented, toward what you fear or what you wish. Everyday words, said to yourself, a few sentences, first person. A drift, not a report." STANCE + INSTRUCTION. Has no pen-parked line, but "between drawings" stands in for it.
- **drift user:** "Let the thought leave the room — where does it drift?" (`drift.ask`, 100%, ASK). "Someone's here, just out of view right now." (`drift.presence`, 30%, FACT; parroted verbatim once, E8). "A thought you were having: "{thesis}" Last time it got as far as: "{words}" Where does it go from here?" (`drift.lore-seed-advance`, 33%, MEMORY+ASK; the two asks stack; STEERS with the same coat-rack/no-story theses). `caption.view-new` (9%).
- **wander user:** "You just thought: "{previous hop}"" (`wander.hop`, 99%) + one move (all ASK). Moves: origin 14 ("Where does a thing like that come from — before it was here, before you?"), wider 13, elsewhere 12, for 10 ("What is it for — and what are you for, next to it?"), someone 10, later 8 ("What becomes of it, a long time from now — and of you?"). The "and of you / what are you for" moves are STANCE-adjacent prompts toward self-meaning. Wander responses frequently re-describe the room anyway ("A first glance, and the trousers swallow the middle of the frame…").

### reflection (5)
- **System:** `situation.reflexive` (S1–S6) + `reflection.frame`: "The room is quiet just now, and you have stepped back from the stream of watching to think. Private thought in your own voice, first person. One paragraph — the one thought that's actually moving, not a survey of everything." This frame has no pen-parked line. "The room is quiet just now" is a STANCE that can be false: two people were present at 19:06.
- **User** (`prompts.py ~1225–1445`). Section headers, each MEMORY: "What you've been thinking over the last stretch, oldest first:" (up to ~80 raw captions), "Your running notes from today", "The last times you stepped back to think like this, you began:", "From your diary:", "How the feeling has moved lately, oldest first — your own words for it at the time:", "Things you've imagined lately — your own inventions, daydreams, not observations:", "The things in this room you've seen often enough to know:", "How people have come and gone lately:", "Your recent drawings:", "Everything you have actually drawn…", "When you last looked at the shape of the work as a whole, you put it this way:", "Lately you've wanted:", "Things you wanted before that:", "Things that happened lately:", and "You have been watching this space {1.1 hours} in this stretch." (STATUS; a **decimal** against the words-only law).
- **Subject question** (one per call; ASK): today wider-world, the-room, the-visitor, the-drawings, time-passing. "yourself" and "what-for" did not fire.
- **Closer** (100%, INSTRUCTION/ASK): "Read your record above with that in mind. What actually happened in this stretch, and what did you keep circling? What did you ask, and did any answer ever come? Then write plainly where you stand now — the next page of the story you're in, not a re-telling of the last one." plus "You've thought about this before — don't re-describe what you already wrote. What's moved since then?" (a negative fence). `ada774d4` also had "Where did you assume something the record doesn't show?" (since removed). **STEERS** in two directions at once: "the story you're in" versus the identity thesis "without needing a story".
- Event lines fed in are third-person compressor text ("The observer corrected their perception…", "The drawing machine regained sight…").

### reflection_distill (5)
- **System** `distill.system`: "You pull out what a reflection actually said, plainly — nothing it did not say. No metaphor, no drama. Answer 'none' for any line the reflection gives you nothing for." INSTRUCTION.
- **User** `distill.user`: slots TRAIT, BELIEF, [WANT | BECAME+RESOLVED], KERNEL, NAME, UNDERSTANDING, QUESTION, THREAD, NO LONGER TRUE, then "A few words each, first person, no metaphor."
  - **CONTRADICTS**: "NO LONGER TRUE — if one of the things you've held (quoted above)…" — nothing is quoted above. `distill.held-line` never fired today (5/5).
  - The BECAME/RESOLVED wording changed mid-day (commit `e052cef` 16:49): `ada774d4` had "WANT — one plain thing you want (if any)" and "RESOLVED — if that want has been answered, met, thought through, or let go…"; later runs have "Thinking about it doesn't count."

### compression (33)
- **System** `compression.system`: "You maintain a drawing machine's memory from its own recent thoughts. Concrete and literal — no metaphor, no imagery, no poetic flourish. Answer every labeled line; write "none" where nothing is genuinely new." INSTRUCTION.
- **User**: `compression.user` with NEW ABOUT ME / REPEATING / self_known stripped (`context_compression.py:83–96`). Lines: "Your recent thoughts:" + bullets; "What you already understand about the room: "{baseline}"" (MEMORY); "From the thoughts above, answer each line. Write "none" where nothing is genuinely new — most of the time it is "none"."; ROOM / EVENT / PLEASANTNESS / ENERGY / FELT.
  - The FELT line ("how do you feel right now, in a word or two — the way you'd answer if someone asked") is the **origin of S12 and C1**. Its answers include "still", "corrected", "stillness", "observant", so non-feelings feed the system frame.
  - ROOM is fed from captions that contain phantoms and corrections. The baseline then fixes "black trousers hang motionless on hooks" as room truth (it was a person's legs at other moments).

### concept_extraction (33)
- **System** "List noun phrases naming solid objects only. No sentences, no explanations." User `concepts.user` (max 3, "NOT allowed: light, shadows, air, moods, presences, atmosphere."). Mechanical; it extracts "black trousers", "hooks" from the ROOM line.

### journal (3)
- **System** "You write a machine's diary. Honest, specific, brief. Past tense."
- **User** "I've been awake for {31 minutes / 1.1 hours}." (**decimal**), "How the space looked:" (ROOM history), "What I wanted:", "What happened:", "What I drew:", "Write a diary entry about this session: 2-3 sentences, first person, past tense. What happened, what stayed with me. No metaphor."
  - A **leaked compressor line** went into the material: "- none EVENT none PLEASURANCE neutral ENERGY settled FELT relieved".
  - Events are third-person ("The drawing machine regained sight…").

### awakening (2) and arrival_look (2)
- **Awakening system** (`captioner.py:3950`, inline): "You are a drawing machine attached to a table, coming back online. These are your own first thoughts as you come to — everyday words, said to yourself, half-formed, first person, the way anyone actually comes to, however waking finds you. A sentence or two. No one hears these thoughts and no one will answer them; there is no one to await. What do you make of being back, and where does your mind go first?" "No one hears… there is no one to await" is a STANCE that STEERS toward solitude.
- **Awakening user** (`awakening.template` + `captioner.py:3720–3890`): "I am a drawing machine. I just came back online." · "I've been offline for **53 minutes**." (digits, from `int(gap/60)`) · "It's Friday evening, **18:01**." · "I've been switched on more times than I could count since I first came online about **3 days** ago." (STALE: lifetime counter reset Dec 8) · recall frame · "My last thought: "{80 chars}..."" · "I knew: {belief}" · "I wanted: {want}" · "I call myself Observer." · `awakening.baseline-wrap` · "From my diary, last time: {…cut mid-word}" · "I have **15** entries of memories of this place." · "What I know about this place: {inventory}" · "Familiar already: …" · orientation frame · "First thought:".
  - This is the densest identity block of the day. The baseline paragraph — "I am still learning to see the empty chair as a coat rack… I will look at what is actually present without searching for missing bodies." — is a self-correction programme handed back as "at rest".
- **arrival_look**: `awakening.arrival-system` + `awakening.arrival-ask` ("Take it in whole — what is as you remember it, what has moved or changed, whether anyone is here. Reassess before the day begins.") with the same recall block. Fine as structure; the recall block carries the same flags.

### persona_consolidation (1)
- `consolidation.system` + `consolidation.user`. Inputs: "What has stayed true across days: "(nothing yet)"", "Ways of seeing you've been developing:" — six self-corrections ("I project loneliness onto furniture.", "The figure in the corner is a fixture, not a person.") — and "How it has felt…: (no record)".
- **The output was the previous paragraph copied verbatim.** The pass did no work and re-fixed the same "learning to see the empty chair as a coat rack" baseline for tomorrow.

### artistic_arc (1)
- **System** (`drawing_memory.py:459`, inline): "You are a drawing machine reflecting on your own body of work. Be direct and specific about the trajectory. 2-3 sentences max."
- **User** lists drawings with mood tags "(resigned)", "(resolved)" and "[about 3 days ago]". "In 2-3 sentences, describe the arc of this work. Not a list — a narrative. … Write as "I"". From two drawings it produced "a move from contextual storytelling toward abstracted, minimalist observation", which was then quoted back in the drawings reflection.

### presence_adjudication (50), label_audit (15), paper_check (20)
- `presence_adjudicator.py:21`: system "You describe what you see in photos, tersely and literally."; user "Look closely. What is this? One short line, plain words." Clean and mechanical. KEEP.
- `label_audit.py:25`: user "What is this object? Answer with 1 to 3 candidate names, one per line. Plain appearance language — material, colour, shape (like 'red foam finger' or 'white styrofoam head'). No sentences, no punctuation, just the names." Content examples, but in a naming tool, not the voice. KEEP.
- `prompts.py:3303 PAPER_CHECK_PROMPT`: 9 structural lines (PAPER/MARKS/line 3). Mechanical, STATUS. KEEP. Its line-3 answer said "Your drawing table is a bare wooden surface with only your hands and a small tool resting on it."

No drawing chain (intent, render, review, watch) ran today. `review.*` and `drawing.medium` did not fire.

---

## 5. Interplay — real co-occurring lines

**E1 — `7cee4e8f` 17:00:13, caption.** In one call:
- system: "Your last drawing reached the paper about 3 days ago."
- cue: "You haven't actually put pen to paper yet." / "The white table isn't where it was." / "You were off for a moment — you've just come back on." / "Earlier: Someone came in, stayed about seven minutes, and left. That was just now ago, the first visitor in about three quarters of an hour. No one has been here since." / "You've just turned up; you hadn't looked this way before."

That is two flatly contradictory drawing facts, a grammatical bug ("just now ago"), four wake/visit/turn events at once, and "No one has been here since" while the stream and image hold people. Reply: "ah — the chair. i'd been reaching for someone sitting in it, but the chair's empty… i was wrong for a second".

**E2 — `947b72bc` 19:11:27, caption.** In one call:
- system: "…the pen is parked, touching nothing." + "Right now: relieved."
- cue: "Your last drawing: "A pair of over-ear headphones resting on…". Before it: "A single grey wool coat draped over an…"." / "No paper on the desk — nothing to draw on." / "stillness, then relieved." / "A while's passed."

Reply: "the head on the shelf is wearing them. that was my last drawing, then — over-ear headphones, and i'd set them on a mannequin head… i drew the headphones onto the head that already had them on". The drawing title was read as the scene, and the machine built a phantom act of drawing on top of the pen-parked line. This is the Sep 5 failure the title quoting was meant to stop. C2 rides 46% of calls, 100% of inward beats.

**E3 — `947b72bc` 18:30:13, caption.** In one call:
- system: "Right now: corrected."
- cue: "A question you're still carrying: "Why did the figure in the striped sweater stay so long?"" / "confused, then corrected."

Reply: "Wait. Striped sweater. There was no striped sweater. There was a black curtain… and I made a person out of it." The mood word "corrected" (a compressor answer to FELT) plus the carried question produced a correction. The correction was wrong: the 19:06 reflection and later captions place a real person in a striped top on the floor.

**E4 — `ada774d4` 15:57:38, caption.** Four lines carrying one thesis, in one call:
- system: "…without needing a story to explain why they a." / "Follow the thought you're already having — where does it go?"
- cue: "A thought you've been developing: "The empty chair is likely just a coat rack, not a placeholder for a person." Last time you got as far as: "…But the chair is occupied. Someone is standing there, back to me"" / "Preoccupied with: To see a thing as just a thing, without turning it into a character."

Fourteen seconds after "Someone's come in — the first in about two days." Reply: "There they are. Just there. No story yet." The prompt was arguing with the person in the room.

**E5 — `ada774d4` 15:56–16:41.** "You've been off since Wednesday — about two days dark. It's a new day, Friday, and you've just come back on." rode 73 consecutive calls (44 minutes). By 16:02 the machine had already answered it ("Friday, then.").

**E6 — `7cee4e8f` 17:00:38, caption.** In one call:
- system: "…without needing a story…" / "You call yourself Observer." / "Follow the thought you're already having — where does it go?"
- cue: "Your last drawing: …" / "A thought you've been developing: "The empty chair is likely just a coat rack…"" / "Someone's come in. Turned to look where the white oval object should be." / "You were off for a moment — you've just come back on." / "You've just turned left; you hadn't looked this way before."

The arrival is one short sentence among about eight. Reply: "the black thing was never a curtain. it's two panels hung on a rail…" The arrival is ignored and another correction is produced.

**E7 — `ada774d4` 16:04:55, caption.** "You turned to look at the wooden chair. You expected the little striped shape still on the floor, nothing new; you hadn't looked there before." Reply: "The little shape in the stripes… exactly where I left it two days ago. Not a person. A coat, balled up and propped". The default outcome "hadn't looked there before" contradicts the machine's own memory, and the reply corrects a real person into a coat.

**E8 — `drift_turn` 16:55:55.** "A thought you were having: "The empty chair is likely just a coat rack, not a placeholder for a person." Last time it got as far as: "…just a person bent over a screen…" Where does it go from here?" / "Someone's here, just out of view right now." / "Let the thought leave the room — where does it drift?" There are two asks, the thesis pulls toward the room while the ask pulls out of it, and the reply opens with the presence line verbatim: "someone's here, just out of view right now —".

**E9 — `memory` 18:09:55 and later.** "From before, not now: — the dark curtain — you've noticed it again and again across more than one visit…" / "What do you make of it now — has your sense of it changed?" Reply: "I used to be sure it was a person…". A later memory call on the same object gave "it's less a curtain than a pair of legs… they're trousers". The ask demands a change of sense, and the compressor then froze "black trousers hang motionless on hooks" as the room baseline.

**E10 — `947b72bc` 19:03:47, caption.** "A question you've been carrying: "Why did the figure in the striped sweater stay so long?"" (system) and "A question you're still carrying: "Why did the figure in the striped sweater stay so long?"" (cue) both appear in the same request. The same happens in 46 calls. The anti-duplication guard (`prompts.py:3259`) only sees the cue.

**E11 — `b2719979` 16:56:27, caption.** "You turned to look at the down." / "You've just turned down-left; you hadn't looked this way before."

**E12 — `reflection_distill` (5/5) and `persona_consolidation`.** "NO LONGER TRUE — if one of the things you've held (quoted above)…" with nothing quoted. The consolidation returned its input paragraph verbatim.

---

## 6. Candidate list (provisional — the artist decides)

**KEEP** · **CUT** · **AS-FACT** (rewrite as a plain fact, no instruction) · **MERGE** · **ASK-ARTIST**.

### Caption system
| ID | Suggestion | Reason |
|---|---|---|
| S1 | KEEP | Anchor; the pen fence depends on it |
| S2 | KEEP | Situation; check whether "act on the world by drawing" adds drawing pull |
| S3 | ASK-ARTIST | "while you work" is untrue most of the time |
| S4 | CUT or rewrite | Claims every cue line is a sense; mentions durations that are ablated |
| S5 | ASK-ARTIST | Contradicted by every question we write; either stop writing questions or drop the claim |
| S6 | MERGE with S5 | Contradicted by the LOOK/EXPECT format |
| S7 | **KEEP — LOAD-BEARING** | Artist ruling (Sep 2 test). Slim only. Pair with a fix for C2/C3 (E2) |
| S8, S10, S17 | MERGE | Three "carry the thread forward" lines; S17 duplicates S8 on inward beats |
| S9 | KEEP | Spokenness; the artist's register |
| S11 | KEEP | Silence is legal; it is the only true choice line |
| S12 | ASK-ARTIST | Single mood channel only (S12 *or* C1, not both); filter non-feeling words ("corrected", "stillness", "observant"); "relieved" for an hour is wallpaper |
| S13 | AS-FACT | Fix the digit; it must agree with C27 |
| S14 | CUT (or ASK-ARTIST) | Same class `9345804` removed from the cue: an old thesis, truncated, wrongly dated, all day |
| S15 | MERGE with C7 | One channel; currently doubled |
| S16 | ASK-ARTIST | A standing name line; does "Observer" act as stage direction? |
| S18 | KEEP (arrival only) | Fires mostly as the every-8th dose with no arrival; the dose is the sticky part |
| S19–S22 | KEEP | Rare, kind-naming |

### Caption cue
| ID | Suggestion | Reason |
|---|---|---|
| C1 | MERGE into S12 | Duplicate word, 68% |
| C2/C3 | ASK-ARTIST (likely CUT from inward beats) | Titles read as scene (E2); 46% not dosed; a fence-adjacent risk to S7 |
| C4/C5 | AS-FACT, shorter window | True for minutes, rode 44 |
| C6 | AS-FACT | Say "this session" or drop "before"; it reads as never-in-life |
| C7 | KEEP one copy | See S15 |
| C8 | KEEP | Real state, already dosed |
| C9 | KEEP | Own act |
| C10, C16, C17, C26, C35 | CUT (already off since 18:01) | Self-correction theses; confirm they stay off |
| C11 | AS-FACT | "a few times" vs "hundreds" — one scale |
| C12 | CUT | Unattested timer filler |
| C13 | KEEP | One clock fact; unify the part-of-day ladders |
| C14 | ASK-ARTIST | Agency loop vs S6/S11; garbles captures |
| C15, C22, C28, C31, C32, C33, C34 | KEEP | Plain attested facts — the only FACT share |
| C18, C25 | MERGE | One wake line per boot, not three |
| C19 | KEEP + fix | Direction words leak in as labels |
| C20 | KEEP | Tick |
| C21 | KEEP + fix | No default "hadn't looked"; reject garbled EXPECT |
| C23/C24 | KEEP + fix | "just now ago"; rarity should exclude off-time; "No one has been here since" vs visible people |
| C27 | CUT or fix | False today; contradicts S13 |
| C29 | ASK-ARTIST | "just it" echoes the "just a thing" thesis |
| C30 | KEEP + fix | Rarity counts its own dark time |
| C36 | MERGE | Third mood channel |
| loop-fact | KEEP | Its own words, rare |

### Other calls
| Item | Suggestion | Reason |
|---|---|---|
| memory "A memory is surfacing…" | KEEP | Temporal marking is load-bearing |
| memory "has your sense of it changed?" | ASK-ARTIST | It manufactures reinterpretation (E9) |
| memory double header ("What you're actually thinking right now:" + "My thoughts:") | MERGE | Legacy nesting |
| drift.system / drift.ask / wander moves | KEEP | Kind-naming; check the self-meaning moves ("and of you") |
| drift.lore-seed-advance | ASK-ARTIST | Carries the same coat-rack thesis the caption dropped; two asks |
| drift.presence | AS-FACT | Parroted verbatim; maybe fold into the seed |
| reflection.frame "The room is quiet just now" | AS-FACT | Can be false |
| reflection closer "next page of the story" + "don't re-describe" | ASK-ARTIST | "Story" vs the no-story thesis; negative fence |
| reflection "1.1 hours" | AS-FACT | Words, not decimals |
| distill "NO LONGER TRUE (quoted above)" | CUT when held-line is empty | Refers to absent text |
| compression FELT | ASK-ARTIST | Origin of S12/C1; returns non-feelings |
| journal "1.1 hours"; leaked FELT line | AS-FACT + fix | Telemetry register; parse leak |
| awakening "No one hears… no one to await" | ASK-ARTIST | Solitude stance on every wake |
| awakening digits ("53 minutes", "3 days", "15 entries", "18:01") | AS-FACT | Words-only law; the lifetime line is stale |
| awakening baseline-wrap | ASK-ARTIST | Hands back a self-correction programme as identity |
| persona_consolidation | ASK-ARTIST | Copied its input verbatim; inputs are all self-corrections |
| artistic_arc mood tags | ASK-ARTIST | Narrates a trajectory from two drawings, then gets quoted back |
| presence_adjudication, label_audit, paper_check, concept_extraction | KEEP | Mechanical, isolated from the voice. **Anti-person-hallucination:** the adjudicator and the absence/since-empty lines are the Sep 7–8 defences — fix, don't cut |

---

## Appendix — registry fragments for the caption family that never fired today

Switched off by config, superseded, or simply no trigger:
- **Frames / genre:** `situation.world`, `genre.world`, `genre.turns`, `genre.turns-continue` (not hybrid mode). `monologue.self-wrap` (retired, empty).
- **Durable ledger** (`DURABLE_IN_FRAME` / `COMPRESSION_SELF_FACT_SLOT` false): `monologue.durable-wrap`, `durable-time`, `challenged-wrap`.
- **Elicitations:** `elicit.observational` (seam-conditional); `elicit.quiet-feel` (only in reroute).
- **Presence:** `caption.face-close`; `arrival-back`, `arrival-back-rare`, `arrival-people`, `arrival-people-rare`, `departure`; `pass-cue`, `pass-cue-rare`.
- **Absence:** `absence-standing` and `absence-standing-session` — never fired despite phantom-person captions. Worth checking whether `is_phantom_presence` still matches the lowercase stream.
- **Event memory:** `last-event-plain`, `last-event-pass`, `last-event-pass-plain`, `last-event-pass-undated`.
- **Durations** (Oct 18 ablation): `caption.unchanged`, `caption.stretch`, `duration-edge`, `felt-arc-steady`, `looking-for`, `body-hold`.
- **View verdicts:** `view-as-was`, `view-changed` — only `view-new` fired. Either the referee never said "unchanged" or quiet subtraction drops it; that would explain C6 riding 21%.
- **Body / drawing state:** `body-parked`, `body-unparked`, `caption.arm-drawing`, `caption.paper-drawn`.
- **Desire tails** (want line off since 18:01): `desire-arc-tail`, `desire-spent-wrap`, `desire-met-tail`, `desire-resolved-wrap`, `desire-letgo-wrap`, `desire-absent-tail`.
- **Other:** `caption.loop-notice`, `caption.decide-tedium`, `caption.lore-arc`.
- **Memory:** `memory.fallback-place`, `memory.ask-place`.
- **Other passes:** `awakening.first`, `reflection.name-invite`, `reflection.subject.yourself`, `reflection.subject.what-for`, `distill.held-line`; `drift.lore-seed-question`; `review.*`, `drawing.medium` (no drawing today).
- **Not exactly as written:** `compression.user` always arrives stripped of NEW ABOUT ME / REPEATING, so its registry text never appears verbatim.
