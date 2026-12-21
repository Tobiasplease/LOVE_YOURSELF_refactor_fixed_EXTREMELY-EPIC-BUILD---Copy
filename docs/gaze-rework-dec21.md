# Gaze rework: findings and a proposed design (Dec 21 2026)

A study, not a change. Nothing in the code, the running machine or the servos was touched. Every claim is marked **[verified]** (read in code, counted in logs, or measured on the live machine today) or **[inference]** (my reasoning from those). Scripts used for the counts are in the session scratchpad and can be moved to `debug/` if wanted.

## The short version

1. **The head never rests, and the model never chose most of it.** On the Dec 18 eye-probe recording (30 minutes, commanded pose at 8 Hz) the head was commanded through about 750 degrees a minute, and it never stayed within 6 degrees of one place for 30 seconds. Across the 12 seconds one caption takes, the head had moved a median of 15 degrees. A five-minute sample today gave the same picture (687 degrees a minute, median 23 degrees). **[verified]**
2. **The "disagreeing with itself" look has one main cause.** When someone is in the room without a visible face, the head follows their body for exactly 30 seconds, is forced to look away for 5 seconds, and is then pulled back. 43 of 44 such episodes on Dec 18 ended at that 30-second cap. In today's tmux pane there were 17 entries and 15 forced look-aways in 14 minutes. **[verified]**
3. **Past attempts cost the monologue through format and cue lines, not through tokens or latency.** The LOOK/EXPECT lines leaked into the voice, the parser ate ordinary prose, ask cycles lose the sentence continuation, and "you've just turned" lines came back as narration. There is no record of latency or token budget hurting the voice. **[verified, with one gap noted in section 3]**
4. **A private follow-up question after each caption costs about half a second and never enters the stream.** Measured this evening by the coordinating session: caption request + its reply + one short question reused 2,681 cached tokens, read 79 new ones in 0.47 s and answered in 0.03 s, with the clip still in view. With a grammar the answer is one token. **[verified by the coordinator; my own text-only test: 172 tokens read in 0.30 s, 2 written in 0.04 s]**

**Recommendation:** one fixation at a time, moved only between captions; after each caption a private, grammar-constrained follow-up turn in which the model, still seeing the clip, answers "stay" or points to a part of the picture; the head moves, settles, and only then is the next clip cut; the cue says the move once, literally, after it is measured. Detections stop moving the head and become nothing more than labels. One reflex remains: turning to a person who arrives.

---

## 1. What moves the head today

All of this is in `vision/gaze.py: update_gaze` (called once per camera frame from `machine.py:1621`), unless noted. **[verified in code]**

| # | Mover | What it does | Is the model told? |
|---|---|---|---|
| 1 | Face tracking (`state="tracking"`, line 1004) | Follows a detected face | No (presence lines only) |
| 2 | Grace (line 1047) | Holds 3 s after the face is lost | No |
| 3 | Aware tracking (line 1073) | Follows a YOLO body box; capped at 30 s (line 1078) | No |
| 4 | Aware look-away (lines 1089-1104, 1248) | After the cap: a random pose on the other side for 5 s | No |
| 5 | Search (line 1259; armed from `machine.py:1660`) | Sweeps 30-degree zones for a person who was lost for 3 s | No |
| 6 | Glance: check (line 757) | Looks where a person was last seen | "Turned to look where they were." |
| 7 | Glance: chosen (line 778) | The model's own LOOK; held 9.8 s | "You turned to look at the {label}." |
| 8 | Glance: revisit / investigate / explore (lottery, line 800) | Random registry object or unvisited zone, about every 45 s, held 5 to 10 s | Revisit only: "Turned to look where the {label} should be." Explore and investigate are silent |
| 9 | Perlin drift (lines 883-930, 1337-1352) | Wanders 85% of the pan range and 55% of the tilt range whenever nothing else holds the head | Only the generic "You've just turned {direction}." when the pose changed by 20 degrees |
| 10 | Stillness pauses (line 1361) | 1 to 3 s holds, 35% chance per frame when near the target | No |
| 11 | Concept nudge (`nudge_toward_concept`, called from `captioner.py:3199`) | 15-degree bias on the drift for 6 s | No |
| 12 | Tremor and "orbital" forces (`update_physics_step`) | Mood-scaled shake added to the position itself | No |
| 13 | Drawing lock, paper check, finished-sheet capture (`set_drawing_mode`, `set_paper_search_mode`) | Parks the head on the sheet | Yes, by the drawing lines |
| 14 | LLM zone (`set_llm_zone`) | Dead: the only callers are in `debug/test_llm_gaze_control.py` | - |

Things that follow from the code and are worth knowing:

- **"Stay" does nothing.** When the model answers `LOOK stay`, no request is made (`captioner.py:1768`) and nothing holds the head; drift and the lottery carry on. On Dec 18, 5 of 19 decisions were "stay". **[verified]**
- **The Sep 12 rule "below attention 0.5 a chosen look holds" acts only on the dead zone path** (`llm_zone_active` is never set true), so it has no effect. **[verified]**
- **The tracking law maps picture position to an absolute servo angle** (`raw_target_x = PAN_MIN + 90 * face_x_norm`, lines 1036 and 1127), not to an error from the current pose. **[verified in code]** I believe this is why the head hunts around a seated person instead of centring them (while "aware" on Dec 18 it still travelled 705 degrees a minute with a pan spread of 6 degrees). **[inference; not tested on the rig]**
- **"Thought leads gaze" rarely fires.** `spatial_registry.note_mentions` needs the full registry term verbatim in the caption. That happened in 14% of captions on Dec 18 and 11% on Dec 11. A head noun from the registry ("curtain", "chair") appears in about 60%, and 29% name two or more different ones. **[verified]**
- **The registry is one picture's worth of things.** 21 of its 24 entries sit within pan 77-117 and tilt 92-131, and most were last seen in the same second: the wide lens holds them all at once. A 10-degree turn does not change what is in view. **[verified]** So a new pose alone cannot make "looking at X" true for the model; what the model is shown has to change too. **[inference]**

### How often each fires

Counted from event logs (`glance_start`, `decision`, `llm_api_call`) and the eye-probe pose trace. **[verified]**

| Measure | Dec 11 evening (947b72bc, 5.1 h) | Dec 18 evening (26e3e246, 1.8 h) |
|---|---|---|
| Glances per hour | 41 | 44 |
| Glances chosen by the model | 33 of 209 (16%) | 13 of 80 (16%) |
| LOOK asks / caption calls | 33 / 603 (5%) | 19 / 265 (7%) |
| Median caption call | 17.4 s | 11.3 s |

Eye-probe trace, Dec 18, 30 minutes: 75% of the time in "aware", 24% idle; 92 state changes (3.1 a minute); time spent in holds of 12 s or more within 3 degrees: 12%. I could not reproduce the "12 of 44" figure in the brief; the counts above are what the logs give.

## 2. Where the words and the eye come apart

**[verified unless marked]**

1. **The head leaves before the words arrive.** A caption takes 11 to 17 s. A chosen look is held 9.8 s and a lottery glance 5 to 10 s, so the sentence about a view is always shown after the head has left it. A new glance started during 13% (Dec 18) and 18% (Dec 11) of caption calls, and drift moves the head during nearly all the rest.
2. **A decision takes a median of 18 s to reach the head** (maximum 116 s on Dec 18; 22 s median on Dec 11). The request is only picked up in the idle branch, outside a stillness pause, with no glance running and nobody being tracked.
3. **"You turned to look at X" is usually said about the wrong frames.** Of 13 such lines on Dec 18, 5 were attached to a clip cut between 2 and 9.8 s after the turn began (settled and still held). Dec 11: 8 of 32.
4. **The label can be a direction.** 9 of 19 decisions on Dec 18 resolved to "direction", producing "You turned to look at the left."
5. **The clip prefers blur.** `frame_buffer._select_frames` (line 121) keeps the frames with the largest pixel difference from ten seconds, then the clip takes the last four (`captioner.py:2888`). The eye probe measured 42% of buffer frames blurred.
6. **Pose tags are early.** `machine.py:1550` tags each frame with the commanded pose before the servo has followed (about 0.5 s, per the eye probe). The registry, the pose referee and the head line all inherit this.
7. **Positions are computed with the wrong scale.** The registry assumes 60 by 34 degrees of view; the eye probe measured 4.0 px/deg pan and 2.3 px/deg tilt against 5.3 nominal. An object away from the picture centre is stored at the wrong angle, so a glance "at" it does not centre it. **[inference from the two verified numbers]**
8. **Most movement is unexplained to the model.** Movers 1-5, 9-12 and two of the three lottery kinds say nothing. Meanwhile 45% of caption cues on Dec 18 carried some gaze line (27% "You've just turned…"), so the model is told a lot about its head and little of it is the cause.

## 3. What earlier attempts cost

Full chronology from git history and docs. **[verified from commit messages and docs; the measurements are the ones recorded at the time]**

| When | Mechanism | What went wrong | Evidence |
|---|---|---|---|
| Mar 13 (231c4f4) | "LOOK: left/right/…" at the end of every caption | Format leaked: the stripper had to remove "LOOKE", "LOook", direction-only captions | d28e706, code only, no counts |
| Mar 18 (d28e706, 0fbdd44) | "*glancing left*" at the start of the thought, zones | Gated out of introspective mode the same day | no measurement |
| Apr 13 to May 12 (fcf3997, 33364df) | No format; a 120-line keyword parser on free text | Removed, replaced by the concept nudge | no reason recorded |
| Aug 17 (a3980c7) | Mentioned terms weight the lottery | No cost to the voice; still live, rarely fires (section 1) | - |
| Sep 5 (d0db732 and four more) | LOOK / EXPECT every 3rd quiet caption | 0 of 2 answered with the prefill, so ask cycles drop the continuation; 2 of 8 answered when asked last; a stored pair "started teaching the window the format" | commit messages |
| Sep 10 (47a990e) | Same | 28 of 36 pairs rode into captions unparsed; 29 prose clauses eaten ("But look - this foam finger…") | `docs/where-we-are-sep9.md` |
| Sep 12 (239f6be) | Head-turn line for 45 s after a turn | "I'm looking up-right now" in 23% of captions; 14% after shortening to 10 s | commit message |
| Dec 8 (fa10fd4) | Direction line on every call, ask every 3rd | "0 questions, 0 'wonder', 0 'I want' in 34 captions… 'Right side it is then.'"; ask cut to every 8th | commit message |
| Dec 11 audit | - | The ask contradicts two system lines; "You turned to look at the down." | `docs/prompt-inventory-dec11.md` C14, C19, C21 |

Grouped by cause:

- **A format inside the voice call** (strong evidence): leaks, a parser that eats prose, a lost continuation on every ask cycle.
- **Cue lines about the head, repeated** (strong evidence): the voice narrates them back.
- **Stale or false claims** (strong evidence): open-loop directions, "hadn't looked this way before" 293 times.
- **Tokens:** the ask adds 30 tokens of budget. I found no measurement that it shortened or flattened the thought. On Dec 18 ask replies were longer (375 against 231 characters), which is the two extra lines.
- **Latency:** no evidence anywhere. Ask calls took 12.5 s against 11.3 s.
- **Not found:** a before/after voice measurement that isolates the decision loop. `docs/caption-audit-dec11.md` says so itself.

The opposite failure is also on record: with no direction line at all the model invented angles in 52% of replies (Oct 18). So the answer is neither "say nothing" nor "say it every time".

## 4. Architectures compared

Hardware facts used below. **[verified today]** GPU: 19,956 of 24,576 MiB used with the machine idle between drawings, so about 4.6 GB nominal headroom, on a card with a history of out-of-memory at that headroom and Xid 79 at the drawing handoff. CPU: 32 threads, 43 GB RAM free. On disk: Qwen3.5-9B Q5 (6.6 GB), YOLOv8/11, YOLO-World. `opencv-python` has no saliency module; ORB and optical flow are present.

| Option | What the model is asked, how often | Added time | Cost to the monologue | How it knows it moved | Visitor walks in | How it fails |
|---|---|---|---|---|---|---|
| **(a) Decision inside the caption** (today) | Two formatted lines, every 8th to 32nd quiet caption | about 1 s | Format in the voice, lost continuation, parser risk (section 3) | A cue line, usually about the wrong frames | Ask is skipped | As recorded |
| **(b1) Private follow-up turn, sighted** | One question appended to the caption just made; one-token answer by grammar; every caption | 0.5 s measured | None in the voice call or the stream. One cue line per move | Cue line written after the move is measured | Reflex turns the head; follow-up decides whether to stay with them | Cache miss if another call lands in between: 3 to 10 s. Model may always answer "stay", or favour one option |
| **(b2) Private call, text only** | Last thought + a list of named offers | 0.35 s measured | None in the voice. But the offers are names chosen by code | Same | Same | Blind: chooses from words, not the picture. Evicts the slot's cache |
| **(c) Read the intent from the monologue** | Nothing | 0 | None | Same | Same | 60% of captions name a registry noun, 29% name several; it can never decide to leave; looking at X makes it talk about X, which keeps it on X |
| **(d) A small second model directs the motors** | Depends | Moondream-class on GPU: about 2 to 2.6 GB, eats the headroom. 9B on CPU: seconds per answer [inference] | None | Same | Same | Two minds: the one that speaks did not choose. GPU risk. Slower than (b1) |
| **(e) Saliency/novelty proposes, model accepts** | Accept or decline | as (b) | None | Same | Novelty is the reflex | Code chooses what is interesting; the model only vetoes |
| **(f) Persistent room map** | Nothing by itself | 0 | None | Gives places stable names and lets a place be remembered across sessions | - | Parallax on near objects; build and upkeep cost; with this lens most things are already in view |

What I take from the comparison:

- **(b1) is the decider.** It is the same model, in the same context, looking at the same frames, answering one private question. That is as close to "the LLM directed it" as this hardware gets, and it costs half a second. Nothing it writes is stored, so nothing can be imitated.
- **Let it point rather than choose from a list.** Because the follow-up still sees the clip, the answer can be a region of the picture ("upper left", "centre", …) or "further left/right/up/down" for outside the view. Code turns that into degrees. No object names are offered, which keeps the prompt free of content, and the weak text matching of (c) and `chosen_glance.resolve_target` is not needed. **[inference: pointing accuracy of this model on a coarse grid is untested]**
- **(c) is not a decider, but its instinct is right.** The thing the thought is about should be what gets looked at. In (b1) the model does that itself by pointing.
- **(e) survives only as the one reflex** (a person arriving) and as labels for the cue.
- **(d) is rejected.** A small model is useful here as a sense (YOLO-World on CPU already is one), not as the one who decides.
- **(f) is last.** Its first piece, measuring the real degrees per pixel, is needed early and is cheap.

Related work that points the same way: LaMI (CHI 2024, a pan-tilt robot head) has the language model name a gaze target while a rule layer handles immediate reactions; AdaFocus separates "whether to move" from "where"; robot saccadic suppression (Avelino et al., Vizzy) withholds vision while joint velocity is high, gated on commanded velocity, with padding after the stop; Itti-Koch inhibition of return works best soft and decaying. Sources are listed at the end.

## 5. Recommended design: the fixation loop

**One owner.** A new small module (suggested `vision/fixation.py`) holds the single current fixation: target pan/tilt, when it began, who set it (the model, the person reflex, the drawing), and its label. `update_gaze` follows that target and nothing else. Movers 3-5 and 8-11 are retired once their replacements are proven.

**Organic motion is an overlay.** Mood still sets spring, damping and a small slow sway (a degree or two) around the fixation. It never picks a target. The picture stays sharp because the sway is kept under the blur threshold the eye probe measured.

**One rhythm: speak, decide, move, settle, look, speak.**

1. The caption ends. The head has not moved since the clip was cut, so the words appear while the head is still on what they describe.
2. Under the same lock, straight away, the follow-up turn is sent: the caption request, the reply, and one short question. The grammar allows `stay`, one of nine picture regions, or `further left/right/up/down`. Half a second.
3. If the answer is a move, the head turns. Code waits for the commanded velocity to reach zero, then for the picture to stop shifting (`vision/scene_motion.py` already measures the whole-view shift), plus the 0.5 s lag.
4. Only frames after that point may enter the next clip, and the clip picker takes sharp frames, not the most different ones.
5. The next cue says the move once, as a measured fact, and only if the picture really shifted: for example "You turned to look at the upper left of what you were seeing." Wording is the artist's. On a stay, nothing is said, except at duration edges: "You have been looking here for two minutes." (time as change; the fixation's start time makes this exact).

**What else can ride on the follow-up for almost nothing.** One more constrained field is reasonable: a few words naming what it is looking at, in its own words (about 6 tokens, about 0.2 s). That label, never a detector's, is then what the cue and the duration line use ("You have been looking at {its words} for two minutes."). I would stop at two fields. A third turns it into a second monologue and makes its answers worth imitating if they ever leak.

**The person reflex.** When the presence belief turns on (the adjudicated edge, unchanged, so it stays robust for crowds), the fixation switches to the person without asking, and the next cue says so literally. Following uses an error-from-centre law with a dead zone, and no 30-second cap. Whether to keep looking at them is then the model's answer in each follow-up, like any other fixation. With several people the reflex takes the newest arrival; the model can point to another.

**Drawing, paper check, finished-sheet capture** keep their locks, expressed as fixations owned by the drawing.

**How this depends on the cache.**

- As measured tonight, the follow-up reuses the caption's tokens when it comes straight after it. The design issues it under the same client lock, before compression, adjudication or anything else.
- On a miss the follow-up would take 3 to 10 s. Policy: give it a 2-second timeout; on timeout the head holds, the miss is logged, nothing is said. A miss is a "stay" that nobody chose, and the log must show it as such.
- If caption caching itself gets fixed later, nothing here changes: the follow-up is discarded and the next caption carries a new clip anyway.
- If the follow-up turns out not to survive in practice, fall back to (b2): text-only, 0.35 s, blind.

**Cost to the monologue, by the causes in section 3.** No format in the voice call. No ask cycle, so the continuation is never dropped. At most one head line per move, against 45% of cues carrying one today. No claim is made that was not measured.

**Known risks.** The model may answer "stay" nearly always, or favour one region (in my one text-only test "stay" had 43% of the probability). The stage 3 shadow run measures this before anything moves. Pointing may be too coarse to centre small things; stage 5 closes the loop with the detector box. Fixations make each caption 2 to 3 s later after a move [inference from servo speed limits in code, not timed].

## 6. Build order

Each stage sits behind its own switch, leaves the current gaze available, and can be judged alone.

| Stage | What is built | Switch | It worked if |
|---|---|---|---|
| 0 | Measure only: log pose at clip cut and at caption display; run the eye probe as baseline | none | Baseline numbers exist for the current run |
| 1 | Truth in the eye: lag-corrected pose tags, real degrees per pixel, clip from settled sharp frames | `GAZE_SETTLED_CLIPS` | Blurred clip frames fall from 42% to under 5% (eye probe). `voice_scan.py` no worse |
| 2 | Fixation owner and rhythm, targets still from the old lottery but only between captions; overlay replaces drift; "stay" becomes real | `GAZE_MODE=fixation` | Head displacement across a caption call falls from a median of 15-23 degrees to under 2; holds of 1.5 s or more rise from 9% to over 80%; commanded path falls from about 750 degrees a minute by an order of magnitude |
| 3 | Follow-up turn in shadow: asked and logged, not acted on | `GAZE_FOLLOWUP=shadow` | Added time about 0.5 s; miss rate known; spread of answers known (not all "stay", not all one region); voice unchanged |
| 4 | Follow-up acts; move line in the cue; lottery, LOOK/EXPECT ask, nudge and mention weighting retired | `GAZE_FOLLOWUP=act` | Share of head moves chosen by the model rises from 16% to a clear majority; decision-to-arrival falls from a median of 18 s to under 3 s; no LOOK/EXPECT tokens exist to leak; "narrates its own looking" does not rise above the 7% of Dec 18 |
| 5 | The fovea: after a move the next call also gets a crop of the fixated region (the close-look path already builds crops); detector box re-centres the target | `GAZE_FOVEA` | Captions after a move mention something in the fixated region more often than before (count by hand on a sample) |
| 6 | Person reflex rework: error-based following, no cap, no look-away, no search sweep | `GAZE_PERSON_REFLEX=v2` | Aware entry/timeout cycles fall from about 85 an hour to zero; presence adjudication results unchanged on a day with visitors |
| 7 | Room map: persistent per-place reference views, feature-based registration | `GAZE_ROOM_MAP` | "Something here is different" survives a restart; pointing "further left" lands where expected |

Stages 1 and 2 fix most of what a visitor sees and need no new model behaviour. Stage 4 is where the old code paths are removed in the same commit, per the handoff directive, and `docs/runtime-map.md` is updated.

## 7. Decisions that are the artist's

1. **Pointing or naming.** Should the private question let the model point into the picture (no names offered, my recommendation), or choose among named things?
2. **Every caption, or less often.** Asking after every caption gives about 250 decisions an hour at half a second each. Asking only after a fixation has lasted some time is calmer but less its own.
3. **How much sway.** The amplitude of the mood overlay: enough to feel alive, small enough to keep the picture sharp. This needs your eye on the rig.
4. **The reflex.** Should a person arriving always take the head, and what happens to the thought in flight: shown as it is, held, or dropped?
5. **The wording** of the move line, the duration line and the private question.
6. **Whether its own name for what it sees** (the second follow-up field) should be the label used in cues, replacing detector terms there.
7. **Crowds.** With several people, who gets the head first, and may the model look away from a person who is addressing it?
8. **Caption timing.** Is a 2 to 3 s wait after each move acceptable?

## 8. What I could not verify

- Whether the follow-up's cache reuse survives real conditions (another call type in between); the coordinator flagged the same.
- Whether `grammar` works together with image input on this build was not tested by me; the coordinator's measurement suggests it does.
- How well this model points on a coarse grid.
- Whether the px/deg mismatch is the lens or the servo travel.
- The real effect of the absolute-angle tracking law on the rig (read in code only).
- Servo travel time and settle time for a 30-degree move.
- The "12 of 44" and "5-9%" figures from earlier notes; my counts are in section 1.
- All web sources below were gathered by a helper agent; I did not re-read them.

## Sources for related work

- LaMI: https://arxiv.org/html/2401.15174v4
- AdaFocus / ZoomEye: https://arxiv.org/html/2603.00171v1, https://arxiv.org/abs/2411.16044
- Saccadic suppression on a robot head (Avelino et al.): https://vislab.isr.tecnico.ulisboa.pt/wp-content/uploads/2016/09/avelino2016bica.pdf
- Inhibition of return and scene viewing: https://pmc.ncbi.nlm.nih.gov/articles/PMC5390002
- Mosaics from a rotating camera: https://www.doc.ic.ac.uk/~ajd/Publications/lovegrove_davison_eccv2010.pdf
- llama.cpp server (grammar, `n_probs`, `cache_prompt`): `~/llama.cpp-38/tools/server/README.md`
