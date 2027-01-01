# Runtime Map — what is actually live

**PRIMARY MODEL (Aug 19 2026, artist ruling): Qwen3.8-27B — the CODE DEFAULT
(bare `python machine.py` boots it; utils/llama_server.py pins, run_38.sh =
same stack explicit). ComfyUI auto-launches at boot if port 8188 is silent
(utils/comfy_launcher.py — detached, survives restarts, log
event_log/comfyui.log).** —
"no point iterating for an outdated model." All prompt/gate tuning targets
3.8 from here; 3.6 (`run_27b.sh`) is a parked arm. Known 3.8 deltas: stronger
document-follower (trips format-shaped gates more — audit what gates discard
before judging it), bare-clock-stamp admission fix already in, verbosity
retuning (STREAM_CONSOLIDATE_CHARS) still open.

Last verified: June 12, 2026 (branch: rebuild/north-star); dead-code entries
updated July 7, 2026 (handoff cleanup pass).
This is the maintenance view: every line the model sees, where it comes from,
and which subsystems are healthy, weak, or dead. Update it when wiring changes.
The audit habit that produced it: features fail SILENTLY here — always check
the event log / state files for evidence a subsystem is producing output,
don't trust that code existing means code running.

## NEW Jan 1 2027 — the setup utility (BIOS-style settings menu)

`./settings.sh` (= `python tools/settings_tui.py`): a keyboard menu in the
terminal (stdlib curses, works over SSH). Pages: Voice, Experiments, Gaze, Mood
and body, Drawing, Model server (73 settings, each with a plain description,
its default and limits), plus Advanced (every config value, read only) and
BIOS actions (save, save and restart machine, discard, load defaults). Safety
rails are not in the menu (`tools/settings_schema.py` LOCKED).

Saved to `config/settings.json`, which holds only what differs from the
defaults. `config/settings_file.py` applies it twice: into the environment at
the top of `config/config.py` (env-read settings, derived values, and modules
that read the environment directly) and onto the module at the end (plain
constants). A variable exported in the shell still wins. The mood dials of
`mood/situation.py` now have `config.py` entries (`MOOD_*`, same defaults).
Checks: `python tools/settings_tui.py --check` (menu against config.py),
`python debug/test_settings.py` (the file reaches the machine, 11 cases).

## REMOVED Jan 1 2027 — the prompt panel

Artist: the panel never really worked; a new one may come later. Removed
`prompt_panel/` (server on :8770 + index.html), the registry's STORES and PASSES
tables (panel-only metadata, ~430 lines) and the override machinery
(`config/prompt_overrides.json`, `set_override` / `clear_override` /
`_load_overrides`). The one live override, `genre.hybrid`, is now the registry
text, so all 157 fragments return exactly what they returned before (checked).
Edit `captioner/prompt_registry.py` and restart. `validate_override` is now
`validate_fragment_text`. Older entries below that mention the panel or the
override file describe the past.

## CHANGED Jan 1 2027 — the live settings are the defaults (system map step 1)

A bare `python machine.py` used to run a different machine from the launcher:
legacy gaze, the engine mood on the body, the pre-Dec-8 voice, and llama-server
without `--parallel 1` (the Oct 19 OOM fix). The 17 switches from
`start_impostor.sh`'s VOICE_ENV are now the defaults in `config/config.py`
(`GAZE_MODE=fixation`, `GAZE_FOLLOWUP=act`, `GAZE_SETTLED_CLIPS`,
`MOOD_BODY_SOURCE=situation`, `AROUSAL_TEMP_SPAN=0`, `CAPTION_NUM_PREDICT=110`,
`CAPTION_THINKING` with types drift_turn/wander_hop/memory,
`CAPTION_FELT_WORDS=false`, `CAPTION_IDENTITY_LINES=false`, `CAPTION_VIEW_TIME`,
`QUIET_SUBTRACTION`, `PHANTOM_PRESENCE_GATE=false`, `STREAM_WINDOW=8`,
`DECIDE_EVERY_N=8`, clip CRF 16 / veryfast), `LLAMA_EXTRA_ARGS` defaults to
`-fa on --parallel 1`, and a bare boot with no display sets
`QT_QPA_PLATFORM=offscreen`. Checked by dumping all 549 settings with and
without the launcher's environment: identical; the launcher's own values are
unchanged. `start_impostor.sh` keeps VOICE_ENV empty, for one-run variants.
Tests that exercise switched-off options now set those options themselves
(`test_phantom_presence`, `test_standing_facts`, `test_tedium`).

## LIVE Jan 1 2027 — the body moves by the situation mood; the camera glances again, sparingly

Artist: organic movement back in the camera, mood dependent and sparing (the
picture must stay sharp for the model); the mood needs more variance (chaos,
randomness, outside factors, sometimes more sensitive); waking should set an
initial state.

- **`MOOD_BODY_SOURCE=situation`** (launcher; config default `engine`):
  `machine.body_emotion()` / `body_arousal()` feed the gaze (physics, sway,
  micro-glances), the breathing and the kinetic bus (temperament and its
  movement sampler) from `mood/situation.py` instead of the mood engine's
  read of the captions plus a slow sine. The voice does not read it.
- **`mood/situation.py` now has:** an Ornstein-Uhlenbeck wander on both axes
  (`MOOD_WANDER_V/A` 0.12, tau 900 s; four flat hours in test span arousal
  0.09-0.48); a temperament per calendar day, sensitivity and volatility
  (log-normal, 0.55-1.8, logged as `mood_temperament`) scaling event terms and
  the wander; a time-of-day arousal curve (`MOOD_DAYCURVE`, peak mid-afternoon);
  a waking state (`awaken`, logged `mood_awakening`: last valence carried over,
  fading over `MOOD_WAKE_CARRY_H` 12 h, plus an arousal jolt growing with the
  time dark, scaled by sensitivity, plus noise); labels and body states change
  only after holding `MOOD_LABEL_HOLD_S` (60 s). Body states mapped from (v, a):
  energized_engaged, alert_curious (also after a scare), calm_observant,
  quiet_detached, withdrawn_distant.
- **Micro-glances** (`vision/gaze.py` `MICRO_GLANCE`, `GAZE_MICRO_GLANCES`,
  `GAZE_MICRO_RATE_MULT`): small glances off the resting point, quick out,
  0.6-2 s dwell, slower back; 0.5-6 a minute and 1.5-4 degrees by body state.
  Only while the head is free between looks and resting; never while a look is
  held or a person followed; a look that begins mid-glance pulls it back and
  `settled_for()` waits for the return, so clips stay settled.
  Test: `debug/test_fixation.py`, `debug/test_situation_mood.py`.

## CHANGED Jan 1 2027 — person mode survives looking down; the gaze knows someone is out of view

Run 4d383f04 (Jan 1): the presence belief held from 15:52, but the head was low
on 42 of 78 looks (the private follow-up often chooses "down"), and
`determine_prompt_mode` put looking down before the belief, so person mode
(relational) ran on 4 of 63 captions, its dosed question 0 times, and the gaze
never saw a face.

- `determine_prompt_mode`: an adjudicated belief now returns "relational"
  before the looking-down rule (reverses the Sep 4 ordering; raw detections
  still cannot make relational mode; `debug/test_phantom_presence.py`).
  Risk kept in view: the belief itself is the unreliable part (see
  `docs/presence-redesign-dec30.md`).
- `vision/fixation.py`: the captioner hands the belief in before each
  follow-up (`set_presence`). With someone believed present but out of view,
  the question adds "Someone is in the room, out of view." and offers `them`,
  which turns the head back to where a person was last followed
  (`gaze.chosen-them`: "You turned your eyes back to where they were.").

## SHADOW Dec 30 2026 — a mood caused by the situation; the read stops cooling the voice

Audit (Dec 30): the only mood input is the LLM read inside the compression
call, which reads the machine's own captions, so it is circular (since Nov 20
about 88% neutral, 75% settled; the caption mood scalar only ever took 0.25,
0.5, 0.54, 0.75). Its one live path to the voice, arousal -> caption
temperature, mostly COOLED it (settled ~0.83, drained ~0.76). The felt words
left the caption on Dec 18 (`CAPTION_FELT_WORDS=false`).

- **Test:** `AROUSAL_TEMP_SPAN=0` in `start_impostor.sh`: the read no longer
  moves caption temperature. (The felt loop's arousal -> token budget is
  untouched.) Compare "?" and "!" shares with the Dec 30 baseline: "?" 5-9%,
  "!" 0%.
- **Shadow:** `mood/situation.py`, ported from `utils/mood.py` on
  `rebuild/every-frame` (Sep 6). Valence/arousal with inertia (tau 600/300 s),
  pulled by the read and by the situation: hours awake, hours with no one seen
  (gaze sightings or the presence belief), stillness (`_world_change_ts`),
  night, refusals (`_loop_hits`, `_skip_streak`), a completed reflection
  (`reflection_loop.last_settled_ts`), a scare (a movement look after 10+ min
  with no one seen), someone in view. Label: neutral / flat / serene /
  frustrated / keen / on_edge. Ticked from `machine.py`'s mood thread; logs
  action `mood_situation` on a label change and every 5 min; state in
  `event_log/mood_situation.json`. Nothing reads it yet. Test:
  `python debug/test_situation_mood.py`.

## CHANGED Dec 30 2026 — counted seconds leave the stored lines

"37 seconds since i last moved" appeared at 16:04 (run 1e982c9b) with no
seconds in any prompt and no clock stamp from the server (patch confirmed
loaded), and became an opening template carried across restarts: in run
096d8f85, 5 of 20 captions opened with a count, and the saved stream tail and
recent memory held "25 seconds. nobody stood up", "105 seconds ago i was
asking", "45 seconds.". `utils/stream_form.stored_form` (used by
`_stream_push`, `MemoryMixin` memory entries and the saved-state restore)
drops a short leading count sentence and the numeral of any other count; it
also holds the Dec 21 collapse of doubled ? and !. Spoken and logged text is
unchanged.

## CHANGED Dec 30 2026 — the drawing holds its want by how strong it is

Artist: drawings have narrowed to single isolated objects (the cup, Dec 30).
No single-object rule is live; the subject came from a want said once eight
minutes before a startup-triggered drawing, which the stocktake repeated and
the intent shrank. In `stream_drawing_analysis` (`captioner/prompts.py`):

- `_want_line` states the want's weight as measured facts. Said once and not
  what started the drawing: `Once, {when}, you wrote: "{want}"`. Otherwise the
  old `Since {when}, you've wanted: {want}`, plus "You have come back to this
  want {n} since." (want ledger `affirmed`) and "This want is why you are
  drawing now." when the trigger reason was `desire`
  (`state_manager.drawing_trigger`, set in `drawing.py` when a trigger fires).
  Of 9 wants in the ledger, 8 were never affirmed.
- The intent asks for "the drawing", not "the one image".
- Left alone on purpose: the stocktake (artist: a "what's missing" question
  risks a binary), and pre-wipe drawing memory stays out.

## BUILT Dec 30 2026 — one owner for the head (gaze rework stages 2-4)

Switches: `GAZE_MODE=fixation` and `GAZE_FOLLOWUP=act` (both on in
`start_impostor.sh`; config defaults are `legacy` and `off`). Code:
`vision/fixation.py`, driven from `vision/gaze.py:_fixation_update`, which
`_update_gaze` calls after the drawing lock and instead of the hold branch and
the whole state machine. Test: `python debug/test_fixation.py` (simulated room,
closed loop, no servos).

- **One fixation** (kind `place` / `face` / `body` / `motion`, who chose it,
  since when). Drift, the glance lottery, the aware cap and look-away, the
  search sweep, stillness pauses and the concept nudge do not run in this mode.
- **Face reflex:** a face takes the head at once, during a caption too, and is
  followed by error from the picture's centre (the pose the frame was taken
  from, lag-corrected, plus its offset), dead zone `GAZE_FACE_DEAD_ZONE` + 0.4
  x face width, on the tracking spring. Lost: keeps looking there for
  `GAZE_FACE_GRACE_S`, falls back to a body if one is seen, else lingers
  `GAZE_FACE_LINGER_S` and rests.
- **Body:** captured after `GAZE_BODY_CAPTURE_S` of continuous sight, aimed at
  the top quarter, wider dead zone, softer spring (`BODY_PHYSICS`), let go after
  `GAZE_BODY_LINGER_S`. No fresh-arrival edge is used anywhere: the artist
  reports it retriggers all day with one person in the room.
- **Sudden movement:** with the head quiet for 1.2 s, a change confined to
  0.4-20% of a 96x54 picture against the view 0.3 s earlier, twice running,
  takes the head for `GAZE_MOTION_LOOK_S`; refractory `GAZE_MOTION_REFRACTORY_S`.
- **The model's choice:** after each caption, under the same inference slot
  (`utils/llama_server.arm_followup`, run inside `_query_native_video`), a
  private question with a grammar: `stay`, `them` (when someone is in view and
  not already followed), eight parts of the picture, `further left/right/up/down`.
  Applied when the hold is released. A part of the picture while following
  someone means leaving them be: faces not recaptured for `GAZE_IGNORE_FACE_S`,
  bodies for `GAZE_IGNORE_BODY_S`. Every answer is logged (action `fixation`,
  `followup`, with ms and cached tokens). Video captions only; never during a
  drawing.
- **Fallback wander** only when the follow-up is not acting (`GAZE_WANDER_*`).
- **Aware in private, sparing in the voice (Dec 30 late):** the private
  question now also says how long the eyes have been where they are, its own
  last few turns ("Lately: you turned toward the bottom; then your eyes went
  to someone") and how often it chose to stay (`GAZE_FOLLOWUP_MEMORY`). The
  caption gets, besides changes and duration edges, one plain standing line
  ("Your eyes are following someone.") only after `GAZE_STANDING_EVERY_N` (5)
  captions with no gaze line. Reason: with no standing gaze line at all the
  voice began inventing seconds ("37 seconds since i last moved", from 16:04,
  0 of 321 in the morning run), the same vacuum that produced invented angles
  on Oct 18; a line on every call is narrated back (Dec 8).
- **Quieter people (Dec 30 evening, after run 1e982c9b):** the face/body
  handover was already silent, but "Someone is in view…" came 9 times in 36
  minutes (each time the 2-minute ignore ran out after the model looked away)
  and the movement reflex fired every ~10 s on the person being ignored (37
  motion looks), undoing the look-away. Now a capture is announced only when
  nobody was seen for `GAZE_PERSON_QUIET_S` (180 s), its loss only if the
  capture was announced, and there is no movement reflex while a person is in
  view. First live numbers: follow-up 0.9 s median, 97% of the prompt cached,
  0 errors, answers spread (stay 3 of 9 in the first stretch).
- **What the caption is told** (registry `gaze.*`, one line, said once, cleared
  when a caption carrying it comes back): what took the head ("A face came into
  view, and your eyes went to it."), what it lost, its own turn ("You turned
  your eyes to the upper left of what you were seeing."), and duration edges
  while nothing changes ("You have been following them for two minutes." /
  "You have been looking here for ..."). `get_head_line` and the LOOK/EXPECT
  ask are off in this mode.
- **Picture directions are measured, not assumed:** the Dec 18 probe gives
  +4.0 px per +1 deg pan and +2.3 px per +1 deg tilt at 320x240, so what is on
  the picture's left is at higher pan and what is above is at higher tilt; one
  frame is `GAZE_DEG_PER_FRAME_W` 80 x `GAZE_DEG_PER_FRAME_H` 104 commanded
  degrees. **The spatial registry and `machine.py:1577` use the opposite pan
  sign with a 60 deg field**, so registry angles (and legacy "revisit" glances)
  are mirrored; `get_gaze_description` likewise calls higher pan "right".
  Untouched in this change.
- Grammar checked against the live server Dec 30 (text-only): answer
  constrained to the options.

## LIVE CHANGE Dec 21 2026 — the look while drawing sees the sheet

Run d6b7d6fb drew for twelve minutes and talked about the curtain and the
floor in a broken register ("That IS Figure B standing very close by
indeed?!"). Three causes, all in `Captioner._watch_drawing`:

- **Samplers.** The path still carried `repeat_penalty` 1.15 over the stream,
  which the caption dropped on Aug 28 (see Generation regime). It now uses the
  caption's own: `CAPTION_TEMP`, `CAPTION_TOP_P`, `CAPTION_MIN_P`,
  `CAPTION_REPEAT_PENALTY`, DRY over `CAPTION_DRY_LAST_N`.
- **The picture.** The drawing gaze leaves the sheet in the bottom quarter of
  the frame. The call now gets `drawing/sheet_crop.watch_crop(frame)`: the
  detected sheet plus room above it for the hand. No sheet found, or all
  G-code lines sent, means no call — which also ends the watch lines that
  ran on through the completion ritual with the eye already on the room.
- **The cue.** It was one fixed sentence every 20 s. It now reads, literally:
  "Your arm is drawing. It has been drawing for about seven minutes. About
  two thirds of its lines are on the paper. The picture shows the paper below
  you and your hand on it. Your hand covers some of the marks." The intent
  ("You set out to draw: …") rides the first look and every sixth after.
  Progress is `state_manager.cnc_progress`, written by `grbl_utils` every ten
  lines; the start is `state_manager.cnc_start_time`.

The cue text is inline, not in the prompt registry. Check:
`python debug/test_drawing_watch.py [frame.jpg --live 4]`.

Seen in the same run, untouched: the drawing fired five minutes after boot
with reason "startup" and no want; mood sat at its floor (0.25) for the whole
drawing; three captions in a row opened "Three days." off the wake-up line.

## LIVE CHANGE Dec 21 2026 (night) — the server no longer stamps a clock into every clip

llama-server's video reader (`tools/mtmd/mtmd-helper.cpp`) wrote the text
`[0m0.00s]` in front of the first frame of every clip, and again every 5 s of
clip. Nothing in this repo wrote it and no log here showed it. The model read
it and counted: "10s in", "20s since i last spoke" on 11 of 17 captions in run
86c5014c, and the "15 seconds is a long time" chant of Dec 18.

- **Patch** (local, in `~/llama.cpp-38`, saved here as
  `tools/patches/llama38-no-video-timestamp.patch`): the default interval is 0
  (no stamp). `MTMD_VIDEO_TIMESTAMP_MS=5000` in the server's environment
  restores upstream. Rebuild: `cmake --build build --target llama-server -j`.
  The pre-patch binary is `build/bin/llama-server.pre-dec21`.
- **Checked** on a test port with one 4-frame clip, asking the model to quote
  any text before the frames: upstream setting answered `[0m0.00s`, patched
  answered `none`.
- **Side effect, not understood yet:** the same clip is 1,068 prompt tokens
  patched against 1,589 stamped. The stamp was costing about a third of the
  clip's tokens, probably by splitting how frames are paired. Calls should be
  quicker; whether the picture reaches the model any differently is unmeasured.
- The saved window was cleared before the restart (13 of its 30 recent lines
  counted seconds); backup `event_log/system_state.json.pre-timeleak-reset-20261221`.
- The server still prefixes each clip with the word `Video:`.

## LIVE CHANGE Dec 21 2026 (night) — the eye stops before it looks (gaze rework stages 0-1)

Design and evidence: `docs/gaze-rework-dec21.md`. Switch: `GAZE_SETTLED_CLIPS`
(on in `start_impostor.sh`, off by default in config).

- **Hold.** When a caption comes due, `Captioner._eye_before_cycle` calls
  `vision.gaze.hold()`. The head stops where it is: `_update_gaze` returns
  early while held, so no drift, glance, aware tracking or search steers it.
  Drawing lock and the startup sequence still come first. The hold is released
  in `_eye_after_cycle` when `_process_frame` returns, or after
  `GAZE_HOLD_MAX_S` (45 s) if nothing releases it.
- **Settled clip.** The cycle waits until the commanded pose has been quiet for
  `GAZE_SETTLE_QUIET_S` (0.3 s), adds `GAZE_POSE_LAG_S` (0.5 s) for the picture
  to catch up, then waits for `VIDEO_NATIVE_FRAMES` frames taken after that
  (`frame_buffer.get_since`), up to `GAZE_SETTLE_MAX_WAIT_S` (4 s) in all.
  `_assess_scene` reads those frames, so the clip is a contiguous run from one
  pose. The still for the cycle is the newest frame after the stop. Cost: about
  2.5 s per caption at the buffer's 2 frames a second.
- **Lag-corrected tags.** `machine.py` tags each buffered frame with
  `gaze.pose_at(now - GAZE_POSE_LAG_S)` instead of the pose just commanded.
- **Stage 0 log, always on:** action `eye_cycle` per look — `moved_deg` (how
  far the commanded pose travelled between the start of the look and the
  words coming back), `held`, `waited_s`, `clip_frames`, and `sharp` (variance
  of the Laplacian per clip frame, now stored on every buffered frame).
- **Free window.** The head is left free for at least `GAZE_FREE_MIN_S` (3 s)
  between looks; without it, back-to-back captions re-held it at once and it
  never moved (run 86c5014c: 13 of 14 looks with 0.0 degrees of travel, seven
  of them starting with no wait).
- **Eased stop and sway** (`GAZE_HOLD_EASE_S` 0.5, `GAZE_HOLD_SWAY_DEG` 1.0):
  the head coasts to rest in the direction it was travelling instead of a dead
  halt, then sways slowly around the rest point (`HOLD_SWAY` in
  `vision/gaze.py` scales it per emotion state; tilt 0.7 of pan, out of
  phase). Fastest sway is about 0.6 deg/s, under a pixel in one exposure.
  `settled_for()` ignores the sway. Either setting at 0 restores the old stop.
- **Fixed Dec 30:** the free-window sleep ran after the look's start time and
  deadline were taken, so it ate 3 of the 4 s settle budget: in run 70dfb84c
  59 of 87 looks got no settled clip frames and fell back to the old picker,
  and `moved_deg` counted the free travel (median 20 deg). The sleep now comes
  first.
- **First live numbers (86c5014c, 14 looks):** travel during a look 0.0 degrees
  on 13 (the 14th outlasted the 45 s hold), every clip 4 frames over 1.6 s
  with no ego-motion flagged, settle wait about 2.5 to 3.9 s when the head had
  been moving.
- **Not done:** the registry's degrees-per-pixel (stored positions would need
  migrating), and everything from stage 2 on. The old movers still choose
  where the head goes between looks. Test: `python debug/test_gaze_hold.py`.

## LIVE CHANGE Dec 21 2026 (evening) — single marks in the stream; the memory beat fires once

- **`Captioner._stream_push` stores single marks.** Runs of `?`/`!` collapse to
  the first mark and runs of spaces to one, in the stored copy only. The window
  is what the next line imitates: the "?!" register of run d6b7d6fb survived a
  restart through the saved stream. Replay evidence, 6 samples an arm
  (`debug/test_stream_form.py d6b7d6fb drawing_watch`): that window gave 7
  doubled marks and 15 questions, the same text with single marks 0 and 6.
  Presence penalty is not the source: 0.6 against 0.0 from one live window, 8
  samples each, gave no doubled marks either way and the same lowercase run-on.
- **The memory beat is stamped when its call returns** (`last_memory_mode_time`).
  It was stamped with the cycle's start time; a call that waited minutes behind
  the drawing's GPU handoff left the stamp stale and the identical ask fired
  again on the next cycle (16:42 and 17:11). The second answer invented a woman
  opening the curtain.

Cache readings from the same evening (no code change yet):
- Captions reuse 0% of their prompt; 2,200 to 7,500 prompt tokens a call, read
  at about 1.35 ms a token (3 to 10 s), then about 36 tokens a second out.
  The clip is most of it: system prompt plus stream is 400 to 750 tokens, so a
  perfectly ordered prefix saves under a second a call.
- An identical image IS reused: the same request twice cached 2,681 of 2,685
  tokens. So a follow-up turn appended to the caption that was just made costs
  about half a second of model time (79 new tokens read, 2 written) and still
  has the clip in view. Constrained with `grammar`, it answers in one token.
- Most calls log `selected slot by LRU` and then save a 0.5 to 0.9 GB state
  into the server's RAM prompt cache, evicting the oldest: about 0.4 to 0.7 s
  between slot pick and launch against 0.06 s when the slot is reused. Whether
  that RAM cache ever pays (it may be what lets a follow-up survive an
  interleaved call) is not yet measured; do not pass `--cache-ram 0` blind.

## INSTRUMENTATION Dec 21 2026 — is the KV cache doing anything?

`python debug/cache_stats.py [--by-type]`. Live readout: `[CACHE]` one line per
caption, off with `LLM_CACHE_LOG=false`.

`cache_prompt` has been True since the stream landed (`llama_server.py:878`,
"the stream is a stable prefix — reuse the KV cache"). But a prefix cache ends
at the first CHANGED token, and the SYSTEM prompt sits at position zero and
MOVES — the mode elicitation, "You are between drawings at the moment", the
every-`IDENTITY_EVERY_N_CAPTIONS` identity dose, the persona. If it moves,
everything behind it is re-read however stable the stream is.

Nobody could say either way: only `_query_native_video` read `usage`, and only
to print it. The other three paths — including `_query_multi_image`, which is
the default under `VIDEO_MODE=multi` and therefore the hot caption path —
discarded it. All four now capture `usage.prompt_tokens` and
`usage.prompt_tokens_details.cached_tokens` via `_usage_tokens()` and pass them
to `log_llm_call`, which writes `prompt_tokens` / `cached_tokens` /
`cached_frac` onto the `llm_api_call` event.

**Why this is upstream of the voice, not a performance errand.** Prompt eval is
the cost that sets the 8s cadence, and that cadence is the likeliest reason
`CAPTION_NUM_PREDICT` is **38** — one or two sentences, 7,000 times a day, on a
27B with 16k loaded, while `REFLECTION_NUM_PREDICT` is 320 and the reflection
channel is the only one that has produced a real arc. North-star Principle 5
calls 80 tokens "relics of a 7B LLaVA"; 38 is below the relic. If the cache is
cold, the budget was cut to pay for re-reading the same self-description all
day.

**Reading the result.** Cold (<25%) → the prefix is being invalidated; the
proposed fix is a REORDERING, not a rewrite: order the prompt strictly by rate
of change — band 1 fixed for the session (situation, genre), band 2 changing a
few times a day (diary, lore, drawings, place), band 3 every call (image, last
thoughts, live event, drawing state, elicitation) — bands 1–2 in the system
message, band 3 in the tail where the ask already lives. Warm (>60%) → prompt
eval is not the constraint, the 38 cap is a choice to revisit on its own
merits, and the reordering is not worth the churn.

**Two caveats, both load-bearing.** The image cannot be cached and is the
largest single chunk (1024–2048 tokens vs ~500 of self-context), so the direct
saving is modest — the value is that the cached band can then grow cheaply,
which is what makes Principle 5 affordable. And `STREAM_WINDOW = 24` is a
SLIDING window: appending is cache-friendly, but dropping the oldest entry
changes the prefix, so a sliding window is cache-hostile by construction. Let
it grow and trim rarely.

**Do not conclude that identity should therefore ride every call.** Aug 22
measured the opposite: identity on every frame became a standing instruction
("I invent imaginary critics…" ~180×/night elicited invented observers, which
the distiller then confirmed off the machine's own echo). The cached band wants
to be a library — dated past thoughts, diary entries, the drawing record — not
a standing self-description. Material can sit there permanently without
becoming an order; a trait line cannot.

## LIVE CHANGE Dec 18 2026 — the subtraction run

Launched from `start_impostor.sh` (the switches default to the old behaviour in
`config/config.py`; only the launcher turns them off):

- `CAPTION_THINKING_TYPES=drift_turn,wander_hop,memory`: the caption and its
  reroute no longer think first. Over Dec 8–18, 85–90% of caption thoughts ran out
  of budget, 22–32% of replies were stubs under 45 characters, and ~60% of the
  hidden thoughts called the input "the user".
- `CAPTION_FELT_WORDS=false`: no `monologue.felt-frame` ("Right now: X.") in the
  frame and no "X, then Y." in the cue (`prompts.py` §5). The felt read still runs
  and still modulates sampling (`FELT_SAMPLING_ENABLED`).
- `CAPTION_IDENTITY_LINES=false`: no `monologue.self-thought`,
  `monologue.self-question` or `monologue.name-wrap` on caption calls. Reflections
  still carry the name.

Memory reset 17:39 (backups `*.wipe-bak-20261218_17*`); `force_memory_reset.py`
now also prunes monologue-promoted vocabulary ("kid", "striped sweater" were
detector terms learned from the voice). First boots get a literal arrival look
(`awakening.arrival-*-first`). After a turn the head line says how long since it
last looked there, never sameness (`_view_verdict_line`); "you hadn't looked this
way before" is gone. Eye probe (`debug/eye_motion_probe.py`, 30 min): 42% of buffer
frames blurred, holds of 1.5 s or more 9% of the time, the camera follows the command
one buffer interval (~0.5 s) late, 4.0 px/deg pan and 2.3 px/deg tilt (60° nominal
is 5.3), so frame pose tags are early and the HFOV or servo travel is off.

Artist ruling (Sep 5, restated Dec 18): **time passing is change.** The caption
frame carries no duration at all; the Oct 18 ablation (`CAPTION_DURATION_LINES=false`)
removed the stasis counters and nothing replaced them. First piece built, logging
only (`CAPTION_VIEW_TIME=false`): the spatial registry keeps per-term visits
(`visit_start`, `prev_visit_end`; `view_time()`), and `prompts.get_view_time_line`
works out, once per event, "Looking at the {term} again after {away} away." (after
`VIEW_AWAY_MIN_S` out of view, never across a restart) or "You have been looking at
the {term} for {held}." (at `VIEW_HELD_EDGES_S`), plus " You first saw it {when}."
for earlier days. Every event is logged (`action: view_time`, `[⏳]`), so how often
each would be true can be read before it reaches the caption. With the switch on,
"A while's passed." stops. Test: `debug/test_view_time.py`. Still to come: company
("alone since…"), the want's age, the clock.

Dec 18 evening, after the first logged run (26e3e246): **ON** (`CAPTION_VIEW_TIME=true`
in the launcher). The run without it invented its own clock in digits from an empty
cue ("15 seconds is a long time to just be looking at a bucket", then "21 minutes…
24 minutes…"), which the stream and the reflections amplified. Redesigned before
switching on: one subject (the chosen look, else the term nearest the centre — the
detector now stores `fw`/`fh` with its boxes), "The {term} has been in view for
{held}." (not "looking at": the wide lens keeps ten things in frame), at most one
spoken line per `VIEW_TIME_MIN_GAP_S` (240), and `VIEW_ROOM_RETURN_MIN` (3) returns
together become "Looking at the room again after {away} away." The memory beat no
longer asks "has your sense of it changed?" (it scripted "I used to think… but now…"
ten times in two hours; `memory.ask-real` is now "A thought or two about it, in your
own words."), its age is the day in words ("first noticed earlier today"), and the
stacked "A memory is surfacing…" system line is gone.

Same evening, first spoken line lost: the cue carrying it was rejected as a repeat
and rerouted to a memory beat, while the line had already started its quiet gap.
Now a line is only *offered* (`_view_time_pending`); it counts as said when the
caption whose cue carried it (`_cue_view_line`) is admitted to the stream
(`Captioner._view_time_confirm`, called after `_stream_push` on the main path),
and an unconfirmed line is offered again for up to two minutes. The memory beat's
fallback "this place — you've been here before" (said to a fifteen-minute-old
machine) is now "this room, which you first saw {when}" from `lifetime_state`.

## LIVE CHANGE Dec 8 2026 — the numeral gate covers the name slot

Tests: `debug/test_invented_numerals.py`. Artist, after a week's running:
*"I note its still assigning numbers as names."*

Fourth occurrence, and the first the gate already existed for. Two independent
holes, both closed:

**1. Three of four ledger write paths were ungated.** `utils/lore_ledger`
applied `refuse` to `note_reverie` only. `note_name`, `note_lore` and
`note_question` had no gate, and the distiller hands all three
(`context_compression`, the `LORE_ENABLED` block ~line 968). The self-name is
the worst of them: a numeric name becomes the standing name, read by
`prompts.py:182`, `prompts.py:1128`, `captioner.py:3838` and the compression
state, and rides the identity dose as `monologue.name-wrap` — "You call
yourself 1928."

**2. Even gated, a bare `1928` passed.** The sentence patterns require company
(a verb, a possessive, a pair, a grounding box) and the bare-subject case is
anchored on TRAILING punctuation — `(?:^|[.!?]\s+)\d{3,4}\s*[,.]`. `note_name`
runs `.strip().strip(".\"'")` first, removing exactly the punctuation the
pattern needs. So the gate could not have caught a name even where it was
called. `_BARE_NUMBER` in `utils/invented_numerals` closes it: a stored string
that is nothing but a number is never content in any of these stores. Two
digits up, where the sentence patterns need three — a whole string cannot be a
count in a clause.

`debug/test_invented_numerals.py` section [3] asserts gate coverage against the
module source, so a new write path added without the gate fails a test instead
of a run. That is the actual regression here: one of four paths was gated and
it went unnoticed for six weeks.

**Known limit, asserted deliberately in [4]:** a number in OBJECT position is
not caught ("Who is 1928 and why?"). The only pattern that would catch it is
verb+number, which is every legitimate count in the corpus — "holds 200",
"counted 104", "been 1928 days". Second-order anyway: a question about 1928
requires 1928 to have been stored as somebody first.

**Existing state is not cleaned by this.** The gate is write-path only ("a
thing that was never stored needs no purging"). A numeric name already in
`event_log/lore_ledger.json`, `machine_identity.json` or ChromaDB stays until
purged — `debug/purge_numbered_people.py` and `debug/purge_chroma_numerals.py`,
with machine.py stopped (never edit identity state under a live process).

**Note against Nov 30:** that change made threads affirm by meaning and made
faded threads recoverable, so a numeric thread that got in is now *harder* to
lose than it was. The gate had to come with it, and did not.

## LIVE CHANGE Dec 1 2026 — the detector's names reach the voice

Design: `docs/perception-to-voice-dec1.md`. Tests:
`debug/test_unnamed_object_line.py` (detector stubbed; no YOLO or camera).

Artist: the object detection "is kind of half baked… all it does is assign a
select room of about 5 labels to objects that are adjacent."

**The five labels were the overlay cap.** `get_detections_for_drawing()` had ONE
consumer in the codebase — `machine.py:1759`, the magenta-box preview loop —
capped at `OPEN_VOCAB_MAX_BOXES` (4), best-per-term, hidden once the gaze drifts
6°. That display cap was the detector's only reader of NAMES.

**The circuit was closed.** voice → concept → `vocab_promotion.set_vocabulary`
→ detector → `spatial_registry` → gaze glance → voice. Every arrow live, and
none running back: the three places detections touched the caption frame
(absence event, `caption.investigate`, `verified_recently_matching`) are all
meta rather than naming, and `get_familiarity_line`'s labels come from ChromaDB
concepts extracted from caption TEXT. So the detector could only confirm words
the monologue had already produced. Seed vocabulary 16 terms; promotion only
adds nouns the monologue already repeats.

**`caption.unnamed`** is the return path: one term in view the recent stream has
not named, stated plainly.

| what | where |
|---|---|
| uncapped term accessor | `open_vocab_detector.get_terms_in_view()` |
| shared attestation | `_best_per_term_in_view()` — extracted from `get_detections_for_drawing`, so the overlay and the voice cannot drift apart on what "in view" means |
| the line | `prompts.get_unnamed_object_line`, in `build_situational_line` under `if not parts` — the quietest fact there, never displaces a person or a change |
| dose | `UNNAMED_OBJECT_EVERY_N` 5 cycles, `UNNAMED_OBJECT_MIN_CONF` 0.30, `UNNAMED_OBJECT_TERM_COOLDOWN` 900s |

Bare wording on purpose (`"The {label} is in view."`) — the novelty is in the
selection, and any "you haven't mentioned it" phrasing invites compliance and
makes it an inventory. Under-fires on purpose: a term is treated as named if ANY
of its words (>3 chars) is in the stream, so "basket" suppresses "wire basket".

Off: `UNNAMED_OBJECT_LINE_ENABLED=false`.

**Known tension, NOT addressed (see the design note).** The two eyes are
inverted: YOLO-World reads the full frame on its own CPU pass, while the VLM's
caption image follows attention down to `ATTENTION_IMAGE_TOKENS_MIN` = 256
against the ≥1024 Qwen-VL needs for grounding. The accurate eye was mute; the
talkative eye is squinting. Deliberate trade (`attention.py`), but it means
discovery is hardest when the machine has most time to look.

**Also queued:** `label_audit` only audits terms with `LABEL_AUDIT_MIN_HITS` (5)
— i.e. already in the vocabulary — so it refines names instead of finding
objects. Pointing it at unmatched regions turns its existing one-call-per-ten-
minutes into the discovery channel. That is the bigger of the two remaining.

**Ruled out:** burning text into the camera frame (imprinting; 3.8 is a stronger
document-follower and would transcribe; and the frame passes through ControlNet
into the plotted drawings). Same information as prompt text costs none of it.

**Not runtime-verified** — no YOLO weights, camera, chromadb or GPU in the
container the change was written in. The stubbed tests pass and three of five
neighbouring suites still pass (two need cv2); `get_terms_in_view` against real
detector output has never executed.

## LIVE CHANGE Nov 30 2026 — the lore ledger stops selecting against development

Design: `docs/arc-organs-nov30.md`. Inspector: `python debug/lore_stats.py
--threads` (reads `event_log/lore_ledger.json`; first consumer of
`thread_stats`). Tests: `debug/test_lore_ledger.py` section `[1c]`.

The artist's report was that names and theories "never last and fold into a
more meaningful long term narrative". Cause, in `note_lore`: extend-or-open was
decided by content-word Jaccard at 0.25, which a restatement in similar words
CLEARS and a telling that has DEVELOPED does not — so a theory that moved
opened a rival and evicted something. Permanence for repetition, eviction for
change, in the organ meant to hold arcs. Oct state: 536 threads, 527 faded,
496 never affirmed, 58% never surfaced once.

Four parts, one change (each inert alone — see the design note's §1.4):

| what | where | note |
|---|---|---|
| affirm by MEANING | `lore_ledger._affirm_target_locked` | cosine on chroma's default embedder ≥ `LORE_AFFIRM_SIMILARITY` (0.55); candidates are threads of ANY status, since a restatement in the machine's own words is its own vote; **fails open to the original Jaccard test** whenever the embedder is unavailable (`_embed` returns None and latches dead) |
| a faded thread is recoverable | `note_return`, `note_return_by_overlap` | `faded` wakes to `alive` like `dormant` already did, and the overlap scan no longer skips it |
| the caption line reaches further | `thread_pool` → `prompts.get_lore_line` | was `alive_threads(3)` sorted by `last_ts`, i.e. the three most recently touched; now `LORE_THREAD_POOL` (5) alive plus **at most one revived FADED** thread, least-surfaced first |
| the line can say what the thought USED TO BE | `caption.lore-arc` | every `LORE_ARC_EVERY_N`-th (3rd) lore line shows the oldest `history` telling beside the current one; affirming has always written history and nothing ever read it |

**DORMANT is deliberately excluded from the revived slot, and `pick_seed` is
unchanged.** The two exits are not alike: `dormant` means offered
`LORE_THREAD_PRUNE_OFFERS` times and ignored, and the Sep 13 ruling is that
only the machine wandering back revives those (`debug/test_lore_ledger.py`
encodes it — an earlier draft of this change broke that test by widening
`pick_seed`, and was reverted). `faded` means evicted by cap pressure, which
58% of threads met without ever being surfaced once; those never had a chance,
and the revived slot is for them.

`LORE_THREADS_MAX` 6 → 10, now env-tunable. `_content_words` stays — still used
by `note_return_by_overlap`, `question_for`, and the Jaccard fallback.

Baseline arm (reverts all four without touching code):
`LORE_AFFIRM_BY_MEANING=false LORE_THREADS_MAX=6 LORE_THREAD_POOL=3 LORE_ARC_EVERY_N=0`

**Not runtime-verified.** Written in a cloud container with no chromadb, cv2 or
GPU: the Jaccard fallback and every lifecycle path are covered by the tests
above, but the embedder path has never executed and `black`/`isort` were not
run. First live run: check `[🧠] memory surface (lore)` lines for the arc form,
and `lore_stats.py` for `affirmed` rising against `opened`.

## LIVE CHANGE Oct 18 2026 — the duration/self-fact ablation (Phase 1 of the diary layer)

Measured first: `docs/stationarity-oct18.md`. The monologue is a **stationary
process**, not a plateau — the word-frequency cosine between the first and last
6-hour window of the 92-hour run (f5cbdb1c) is **0.992**, and on one unchanged
model the lexical range fell 3814 → 1644 unique words per 60k caption tokens
between mid-August and October. Design that follows from it:
`docs/diary-memory-design-oct18.md`. Standing metrics: `debug/diary_metrics.py`.

**Three switches in `config/config.py`, all defaulting OFF, all reversible by
env var.** This is an ABLATION: the implicated mechanisms are off with nothing
in their place, so the diary layer that follows has a clean baseline to beat.

| switch | what stops reaching the model |
|---|---|
| `CAPTION_DURATION_LINES=false` | the stretch line (`get_unchanged_line`), the head hold (`_head_line_from`), the felt-arc STEADY half, the want-arc tail, the room tenure (`get_tenure_line`), the drawing age for every mode but awakening (`get_last_drawing_age_line`), and the awake-duration inward anchor (`captioner.py` ~2573) |
| `COMPRESSION_SELF_FACT_SLOT=false` | the `NEW ABOUT ME:` ask AND the `What you already know about yourself:` read-back, stripped from `compression.user` by `_drop_ablated_slots`; `_absorb_self_note` no longer runs, so `self_notes` and the durable ledger stop growing (files kept) |
| `COMPRESSION_REPEATING_SLOT=false` | the `REPEATING:` ask, `_absorb_loop_notice`, and source 2 of `build_loop_notice_line` (a stale notice from a pre-ablation run cannot fire at boot) |

**Still live, deliberately** — the distinction is *a thing that happened, with a
date* versus *a counter of how long nothing has happened*:
`caption.last-event` and its pass variants, the rare-arrival cues, the blink
line, the felt-arc **TURN** (a tenor that CHANGED is an event, and the emotional
arc is what the diary is meant to make legible), `monologue.self-thought`, the
awakening gap, the time-of-day inward anchor, and the echo-gate source of the
loop notice. Compression keeps `ROOM`, `EVENT`, `PLEASANTNESS`, `ENERGY`, `FELT`
— the felt-state system consumes those and was not touched.

**This reverses a Sep 11 ruling on purpose** ("the appropriate data should reach
every single call"; `build_standing_facts`: "the recitation risk is accepted and
measured, not dosed away"). It was measured: duration lines rode **100%** of
October caption calls at **2.93 per call** out of 6.9, and the top October
6-gram was "days is a long time to". If the stretch line is missed, note that it
was the best-written of the ablated lines — it may deserve to come back dosed
rather than standing.

The affected debug tests (`test_standing_facts`, `test_stretch_line`,
`test_time_and_loop`, `test_agency_round`, `test_felt_arc`) now assert the new
default AND still exercise each mechanism with its flag flipped on, so the
September rulings stay testable.

## Known failure, SOLVED Aug 9 — the 27B was running on the CPU

Runs went off a CLIFF, not a slope: healthy for ~20 minutes, then EVERY call
failed for the rest of the run, always starting just after a drawing cycle.
The two calls per hour that got through took 34.8s and 58.8s against a 60s
timeout — so nothing was hung, generation had simply collapsed to ~2 tok/s.

`ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected`
in `event_log/llama_server.log`, on every recent server start. llama-server was
loading the whole 27B into system RAM (23.5GB RSS, 1300% CPU, 0 MB VRAM) while
the GPU sat idle. Cause: **ultralytics implements `device="cpu"` by setting a
PROCESS-GLOBAL `os.environ["CUDA_VISIBLE_DEVICES"] = "-1"`** and never restoring
it (`utils/torch_utils.py:185`). The open-vocab detector (Phase 1, Aug 5) calls
that every 4s, so from its first pass onward every subprocess machine.py spawned
inherited "-1". The cliff lands after a drawing because a slow call trips the
wedge watchdog, the watchdog restarts llama-server, and the NEW server is the
one that inherits the poisoned env — which is also why it never recovers and
why "restart fixes it" only worked when the restart beat the first detection.

Fixed in two layers: the detector restores the variable itself
(`_cpu_without_hiding_the_gpu`), and `start_server` hands the child the
`CUDA_VISIBLE_DEVICES` captured at import rather than whatever an imported
library has since done to `os.environ`. `_warn_if_running_on_cpu` now reads the
server's own startup lines and says so loudly — this presented as "healthy but
slow" because a CPU-loaded server answers `/health` perfectly.

NOTE the related weakness this exposed: `ensure_server_up()` returns True as
soon as `/health` answers, so a crippled-but-responding server is declared fine
by the recovery path. `/health` is a liveness check, not a health check.

## Known failure, SOLVED Aug 5 — the stderr pipe

`llama-server` was started with `stderr=subprocess.PIPE` and nothing in the
codebase ever read it. The pipe buffer is 64KB; the server logs every request;
once full, the writing thread BLOCKS in `write()` and generation stops while
`/health` keeps answering from another thread. That is the "hangs mid-generation
but health is ok" failure the wedge watchdog was built for, and the artist's
description exactly: works for a while, then hangs forever, restart fixes it.
Multi-image looked guilty only because it is the chattiest path, so it filled
64KB fastest. Measured at 20-53 timeouts/hour on every 27B run since Aug 1.
Fixed: stderr goes to `event_log/llama_server.log` (rotated at 50MB), which also
gives the server's own account of any future failure. Reproduced and verified
in isolation — an unread PIPE blocks, a file does not.

## Known failure, SOLVED Aug 12 — the clock step (RTC ~53 days fast)

Run 980f6e82 booted while the clock still read October (dying RTC battery),
NTP stepped it back ~51 days two minutes in, and every `now - last_X`
interval gate froze — the machine would have sat silent until October.
Guard: `utils/clock_guard.py`, called first thing in machine.py BEFORE any
project import can write a timestamp. (1) Boot: if NTP is active, unsynced,
AND a network route exists, wait up to `CLOCK_SYNC_MAX_WAIT_S` (45s, env) for
the step to land before the run starts; offline exhibitions have no route and
start instantly on the local clock (a stable wrong clock is internally
consistent). (2) Runtime: wall-vs-monotonic jump watch (`CLOCK_JUMP_ALERT_S`
30s, env) — a step prints a banner + ERROR event naming the remedy (restart,
then `debug/sanitize_future_timestamps.py`) and nags once a minute until
restarted. NTP slewing never trips it. Proof: `debug/test_clock_guard.py`.
Real fix remains a new RTC battery.

## The caption loop (breathing cadence: 4s live / 7s normal / 12s after 2 quiet min)

```
camera frame (~30fps)
  ├─ YOLO + ByteTrack (person bbox, track id, count)     [perception/object_detection.py]
  │    cadence 0.1s person-present / 1.5s idle (config); bbox = sticky track id, not per-frame argmax
  │    model yolo11m-pose since Aug 25 (yolov8m July 10 before it) — a person-verdict now
  │    needs a COHERENT SKELETON (≥5 confident keypoints over ≥2 of head/torso/limbs,
  │    YOLO_SKELETON_*): mannequin heads, the face cast, hanging legs, and the machine's own
  │    arms produce no candidates at all (verified debug/test_pose_gate.py). Known hard case
  │    that geometry cannot refute: the life-size sweater doll — full humanoid skeleton
  │    (12 kps, 3 regions) — that one belongs to the adjudicator + effigy stillness
  ├─ Face DNN (face bbox)                                 [machine.py]
  │    tracking dead zone scales with face size (config FACE_TRACK_*) — close faces used to
  │    drive servo hunting ("bobbing") that blurred captures; tracking physics now ~critically damped
  ├─ frame_buffer.push(frame, detection-snapshot)         [machine.py → captioner/frame_buffer.py]
  │    snapshot: face?, person?, count, track_id, pan/tilt, person_angle, ego_motion
  └─ captioner._process_frame                             [captioner/captioner.py]
       ├─ _assess_scene → salience verdict (FIRST)        [captioner/captioner.py]
       │    scene motion OR arrival OR eye-contact onset OR WORLD CHANGE → _salience_hot
       │    world change (Sep 3, supersedes July 26 single-slot view replacement): per-pose
       │    64px references (vision/pose_view_memory.py, WORLD_POSE_* knobs) — same-pose
       │    change (bumped camera/lights-out) AND change found on RETURNING to a view
       │    ("It's different here from when you last looked this way"); world_changed →
       │    episodic log (new unchanged-clock anchor); confirmed-unchanged looks →
       │    world-verified stillness → boredom (capped 0.6); saccade/ego frames never
       │    compared; stale refs re-baseline silently. Test: debug/test_world_anchor.py
       ├─ build_simple_caption_prompt  → USER PROMPT      [captioner/prompts.py]
       │    salience hot → interior lines stripped (present only)
       ├─ get_monologue_system_prompt  → SYSTEM PROMPT    [captioner/prompts.py]
       ├─ video decision + motion framing                 [captioner/captioner.py]
       └─ query_model_video / query_model → caption
            └─ post: concept match → activation → compression.add_caption
                     → observation store (after_monologue)
```

Verify salience in logs: every CAPTION entry carries `salience_hot` and
`caption_interval`.

### Generation regime (Aug 28 — the long/rambly/unpunctuated diagnosis)

Measured on run 640cb96e (1532 captions): 70% of caption responses ended AT
the token cap (the model near-never stops on its own — so the cap IS the
length; median 67 words, p10 32, and "a short thought" was impossible);
median 6.8 sentence marks per 100 words with 52 fully unpunctuated captions
(repeat_penalty 1.15 taxes every repeated token, and prose's most-repeated
tokens are the period and comma — the "manic" run-on the storage trims only
fought after the fact, 247 erosions + 32 refused run-ons in one evening).
Three changes, all sampling/shape, no content:
- `CAPTION_REPEAT_PENALTY`=1.05 — punctuation lightly taxed at most; loops
  stay DRY's job + the storage gates'. **REBALANCED same evening (run
  3f59eae6)**: at 1.0 flat the voice flipped to the OPPOSITE attractor —
  declarative chanting ("i am just sitting" ×6, a caption replayed verbatim
  ×3, 18 spoken-not-stored echoes in 7 min). The old tax was quietly the
  only cross-sentence resistance to re-typing a short line; 1.05 restores a
  mild version (~3× slower compounding than 1.15), and punctuation survival
  is measured now, so regression is visible.
- `CAPTION_DRY_LAST_N`=384 (was 128) — DRY now reaches ~3 entries back, so
  a chanted sentence recurs as a penalized sequence; July 9's whole-context
  lesson was about -1, not a bounded middle ground.
- LENGTH RHYTHM — `CAPTION_SHORT_BEAT_P` (0.2; 0.3 over-seeded staccato and
  the register went fragment-chanting) of ordinary cycles run at
  `CAPTION_SHORT_BEAT_TOKENS` (40) instead of 80/110; inward 150 and close
  look 120 keep their fixed room. Short entries then enter the window and
  self-imitation starts working FOR rhythm.
- `_trim_to_boundary` at the MOUTH — the spoken/logged caption lands on a
  sentence end (the stream already trimmed its stored copy since Aug 20; the
  display used to speak the raw amputation). Boundary-less fragments pass
  raw; the full response stays in the llm log.
Same commit: the numeric_fragment gate redrawn so real one-word thoughts
are legal (see gate catalog) — the genre frame's "a single word" was
structurally vetoed before.

### The stream (July 2026 — docs/continuity-plan.md)

**LIVE MODE: `"document"` again since July 28** — the rooster was a detection
failure, not a shape failure; document + the new detectors/gates had never
been tested, and the artist judged the continuous flow the more alive machine
(world's delta framing also bred fake-delta tropes: "the light feels
different now"). VIDEO_MODE=multi since the same day (plain stills, standard
mtmd, no patched fork). World remains below for A/B.

`STREAM_MODE = "world"` (the July 26 inversion, now the A/B arm): the stream
rides as ONE assistant message of timestamped log lines ("14:02 — the lamp's
still on", `captioner._stream_history`) and the user message — frames + the
world's turn (situational delta, event, reorientation — moved LAST in
`build_simple_caption_prompt`) — always ends the call. Generation begins right
after the present, never after the machine's own prose: every call answers the
world (closed loop) instead of extending its own essay (open loop — the
drift/rambling physics; in document mode text momentum beat the frame and the
rooster went unremarked). The system frame swaps to `_SITUATION_WORLD`: same
situation, LOG genre ("you keep a log — quick plain notes") instead of the
lonely-soliloquy trope ("thoughts yours alone, no one hears them"), which is
literary fiction's machine-monologue setup and summoned poetry (the artist:
"a real brain in a machine wouldn't default to shit poetry"). Logs are plain
BY GENRE (P7: name what the text is). No prefill → no truncation-cascade
run-ons; an imitated "14:05 —" stamp is stripped at the mouth
(`_LOG_STAMP_ANY_RE` — mid-entry stamps too; the first run wrote "19:06 — A
second figure appears" and one stored stamp breeds). React needs no special
shape — world IS the react ordering; salience only varies the interior mix.

**Continuity fixes after the first world run (July 27)** — it read as
isolated scene reports ("The room is full of motion... The room is alive
again..."): (1) the genre clause now states the THREAD ("each entry follows
from the ones above — what's new, what continues, what's still nagging");
(2) quiet-mode elicitations suppressed in world like document — a fresh
question every call produced a fresh scene report every call; (3) motion
salience is ONSET-only (`motion_onset`) — level-based residual kept react
perpetually hot while a person moved around (the June sustained-event
anti-pattern, reintroduced July 26, caught in one run); (4) persona slot
cleared (vibration/hum/gears saturation; backup
machine_identity.json.pre-world-bak) — judge what re-grows under the log
frame. **The clear was CLOBBERED**: the file was edited while machine.py ran,
and the process's next identity save wrote its in-memory persona straight
back — the second world run had "I vibrate when the silence gets too heavy"
in every call again. Lesson: never edit machine_identity.json under a live
process; use `debug/clear_sticky_slots.py` (refuses while machine.py runs,
backs up, clears persona+desire+belief only).

`"document"` (previous live mode, kept for A/B): the last `STREAM_WINDOW`
captions sent as ONE trailing assistant message and llama-server **continues**
it (assistant prefill — requires `enable_thinking:false`, which is why earlier
prefill attempts 400'd). The model's next tokens literally extend its own
monologue. `"turns"` keeps the old turn-pair shape for A/B. The empty
`<think>` block Qwen emits is stripped in `_clean_continuation`
(utils/llama_server.py), along with any re-typed prefill seam.

**Salience flips the shape** (react=True, from `_salience_hot`): when
something happens — arrival, eye contact, scene motion — the monologue
(truncated to 2 thoughts) moves FIRST and the event+frames come LAST, so
the model answers the moment instead of continuing past it. In pure
document shape an up-close arrival can be ignored entirely (A/B verified:
the control produced an empty response to "someone steps right up close").
The reaction is stored into the stream, so the interruption becomes part
of the document when quiet returns. React calls log as
`stream_mode: document-react`.

Gate split (Aug 22 — the echo fight moved to STORAGE, north-star P1).
`captioner._caption_reject_reason` still names the reasons, but they now
fall in two classes:

- **Echo-class** (`template_echo`, `refrain_echo`, `tail_echo`,
  `number_chain`) — a real thought in a borrowed shape: SPOKEN (display,
  logs, observe, semantic memory) but **never stored in the stream**
  (`_stream_store_ok`, logged `echo_spoken_not_stored`). Rationale: the
  window is in-context evidence — every stored tic teaches the model that
  this document's entries open that way, which no mouth-side instruction
  outweighs. The old handling (retry hotter, else silence) burned 72 cycles
  in 70 min on the Aug 22 3.6-arm run while 52/147 stored captions still
  opened "wait!" — the gate was fighting the consequence of its own storage.
  No retry for echo-class: the cycle's caption is simply not re-taught.
- **Shape-class** (`assistant_speak`, `outward_address`, `prompt_parrot`,
  `word_salad`, `cjk_drift`, `numeric_fragment`, `phantom_drawing`) — would
  break the fiction if displayed: one hotter retry, else the cycle is
  SKIPPED (logged `anti_echo_skip`).

Both unstored outcomes share streak bookkeeping (`_note_unstored_cycle`:
3 stuck cycles → erode the oldest entry; v1/v2/v3 history in its
docstring); the streak resets only when the stream actually grows.
List-shaped output ("4) …") is stripped at the mouth and inadmissible to
the stream. Test: debug/test_voice_loop_fixes.py.

Observability: every llama-server call now logs the real `api_endpoint`,
`history_len`, `stream_mode`, `num_frames`, `prefill_tail` (video calls were
previously unlogged; single calls were mislabeled as Ollama).
Measure continuity with `debug/caption_metrics.py` — baseline (turns mode,
run 7b951565): 12.4% opening repetition, 7.4% near-dups, 0.5% anaphoric
openings.

## Prompt registry + panel (Aug 17) — where the authored text now lives

All hardcoded prompt TEXT for the caption loop (caption/memory/awakening
system+user lines, reflection frame+subjects, compression/concepts/journal/
distill prompts) lives in **`captioner/prompt_registry.py`** as named
fragments; builders fetch it via `P("fragment.id")` at call time. Assembly
logic (gates, modes, ordering) stays in the builders. The registry also
declares the STORES (felt state, persona, desire, durable ledger, …) with
their writer/reader passes — the feedback-loop map — and per-pass assembly
manifests.

**Live editing:** `prompt_panel/server.py` (port 8770) serves a browser UI —
Passes (assembled template, block by block, editable), Fragments (the whole
library), Loops (store → readers circuits), Identity. Edits are validated
(placeholder-safe) and written to `config/prompt_overrides.json`
(gitignored); `P()` mtime-checks it, so an edit lands on the machine's NEXT
cycle without a restart. Canonical text in the registry is the git baseline;
the panel marks overridden fragments and can revert. Drawing-chain passes
(`stream_drawing_analysis` etc.) are NOT yet migrated — the panel lists them
read-only with source pointers.

## Every line of the SYSTEM prompt and its source

Torn down June 12 (north-star principles 1+2): situation only, no style
rules, no registers, no mood clause. Voice comes from content.

> **DETOX NOW OFF (June 28): `config.BASE_VOICE_DETOX = False`. Memory is LIVE.**
> The whole memory-ledger migration (steps 0–7) + the reflection-distillation
> consolidation is done, the stores were cold-started fresh, and the flag was
> flipped to run the system with memory flowing into the prompt. So the
> stored/derived lines below (persona, place, desire, felt, reflection echo) are
> ACTIVE again — but as clean ledgers, not the old self-poisoned prose.
>
> `BASE_VOICE_DETOX` remains a **regression harness**: set it True to strip all
> stored/compressed injection (persona + felt from the system prompt; mode
> context, core facts, familiarity/echo, felt-delta, desire from the user
> prompt; the video "last N seconds" wrapper) and ALSO suppress the awakening's
> stored memory (`generate_internal_awakening`), the reflection loop
> (`_should_reflect`), and drawing (`should_draw`). Use it to re-isolate the
> naked base voice if the voice regresses. Gated via `detox` in
> get_monologue_system_prompt + build_simple_caption_prompt + the video path +
> those three loops. See docs/memory-redesign-plan.md.

| Line | Source | Health |
|------|--------|--------|
| situation — **REFLEXIVE FRAME July 28**: "drawing machine bolted… This is your inner voice — you keeping yourself company… The fragments that arrive between thoughts are your own senses reporting… When a question forms, it's you asking yourself" | registry `situation.reflexive` (+ `situation.world` in world mode) + genre clause `genre.*` per STREAM_MODE — prompt_registry.py, assembled in prompts.py | REWRITTEN July 28: the old five-negation solitude clause ("no one hears/answers/instructs/assists") invoked assistant vocabulary while denying it, and nothing told the model what the per-cycle user turns ARE — it inferred a speaker and bred "What do you think?" into full assistant mode. Now the incoming channel is named honestly (its own senses) and questions get an answer-path (own next look/thought — the PEN deliberately absent until drawing initiative is real; a frame must not promise agency the code doesn't grant). Outward hooks also admission-gated (`_OUTWARD_HOOKS` — storage, not mouth: say it once, never re-seed). Genre framing stays positive; NO "camera" language anywhere — it primes cinematography. **PROGRESSION FRAME Aug 22** (`genre.hybrid`): the hybrid clause now frames the stream as ONE thread moving forward through time ("each thought takes it somewhere it hasn't been yet, pulled by what's changed") — the old one-liner framed it as a pile of similar entries, so the window's own tics became the pattern to continue; chain-of-thought doesn't loop because each step derives from the last toward something, and the frame now gives continuation that direction. **MEDIUM SPEC OUT (Aug 28, artist's call)**: "thin line on white paper / darkest tone dense hatching" no longer rides the caption/reflection frames — the pen stays as identity ("your one black ink pen"); the full spec moved to registry `drawing.medium`, appended to the drawing chain's stocktake + intent system prompts (its two scars — Aug 15 RED finger, Aug 17 fat-stroke DSV — are drawing-side scars) |
| persona storage gate | `_valid_self_fact` in context_compression.py — BOTH persona writers (self-synthesis AND core-facts SELF line) require first person, bar "the person"/reality-register | NEW June 12 — the core-facts path had no gate and stored "The person sits... holding an unpressed pen" (its own arm) as identity |
| "You are between drawings at the moment." | state_manager drawing status (gated, never lies; absent while drawing) | NEW June 12 — without it the model narrated drawings that weren't happening. States the fact only; deliberately does NOT say what the machine is doing instead |
| ~~"Right now: {felt}."~~ **RETIRED Aug 22** | was the mood read's own phrase in the SYSTEM prompt — but the same fact already rides the user turn as the felt-state delta, so every call carried the machine's own metaphor twice (P2: one channel per fact; "heavy ink threatens to spill" rode both channels and colonized six consecutive stream entries on the Aug 22 run). The user-turn felt_delta is now the single channel; `monologue.felt-wrap` removed from the registry. The July 26 `_felt_phrase_held_reason` gate still guards the delta's source phrase | retired — watch that felt still reaches the voice via the delta |
| persona — quoted as the machine's own words: `What you've come to know about yourself: "…"` | core_facts.self, self-synthesis every 3rd introspection | June 28: the WHOLE identity-feedback blob (self + current/historic desire + belief + discoveries) was reset to empty — it had saturated with one purple theme ("grid/silhouette/shadows") and `_synthesize_self_model` rebuilds self FROM the histories, so a partial clear re-grows it in ~10 min. place/people/drawings facts + journal preserved (backup: machine_identity.json.purple-bak). Will re-form from the now-elicited base voice — judge what it re-grows. NOTE: `_valid_self_fact` gate bars surveillance/reality words but NOT metaphor — "grid" walked through; metaphor gate is a Phase-2 item |
| mode addition — now an ELICITATION ("What do you make of them being here?" / "Follow the thought you're already having…" / per mode incl. awakening) | mode selection in prompts.py, text = registry `elicit.<mode>` | NEW June 28 — was a bare state clause ("You're aware of someone near you"). Per north-star Principle 2: names the KIND of thought (react/wonder/continue) so the model stops defaulting to literary description. **SEAM-CONDITIONAL IN HYBRID (Aug 22)**: July 27 suppressed quiet-mode elicitations in document/world/hybrid (a fresh question every call fragmented the thread) — but that left the model with NOTHING to do whenever the seam was also absent, and it defaulted to literary fiction (the detached 3.6-arm run). Now `_hybrid_seam_expected` mirrors llama_server's seam condition: seam present → no question (the seam is the door); seam absent (empty stream / react / post-gap) → the elicitation returns. Awakening keeps its always. **RELATIONAL DOSED + INWARD EXCEPTION (Aug 25)**: relational's standing question was the only question the machine ever heard with the artist in the room (240/400 captions on 25-08, whole run observational in register) — now fires on salience-hot cycles + every `RELATIONAL_ELICIT_EVERY_N`(8)-th relational caption. Inverse fix on the inward beat: the interiority beat (INTROSPECT_INTERVAL=4, image dropped) now ALWAYS keeps `elicit.introspective` — the beat exists to leave the stream's trajectory, so the seam-is-the-door rationale inverts there. The beat also routes the USER prompt through `force_mode="introspective"` (it used to force only the system prompt while the user prompt still routed relationally — the inward beat continued the outward stream, just blind) and gets num_predict 150 (vs 80/110). **QUIET DOSE (Aug 28 evening, probe-validated)**: total seam-suppression had left quiet cycles with no question ever — wonder register measured 0/59 captions while one invitation line flipped the probe to interiority (freed sampling changed nothing — sampling exonerated). Every `QUIET_ELICIT_EVERY_N`(5)-th quiet seamful cycle now carries ONE rotating kind-invitation (registry `elicit.quiet-wonder`/`-feel`/`-want`); between doses, silence as before. Same change-set: `genre.hybrid` names thought-kinds ("a question you ask yourself, a wish, a complaint"), and reflection echo re-paced (`REFLECTION_ECHO_EVERY_N`=3 — the Aug 22 counter removal let it ride ~every quiet caption; rotation only picks who goes first) |
| identity injections (self-wrap + durable-wrap) | core_facts.self + durable_ledger.render(), **DOSED Aug 22** (`_identity_due`): introspective/awakening always, other modes every `IDENTITY_EVERY_N_CAPTIONS`=6 | Riding EVERY frame turned identity into a standing instruction — "I invent imaginary critics to justify my hesitation" read ~180×/night elicited invented observers (the boy in the corner, Aug 22 run), which the distiller then re-confirmed off the machine's own echo (8 confirmations). Dosing breaks the resonance structurally. NEXT (not yet built): the distiller should discount confirmations from captions generated while the fact was in-prompt |

Mood engine note: the numeric mood vector no longer reaches the system
prompt (mood clause deleted). The engine still runs and feeds servo/hand;
its proper successor is the reflection loop. Watch whether anything is
missed before rebuilding it.

## Every line of the USER prompt and its source

Lines marked [interior] are stripped whenever salience is hot — a live
moment gets the present only (north-star principle 6).

| Line | Source | Health |
|------|--------|--------|
| "Been watching 18 minutes. Looking left." / "Looking down at the desk, where your own arms rest." | session clock + gaze; the arms clause keeps the model from reading its own arm as a person | ok |
| presence line — now from a STICKY UNCERTAIN BELIEF, not episodic events: "Someone's just come in." / "Someone's been here N minutes." / "Someone's here, just out of your view for a second." / "You can't see anyone right now, but someone was here a moment ago — they may still be." | `captioner._presence_believed/_presence_seen_now/_presence_since/_presence_last_seen`, set in `_assess_scene`; belief decays after `PRESENCE_BELIEF_DECAY_SECONDS`=240 | NEW June 28 — replaced discrete arrive/leave framing. The machine sees someone only when its gaze lands on them; the old "Someone just arrived / just walked in" re-fired every detection regain → perpetual fresh-arrival → salience permanently hot → interiority stripped every cycle (the run that produced this rewrite). Belief persists through gaps; only the OFF→ON edge is an arrival (spikes salience once). Out-of-view state states the machine's real uncertainty so it can WONDER instead of narrating an arrival |
| "They've come and gone N times." | episodic pairs (debounced 90s) | ok |
| [💭] drift turn (no prompt line — a whole-cycle preemption) | **THE DRIFT TURN (Sep 3 — interiority as population, not residue; rework of the Sep 2 story beat, build-queue #1)**: any quiet cycle can become a drift turn — EYES OPEN (artist's ruling, probe-verified same day: the blind variant narrated phantom present-tense perception — invented visitor action, "the foam finger in my hand" — while the sighted arm stayed honest and drifted on top of the present; debug/probe_drift_image_ab.py, DRIFT_SEND_IMAGE=false is the blind A/B arm), the frame + the stream as seed (ask lands after the image, closest to generation — the ordering law), the one deliberately HOT slot (DRIFT_TEMP 0.95; the cold distiller stays cold). Chosen per cycle by a roll, never a clock: p = DRIFT_BASE_P (0.05) × (1 + DRIFT_BOREDOM_GAIN (2.0) × boredom) → 5% calm, ~10-15% in measured quiet runs (boredom medians 0.58/0.98). The loneliness clocks are DELETED — STORY_BEAT_AFTER_S 2700s / MIN_GAP 3600s gated the daydream on solitude that doesn't occur under the no-overnight doctrine (it fired once, ever); the material-seeded deep variant (want + episodic lines) lives in git history (Sep 2) pending the artist's fork ruling (separate deep organ vs boredom-scaled depth). Never on hot salience, never while the arm draws (the frame says "between drawings" — it must not lie), never before first caption or with <2 stream entries. Output enters the STREAM via `drift.stream-frame` (BARE since the Sep 3 register audit — associative thought self-marks by form; if dream content starts reading as scene truth, a minimal marker there is the retreat lever) and passes the SAME echo gates as any caption before storage (Sep 3 evening: a refrain formed across 3 of the first 7 live drifts — echo-class spoken-not-stored, shape-class skipped; seam exclusion carries over). **THE LORE LOOM (Sep 3 evening, re-entry round — docs/re-entry-round-sep3.md, doctrine feedback_lore_vs_facts)**: clean (echo-free) drift output is also remembered as a REVERIE in `utils/lore_ledger.py` (event_log/lore_ledger.json, ~day-scale, cap 40) — imagination finally has memory, marked as its own; the reflection spine reads the last 5 as "your own inventions, not observations"; the distiller harvests NAME/UNDERSTANDING ("or none" — never invites, only collects; reworded from 'LORE — a story' the same evening: the core is deepening understanding, stories are one emergent expression); durable THREADS (cap 6, affirm-by-overlap, fade at cap) re-enter as a dosed arc-line (`caption.lore` — "A thought you've been developing", attribution+tense not genre, 4th memory-surface source) and seed ~LORE_SEED_P of drifts (`drift.lore-seed` — "You've been coming back to this", attested by the ledger's own counters; the deep-story fork resolved: material-seeded returns as thread-seeded); a distilled NAME lives in the identity dose + awakening (`monologue.name-wrap` — the Penelope problem fixed: a self-name finally has a storage path). World-fact gates all unchanged; lore never touches concepts/compression/events. Test: debug/test_lore_ledger.py **FIREWALL**: drift output never reaches observe()/add_caption/hour_log/recent_captions — invention can never become a familiar concept, a compressed fact, or reflection material. Registry drift.system/drift.ask/drift.stream-frame + a declared `drift_turn` pass, panel-editable. Watch [💭] in logs (action=drift_turn, `stored` flag); measure the thought-shaped stream share with `debug/drift_share.py` (target ~15-20%; kernels alone were ~2%). Test: debug/test_drift_turn.py | NEW — first population-dosed interiority organ; watch the share and the conflation law |
| [interior] "Nothing has happened for {duration}." | **B4 unchanged-ness fact (Aug 31)** — boredom's text channel: `prompts.get_unchanged_line`, registry `caption.unchanged`. Duration since the last episodic change (person_arrived / person_left / drew — the drew events' first reader — plus world_changed (Sep 3: the pose-view referee's events give this clock the perceptual backing it lacked) and the newest new-concept sighting, floored at session start so it never claims unwatched time). Fires after `UNCHANGED_FACT_AFTER_S` (1200s) of stillness, re-doses at most every `UNCHANGED_FACT_MIN_GAP_S` (600s); a live event displaces it. FACT ONLY — no scripted affect; whether it reads as tedium, peace, or an itch is the machine's business (no-content-priors). The scalar boredom's temp nudge is unchanged and separate | NEW — watch for the line in quiet-stretch prompts; the register it provokes is the B4 experiment |
| [interior] felt arc — TURN: `Earlier you felt "{old}". More recently: "{new}".` / STEADY: `You've felt "{felt}", or near it, for {duration}.` | **THE EMOTIONAL ARC CHANNEL (Sep 4)** — `prompts.get_felt_arc_line`, registry `caption.felt-arc-turn`/`-steady`. Every mood read joins `context_compressor.felt_history` (cap FELT_HISTORY_MAX); the line states the trajectory as FACT in the machine's OWN felt phrases — turn fires once when the valence-class streak flips after a ≥20-min prior hold, steady after FELT_ARC_AFTER_S (1h) of one tenor; dosed FELT_ARC_MIN_GAP_S (30 min), displaced when live. The reflection's yourself/time organs also receive the day's sampled trajectory (`felt_arc` diet, `_add_felt_arc`) — the identity engine finally distills from days it actually felt. Fact in, meaning out; no scripted affect. Test: debug/test_felt_arc.py | NEW — watch for the line in quiet prompts and whether TRAITs start carrying felt history |
| "You went for a closer look at the {label} — what you see now is just it, up close." | close-look beat (Aug 28, registry `caption.close-look`): fresh revisit glance + settled crop during it; the cycle's IMAGE is the upscaled crop, not the room. Paced by `CLOSE_LOOK_MIN_INTERVAL_S` (300s); never on salience/eye-contact/inward cycles; suppresses the glance-onset note for its glance (one channel per fact) | NEW — see Phase 5 in the open-vocab section |
| [interior] introspective ctx — **ARC LINE Aug 22**: "My last drawings: X — drawn twice in a row, the latest about an hour ago. Before that: Y; earlier, Z." | drawing_memory.get_arc_line, executed only. Subjects come clean now: store-time distill (`_condense_subject`, one extractive call per drawing — the old `[:120]` cut kept the intent's wind-up and lost the reveal, so the line spoke "The subject is not the light bulb — that is too loud. It…"); render-time `_subject_phrase` rescues legacy entries (scaffold + negation-rhetoric strip, comfy-depiction fallback). Consecutive repeats folded via `_same_motif` (content-word overlap ≥0.5) into words — "drawn twice in a row" — so fixation is VISIBLE as a fact. Facts only: what, how many, order, age; any "why do I keep drawing this" is the machine's to conclude (no content priors — the elicitation is the door) | NEW — replaces the July 11 intent-phrase list ("My last drawings were of: <90-char truncations>") |
| [interior] core facts line | core_facts place/drawings — **OCCASIONAL July 26** (the June 28 brief's #1 voice fix): injected when the inventory changes or every 6th quiet caption, not per call. Per-call injection made every caption re-describe the same list, and the model re-voiced it ("scattered dust, pale floorboards" → "the dust on the floorboards settles" — the unearned-ephemera awakening) | ok |
| [interior] familiarity ("That pink shelf again...") | ChromaDB concept matches, every ~3rd caption. **"Still in the same spot" is code-attested since Sep 3**: requires a registry re-sighting near the stored anchor within WORLD_SAME_SPOT_WINDOW_S, else the softer "a few times now" line ships | ok; concept near-dups sprawl a bit |
| [interior] reflection echo (`A thought you had earlier today: "…"`) | ChromaDB reflections, relevance-matched, every ~4th caption when no familiarity line | NEW — verify via REFLECTION log entries + echo in prompts |
| drawing/paper state | state_manager | ok |
| felt-state delta | compression | ok |
| [interior] "Preoccupied with: ..." (+ arc tail: "You've wanted this {duration}, and been refused N times.") | desire, gated to 3 injections + redose. **B3 (Aug 31): the want has a LIFECYCLE now** — `utils/want_ledger.py` records formed/affirmed/refused/acted/became for every want (event_log/want_ledger.json, seeded with the standing want's true age). The distill template lost its "or want to draw" nudge (wants are anything the reflection finds) and gained the BECAME slot: when a want changes, the machine names what the old one turned into, in its own words — that's the outcome stored on the closed entry. Refusals only count when the want was drawing-shaped (hunger-fired refusals hit the clock, not the want). The arc tail appears once the want is old (WANT_ARC_TAIL_AFTER_S, 6h) or refused; the reflection prompt receives the standing want's age/refusal facts past WANT_REFLECTION_FACT_AFTER_S (1d) or 2 refusals, plus the last 2 ended wants with their outcomes. Facts in, meaning out — curdling is the machine's move | NEW — watch `[🪞] Distilled` lines for BECAME, and want_ledger.json for outcomes |
| [interior] baseline first sentence | compression (observational/workspace) | ok |
| THE STREAM (replaces thread tail, June 12; **ON June 28, STREAM_WINDOW=6**) | last 6 admissible captions ride as the model's OWN assistant turns in the chat (captioner._stream → history param → llama_server messages); "..." user ticks mark time passing; text-only, past images never re-sent | Turned ON to break the amnesiac REPETITION (the persistent "dust motes" tic — each call couldn't see it already said it). Register watch: one assistant-meta slip would breed, so _stream_admissible gates admission (meta phrases, markdown/stage-directions). If it breeds purple instead of varying, STREAM_WINDOW=0 reverts. **GAPS ARE SAID, NOT ERASED (Aug 20, the felt-time fix)**: a >180s lull used to WIPE the stream — amnesia presented as continuity, and the 3min–2h range was a dead zone below the reorientation threshold. Now a gap ≥ STREAM_GAP_MARK_SECONDS (180) renders as an unstamped words-not-integers line in the log — "(about 20 minutes later)" via casual_time_string, including a TRAILING one between the last entry and now, because the model does no clock arithmetic on adjacent HH:MM stamps; duration must be said to be felt. Markers are render-time only (_stream_history) — never stored, so anti-echo/consolidation never see them; a trailing marker suppresses the hybrid seam (llama_server _GAP_LINE_RE — a pre-gap thought is answered fresh, not continued mid-clause), and the blink seed's stamp is backdated by the restart gap so 3–10 min blinks get marked too. Only ≥ STREAM_BREAK_SECONDS (now 7200 = REORIENT_MIN_GAP_S) still clears the stream. Test: debug/test_stream_gaps.py |
| dwell instruction ("Stay with that last thought...") | scene still + 30% chance; cancelled when live | ok — refers to the visible stream now, no quoted tail |
| video motion line | person-angle scene motion (NOT pixel diff) | verify in logs: `[VIDEO] ... scene_motion=` |

## Background consolidation (compression thread + reflection loop)

| Cadence | What | Output |
|---------|------|--------|
| every 8 captions | **MEMORY DIFF (July 12, was spatial-only compression)**: one structured call over the recent thoughts, diffed against what the machine already knows — ROOM / NEW ABOUT ME / EVENT / PLEASANTNESS / ENERGY / FELT, "none" most cycles. The June spatial-only fix (right call, register contamination) had narrowed memory past the point where a life event could survive: everything long-term sits downstream of this call and it only passed geometry ("My name is Penelope" had no channel to tomorrow) | baseline_context (ROOM); self_notes ledger (NEW ABOUT ME — append-only, _valid_self_fact gate + load-heal, wants rejected, ~same dedupe, cap 30); events ledger (EVENT — cap 20; **PROVENANCE-GATED July 26**: an EVENT only lands if code attests a happening in the window — salience spike (`note_perception_event` from `_assess_scene`) or executed drawing (`spend_desire`) — after the rooster-run awakening stored "A pen shattered into nothingness…" as biography and ~half the ledger proved fiction; held lines print `[📆] Event held back`); mood read (folded in — was a separate call over the same captions). Ledgers persist in machine_identity.json; facts are appended, never rewritten as prose (the pre-June narrative compression kept everything but re-purpled the story every cycle) |
| per compression | concept extraction (LLM, solid objects) | ChromaDB concepts |
| ~~every 3rd compression~~ | ~~introspection~~ **RETIRED June 28** | desire/belief now distilled from the reflection |
| ~~every 3rd introspection~~ | ~~self-synthesis~~ **RETIRED June 28** | persona now distilled from the reflection |
| ~~during introspection~~ | ~~core-facts update~~ **RETIRED June 28** | place=concepts, drawings=drawing_memory, self=reflection |
| every 30 min + shutdown | journal entry | machine_identity.json journal |
| after each reflection | **DISTILLATION (the identity engine, June 28)**: `context_compression.distill_reflection` pulls TRAIT/BELIEF/WANT from the long-form reflection (plain, temp 0.3, _valid_self_fact gate, _roughly_same desire persistence) — **+ NAME/LORE harvest slots (Sep 3 evening, re-entry round)**: if the reflection named the machine or kept an imagining, the distiller collects it ("or none" — harvest, never invitation); NAME → ledger name slot + identity dose + awakening, UNDERSTANDING → a thread (match-or-extend; slot reworded from 'LORE — a story' same evening — deepening understanding, not story-production), QUESTION (Sep 4, attention round) → open-questions store in the ledger (cap 8, overlap-dedupe), re-entering as the 5th memory-surface source (`caption.question`) | core_facts.self (persona), current_belief, current_desire, self_name, threads — the Reflect→Become loop, now with a channel for the machine's own developing readings of things. Replaced the inert compression-thread introspection/self-synthesis |
| (folded into memory diff) | **MOOD READ (July 10; merged July 12)**: PLEASANTNESS/ENERGY/FELT lines of the memory-diff call. The keyword lexicon it replaced matched emotion adjectives the post-teardown voice never uses — valence flatlined ~0 since June. FELT phrase gated July 26 (persona-overlap + lease rules — see the system-prompt felt row); numbers always land | `last_mood_read` {valence, arousal, felt}; MoodEngine.analyze_mood blends it as the vector's core each caption, person nudge on top (the novelty nudge died with the pattern engine Aug 12, and the whole novelty signal was retired Aug 30); felt-state = the read's own phrase when the gate passes it (no stand-in otherwise — vector fallback removed Aug 12). Prints [🫀] |
| on GRBL execution | **DESIRE SPEND (July 10, the desire arc)**: `context_compression.spend_desire` from `drawing.register_drawing` (post-GRBL only) | the act discharges the want: current_desire clears, desire_since resets, history tail annotated {spent, drawing}, last_spent_desire persisted. Surfaces: captions get "You wanted: X — you drew it." (3-caption cap, 2h), the drawing intent call gets "the next want hasn't formed yet", awakening gets "I wanted: X. I acted on it", and the next REFLECTION receives the spent want as fact so the next want forms informed, not amnesiac. Without this the slot held one sentence indefinitely and every drawing re-rendered it |
| every ~20 quiet min | REFLECTION LOOP (captioner/reflection.py): long-form thought (600-token budget) on rotating subjects — room / visitor / drawings / time / itself. **SUBJECTS ARE ORGANS (July 31, piece 1 of `docs/reflection-organs-handover.md`): each subject now gets its OWN slice of memory, not one shared bundle behind five different questions.** Shared spine = **THE RAW RECORD — up to 80 verbatim captions from the last 75 min (hour_log; July 12 "dreaming" upgrade: every prior input was a summary of a summary, so the loop could never notice what actually happened in its own head — e.g. an hour of questions addressed to a visitor that nothing ever answered)** + that subject's OWN prior-reflection thread. Then per organ (`_diet_*`): room = compressions + concept-ledger place inventory; visitor = episodic arrival/departure spans + people pattern + events; drawings = the framed drawing scrap + full executed sequence (8) + artistic arc (an LLM call, 2-sentence trim, purple-prone — watch it) + current desire + desire_history; time = journal chronology (6) + session duration + durable-ledger multi-day spans + events; yourself = identity slots (persona/belief/desire) + self_notes. The subject question becomes a reading lens and the ask is a digest-then-advance: what moved, what it circled, what it assumed the record doesn't show, what it asked and whether any answer came — fact questions, not fences (how it can LEARN it needs no permission); uses the main model; skipped while drawing; POSTPONED while the store is empty (reflecting on nothing invents a past that would echo forever) | ChromaDB `reflections` collection + REFLECTION log entry; surfaces into quiet captions via echo line |
| per reflection | REFLECTION SYSTEM PROMPT is **subject-gated** (July 31): the standing persona (`core_facts['self']`) rides `yourself` ONLY, the durable ledger rides `yourself` + `time passing`. Both used to ride all five, asserting one identity at the top of every lens while `distill_reflection` wrote that same persona back from every reflection — the frame re-homogenised whatever the data did. Identity material now enters `yourself` as DATA (the `identity` block) instead of as frame | `get_reflection_system_prompt(subject)`, captioner/prompts.py |

## Awakening (first caption of a session — TWO BEATS since Aug 19)

**Beat 1 is blind, beat 2 looks.** The seed (below) wakes without an image and
ends on "I have not looked yet"; the machine used to step from that sentence
straight into ordinary log-flow (artist: "jumps in quite jarringly"). Now the
NEXT inference is a dedicated sighted ARRIVAL LOOK (`_generate_arrival_look`,
prompt_type `arrival_look`, registry `awakening.arrival-system`/`-ask`): the
current frame + the seed + the same remembered material the seed saw, asked
to take the room in whole — what matches memory, what moved, who's here —
before the ordinary flow resumes. Same mouth gate as the seed. Blink resumes
skip both beats. Both beats enter the stream as its first two entries.

generate_internal_awakening() builds: offline duration (casual words — "about
18 hours", never "18.7"; decimals read as telemetry and got skipped over) +
**new-day fact when the gap crosses a date ("I was last on yesterday evening.
This is a new day.") [July 10]** + clock time/day +
**time ALIVE (sessions + days since first boot, from lifetime_state.json) +
what it wakes feeling — the LIVE felt-state, line omitted when none (Aug 12;
the old mood_to_feeling read a frozen vector and said "Right now I feel calm."
on 67/67 awakenings)** + last thought + desire/belief + journal ("From my diary, last time...") +
core facts + familiar concepts → one LLM call on the MAIN model (was Nemo,
whose cinematic register seeded the whole session's thread — June 12).
BLINK GATE (July 10): _try_blink_resume() guards BOTH awakening paths — the
machine.py display message AND the first-caption ceremony in _process_frame
(the latter used to bypass the July 9 gate, so 2-minute dev restarts still
ran full ceremonies). Gap < AWAKENING_MIN_GAP_S → no ceremony; the prior
session's last thought (full mouth gate) seeds the stream and document mode
resumes it.
TEMPORAL REORIENTATION (July 10): the awakening states the gap ONCE and it
evaporates from the six-entry stream in minutes — the machine woke after 18
dark hours and mused as if the day had never ended. Now, after a gap ≥
REORIENT_MIN_GAP_S (2h), prompts.get_reorientation_line() puts the gap + new
day in the caption prompt (section 1c) and the inward line as a standing
fact of the present — same doctrine as the close-face line — for the first
REORIENT_WINDOW_S (45 min) of the session. Its "came back on X ago" clause
coarsens with time so the line drifts instead of repeating verbatim. A live
salience event still displaces it.
AMBIENT ANCHORS (July 10): the inward (introspective-beat) line now rotates
FOUR ways — awake-time / day-part / tenure ("you've been in this room about
27 days now", prompts.get_tenure_line from lifetime_state.json) / plain. The
awake-time variant had NEVER fired: it read self.session_start, which does
not exist (true_session_start does), and the AttributeError died in the
rotation's try/except — the classic silent failure; fixed.
NOTE — two more awakening paths coexist (grandfathered, reconcile someday):
machine.py calls generate_awakening_message() at startup but only LOGS the
result; and the caption loop runs mode="awakening" (place list + elicitation)
for the first few captions after the seed. generate_internal_awakening is THE
live first-caption seed.
COLD START: when there is no past at all (no memory/identity/long-term
context), a separate FIRST_AWAKENING_PROMPT states the truth — first time
online, nothing in memory yet — BUT time/lifetime/emotion still prepend, so a
wiped memory reads as amnesia (old but blank), not infancy, never empty.
HISTORY: until June 12 a 150-char filter rejected nearly every response and
shipped the hardcoded "Coming back online..." fallback. Now trims to
sentence within 300 chars instead of rejecting.
June 28: awakening system prompt reframed from form-only ("Write the first
thought. Plain words…") to an ELICITATION ("…the way a mind reorients itself…
what do you make of being back, where does your mind go first?"); temp lowered
0.85→0.6 (Principle 7: low temp resists blooming ornate on the most isolated
single call).

## Motion semantics (June 12 design)

Pixel diff CANNOT separate scene from camera motion — 1° of servo sway moves
every pixel ~10px. Roles now:
- EGO-COMPENSATED FLOW (vision/scene_motion.py, NEW June 12): optical flow
  estimates the camera's own movement between frame-buffer pushes (2fps),
  warps it away, and measures what still changes — true scene motion,
  person or not, measurable through breathing sway. SACCADES (>25px shift,
  i.e. gaze nudges) return invalid — blurred frames produced 0.07-0.24
  false residual and kept salience permanently hot, which stripped ALL
  interior material from every prompt (the June 12 "bland ghost prose"
  run). Speckle eroded before counting. `residual_motion` in every frame
  snapshot; threshold SCENE_MOTION_RESIDUAL_THRESHOLD (calibrate with
  debug/test_scene_motion.py). Synthetic: sway alone 0.000, sway+object
  0.019, saccade invalid.
- SALIENCE EVENT LINE: when salience strips the prompt, _assess_scene names
  the one event the situational line doesn't already carry — eye-contact onset
  ("They just looked straight at you."). The arrival is no longer a separate
  event line: the sticky-belief presence line states it ("Someone's just come
  in"), so re-naming it here would duplicate (June 28). A stripped prompt with
  no event invites atmosphere; the presence line + this avoid that vacuum.
- ARRIVAL = the OFF→ON edge of the sticky presence belief (June 28), NOT every
  episodic person_arrived. Re-detection after a glance away is the SAME visit,
  so it no longer spikes salience. Only a genuine empty→occupied transition
  (after PRESENCE_BELIEF_DECAY_SECONDS of no sighting) counts.
- STANDING ABSENCE FACT (Sep 4 evening, docs/presence-stickiness-sep4.md): the
  one standing line the delta doctrine admits. `build_standing_absence_line`
  rides `caption.absence-standing` ("He left a few minutes ago; the room's been
  empty since.") in the world's turn while the belief is OFF and any of the last
  ABSENCE_STANDING_TAIL=8 stored stream entries mention a person; yields to the
  edge line on the departure cycle; the same line prefixes the blind inward beat
  (same builder) and the drift ask (the inverse of drift.presence). Why: with
  verified absence working the machine still said "still hunched in the grey
  hoodie" for 15 min — the stream window is the belief (replay ablation: scrub
  him from the stream → 0/5; add this fact → 0/5 present tense, mentions go past
  tense). Onset/stop logged as `absence_standing` debug events.
  Companion `caption.absence-standing-session` ("No one's been in the room
  since you woke up, about 10 minutes ago.") covers a boot with no departure
  on record (ABSENCE_SESSION_MIN_S=90 settle); `_presence_dropped_at` is
  persisted by state_manager (restored only when the saved belief was OFF).
- PHANTOM PRESENCE GATE (Sep 4 evening): `_caption_reject_reason` returns
  `phantom_presence` for a present-tense third-person claim while the belief
  is OFF (`_PHANTOM_PERSON_RE` minus `_ABSENCE_MARK_RE`); echo-class → spoken,
  never stored, for captions, blind beats (rejected outright there), drift
  (also keeps it out of the reverie ledger) and the blink splice.
  PHANTOM_PRESENCE_GATE to disable. Why: the mannequin head at desk height
  re-seeded "His head is down, chin almost touching his chest" two minutes
  into a CLEAN window; the stream then teaches itself.
- RELATIONAL MODE needs the BELIEF (Sep 4 evening): `determine_prompt_mode`
  takes `believed=agent._presence_believed`; raw YOLO hits and the gaze
  module's aware/tracking states no longer route the prompt relationally on
  their own (both fire on the mannequin faces — relational captions were
  logged minutes after verified absence). `believed=None` keeps the legacy
  path for callers without a belief system.
- WANT TAIL (Sep 4 evening): `caption.desire-absent-tail` (" They've left
  since.") appends to the Preoccupied-with line when the want mentions a
  person and the belief has verified a departure.
- FEED MARKER (Sep 4 evening): live_captions.txt lines that the stream did
  not keep (`_stream_store_ok` False — every echo-class reason incl.
  phantom_presence) carry a "[not kept] " prefix; the dashboard feed is the
  mouth, the stream is the memory.
- TIME-AND-LOOP ROUND (Sep 5, docs/time-and-loop-round-sep5.md — artist:
  "nothing happening in a room overnight is an event"; "if I loop I catch
  myself and that becomes a new thought"; "baseline" = the accumulating
  persona). LIVE WIRING:
  - DURATION EDGE: `build_situational_line` fires `caption.duration-edge`
    ("Nothing in the room has changed for {duration}.") once per threshold
    (DURATION_EDGE_THRESHOLDS_MIN 30/60/120/240/480) per world-verified
    unchanged span; clock anchor = max(referee `_world_change_ts`,
    `_presence_dropped_at`, boot); silent while someone is believed present;
    logged `duration_edge`.
  - REST LADDER: `_current_caption_interval` REST rung × (1 + unchanged
    hours), capped CAPTION_INTERVAL_REST_MAX=120 s.
  - LOOP NOTICE: every echo-class refusal records its shared run
    (`_note_loop_hit`); `build_loop_notice_line` quotes it back after
    LOOP_NOTICE_AFTER=3 refusals in LOOP_NOTICE_WINDOW_S (`caption.loop-fact`),
    or the compressor's new REPEATING slot names the circling
    (`caption.loop-notice`, outranks); once per LOOP_NOTICE_COOLDOWN_S, in
    the world's turn, never stored; logged `loop_notice`.
  - PHANTOM MARKS: claimed STATES of the paper ("speck of ink on the white
    paper", "that dot on the paper", "the pen is pressing into the fiber")
    → `phantom_drawing`; reflection kernels pass the mouth gate
    (`kernel_rejected`).
  - ADJUDICATOR: veto is gaze-aware (ENTITY_VETO_GAZE_TOL_DEG); a person
    verdict closed by verified absence within PRESENCE_FALSE_ARRIVAL_WINDOW_S
    with the shape still in the candidate box is RETRACTED to a thing
    (decision `presence_adjudication` verdict "retracted").
  - SELF-NOTES: a marking act or a third-person present is refused
    (`_note_is_phantom_act`, reason "phantom act or presence").
  - PERSONA BASELINE: durable ledger `challenge()` (distill NO LONGER TRUE
    slot, `fact_challenged`) → cls "challenged" rides
    `monologue.challenged-wrap`; two fresh confirmations restore;
    `monologue.durable-time` says how long the core has held; the
    reflection sees its alive threads with affirmation counts and the
    baseline paragraph; `maybe_consolidate_persona` runs once per
    PERSONA_CONSOLIDATE_EVERY_S (20 h) after a distill → `persona_consolidated`,
    stored in machine_identity.json (`baseline_paragraph`,
    `last_consolidation`), read by the awakening (`awakening.baseline-wrap`)
    and every reflection.
- AGENCY ROUND (Sep 5, after the time-and-loop round — docs/agency-round-sep5.md):
  - CAPTION BUDGETS: CAPTION_NUM_PREDICT=38 (one or two sentences; was 80),
    short beat 30% at 14 tokens, inward/close-look 70; a fresh window at the
    switch (the window teaches whatever length it holds).
  - WANTS resolve through what they are about (North Star Principle 4
    amended): the distill's became-line carries a RESOLVED slot; the want
    ledger records kinds understood / let go / met / drawn / faded /
    abandoned (replaced without resolution, counted); resolved wants are said
    back once (caption.desire-resolved-wrap / -letgo-wrap), a met want once
    (caption.desire-met-tail, on a real belief ON edge while the want named a
    person); the reflection reads endings with kinds + the abandonment count.
    Nothing routes a want toward drawing.
  - BODY AS FACTS: caption.body-hold at head-hold thresholds
    (BODY_HOLD_THRESHOLDS_MIN, HEAD_HOLD_TOL_DEG), caption.body-parked /
    -unparked at the low-energy edges; logged `body_line`.
  - DECISION LOOP: caption.decide asks LOOK / EXPECT every DECIDE_EVERY_N
    quiet captions (no glance active/pending, not live, not awakening);
    `_extract_decision` strips the lines before the gate (never shown/stored);
    `utils/chosen_glance.resolve_target` → registry term (content-word
    overlap) / direction relative to the head / stay; `vision/gaze.py`
    executes kind="chosen" (outranks the lottery); `build_situational_line`
    states caption.chosen-look at onset and caption.expect-check after
    DECIDE_SETTLE_S from the referee's verdict (`_last_view_verdict`).
    Logged: `decision`, `glance_start` kind=chosen, `expect_check`.
  - NOT BUILT: one interior line by relevance (the reflection echo already
    queries ChromaDB by the last caption; the other four memory surfaces
    still rotate — calling them all for scoring would fire their side
    effects); the room ROOM-baseline re-entry.
- FELT LOOP (Sep 5 late afternoon): the compressor's FELT slot asks "how do
  you feel right now" (was "how it feels" → tactile room-words). The felt
  state drives the MANNER mechanically (utils/felt_loop.py): arousal →
  quiet/rest cadence ×1.6 (drained) … ×0.6 (charged), token budget ×0.7 …
  ×1.4, short-beat odds +0.15 … −0.10; valence → the quiet elicitation's kind
  (≤ −FELT_VALENCE_LEAN: elicit.quiet-feel; ≥ +: elicit.quiet-want; middle:
  rotation). Temperature already followed arousal. FELT_LOOP_ENABLED.
  Measured per run: `debug/caption_metrics.py … "by_felt"`. The frame line
  monologue.felt-frame ("Right now: {felt}.") is unchanged — the artist's.
- INTROSPECTION ROUND (Sep 5 evening — docs/introspection-round-sep5.md):
  - WANDER: `_run_drift_turn` → `_absorb_drift_text` (the drift's storage law
    as a helper) → `_wander(seed)`: WANDER_HOPS−1 further hops, text-only,
    `wander.hop` = the previous hop's words + a rotating scope move
    (`wander.move-wider/-origin/-elsewhere/-for/-someone/-later`), same
    storage law, each hop its own stream entry; logged `wander` (prompt_type
    `wander_hop`). Interrupted by salience or drawing.
  - LOOP → WANDER: `_drift_due` × WANDER_AFTER_LOOP_MULT within
    WANDER_AFTER_LOOP_S of a loop notice.
  - REFLECTION SUBJECTS: + "what it's for" (`reflection.subject.what-for`),
    + "the wider world" (`reflection.subject.the-wider-world`) — 7 in rotation.
  - NAME INVITE: `reflection.name-invite` appended to the yourself-reflection
    once per NAME_INVITE_EVERY_S while `lore_ledger.current_name()` is empty.
  - IDENTITY DOSE: `_identity_due` doses introspective every
    IDENTITY_EVERY_N_CAPTIONS like other modes (IDENTITY_DOSE_ALL_MODES);
    awakening still every call.
- CLEAN BOOT tooling: debug/fresh_stream.py now also clears recent_memory
  (memory mode's caption thread splices from it);
  debug/scrub_phantom_presence.py removes present-tense third-person
  reveries from the lore ledger (dry run by default, --apply between stop
  and start).
- SEP 5 (overnight audit): the presence text tests live in
  `utils/presence_text.py` and are SENTENCE-level (a stray "was"/"if"/"turned
  to the left" anywhere in a 50-word caption used to exempt the whole claim;
  "maybe he's still there" is wondering and passes). The standing absence
  fact triggers only on present-tense claims in the stream tail (with
  "someone"/"person" as triggers it rode 60% of calls and fed itself).
  EPISODIC PEOPLE RECORD: `person_arrived` is now written on the captioner's
  adjudicated belief OFF→ON edge (vision/gaze.py wrote it on the face
  tracker's first sighting per session — mannequin faces + every restart
  minted a visitor); `person_left` is written on the verified OFF edge,
  backdated by the empty-look time — nothing had EVER written it, so the
  visitor reflection read "someone arrived … and you never saw them go" for
  every arrival ("six visitors accumulate"). state_manager closes an arrival
  left open by the previous run at restore; reflection.py says only "someone
  came by" for open spans older than this boot.
- pixel diff: only decides whether sending video is worth considering
- ego_motion flag (servo delta >2°/frame): breathing sway (~1-1.2°) + gaze
  nudges flag frames OFTEN — that's expected; only used to pick steady
  frames for superframe pairing
- person_angle (camera_pan + bbox offset × FOV): person-specific scene
  motion — angular movement >4° in window
- person-count changes only count as motion when flow agrees something
  moved (YOLO flicker on a still person used to read as constant
  arrivals/departures)
- VIDEO POLICY (asymmetric, June 12): real scene motion → send all frames
  (temporal change is true, ego noise rides on top); still room → steady
  frames only, or fall back to ONE still image (a still can't invent
  motion — the "moving with purpose" phantom came from ego frames inside
  superframe pairs). Motion detection is YOLO math, never the model
  watching video, so movement always switches video back on.
  Verify: `[VIDEO] Skipped: still room...` lines in console.
- dwell trigger: scene_motion is False → 30% chance of 2-caption
  "stay with that thought" development
- OWN-BODY GUARD (machine.py): tilt <75° (looking >15° down) + no face →
  YOLO person-hits are the machine's own arms, not a visitor. Suppresses
  person/person_count/person_angle in the frame snapshot, the gaze
  aware-state (so no phantom episodic arrivals), and person_present to the
  captioner. June 12: an own-arm hit became both phantom arrivals AND a
  stored identity fact

## Design rule: memory must never override live perception

Core facts are injected into every prompt as ground truth — so they must be
PATTERNS ("one regular visitor, most days") never SNAPSHOTS ("two people sit
facing each other"). A stored snapshot made the model see people for hours
after they left (June 12). People-facts are excluded from the per-caption
prompt entirely: present-tense presence belongs to the live detection layer
(situational line); the people-pattern only reaches awakening/memory mode.

## Open-vocabulary object detection (Phase 1, Aug 5 — OPEN_VOCAB_ENABLED)

Zero-shot object naming so the machine can find the things the machine talks about.
`perception/open_vocab_detector.py` (`OpenVocabDetectorThread`) wraps YOLO-World-S
(`models/yolov8s-worldv2.pt`) — **CPU-only** (60ms/frame; the 3090 belongs to the
27B and Flux). Fed from the camera loop next to the YOLO/ArUco `set_frame` calls;
runs every `OPEN_VOCAB_INTERVAL` (4s) THROUGH normal movement like the YOLO
tracker (second live tuning, Aug 5 — a settle gate starved detection). Only a
genuine mid-saccade frame is skipped (`OPEN_VOCAB_SETTLE_VELOCITY` 20 deg/s,
near the physics velocity caps); below that, velocity just sets
`settled: True/False` on results — provenance, not suppression (efference-copy
principle). Results carry capture-time pan/tilt; each term is flagged `novel`
if absent from the previous pass. Overlay: capped at `OPEN_VOCAB_MAX_BOXES`
(4) — best box per term, new arrivals ranked before confident regulars; boxes
hide once the gaze drifts `OPEN_VOCAB_DRAW_MOVE_TOL` (6°) from capture — the
tolerance must exceed tremor jitter (~2°/axis position noise, invisible to
velocity) or boxes flash, the first live run's symptom. Magenta boxes + labels in the preview window, drawn only while the gaze
hasn't moved since capture.

- Vocabulary: `OPEN_VOCAB_VOCABULARY` in config — the machine's promote-ready terms from the
  Phase 0 scan (`debug/phase0_report/`). Hot-swappable via `set_vocabulary()`
  (recompiles CLIP embeddings, ~4s) — the Phase 2 promotion hook.
- Per-term confidence floors (`OPEN_VOCAB_TERM_FLOORS`): mannequin heads are real
  but faint; book/cardboard box need extra proof.
- Person suppression: detections mostly inside the person-tracker bbox are dropped
  ("sculpted human head" matched a live person in Phase 0).
- Location dedup: strongest box wins a patch; same-term nesting collapses, small
  object in front of a big one survives.
- NOT yet wired: no LLM/prompt consumer, no spatial registry, no gaze targets —
  detector output is structured data only, by design (session brief Phase 5:
  keep the channels separate). Kill switch: `OPEN_VOCAB_ENABLED = False` restores
  prior behaviour exactly.
- Standalone test: `debug/test_open_vocab_detector.py [frame.jpg]`.

**Phase 3 — spatial registry + registry glances (LIVE, Aug 5:
SPATIAL_REGISTRY_ENABLED, GAZE_REGISTRY_GLANCES_ENABLED).** The world map:
`perception/spatial_registry.py` (`spatial_registry` singleton) folds each
settled detector pass into per-term anchors in servo angles (box center →
absolute angle via the machine.py person_angle convention: HFOV 60°, VFOV 34°;
image-y down = tilt down). EMA-smoothed (`SPATIAL_REGISTRY_EMA`), 7-day decay,
persists in `event_log/spatial_registry.json`. Unsettled detections never move
anchors. Idle gaze consumes it: `_update_registry_glance` in `vision/gaze.py`
sits ABOVE the LLM-zone override in the idle target chain — every
`GAZE_GLANCE_INTERVAL` (45s jittered) the gaze commits to a target for
`GAZE_GLANCE_DWELL`: staleness-weighted revisit of a known object (recent
discoveries boosted 3x) or, `GAZE_GLANCE_EXPLORE_WEIGHT` (25%) of the time, an
under-visited pan bucket ("look around"). Arrival triggers the existing
stillness logic → stillness settles the gaze → detector fires on settle → the
anchor sharpens: look→arrive→see is one loop with no new choreography. Person
tracking outranks everything, untouched. Console: `[👁️] Glance (revisit):
pink shelf → ...`. (STALE CLAIM REMOVED Sep 3: `get_self_motion()` /
`info["self_motion"]` was documented here but never existed in code.) Test:
`debug/test_spatial_registry.py` (angle math, EMA, policy split).
**INVESTIGATE GLANCES (Sep 4, attention round — docs/attention-round-sep4.md):**
`pick_glance_target` gains a third kind: with INVESTIGATE_WEIGHT (0.25) the
gaze commits to a FAMILIAR STRANGER — conf ≤ INVESTIGATE_CONF_CEILING (0.35),
hits ≥ INVESTIGATE_MIN_HITS (500); the live map carried a wall lamp at 783k
sightings, conf 0.20 — uncertainty-weighted, 15-min per-term cooldown. The
cycle carries the attested fact (`caption.investigate`: "seen it many times
without ever being sure of it"), the close look accepts the glance, and
discernment verifies it. Glance choices + checks are logged facts now
(`glance_start`/`glance_check`). "What IS that?" stays the machine's move.
**ANCHOR VERIFICATION (Sep 3, world-anchor build):** a detector re-sighting
within WORLD_ANCHOR_CONFIRM_DEG (10°) of the stored anchor stamps
`last_verified_ts` on the entry — position stability, not mere existence; a
far sighting moves the EMA but verifies nothing. Consumed by
`verified_recently_matching(label, window)` → the familiarity line's "still
in the same spot" now REQUIRES a verification within WORLD_SAME_SPOT_WINDOW_S
(900s), else the softer "a few times now" line ships (prompts must not claim
positions the code can't vouch for). Passive in-view misses deliberately do
NOT count against entries — CPU detector recall is noisy; deliberate revisit
glances keep sole miss authority (the absence ladder above).

**Phase 4 — cognizant glances (Aug 17): thought↔gaze closed both ways, plus
discernment.** Three couplings on top of Phase 3:
(1) THOUGHT LEADS GAZE — after each stored caption the captioner calls
`spatial_registry.note_mentions(caption)`; a registry term the monologue just
named pulls the next glances 4× for `SPATIAL_MENTION_BOOST_S` (180s).
(2) GAZE INFORMS THOUGHT — `build_situational_line` notes the glance ONSET
once per glance ("Turned to look where the rooster figurine should be.", via
`gaze.get_glance_info()` — revisit glances only, explores stay silent), so
the view change is the machine's own act, not an unexplained cut.
(3) DISCERNMENT — the registry is often wrong, so glances verify: when a
settled detector pass coincides with an active revisit glance AND the camera
actually points near the anchor (within HFOV/3 — a clamped glance is not
evidence), the pass is the verdict (`note_glance_result` in the open-vocab
thread). Seen → memory holds (misses reset; any re-sighting elsewhere also
resets). Not seen → conf ×0.7 per miss; the 2nd consecutive miss queues an
absence EVENT the situational line delivers once ("The rooster figurine
isn't where it was." — absence as real observation); the 4th forgets the
anchor — the map stores where things ARE. **ABSENCE THROTTLED (Aug 28)**: the
bare 2-miss rule minted 105 events in one evening (run 640cb96e, one per ~4
min — CPU detector misses are routine, and the monologue's emptiness/ghost
register fed on the drip). An event now also needs an established anchor
(`ABSENCE_MIN_HITS`=5), a per-term cooldown (`ABSENCE_TERM_COOLDOWN_S` 6h),
and a room-wide gap (`ABSENCE_GLOBAL_GAP_S` 15 min); weak terms decay and get
forgotten silently. Test:
`debug/test_glance_cognition.py` (mention boost, miss ladder, gates, line events).

**Phase 5 — the close look (Aug 28): the crop reaches the voice.** The audit
proved the machine already looks closely (37 crop examinations in run
640cb96e) — but only a label-checker ever saw the result. Now the same
coincidence discernment trusts (revisit glance + settled detection during it,
which stores a fresh crop) can hand the crop to the MONOLOGUE:
`captioner._maybe_close_look` fires when the last glance is a fresh revisit
(`gaze.get_last_glance` — active-or-just-ended, because a ~7s dwell can end
between caption cycles) with a crop captured DURING it; that caption cycle
sends the upscaled crop instead of the room (`_write_close_look_crop`, saved
beside the frame for provenance — the event log's image_path IS what the
machine saw), with one fact-line in the prompt (registry `caption.close-look`:
your own act; a close view, not a new scene — the zoomed pixels are the whole
invitation, north-star P2). Guards: `CLOSE_LOOK_MIN_INTERVAL_S` (300s — a
beat, not a mode), `CLOSE_LOOK_MAX_AGE_S` (45s freshness), never on
salience-hot / eye-contact / inward cycles, and never in a session's first
`CLOSE_LOOK_MIN_SESSION_S` (120s — run 3f59eae6's FIRST caption woke up
looking at a laptop crop instead of the room: a boot-churn glance during
startup playback passed every freshness gate; the awakening owns those
minutes); close look beats video for its
one cycle (a parked gaze's diff is saccade, not event); num_predict 120.
One channel per fact: the close-look line owns the glance — the situational
onset note is suppressed for that glance. Caption log rows carry
`close_look: <term>`. Kill: `CLOSE_LOOK_ENABLED=False`. Test:
`debug/test_close_look.py` (gates, freshness, ownership, crop writer).

**Aware-churn fix (Aug 10 evening).** The gaze flickered idle↔aware every few
seconds on marginal YOLO hits ("person detected but no tracking target" →
5s timeout → look away → re-trigger), and each 90s-spaced flicker minted an
episodic "someone arrived" (vision/gaze.py ~1160 — a THIRD arrival system,
feeding identity events). Fixes: (1) `YOLO_PERSON_MIN_AREA_FRAC` in
object_detection.py — tiny "persons" are phantoms; size filter beats raising
YOLO_CONFIDENCE_THRESHOLD (which worsens the known seated-still misses);
(2) idle→aware entry debounced (`AWARE_ENTRY_CONFIRM_S`, 2s ≈ two idle-cadence
passes) AND requires an actual bbox to aim at — no more aware-with-no-target.
Face DNN sensitivity knob remains `CONFIDENCE_THRESHOLD` (0.72, raised June 28
for mannequin faces) — untouched, not implicated in this churn.

**Presence identity — the "106th man" fix (Aug 10).** The machine read the one
regular man as endless strangers. Causes: the presence line said "Someone's
come in." on every ON-edge (an anonymous stranger each return — the model
confabulated a count), and core_facts.people was empty. MEASURED dead end:
CLIP cross-outfit similarity (0.70) is BELOW cross-person (0.76) — appearance
embeddings cannot say "same man, new jacket"; do not retry. (Face embeddings
are the real cross-day tool — future, new dependency.) The fix is the
single-occupant PRIOR: the presence line is now the definite singular —
"He's come in." (person_count 1) / "People have come in." (count > 1) /
"He's back." (session re-ID resumed, only when PRESENCE_REID_ENABLED — OFF
since ~Aug 6 by the artist's hand; all re-ID calls no-op while off).
(The relational-mode context line that echoed this register — a hardcoded
"He's here." in get_relational_context — was REMOVED Aug 25 with the function:
it bypassed the ledger/regime machinery entirely and duplicated the presence
fact; presence is solely the situational line's. relational carries no
context fn now.) Gaze-aware belief decay
(re-applied — the Aug 5 version was lost to another session's
`git checkout -- captioner/captioner.py`, see transcripts): absence only
accumulates while the gaze points near last-seen
(PRESENCE_ABSENCE_LOOK_TOLERANCE); not-looking is not evidence of absence.
The singular register is a CONCLUSION, not a hardcoded fact (artist's call):
the arrival ledger (`presence_identity.record_arrival` →
`event_log/presence_arrivals.json`) tracks {ts, person_count} per genuine
arrival; `singular_regime()` (7-day window, ≥80% single-person) picks "He's
come in." vs "Someone's come in." — an exhibition's crowds flip the register
back within hours, no config change. Re-ID re-measured Aug 10: CLIP is dead
at every scope (same-outfit-same-session 0.70-0.74 vs cross-person
0.67-0.76); PRESENCE_REID_ENABLED stays False until an OSNet/face-embedding
backend replaces embed_crop.

**Body schema — visual self-recognition (LIVE, Aug 10: BODY_SCHEMA_ENABLED).**
The arms were a hole in the world model: YOLO called the drawing hand a person
(→ phantom presence while drawing), the object detector labelled an arm
"rooster figurine". `perception/body_schema.py` (`body_schema` singleton,
persistent `event_log/body_schema.json`): TWO-FACTOR self test, place +
appearance — measured (Aug 10) that appearance alone fails here (arm mid-draw
scores 0.75–0.83 vs its own last pose; the hanging wooden figure scores 0.87 —
CLIP tracks pose, not identity, and the studio is full of sculpted limbs).
Inside the harvested reach envelope (pan/tilt-conditioned image regions) the
bar is `BODY_SELF_THRESHOLD` 0.72; outside it `BODY_SELF_STRICT` 0.92.
References harvest by proprioception: CNC phase "executing" + gaze drawing
lock + faceless person-box at the workspace = own arm (`maybe_harvest`, called
each caption cycle; face in view blocks harvest so a visitor can't poison the
gallery). Consumers: captioner presence — a faceless "person" matching the
schema no longer counts as seen (face evidence always wins; veto never fires
against an actual face), sets `info["own_arm_visible"]`; open-vocab detector —
self-matching detections dropped pre-storage (never reach overlay/registry/
audit). Person tracker itself untouched. Seeded from real frames; verified
5/5 verdicts (arm re-seen = self; artist standing in the arm region = not;
wooden figure = not, saved by the place gate). Test/seeding:
`debug/test_body_schema.py [--seed]`.
Consistency rework (Aug 17 — rooster flickered over the arms all night):
the old self-filter checked only the top-4 boxes by CONFIDENCE, so in a
busy pass the arm's patch ranked 5th and sailed through unchecked. Now the
embed budget (`BODY_SELF_CHECK_BUDGET` 6) is spent envelope-first (place-
matching boxes are exactly the ones worth checking), and every confirmed
self drop records a sticky self-region: for `BODY_SELF_REGION_TTL` 20s,
any box overlapping that place at the same pose drops with NO embed
("recent self region" in the log). Arms don't teleport; the filter no
longer flickers with the budget.
Proprioceptive drop (same day — the 0.74 rooster on the drawing hand): a
confident wrong label beats every floor, and the CLIP appearance vote is
exactly the witness being fooled (hand+pencil reads as beak). While
`current_drawing_phase == "executing"` the arm is certainly over the
paper — the harvest's own evidence — so any box in the body envelope at
this pose drops on PLACE ALONE ("drawing, body envelope" in the log).
Outside drawing, the two-factor test is unchanged.
Flood fix + promoted desk zone (same day, two rounds): overlap-over-
smaller-box let a huge floor detection "contain" a small arm ref, count
as in-envelope, and blanket the frame via sticky regions — envelope and
sticky claims are now containment-directed (detection ≥60% inside the
ref, `BODY_REGION_CONTAINMENT`), sticky regions >25% frame are refused,
and proprioceptive drops never seed them. Then the reverse failure: the
3 bottom-strip refs can't contain the raised mid-frame hand, so nothing
dropped at all. Answer (artist's call — promote self explicitly):
`BODY_DRAWING_SELF_ZONE` — while EXECUTING an object-sized box (≤20%
frame, `BODY_DRAWING_ZONE_MAX_FRAC`) mostly inside the desk region IS
the body, no gallery/CLIP needed ("drawing, desk zone" in the log);
background can never qualify (size cap + containment). The gallery also
self-enriches from CLIP-confirmed drops (sim ≥0.80, in-envelope, while
executing, ≤15% frame) so the envelope learns the hand's places.

**Adjudicated presence, phase 1 (Aug 18: PRESENCE_ADJUDICATION_ENABLED,
`perception/presence_adjudicator.py`).** The arrival system was structurally
broken (16 false "genuine arrivals" in one studio day; re-ID disabled because
CLIP can't do cross-outfit identity): arrivals were edge-triggered on YOLO's
person binary in a room full of humanoid sculptures. Now a FACELESS
person-candidate does not commit the presence belief — the machine's own eye
looks once. The question carries no content priors (the artist's law: "I
cannot tell it what or how to think, only provide the structural
perspective"): "Look closely. What is this? One short line, plain words."
The ONTOLOGY of its free reply decides — person-reference commits presence
(arrival fires then), artificial/thing-reference records the machine's own
description in the entity ledger (`event_log/entity_ledger.json`), whose
place vetoes candidates for 6h (`ENTITY_VETO_TTL_S`) before re-asking;
ambiguous replies ("a seated figure") yield NO verdict and the belief holds
until one lands. Face evidence bypasses entirely — faces commit directly,
the veto can never fire against one. Rate-limited
(`PRESENCE_ADJUDICATE_MIN_INTERVAL_S` 25s), yields to drawing generation,
verdicts logged as `decision {event: presence_adjudication}` and
`prompt_type: presence_adjudication`. Gate wired in captioner._assess_scene
(before the belief flip); adjudicator thread started in machine.py beside
the label auditor. The parser's lexicons are generic English (person-words /
artificial-markers / ambiguous body-shape words), extending
OPEN_VOCAB_PERSON_NOUNS — code contributes ontology-reading only, never
candidate categories. Test: `debug/test_presence_adjudication.py`.
Phases 2-3 (entity ledger anchored in the spatial registry + identity as
continuity of the machine's own dated descriptions) designed, not built.
NOTE: effigy stillness-enrollment below is now redundant in the mind's path
(the adjudicator gates presence long before 10-min stillness) and is slated
for demotion to a when-to-ask hint after a judging run.

**Effigy memory (Aug 17: EFFIGY_ENABLED, `perception/effigy_memory.py`).**
The legless floor robot fires the YOLO person tracker constantly ("child"
in captions). Discriminator is TIME: a faceless person-box that holds
pixel-still for `EFFIGY_STILL_S` (10 min) is not a person — real people
can't. Enrolled effigies (persisted `event_log/effigy_memory.json`) veto
the person state AND the frame-buffer presence flag at their place
(machine.py, beside the body-schema veto); a face there evicts instantly
(face evidence always wins); 2h unseen expires. Known limit (config
comment): an effigy that itself moves never accumulates stillness — that
case needs appearance seeding, not built yet.
Consumption-edge gating (same day, second pass — the blue person box on the
drawing hand persisted): machine.py now reads `cached_person_verdict()` (never
computes — an embed in the main loop would hitch the servo physics; the
detector thread keeps the cache warm each pass) and when the verdict is self,
`update_yolo_detection(False)` — so gaze awareness/tracking, bbox smoothing
and the person overlay all see no-person. The overlay draws a gray "SELF" box
instead. The old `own_body_likely` tilt heuristic (machine.py, June) stays for
person_angle only.

**Label audit — the self-correction loop (LIVE, Aug 10: LABEL_AUDIT_ENABLED).**
A wrong label looks healthy from the inside (hits accumulate either way; the
artist: labels "don't correct themselves" — cable bundle stayed "wire basket",
styrofoam head stayed "wooden mannequin torso"). `perception/label_audit.py`
(`LabelAuditThread`, started in machine.py beside the detector): every
`LABEL_AUDIT_INTERVAL` (10 min, skipped while a drawing generates) the
well-detected registry term least recently audited has its latest settled crop
(detector keeps per-term crops) shown to the 27B — "what is this? plain
appearance names" (`prompt_type: label_audit`). Same name → confirmed.
Different → CLIP head-to-head on the crop via a PRIVATE YOLO-World judge (live
model's compiled vocab untouched); challenger beating the incumbent by
`LABEL_AUDIT_MARGIN` is promoted (origin "audit", bypasses recurrence
threshold) — the rooster pattern, automated. Incumbent never removed: it keeps
its true referent, loses only the stolen patch in future contests. Verdicts
(confirmed/relabelled/held/no_candidates) land on the registry entry and in the
event log as `vocab_promotion {event: audit}`. Verified on the real cases:
styrofoam-head crop → incumbent scores 0.00 on its own crop (its wins were
context), "white styrofoam head" 0.25 → relabel fires; cable-tangle-on-face-
cast crop → all names ~0 → held (honest: that patch is YOLOE visual-prompt
territory). Test: `debug/test_label_audit.py`.
Audit discipline (Aug 17 — the rooster gap): `challenger_already_known` was
a no-op (promotion, the audit's only lever, had nothing to promote when the
better term already existed — the rooster kept every stolen patch). Now ANY
lost head-to-head puts the incumbent under discipline: a dynamic floor at
its live EMA conf + `LABEL_AUDIT_FLOOR_NUDGE` (0.08), capped
`LABEL_AUDIT_FLOOR_CAP` (0.5), persisted as `audit_floor` on the registry
entry; the detector merges these with the static term floors (max wins) per
pass, so the term must fire above its own junk-inflated average to claim a
patch. A later confirming audit lifts the floor. Console: `[LabelAudit]
'…' under discipline: floor 0.40 …`.

**Phase 2 — vocabulary promotion (LIVE, Aug 5: OPEN_VOCAB_PROMOTION_ENABLED).**
The recursive part: what the machine says shapes what it can see.
`perception/vocab_promotion.py` (`vocab_promoter` singleton) is fed each
accepted caption from `captioner._process_frame` (right after context
compression). spaCy noun chunks (reuses `utils/pattern_recognition.nlp`) →
rolling window count (`OPEN_VOCAB_PROMOTE_WINDOW` 300 captions) → threshold
(`OPEN_VOCAB_PROMOTE_THRESHOLD` 10) → `set_vocabulary()` hot-swap. Filters keep
mythology upstairs: no proper nouns (coinages), no person heads
(`OPEN_VOCAB_PERSON_NOUNS`), no undetectable heads (shadow/corner/tonight —
`OPEN_VOCAB_STOP_HEAD_NOUNS`), no self-narration (`OPEN_VOCAB_SELF_NOUNS`:
machine/gear/lens — the mirror doesn't chart itself), no abstract suffixes, no
near-duplicates of existing terms (subsumption: "monitor" vs "computer
monitor"). Eviction under cap (`OPEN_VOCAB_MAX_TERMS` 40): ghosts first, then
fewest detector hits; evicted terms get a re-promotion cooldown (churn fix).
Ghosts = promoted, never detected for `OPEN_VOCAB_GHOST_AFTER` — kept and
logged; looking for what isn't there is data. Every promote/evict/ghost event →
event log (`LogType.VOCAB_PROMOTION`) + readable history in
`event_log/vocab_promotion.json` (survives restarts; re-compiled into the
detector on attach). Replay test: `debug/test_vocab_promotion.py [n]` — on 800
real captions promotes pen/workbench/screen/paper/table/curtain/blank
page/glass and nothing else.

## Presence belief: gaze-aware decay + re-ID scaffold (Aug 5)

The "genuine new presence" misfire (the artist greeted as new dozens of times a
day) had two causes; one is fixed, one is scaffolded:

**Fixed — gaze-aware decay** (`captioner._assess_scene`): the presence belief's
240s decay clock now only ticks while the gaze is pointed within
`PRESENCE_ABSENCE_LOOK_TOLERANCE` (30°) of the last-seen spot
(`person_detection_state.is_looking_at_last_known_location`). Previously the
machine's own wandering decayed the belief — absence-of-evidence read as
evidence-of-absence — and every look-back fired a false OFF->ON arrival. Same
bug class as the blur/efference issue. Departure now requires having actually
looked and found nobody, accumulated (`_absence_watch_s`), not wall-clock.

**Scaffolded, DISABLED — session re-ID** (`perception/presence_identity.py`,
`PRESENCE_REID_ENABLED = False`): rolling gallery of person-crop embeddings;
on an OFF->ON edge, a match against recent sightings suppresses the arrival
(`presence_resumed` in scene info). Disabled because
`debug/test_presence_reid.py` proved CLIP image embeddings rank scene
similarity over identity (different people 0.87, same person 0.49 across
scale change). Needs a real person-reid embedding (OSNet-class, ~2MB, CPU)
dropped into `PresenceIdentity.embed_crop`, then re-run the test and enable.
`DetectionMemory.get_person_crop()` added for the crop path.

**Aug 31 — the re-arrival TIME prior (the fix that didn't need re-ID).**
Measured: 73 "genuine" arrivals in one solo workday, median 1.9 min apart —
all the artist returning from out-of-frame. Two independent arrival systems
each had a too-short memory: gaze.py's episodic recorder used a hardcoded 90s
absence heuristic, and the captioner belief's `matches_recent()` returned
None with re-ID off, so EVERY re-sighting after the 240s belief decay
counted as an arrival. Both now share `PRESENCE_REARRIVAL_WINDOW_S` (1800s,
env-tunable): a sighting within the window of the last believed presence is
the SAME VISIT resuming — no arrival event, no episodic record, no salience
spike ("[👤] Re-detected"). Re-ID, when enabled, overrides the prior in both
directions. Departures are now confirmed in retrospect: the belief/state
transition happens on the sweep's honest verdict as before, but the episodic
`person_left` is only WRITTEN once the absence outlasts the same window —
backdated to when they vanished (`episodic_log.record(timestamp=…)`);
re-sighting inside the window cancels it silently
(`person_detection_state._pending_departure`). Consequences: the episodic
record means what it says, "They've come and gone N times" counts real
visits, the visitor reflection organ stops distilling phantom traffic, and
the B4 unchanged-ness clock can actually accumulate (the longest
episodic-quiet stretch in the 8h before this fix was 10.3 min — under B4's
20-min threshold — in a room where nothing happened all day).

## Known-weak / watch list

- **Mood engine** (mood/mood.py): core signal is the LLM mood read (every 8
  captions via context_compression._absorb_mood) + person nudge; the keyword
  lexicon was retired July 10 and the pattern-engine novelty nudge Aug 12.
  Remaining weakness: the 5-label ladder crushes the continuous vector
  (continuous-mood redesign = phase C, docs/mood-novelty-audit.md).
- **Concept near-duplicates**: "still desk" / "desk lamp" / "white table" etc.
  accumulate; matching works but the store sprawls. Candidate: periodic merge.
- **Observations**: storage was dead until June 12 (empty perception arg).
  Memory mode only quotes real memories once the store has >5 entries from
  >1h ago — give it runtime.
- **Superframe vs multi-image**: superframe needs steady frames; if logs show
  constant fallback to all-frames, the 2° ego threshold needs tuning.

## Dead / deprecated (do not revive without checking docs/memory-redesign-plan.md)

- **Aug 30 2026 — the activation network is RETIRED** (branch
  claude/memory-retirement; memory-effectiveness-audit-aug30.md §1):
  captioner/activation_memory.py deleted — ActivationNetwork, ContextualMemory,
  the per-caption activation_snapshot.json dump (activation_visualizer.py has
  no feed now), the every-8-captions compression boost (it was inflating
  times_seen on the concepts ledger), get_beliefs, and the novelty signal
  end-to-end. Boredom survives, computed in MemoryMixin.observe from concept
  metadata + a per-concept recent-attention table (same boost/decay/weights);
  its only consumer remains caption sampling (temp 0.85 / num_predict 110 when
  > 0.7). Also removed: MemoryMixin's never-read timeline/day_stones/
  known_people/primary_person/self_model (and their state_manager round-trip),
  and the drawing system prompt's permanently-false "no person yet" clause.
  The census deletions (claude/census-deletions, dead-code-census-aug30.md)
  landed the same day — zero-behavior-change, five commits.

- **Aug 30 2026 trim pass** (docs/trim-plan-aug30.md §1, five revertable
  commits "trim 1a"–"trim 1e"): the dead caption-prompt layer
  (build_caption_prompt_with_options + drawing-introspection prompt,
  build_focused_caption_prompt, _build_simple_system_context,
  PERCEPTION_SYSTEM_PROMPTS, the STATIC_SYSTEM_PROMPT trio,
  should_include_context, the unreachable observational router branch);
  whole files perception/spatial_memory.py, vision/spatial_awareness.py,
  vision/drawing_inspection.py, config/model_settings.py (base drawing
  options inlined in prompt_interface — payloads unchanged); ~25 orphaned
  symbols across captioner/vision/utils/safety; machine.py's nonexistent
  uArm "controller" backend (teach is the only backend); the retired grbl
  wanderer's subprocess machinery (pause/resume gantry hooks kept);
  run_machine.py, labs/, and root clutter. ~2,000 lines, zero behavior
  change; each commit reverts independently.

- **Aug 12 mood/novelty teardown** (docs/mood-novelty-audit.md tiers 0–3):
  utils/pattern_recognition.py (motif engine + saturated novelty; spaCy
  singleton moved to utils/nlp.py for vocab promotion), hand_control/ app
  (only hand_expression.py survives for servo calibration),
  grbl/idle_movements.py + run_idle_movements.py (wanderer subprocess),
  config/word_lists.py, build_environmental_caption_prompt,
  should_include_context's pressure/curiosity/relational/mood branches and
  the "restless" literals, set_novelty_score (activation network is now
  novelty_score's ONLY writer), get_pattern_data, get_temporal_feeling,
  get_breathing_modifiers, LogType.MOTIF/MOTIF_SCORE, top-level
  movement_recordings/*.json. TIER 4 same day: the frozen captioner island
  (current_mood_vector/current_emotion_state/emotional_journey,
  describe_current_mood, mood_to_feeling, the vector felt-fallback, the
  constant prompt lines "Everything feels slow." / "Right now I feel calm." /
  "You are feeling {balanced…}") — replaced everywhere by the LIVE
  felt-state, line omitted when none.
- utils/ollama.py — REMOVED July 9 (with mistral-nemo and the whole Ollama backend; llama-server is the sole backend, logging moved to utils/llm_log.py)
- get_session_greeting, after_perception, build_monologue_prompt etc. —
  removed June 2026 dead-code purge
- subconscious.py — REMOVED July 2026 along with its debug suite
- **_perform_introspection / _synthesize_self_model / _update_core_facts**
  (context_compression) — RETIRED June 28; identity now distilled from the
  reflection loop (distill_reflection). ~345 lines removed.
- **_compress_perception** (model_wrapper) — removed June 28 (the grandfathered
  "Already noticed" buffer compressor; no callers).
- generate_awakening_message() — listed as "superseded by generate_internal_
  awakening()" BUT machine.py still calls it (943/954). Two awakening paths
  coexist; reconcile before removing. NOT dead.
- reason_about_caption + REASON_INTERVAL (every-320s shallow reflection,
  output discarded) — replaced June 12 by the reflection loop
- SemanticMemory per-concept reflection worker — replaced June 12 by the
  reflection loop (old per-concept reflections still readable in the
  observations collection)
- system-prompt registers (_REGISTER_BORED/ALERT/NEUTRAL) and _mood_clause —
  deleted June 12 in the north-star teardown; do not re-add style fences,
  fix what's being stored instead (north-star principle 1)
- docs/reasoning-model-plan.md — superseded by docs/north-star.md + the
  reflection loop

## Gate catalog — the sticky-slot ruleset (July 9, scrutinized with the artist)

**The voice is free.** No gate bans words from captions. The principle is
DURABILITY: a caption evaporates from the stream in ~6 cycles; the persona
and concept labels re-inject indefinitely. Anything transient (a visitor, a
happening) must not become standing identity — the sticky slots play by
stricter rules, and every entry below was earned from a real poisoning.

**Reject reasons** (captioner._caption_reject_reason — since Aug 22 split
into ECHO-CLASS, spoken but never stored, and SHAPE-CLASS, retry once
hotter else silent skip; 3 consecutive unstored cycles erode the oldest
stream entry — see "Gate split (Aug 22)" above): template_echo (same
5-word opening as a stream entry, punctuation-blind) · assistant_speak
(_STREAM_META_MARKERS: "as an ai", "language model", service closers
"would you like/let me know/feel free to", "the user", token leaks
"<think"/"<end_of") · cjk_drift · numeric_fragment (REDRAWN Aug 28,
artist's call — the old flat 8-letter floor also killed every real
one-word thought ("Rain.", "Still.") while the genre frame promised "a
single word", so the window never held a short entry to imitate; now only
digit-bearing stubs and <2-letter symbol scraps die) ·
number_chain (second number-led thought in the window) ·
phantom_drawing (present-tense marking acts while the pen is parked —
state-checked; free while GRBL executes; "as I draw closer/breath" idioms
exempt) · word_salad (≥12 words with <15% function words — salad is
maximally novel, invisible to every similarity gate; July 9 lesson) · tail_echo (a second consecutive short fragment re-saying the
tail; ONE short restatement is emphasis and passes — artist's call) ·
prompt_parrot (short caption fuzzy-matching a prompt line) ·
refrain_echo (NEW July 27: a shared run of 6+ consecutive words with any
stream entry — the world thread carries phrases forward and a verbatim
formula rode it as a chorus, "…nothing moves but waits for something else
to happen first" ×3; opening-echo can't see mid-sentence repeats; 2-3 word
thematic motifs still pass) ·
outward_address (NEW July 28, register measured not enumerated: ≥2
second-person tokens = the text has acquired a reader — the machine's own
voice says "you" at most once, to a rooster; also planning openers "I'll
begin by…" and parenthetical meta "(Note: …)". The marker list alone leaked
18/58 captions the day the reflexive frame landed. Same density screen on
`_is_plantable_prior` so an assistant tail can't seed the next session's
awakening). Strips
(salvage, not reject): "1)" enum prefixes, "12... 11..." countdowns,
trailing #hashtags. Watch-only: >0.6 word-overlap vs last two thoughts.

**Persona slot** (_valid_self_fact, write AND load — one sentence,
re-injected every call, the strongest amplifier): must be first person,
≤24 words, no similes. Banned registers, each with receipts: reality-DENIAL
(reality/simulation/glitch/distortion — June spiral; existential noticing
is ALLOWED, "existence" was removed July 9) · surveillance-as-identity
("i observe/track/monitor", "wait for movement" — June: made every caption
a security camera; watching is the situation, not the self) · assistant
self-description (compound forms only: "text generator", "await
instruction", "your prompt", "the user" — July 9: "I am a text generator…"
collapsed the voice into awaiting-input theater). "The person" is NOT
banned anywhere — relational self-knowledge ("I miss the person who comes
on Tuesdays") is legitimate identity; scene-text personas are already
rejected by the first-person requirement.

**Concept labels** (_ABSTRACT_CONCEPT_WORDS): affect words (nightmare,
dread, void…) can't become catalogued OBJECTS that the familiarity line
resurfaces ("That nightmare again — it's always there", the May anxiety
loop). Captions muse about them freely.

**Not bans at all**: _PERSON_WORDS (familiarity skips people — the
presence line owns them; one channel per fact) · _DRAWING_LEXICON (a
trigger for the drawing-echo recall, not a filter).

## Watching itself draw (July 9)

During GRBL execution the caption worker switches to
`_process_drawing_introspection`: one thematic consolidation at drawing
start (unchanged), then `_watch_drawing` every `DRAWING_WATCH_INTERVAL_S`
(20s): current frame (gaze holds the paper + arm) + the drawing intent +
the document stream → a watching-myself-draw caption, gated and stored
like any other. The 2026-02-03 refactor emptied this time because the old
camera couldn't see the paper; it can now. Because the captions enter the
stream, a finished drawing is remembered as lived experience — before
this, the machine drew only in blackouts and met its own work afterwards.
Rejected watch captions skip silently (no retries while the arm works).
Logged as `mode: drawing_watch` / `prompt_type: drawing_watch`.
Dec 21: the frame is cropped to the sheet, the cue carries elapsed time and
progress, and the samplers are the caption's — see the Dec 21 entry at the top.

## The drawing pipeline's memory (July 9 provenance fix)

One drawing = ONE drawing_memory entry: created at prompt generation
(`completed=False`), enriched in place by the drawing-start thematic
reflection (`update_last_drawing` — this used to add_drawing a duplicate),
and promoted by `mark_last_completed()` from `register_drawing`, which
fires only after GRBL physically executed. **The artistic arc and drawing
summaries read executed-only** — a ComfyUI generation that never reached
paper is an intention, not part of the oeuvre. Window: 24 entries.

## Drawing trigger (Aug 17: DESIRE MODE — north-star step 5 live)

The want decides (docs/drawing-trigger-desire-plan.md). Each caption cycle
past the gates (DRAWING_INTERVAL check cadence, startup delay, cooldown,
not-generating/executing — the salience deferral was removed Aug 12), and
past the hard DRAWING_MIN_INTERVAL floor (900s), `should_draw` in desire
mode fires on the FIRST of: startup (first drawing of a session rides the
timer — testing-era rule), hunger (DRAWING_HUNGER_S, default 2h since last
drawing), or a persisted drawing-directed want (desire slot, word-boundary
lexicon, ≥600s old). No formed want → no drawing; the no is structural,
never asked. The old scoring formula was DELETED in the Aug 19 consolidation
(proven a pure timer, 26/26; git history keeps it — no formula mode flag
remains). Every evaluation logs DECISION `trigger_decision`
(mode/will_draw/reason/desire+age/drive_level).
The monologue always carries time-since-last-drawing (system prompt,
`get_last_drawing_age_line`, executed-only, survives detox) — hunger is
legible to the machine. Cutover evidence: 5 shadow days, formula 26/26
drew, shadow 7/26 with every refusal explainable.

**THE DRIVE (Aug 18, shadow phase — docs/drawing-drive-plan.md).** Desire
mode proved honest but clockwork-with-extra-steps (the ecology regrows a
drawing-want within minutes of every spend, so fires land at the floor).
Artist directive: no timers at all — an energy. `drawing/drive.py`:
continuous level charged per-hour by arousal (mood_vector[1], injected in
machine.py — never the 5-label ladder) + a standing drawing-want, discharged
to zero by physical completion, monotonic-clock only, persisted in
event_log/drawing_drive.json, boot-seeded 0.9 (testing era). Currently
SHADOW: every trigger_decision logs `drive_level`; tune DRIVE_*_PER_H env
knobs against real days, then `DRAWING_TRIGGER_MODE=drive` makes it the
decider (no floor/ceiling/age gate — only the hardware gates remain).
Proof: debug/test_drawing_drive.py.

## Paper check (Aug 20: PAPER_CHECK_METHOD="vlm" — the machine's eye judges the sheet)

The gate before any physical drawing. Three call sites, all through
`safety.paper_detection.check_paper_before_drawing`: early (drawing/drawing.py,
before ComfyUI gen), post-home (grbl/grbl_utils.py), and image_monitor before
CNC execution. The kinetic get-clear (arms tuck + hold) wraps every check.

- **"vlm" (default)**: `PaperDetector._check_vlm` parks gaze on the table
  (same search plumbing, tight range), grabs PAPER_VLM_FRAMES frames (2) from
  the aruco thread's shared frame, and asks the loaded model per frame
  (PAPER_CHECK_PROMPT in captioner/prompts.py — structural PAPER/MARKS lines
  anchored to "the wooden surface nearest to you, at the bottom of your view"
  because the studio has several tables and the first live fire judged the
  workbench; PAPER: UNSEEN allowed, parses to unclear). Gaze settle before
  frame 1 is PAPER_VLM_SETTLE_S (4s — the live gaze EASES; 1.5s shot a frame
  mid-travel). Verdict states: blank_paper / drawn_paper / no_paper /
  unclear. **Only all-frames-blank_paper allows.** Consensus never claims
  more than every frame agrees on: any drawn sighting → drawn_paper, ALL
  frames no → no_paper, anything mixed/failed → unclear (blocks, but the
  monologue stays silent — no false "no paper" while a sheet is in view).
  KNOWN LIMITS: at 1280x720 (16:9, cropped vertical FOV) with tilt already
  at TILT_MIN, the drawing table sits at the frame's bottom edge; marks
  hidden under the hands/objects on the sheet can read as blank — the
  kinetic get-clear pose matters for MARKS accuracy. **Aug 31: that exact
  failure fired live** — NO 'paper' get-clear recording exists
  (session_paper_*.json missing from movement_recordings/arms/), so
  paper_clear() has returned 0.0 on every check since Aug 20 and its
  warning was DEBUG_MODE-gated (silent). The gantry sat parked on the drawn
  band; two frames honestly agreed blank → false ALLOW → one wasted ComfyUI
  cycle; the post-home backstop (clear view by construction — homing moves
  the carriage) caught it before the pen moved. FIX (same day): when the
  kinetic hook is registered and the get-clear didn't run, an all-blank
  consensus DOWNGRADES to unclear (blocks, monologue silent; summary logs
  "→unclear(uncleared view)"), and the missing-recording warning prints
  loudly at the check site. Drawn/no_paper verdicts stand — occlusion
  cannot fake marks into view. ALLOW resumes once a 'paper' get-clear move
  is recorded in the panel and lands as session_paper_*.json. A drawn-on
  sheet, bare table, clutter, unparseable answer, or model failure all BLOCK —
  the vlm path fails CLOSED at every layer (paper_detection outer except,
  check_paper_before_drawing, and both call-site fallbacks are method-aware).
  Check frames + responses land in event_log/paper_checks/. ~8s per check.
- **"aruco" (legacy fallback)**: 12s organic marker search, marker visible =
  no paper. Blind spot: ANY occlusion reads as paper (Aug 20 bench test:
  false-allowed on a bare table); errors fail OPEN. Kept intact as the
  toggle-back.

**The machine knows it refused (Aug 20, same day).** check_paper_before_drawing
publishes the verdict to state_manager (paper_state + last_paper_check_ts;
errors publish "unclear", never a fabricated "no_paper"). The caption builder's
DRAWING/PAPER STATE block reads it TTL-gated (PAPER_STATE_TTL_S, 30 min —
past that the claim would be memory posing as present-tense truth):
no_paper → caption.no-paper ("no paper on the desk — you can't draw…"),
drawn_paper → caption.paper-drawn ("the sheet already carries a drawing…"),
blank/unclear → nothing. Both fragments live in the registry (panel-editable).
This REVIVED dead wiring: caption.no-paper existed but paper_present was
never set anywhere; image_monitor's 5s last_paper_check_ts dedupe window is
also live now. Second channel: the early-check skip records the state-aware
failure reason in drawing_memory ("already a drawing on the paper" vs "no
paper"), which the workspace context speaks for 10 min ("you wanted to draw
but the sheet on the desk already carries a drawing").

Why: the aruco system was built for a model that couldn't judge a surface;
the 3.8 arm can (6/6 on bench + correct drawn_paper block on first runtime
test). First live fire (17:04, run e9a24f3a): frame 1 read blank, frame 2
caught the sketch — the 2-frame unanimous rule blocked where single-frame
would have false-allowed. Future clause parked: drawn_paper could someday
mean continue-on-same-sheet via ControlNet + executed-stroke provenance
instead of refusing.
Proof: debug/test_paper_check_runtime.py (end-to-end),
debug/test_paper_vlm_check.py (quick A/B), debug/test_paper_vlm_matrix.py
(labeled scenario matrix, accumulates results.csv).

**Get-clear recording now EXISTS (verified Sep 10).** The Aug 31 note above
describes a period with no 'paper' dataset; `TemperamentLibrary.scan()` now
returns `paper: ['session_paper_a.json']`, so `paper_clear()` returns a real
duration and the uncleared-view downgrade no longer fires on every check.

## Finished-drawing capture (Sep 10 — Step 2c of the completion ritual)

**The machine now sees what it made before the paper goes.** Until Sep 10 the
completion ritual homed the gantry, UNLOCKED the gaze (releasing it from the
drawing surface), and then let the uArm hook discard the sheet — no capture
anywhere in the post-draw path. The drawing was thrown away unseen.

**Ritual order (set Sep 10 by the artist)** — the drawing finishes, the body
gets clear, the camera captures, and only THEN does the machine home and the
uArm take the sheet:

    2a  pen UP (was welded to the $H below; nothing may move over the sheet
        with the pen down, and 2b/2c now move things)
    2b  gantry park — direct G0 on the ritual's own port, see below
    2c  finished-drawing capture (kinetic get-clear + gaze park + frames)
    2d  $H home + pen-up reassert
    3   gaze unlock  ·  4  completion memory  ·  4.5  uArm hook → discard

**The SAME recorded take plays as before the drawing — but in two halves.** At
this point in the ritual the bus drops x/y twice over: `_send_plan_raw` returns
early while `is_drawing()` (= `state_manager.is_executing_cnc`, cleared only at
Step 5), and `gantry.alive` is False because `gantry_release()` closed the port
when the drawing began — re-acquired only at Step 7. A recorded 'paper' take
therefore plays its ARM tracks and **silently drops the gantry**.

So the gantry half is replayed by `grbl/paper_gantry.py` onto the serial link
grbl_utils already holds open: same file the bus picks, same samples, same
`clamp_to_reach` floor, same 0.1-unit jitter skip and feed derivation as
`GantryLink.goto`. Acquiring the port through the bus instead would reset GRBL
and home it — exactly what the ritual defers until after the photograph. The
two halves start together and the capture sleeps for `max(arm_clear,
gantry_clear)` (`extra_clear_s`), so the shutter waits for the slower one; the
replay thread is joined before `$H` so nothing else touches the port mid-move.
The pen must be UP first, which is why 2a exists.
Live take: session_paper_a.json → 195 moves, 24.5s of recording.
With more than one 'paper' take recorded the arms pick at random
(`paper_clear` uses `random.choice`) while the replay takes the first sorted —
they can desync, and the replay prints a warning saying so. Keep one take.
FINISHED_CAPTURE_GANTRY_PARK = (X, Y) is the fallback for a take with no x/y
track: an explicit `G90` + `G0` (explicit because setup_basic_grbl only sends
G90 when use_absolute_positioning is on, which it isn't — absolute mode is
otherwise inherited from GRBL's power-on state). None = no park.

`drawing/finished_capture.capture_finished_drawing()` reuses the paper gate's
choreography exactly:

1. `hooks.on_paper_check_start` → `kinetic_bus.paper_clear()` — both arms and
   the gantry play the recorded 'paper' take; returns clear-seconds, capped by
   FINISHED_CAPTURE_MAX_CLEAR_S (20s, well inside KINETIC_PAPER_MAX_HOLD_S=30)
2. gaze parked at PAPER_DETECTION_GAZE_PAN/TILT — **re-tuned Sep 10 on the live
   rig from 80/65 to 90/70** (debug/find_paper_gaze_angles.py): the sheet sat
   at the frame's bottom edge, fine for the gate's yes/no but cropping the
   drawing itself. Pan 90 matches the drawing-watch pan, so the camera no
   longer swings sideways between watching the pen and judging the sheet.
   Shared by the gate, this capture and the "paper" chosen-glance;
   drawing-watch tilt stays separate (set_drawing_mode, TILT_MIN+2) — with
   range 0 here (a still camera;
   the gate's organic drift needs update_paper_search_target(), which only the
   aruco sweep calls), settling FINISHED_CAPTURE_SETTLE_S (4s)
3. FINISHED_CAPTURE_FRAMES (2) frames via `safety.paper_detection.grab_table_frame`
   — the one shared implementation — written to event_log/finished_drawings/
   as `finished_<stamp>_<i>.jpg` at JPEG q95
4. gaze released (which also drops the drawing lock, making Step 3's unlock a
   no-op), then `hooks.on_paper_check_done` → `paper_release()`

Last path filed on `state_manager.last_finished_drawing_image` (+ `_ts`);
logged as NEW_DRAWING / `finished_drawing_captured` with frame count and
`view_cleared`.

**CAPTURE ONLY, on purpose.** Nothing is asked of the model. The critique
removed Aug 5 ("judge THE PAPER, not the ComfyUI image") wants a
post-processed image — deskewed, cropped to the sheet — and this step exists
to produce that raw material first. Toggle: ENABLE_FINISHED_DRAWING_CAPTURE.
Fails silently by construction (swallows its own exceptions, and the call site
wraps it again): a failed photograph must never block the ritual or the uArm
discard. Proof: debug/test_finished_capture.py (stub camera + stub hooks,
asserts clear → park → frames → free → release ordering and the disabled /
no-camera / raising-hook paths).

## Drawing prompt generation (July 10: DRAWING_ANALYSIS_MODE="stream"; Aug 10: stocktake beat + register freedom)

Up to THREE calls (prompts.stream_drawing_analysis), replacing the 5-step committee:

0. **Stocktake** (Aug 10, `DRAWING_REVIEW_ENABLED`, logged as
   `prompt_type: drawing_review`) — before choosing, the machine reads the
   SAME materials the intent will get (whole executed ledger — now all 24
   entries, was 8 — plus reflections retrieved by TWO keys: the stream tail
   for the moment, the body-of-work text for the work itself) and writes a
   2-4 sentence first-person note on where the work has been going and what
   it's missing. The note joins the intent materials AND is stored
   (memory type `drawing_direction`); the PREVIOUS note is read back with
   its age — successive drawings answer a remembered direction instead of
   starting from amnesia. Not the 5-step returning: it reads only real
   material (ledger, own reflections) and speaks in first person.
1. **Intent** — one call in the machine's own voice (_SITUATION system
   prompt + "it's time to draw"). **Sighted since July 27**: the current
   camera frame rides on the call (it arrived as image_path and was DROPPED
   before — the machine decided what to draw blind, which is half of why
   everything became abstract gesture). The system prompt names the choice
   explicitly — draw the room / an object / a person, or something
   remembered, or something imagined; nothing is the wrong kind of drawing
   (the old "Not a report of the room" prohibition structurally excluded
   figuration and is gone). Materials, in this order: "the attached image
   is what you see right now", **the raw record (Aug 18)** — up to 30
   verbatim hour_log entries from the last 45 min, oldest to newest
   ("Your own record of the last N minutes — everything you saw and
   thought"), replacing the 5×400-char stream tail that left intents
   detached from lived experience (same summary-of-summary disease the
   reflection loop had before its July 12 raw-record cure; stream tail
   remains the fallback when hour_log is empty and still feeds the
   reflection-retrieval near-key), drawing musings from the session
   (300 chars — was 120, mid-word), felt state, the sticky slots each
   stated ONCE with age
   ("Since earlier today, you've wanted: ..." — the 5-step printed
   identity==belief twice and led with them, so every drawing became a
   portrait of the same sentence: hovering-pencil ×3 on July 10), the
   executed body of work as plain chronological lines
   (`get_executed_sequence`, no LLM — repetition stays VISIBLE, never
   forbidden: motif fixation is a choice per the artist, drawing the same
   image blindly is a loop), a **vocabulary-loop mirror** (a ≥5-char
   content word present in ≥3 of the last 4 executed lines gets named
   once: "Worth noticing: 'spiral' — in almost every recent drawing" —
   the circle/crack/spiral night of July 20 looped in words, not images),
   and the best-matched reflection as a DATED 400-char prose excerpt
   ("Once, 6 days ago, you found yourself writing: ...") — subjects-only
   starved the drawing of the system's best writing; the date framing is
   the memory/present-conflation rule. The intent is stored as the memory
   entry's compressed_summary (the machine's own words, not ComfyUI prose)
   and logged as `prompt_type: drawing_intent`.
2. **Render** — a FORMATTER, not a style authority. **REWRITTEN Aug 12-17
   (blur diagnosis, memory: comfy-blur-diagnosis)**: the Aug 10 version
   injected "crisp, high-contrast… pure-white background" boilerplate into
   every prompt; the blur it fought turned out to be flux-dev's soft basin
   around sparse subjects at guidance 4.0 (seed-decided), fixed by
   COMFY_FLUX_GUIDANCE=2.5 — blur suppression is guidance's job, never the
   prompt's. The formatter is now one short paragraph: the machine's own
   words wherever they hold (its style/treatment words pass through — that
   channel IS artistic growth), b/w line-art anchor, metaphor translated
   into visibles ("feeling arrives as image, not explanation"), presence
   not absence, adds nothing of its own, never mentions plotters/tracing/
   vectors/machines. Medium truth lives UPSTREAM of the render — since Aug 28 in the
   registry fragment `drawing.medium`, appended to the stocktake + intent
   system prompts (it rode BOTH situation frames before, which put the
   drawing manual in every caption's inner voice; artist's call to split).
   Same guarantee as before: no stage ever imagines color (Aug 15: a finger
   rendered RED because intent had never been told; body color-words beat
   the prefix).
   TRIGGER_PROMPT reverted to the 2025 "impostor black and white sketch
   line art " (the Jul 27 "sharp clean lines…stark white background"
   prefix measurably worsened the blur era). Temp 0.5, logged as
   `prompt_type: drawing_render`. Fallback: raw intent (observer register,
   safe per 2025 evidence). Inspect offline:
   `debug/test_drawing_intent_prompt.py` assembles the real intent prompt
   from disk state, no model needed.
3. **Post-queue echo (Aug 17: LLM summary call RETIRED)** — the old
   `drawing_summary` call re-described the RENDER prompt and stored the
   paraphrase as a second `drawing_intent` memory (every drawing remembered
   twice, two voices). Now display line, `state_manager.current_drawing_prompt`,
   and the `drawing_intent` memory entry all carry the REAL intent verbatim
   (no LLM call). The memory write stays because the live
   drawing-introspection caption mode reads that type ("Your recent
   artistic expressions").

The 5-step committee (context_rich_multi_step_drawing_analysis — env essay /
emotion manufacture / intent / technique fiction / synthesis) was DELETED in
the Aug 19 consolidation: kept "for A/B" since July 10 and never A/B'd.
Stream is the only pipeline; DRAWING_ANALYSIS_MODE flag removed.

## Physical execution fidelity (Aug 10-12 2026)

Traced stage-by-stage (SVG → gcode → warp → paper) after "barely legible"
sheets; the SVG→gcode conversion was faithful, everything physical wasn't:

- **Feed**: distance-scaled speeds RETIRED — pen-down runs one flat
  `GRBL_DRAW_FEED_RATE` (450), pen-up `GRBL_TRAVERSAL_FEED_RATE` (2000).
  February's good sheets were an accidental flat-420 (vpype's 0.03mm segments
  all classed "micro"); centerliner v2's 0.43mm segments pushed the same
  formula to 700-2000 on ink.
- **Pen lifts**: `GRBL_ENABLE_PEN_OPTIMIZATION` now defaults FALSE — on a
  small dense drawing every pen-down fell within the 5mm cluster threshold,
  so ENTIRE sheets ran on the shallow S38 fast lift (3 servo units above the
  documented grazing point, unflat surface): traversals dragged ink through
  the figure. All lifts now deep (S34) + settle dwell.
- **Scale/position**: the warp stream path bounds-normalizes
  (`find_xy_bounds_from_lines` → `warp_transform_line(min_x, min_y, …)` →
  `WarpCalibration.apply_to_line`). Max-only normalization had kept the vpype
  page margin inside the mapping: ink spanning 16-34 of a 0-34 domain printed
  at u 0.47-1.0 — half scale, pressed into the window's right edge (the
  extrapolated calibration strip). Ink now fills the window centered
  (verified: 83x138mm right-edge → 111x184mm centered on a real drawing).
- **Window**: paper_window grown 5% to 260x184mm (backup
  warp_calibration.json.pre_grow2); at 1.05 nothing clamps, ~23% of the
  perimeter rides extrapolated calibration (mild edge curvature, accepted).
- **Tone-aware fills** (Aug 12, `CENTERLINE_TONE_FILLS` default ON,
  prototyped in debug/tone-centerliner-proto/): a detected ink mass renders
  as pen tone — gray-quantile bands drive hatch density along the region's
  own axis, cross-hatch only in the darkest band, locally-dark accents
  become outlined marks, one contour per mass — replacing the uniform 45°
  screen. Artist kept the round-4 config after A/B previews. Known limit:
  fine features in smooth tone (eyes) still band away — the long-term want
  is stroke-native generation, not more filtering. Legacy path verified
  bit-identical behind the flag.
- **Centerline engines** (Aug 12, `CENTERLINE_ENGINE`, default "dsv" since Aug 12 evening — artist's call):
  "v2" = skeleton graph walk (+ tone fills above). "dsv_hybrid" = stroke
  layer through Deep Sketch Vectorization (SIGGRAPH 2024, vendored at
  DSV_HOME=/home/impostor/Deep-Sketch-Vectorization with own venv+weights,
  offline-safe; bcnc/dsv_hybrid.py bridge), masses through the tone
  renderer — fidelity to the generated image. "dsv" = whole ink through
  un-thinned DSV, NO tone fills — the stroke-elegant reduction the artist
  judged best on the eval sheets. Slot: post-ComfyUI pre-GRBL, before
  finish_drawing_generation releases llama-server; frees ComfyUI's cache
  first (it reloads every gen anyway). ~10-35s GPU, ~2-4min CPU fallback,
  and every DSV failure falls through to the v2 skeleton walk. Eval sheets:
  debug/tone-centerliner-proto/engine_comparison_3way.png.
  **Processing resolution (Aug 17)**: predict_s1's default 512 quartered the
  1024 render's pixel area and silently dropped faint strokes/hatching
  (missing-lines complaint: ink coverage 84.5%, broken contours on the
  pointing-hand sheet). Now DSV_RESIZE_TO=768 (coverage 97.2%, 300→612
  strokes, ~31s) with a VRAM ladder: 768 → 512 → CPU; 1024 does not fit
  the 3090 (~23GB). A/B artifacts: scratchpad dsv_ab/ (session 6f7ab315).
  **Physical detail chain (Aug 17, pointing-hand forensics)**: execution was
  clean (revive-link holding; only the chronic post-completion G54 homing
  timeout) and feed is fine — the physical losses were the 512 vectorization
  (above) + sub-mm hatching ticks not landing. Dwell history: 0.12→0.2
  (Aug 17)→SPLIT Aug 18 (sheets still "dotted": motion outran the S34→S56
  landing) into GRBL_PEN_DOWN_SETTLE_S=0.35 / GRBL_PEN_UP_SETTLE_S=0.2
  (legacy GRBL_PEN_SETTLE_DWELL_S env honored as fallback for both; ~7min
  dwell total on a 767-stroke sheet). WARP_INK_SCALE tried 0.85 Aug 17,
  REVERTED to 1.0 Aug 18 — the shrink compounded the dotted feel. Thick-marker renders worm-maze DSV
  (--thin can't split fused fat strokes) → generation now biased fine-tipped:
  "fine-tipped black ink pen / thin line" in the `drawing.medium` fragment
  (stocktake + intent system prompts; lived in both situation frames until
  Aug 28) + formatter anchor. vpype tolerances (0.1/0.05mm at ~5x warp upscale) noted as the next
  cleanup lever, not yet changed.
  **GPU slot contract (Aug 12 night, artist's rule)**: llama-server must not
  start until g-code is FULLY generated; it runs alongside GRBL execution
  only. Enforced by is_generating_drawing: image_monitor RE-ARMS the 5-min
  window when it picks the PNG up (the queue-time timer was expiring
  mid-vectorize and letting the 27B load against DSV), and the release
  moved from image_monitor into process_svg_to_grbl, immediately after the
  servo g-code is written. dsv_hybrid also polls nvidia-smi after freeing
  ComfyUI (release lags the /free call — the OOM race) and scales DSV
  output by its DECLARED canvas (DSV emits at 2x its processing resolution;
  assuming input scale doubled coordinates → the "zoomed/cropped" sheet).
- **Serial revival** (Aug 12): pen-lift commands were timing out with TOTAL
  silence mid-drawing (`Timeout on M3 S38, response=[]` — 8 of 9 drawings
  failed in one afternoon; suspected loose cable / servo-spike stall; the
  same fd answered again seconds later). On a silent TimeoutError the
  executor now calls `_revive_link` (poll `?` up to 20s, watch for a Grbl
  banner) and retries the line in place — G90 absolute makes the retry
  idempotent. Banner = controller rebooted = position lost = abort to
  pen-safety + re-home, as before. Budget `GRBL_SERIAL_RECOVERY_MAX` (3)
  per drawing. Half-inked sheets were ALSO a major "barely legible" cause;
  failed executions never fire `spend_desire`, which is why one want
  (the red foam finger) re-drew four times in an afternoon.

## Kinetic bus (LIVE — default ON since July 27: KINETIC_BUS_ENABLED)

`motor_panel/kinetic_bus.py` — the motor panel's markov generation lifted
into the runtime, behind the mood system. machine.py starts it INSTEAD of
`start_hand_controller()` + `organic_left_arm` (all three want
/dev/arduino_lefthand — never two at once; set the flag False to fall back
to the legacy pair). It owns the lefthand device only (fingers, elbow,
shoulder, wrist); gantry idle stays with grbl/idle_movements, gaze/lung
with their systems.

- THE AWAKENING (July 28, final form): machine.py enables the bus with
  await_homing=True — the body holds STILL through the whole init — and
  at the main-loop threshold a background `_awakening` thread HOMES THE
  GANTRY DIRECTLY (find_grbl_port + ensure_homed in-process, port closed
  after — no subprocess in the path) and starts the uArm's opening play,
  WHILE the main loop brings up the camera window, gaze, lung and bulb.
  KINETIC_HOMING_WAIT_CLEAR=False (artist's call): the homing
  choreography and the $H sweep run SIMULTANEOUSLY — the dance is
  recorded to stay clear of the gantry; set True to restore
  clear-first gating. The first temperament blooms when homing completes.
- IDLE WANDERER RETIRED (July 28): grbl/idle_movement_manager.start()
  refuses (RETIRED flag) — the Lissajous wanderer no longer runs. Its
  pause/resume module functions now forward to the gantry arbitration
  hooks below; stop_idle_movements kept in cleanup to kill strays.
- THE RIGHT ARM IN THE TEMPERAMENT (July 28, KINETIC_GANTRY): the bus
  owns a headless `motor_panel/gantry.py` GantryLink between drawings —
  the datasets' recorded x/y play through the same markov chains as the
  servos (reach-clamped, G1 at chain tempo, ≤3 segments pipelined, pen
  UP unless KINETIC_GANTRY_PEN). The awakening `gantry_acquire()`s:
  port open (resets GRBL) → ensure_homed (tuck choreography fires,
  simultaneous with $H) → the link KEEPS the port and generation flows.
  Drawing arbitration: the legacy pause/resume call sites (grbl_utils
  completion ritual, image_monitor) fire `utils.hooks.on_gantry_pause/
  on_gantry_resume` → bus releases (pen up, port closed) before a
  drawing and re-acquires (re-home + choreography) after. The
  is_drawing() hard gate still drops every plan/pen send as backstop.
  Proof: debug/test_gantry_runtime.py (pty GRBL discipline + bus flow/
  gate/release/re-acquire).
  Failsafe KINETIC_AWAKENING_MAX_WAIT_S if homing never arrives. After
  ANY homing, the SAME dataset resumes (continuity, not a re-pick).
- GANTRY LISTENING + RELEASE RACE (July 28 evening): the first live run
  parked the right arm despite a healthy pipeline (offline repro with
  the real datasets flows 60+ targets/12s — debug/repro pattern in
  test_gantry_runtime). Two fixes: (1) Player.stop() could race
  start() during the homing choreography assembly — a crash inside
  home_release that ensure_homed silently swallowed, which could also
  eat the HOMING_SENTINEL write (sentinel now writes BEFORE the hook;
  Player start/stop take a lifecycle lock and a stopped latch).
  (2) GantryLink was DEAF: it never read GRBL's replies, so an
  alarm-locked or error-rejecting GRBL looked identical to success.
  The link now probes '?' at attach (logs the status line, shouts if
  Alarm), logs its first three streamed G1s, and reports any non-ok
  reply (error:N / ALARM) deduplicated. Diagnosis on hardware:
  debug/test_gantry_live.py (machine.py stopped) homes and sends
  dataset coordinates echoing every GRBL reply.
- EMPIRICAL COLLISION SAFETY (Aug 1, KINETIC_SAFE_*): the camera/IK
  calibration idea was dropped — the machine never needs to know where its
  hands ARE, only which motor COMBINATIONS are safe, and the recordings
  are thousands of those. Both arms train as ONE chain group (x, y, elbow,
  shoulder, wrist, fingers), so a normal walk is demonstrated by
  construction; the danger is the glue. Measured: 8400 pooled
  combinations, neighbours ~1.2-2.0 units apart, but straight-line
  crossfade midpoints land 6.9 (worst 12.1) from anything performed and a
  full gaze lean 11.0 — continuously. motor_panel/safe_envelope.py is a
  cKDTree over the pooled recordings; kinetic_bus._guard runs every send
  (~0.02ms) against the MERGED both-arm pose, since sends arrive split.
  Three details paid for by measurement: the pull target is the average of
  8 neighbours (a single nearest one flips and snaps, 3.6 units), with the
  true nearest as fallback when that average sits off the curved cloud;
  only the channels IN this send may move (a correction written elsewhere
  is discarded, leaving the combination stray); and the correction is
  eased AND slew-capped (KINETIC_SAFE_SLEW), because a raw projection jump
  is exactly the snapping recorded movement exists to avoid. A/B on the
  live bus (crossfades + full lean + startle): median stray 7.5 -> 3.9,
  worst 14.2 -> 10.1; isolated crossfade/lean cases land exactly on the
  3.0 threshold. Inactive (everything passes) without scipy or
  recordings — the guard must never be why the body stops. Proof:
  debug/test_safe_envelope.py.
- THE CHAINS WEREN'T CHAINS (July 31, measured): keying identity at 1 degree
  on all seven servo channels at once meant two moments had to agree on
  every joint to merge — a 600-sample take trained ~568 states with
  BRANCHING FACTOR 1.00. The markov walk was the recording as a linked
  list, and the gaze CHOICE bias (which reweights candidates) had nothing
  to choose between; only the lean offsets ever did anything. Fixed in
  three parts: (1) IDENTITY IS COARSE, POSE IS FINE —
  KINETIC_STATE_BIN_SCALE (8x) merges states while train() stores each
  state's real averaged pose in `state_poses`, so the walk forks without
  quantizing the movement; (2) a transition's dt is now the DWELL time
  spent in the state, not one sample tick (without this, coarse states
  replayed ~14x too fast); (3) THE BODY'S SAMPLER in _pick — temperature,
  repetition penalty, min_p, same vocabulary as the model's, read live so
  mood moves them mid-walk (KINETIC_MOVE_*; arousal from
  mood_vector[1] via the bus's get_arousal). Second-order contexts are
  ~99% single-exit (momentum lock), so _candidates lets temperature above
  1.0 drop to first order — heat is what breaks the groove. Measured
  after: 10-14% of states offer a real choice, two walks share 57% of
  their steps instead of 100%, hot runs agree 34% vs cold 56%, tempo
  preserved. Proof: debug/test_move_sampler.py.
- PAPER-CHECK INTERRUPT + ORGANIC STARTLE (July 30): new bus state
  "paper" (session_paper_*.json) — when safety/paper_detection starts
  its check (vlm look or ArUco search) it fires hooks.on_paper_check_start → bus.paper_clear
  plays the recorded get-clear move (BOTH arms, gantry included via raw
  plan sends), waits the returned clearing time, searches, then
  on_paper_check_done → paper_release blends the SAME dataset back.
  Config: KINETIC_PAPER_TUCK_S / KINETIC_PAPER_MAX_HOLD_S. Panel: the
  runtime lab gained a "📄 paper check" preview button; the state list
  picks "paper" up automatically. STARTLE reworked: the startle take now
  plays RELATIVE (live pose + (sample − first) × NUDGE — zero-offset
  entry, no more frozen median pose), whole body including gantry;
  startle is suppressed while homing/paper own the body. Proof:
  debug/test_paper_startle.py.
- THE ACTUAL PARKED-ARM BUG (July 28, caught live in the terminal):
  KeyError 'x' — generators seed from the body's LIVE state, and the
  servo device reports no x/y (gantry position is commanded, not
  sensed), so the group chain owning the gantry DIED on its first step
  at every bloom (one dead thread per temperament switch; the surviving
  solo chain kept some servos moving, masking it). Fixed at both ends:
  engine._loop fills missing channels from the nearest demonstrated
  state instead of dying; kinetic_bus._live_state merges
  gantry.position ((0,0) after homing) into the seed. Regression:
  test_gantry_runtime's bus test now uses the production shape (a
  servo-only get_state).
- ONE MACHINE PER BODY (July 28): the "phantom left arm" (moving with
  machine.py 'off', glitching during runtime) traced to a forgotten
  login autostart — ~/.config/autostart/impostor.desktop →
  start_impostor.sh → hidden tmux session `impostor-system` running
  machine.py in a 5s restart loop since Sep 2025. Two machine.py
  processes interleaved bytes on the same serial ports. Guards now:
  (1) machine.py claims a flock via utils/single_instance.py — a second
  instance exits with a message; the lock dies with the process, so
  restart loops keep working; (2) every serial open (devices.py
  lefthand, servo_control lunggaze, grbl_utils CNC ×2) passes
  exclusive=True — a second opener fails loudly instead of garbling
  commands, and find_grbl_port's "?" probe now skips ports other
  subsystems hold. The autostart file itself is the operator's to
  remove (`rm ~/.config/autostart/impostor.desktop`) or keep for
  exhibition boot — the flock makes it safe either way. Firmware ruled
  out: the flashed clean variant has no autonomous code (the legacy
  .ino wanderers need a LEFT_ARM_ENABLE nothing live sends — panel
  extras removed July 27; debug/identify_hand_firmware.py verifies a
  flash in doubt). Proof: debug/test_exclusive_ports.py.
- LEGACY MOVEMENT WIRING REMOVED (July 28): machine.py no longer
  imports/starts/stops the old hand controller or organic_left_arm —
  no more change_to_emotion, start_autonomous_mode, send_reactivity_data
  (the "WARNING Hand controller not available" log spam is gone with
  them); the reactivity-pause block that drove the dead Markov loop is
  retired (the bus has startle/reach for person-reactivity). The unused
  hand_control_v2/ directory (zero consumers) is deleted. hand_control/
  modules remain on disk for the standalone legacy tools only — nothing
  in the runtime touches them; full deletion after the validated run.
- GAZE/LUNG DROPOUTS (diagnosed July 28): the lunggaze Arduino
  re-enumerates on USB hiccups (the /dev/arduino_lunggaze symlink
  vanishes and returns) and ServoController used to DISABLE ITSELF
  PERMANENTLY on the first I/O error — gaze+lung dead until restart,
  long predating the panel work. Now it drops the stale handle and
  auto-reconnects (throttled 3s) when the device returns, resending
  fresh state. If dropouts persist, the remaining suspect is physical:
  that board's cable/hub/power.
- EMOTION IS PULLED, not pushed: the bus calls
  `mood_engine.get_emotion_for_hand_controller` (injected at construction)
  every supervisor tick. The old push sites (`change_to_emotion` + the
  mood thread) remain as redundancy but nothing depends on them —
  deliberate hardening against years of push-plumbing accretion.
  Mapping verified: debug/test_runtime_wiring.py.
- HOMING (July 27, playback semantics): the "homing" dataset IS the escape
  choreography — home_clear() eases into the take's first sample, PLAYS it
  through once (straight playback, no markov), holds the final pose, then
  blends back on completion. Two trigger paths, both required because the
  idle subprocess is a separate process: (a) in-process —
  `grbl_utils.ensure_homed` calls `utils.hooks.on_grbl_homing_start/_done`
  (panel, manual tools); (b) cross-process — `idle_movement_manager.start()`
  plays the choreography and WAITS before spawning the subprocess (covers
  machine.py startup homing + every resume-after-drawing respawn: the
  recorded movement is the machine's first gesture on boot), and
  `ensure_homed` touches `utils.hooks.HOMING_SENTINEL` on completion, whose
  fresh mtime the bus watches to release the arm.
- MONITOR: `motor_panel/runtime_monitor.py` — a small read-only Tk window
  opened by machine.py in the old hand controller's slot
  (KINETIC_MONITOR_UI): NOW PLAYING + rotation countdown, pulled mood,
  dataset tree with the playing one marked, gaze vector, ⚡ test.
  The full practice room stays the standalone panel (ports exclusive).

- Bundle choice: session files `movement_recordings/arms/session_{state}_*.json`,
  state = the 5 mood emotions or "drawing" (overrides emotion while
  `state_manager.is_executing_cnc`). Several per state rotate on a dwell.
- DRAWING GATE (July 27): while is_drawing(), the bus drops ALL plan (x/y)
  and step (pen) sends at the output layer — the right hand belongs to the
  GRBL execution, whatever the active dataset's chains contain. Runtime v1
  is doubly safe (owned=lefthand: gantry channels never even train there);
  the gate future-proofs any widened ownership and makes the panel lab's
  drawing checkbox faithful.
- Emotion arrives by PULL (the injected `get_emotion=` wins every 2s
  supervisor slow-lane); the machine.py `set_emotion(...)` push sites are
  redundant-by-design backups. Since Aug 12 the push samples AFTER
  analyze_mood, so it is no longer a tick stale.
- Transitions are seamless: new generators seed from live servo positions
  and ease into the NEAREST demonstrated state (KINETIC_CROSSFADE_S).
- Modifiers (July 27 redesign — directional logic, everything blends):
  the GAZE CURRENT (polls vision.gaze.get_gaze_state; KINETIC_GAZE_* one
  config block): one direction vector driving three coordinated effects —
  LEAN (each applicable channel drifts a bounded number of degrees toward
  the gaze, settling/releasing over LEAN_TAU — the felt one, the whole
  body sways together), TEMPO (gaze-aligned transitions eager, opposed
  reluctant), CHOICE (markov transition reweighting; needs branching in
  the recording). Scaled by KINETIC_GAZE_STRENGTH (runtime tab slider).
  Poses only ever lean by a bounded smoothed amount; the walk never
  leaves demonstrated states (debug/test_gaze_bias.py).
  REACH (July 27, KINETIC_REACH_*): while a person is TRACKED
  (person_state visible — and face tracking already points the gaze at
  them, so gaze direction = person direction), the arm leans OUT toward
  them: the gaze picks a point in the arm's measured 9-point calibration
  square (motor_panel/arm_calibration.json; bilinear over captured poses
  IS the IK — measured, not modeled) and the temperament's field shifts
  partway toward that pose, ramping over REACH_TAU on arrival/departure,
  capped at REACH_MAX_DEG. Proportional joint-space fallback until the
  arm is calibrated. Proof: debug/test_reach.py.
  STARTLE prefers a RECORDED gesture: a dataset assigned under the
  "startle" state interrupts flinch-fast (KINETIC_STARTLE_CROSSFADE_S),
  plays through, blends back to the running temperament; freeze+snap only
  as fallback until one exists. Person ARRIVAL triggers it (cooldown
  against detector flicker). All auditionable in the panel's runtime tab
  (gaze pad, influence slider, ⚡ button); the panel opens on that tab
  when KINETIC_BUS_ENABLED is set.
- Proof: `debug/test_kinetic_bus.py` (bucketing, ownership, seamlessness
  bound, gaze current, startle, homing tuck, drawing gate) +
  `debug/test_runtime_wiring.py` (mood mapping, pull, homing hooks).
- PENDING RETIREMENT (legibility directive, after the first validated
  exhibition-length run on the bus): organic_left_arm.py, the hand
  interface's generation path, and the firmware wanderer variants — they
  are now bypassed by default but still in the tree as the fallback.

## Manual tools (real code, NOT in the runtime path)

Standalone utilities run by hand for calibration and setup — do not mistake
them for dead code, and do not expect machine.py to reach them:

- `grbl/setup_grbl.py`, `grbl/setup_grbl_grid.py`, `grbl/svg_to_grbl.py`,
  `grbl/grid_drawing_ui.py`, `grbl/manual_motor_control_gui.py` — CNC setup,
  grid calibration, and manual control GUIs (warp calibration workflow)
- `grbl/segmented_executor.py` — person-responsive segmented G-code execution;
  currently exercised only from debug scripts
- `tools/arm_gui_tk/` — 2-link arm kinematics GUI for skew correction
  (see docs/skew_calibration_quickstart.md)
- `bcnc/` — G-code conversion library; the runtime entry is
  `image_monitor/image_monitor.py` (raster → centerline SVG). Since July 21
  2026 the live tracer is `bcnc/svg_centerliner_v2.py` (skeleton graph walk,
  every stroke drawn once); `svg_centerliner.py` (v1, contour-of-skeleton —
  drew everything twice) is kept only until v2 is confirmed on paper.
  Same date, anti-blur generation knobs: TRIGGER_PROMPT says "ink" not
  "sketch" (config.py) and the depth ControlNet releases at end_percent 0.6
  (COMFY_CNET_END_PERCENT → drawing/comfy.py node 711).
- `labs/warp-fix-lab/` — experimental warp correction scripts, not integrated
- `debug/` — 103 standalone test/calibration scripts (all verified to import
  only symbols that still exist, July 2026)

## Dashboard + runtime modes (Sep 4 2026)

Remote browser dashboard (GoldSrc-console styled, phone-friendly, offline —
no CDN anywhere). Two tiers, one browser origin; Tailscale is the access
control (no auth built):

```
phone ── :8800  dashboard/server.py     SIDECAR, always-on, own tmux session
                 │   UI (index.html) · start/stop (wraps start_impostor.sh /
                 │   stop_machine.sh) · health probes (llama/comfy/GPU/disk) ·
                 │   caption SSE (tails live_captions.txt) · history (tail-reads
                 │   newest run logs) · ComfyUI gallery · drawing ledger ·
                 │   room cam (CAMERA_2_DEVICE, sidecar-owned) · mode toggle
                 └── /machine/* proxy → 127.0.0.1:8801  dashboard/machine_api.py
                         IN-PROCESS daemon thread (machine.py, pre-main-loop):
                         /state live snapshot · POV MJPEG (clean = frame_buffer
                         JPEGs; annotated = shared frame + own encode) ·
                         POST /shutdown = SIGINT to self = the RESTART button
```

- launch: `dashboard/start_dashboard.sh` (tmux `impostor-dashboard`, restart
  loop — it must outlive machine crashes); stop: `dashboard/stop_dashboard.sh`.
  STOP button = sidecar runs stop_machine.sh (STOP file + SIGINT); RESTART =
  `/machine/shutdown` (SIGINT only, supervisor relaunches).
- the sidecar works with the machine DOWN — that's its job. Machine panels
  grey out on the proxy's 503.
- room cam: `CAMERA_2_DEVICE` (config.py, env-overridable) must be a
  `/dev/v4l/by-id/...` path, never an index; MJPG fourcc forced (USB
  bandwidth); placeholder frame when absent; machine.py never touches it.

**Runtime modes** — `event_log/runtime_mode.json` via `utils/runtime_mode.py`
(mtime-cached poll; the filesystem is the bus, prompt_overrides pattern).
Persists across restarts by construction. `low_energy` gates (gaze pan/tilt,
lightbulb, LCD, camera, and the whole LLM loop all stay LIVE):

1. lung — machine.py main loop passes `servo_controller=None` to
   `update_lung_position` (breathing STATE keeps evolving, writes stop);
   one mid-range park write on the rising edge.
2. left arm — `kinetic_bus._enter_low_energy` (supervisor tick): stops
   gens/choreographies, eases to channel neutrals once (~3s), then ZERO
   writes; `status()["state"]` reads `"low_energy"`. A genuinely-moving
   safety clearing (homing choreography playing / paper / startle) keeps
   the body until its hold releases, then the supervisor re-parks. Exit
   re-picks a bundle ≤2s and re-homes the gantry (tuck fires).
3. drawing — `should_draw()` returns False with
   `last_block_reason="low_energy"` (throttled DECISION entry every 10min);
   drive NOT ticked (level frozen in drawing_drive.json). This transitively
   blocks ALL paper checks (every check site is downstream of the trigger).
   Reserved: a `digital_only` mode key would gate
   `image_monitor._process_png_to_gcode` instead.
4. awakening — machine.py `_awakening()` returns early: no uArm opening
   play, no gantry homing (matters on supervisor crash-restarts).

Bundled fix (same date): `graceful_cleanup()` now calls
`Captioner.shutdown()` — it previously had zero callers, so every shutdown
silently skipped the awakening-continuity save and the closing journal entry.

Gate check without hardware: `debug/test_low_energy_gates.py`.

## Identity in the frame (Sep 8) — descriptions retired, material for reasoning instead
`monologue.self-wrap` ("What you've come to know about yourself: …") is RETIRED
(empty fragment, no users) and `monologue.durable-wrap` ("What has stayed true
across days: …") is off the frame (DURABLE_IN_FRAME=false). Both quoted
first-person self-descriptions as standing facts; the self line "I measure
distance to a task repeatedly" produced captions that measured distances, and
the durable ledger held 40 facts of the form "I stare at objects until I
mistake them for threats". `prompts.identity_material_lines` rides on the
identity dose instead: `monologue.self-thought` (last sentence of the most
recent 'yourself' reflection, with its age, ≤ IDENTITY_THOUGHT_MAX_AGE_S) and
`monologue.self-question` (least-recently surfaced open question from the lore
ledger). `core_facts["self"]`, `self_notes` and the durable ledger still
accumulate (dashboard, consolidation, drawing intent) but reach no caption or
reflection prompt — candidates for retirement.

## Hybrid seam spacing (Sep 8) — `utils/llama_server._seam_prefill`
The trailing space on the prefill seam is conditional: kept after terminal
punctuation (without it a finished sentence reads as a finished turn — 2/8
empty replies in `debug/probe_prefill_space.py`), dropped mid-clause (with it
the model emits a token without its leading space — a word fragment:
"a bright, " → "icky spot"). `_clean_continuation` normalises curly/straight
quotes before matching and strips a short re-typed sentence when it is the
seam's whole last sentence. The 3.6-era "fragment seam" and "document mode"
were both re-tried Sep 8 and reverted (see config notes on SEAM_MODE and
STREAM_MODE).

## Wiring changes, Sep 9–10 (branch `rebuild/pre-mind`) — see docs/where-we-are-sep9.md
- **Frame** — `genre.hybrid` overridden via `config/prompt_overrides.json` (gitignored,
  live): the per-turn novelty demand and the change-hunt are gone; *"One thread
  moving through time, attentive to what you see now and where the thought itself
  leads."* Not yet baked into `prompt_registry.py`.
- **Caption path** (`captioner.py`, `47a990e`): an empty reply reaches the silence
  beat (it was `numeric_fragment` → retried hotter); a backend sentinel is dropped
  and logged, never gated; a retraction (`_RETRACTION_RE`) is exempt from the
  style-class echo gates but never from `_PHANTOM_REASONS`; `_DECISION_SPAN_RE`
  parses `LOOK stay; EXPECT …` and no longer eats lowercase prose (uppercase: any
  separator; lowercase: colon + head of line).
- **Presence** (`cbf5626`): `PRESENCE_REJUDGE_WHILE_BELIEVED` (default on) — a raw
  sighting while believed goes through `presence_adjudicator.gate()` like an edge;
  only `person` inside `ADJUDICATED_PERSON_TTL_S` refreshes the belief. Known
  artifact: gone/back edge lines every few minutes while the head keeps
  re-adjudicating as `person` (9/9); debounce + react/believe split designed, not shipped.
- **Reflection** (`2862c13`): material header is *"What you've been thinking over the
  last stretch, oldest first:"* (no "record"); `distill.system` extracts only;
  TRAIT may only quote the reflection. Parser and other slots unchanged.
- **Measurement**: `debug/measure_voice.py` (six voice metrics, `--hourly`),
  `debug/probe_pose_on_heads.py` (skeleton gate on saved frames, CPU).
- **Ops**: from any non-interactive/agent shell launch with
  `nohup setsid -f ./start_impostor.sh </dev/null >/tmp/start.out 2>&1` and ALWAYS
  verify with `pgrep -af machine.py` + `tmux ls` — the tmux server dies with the
  caller's session and the script still prints "[start] … running" and exits 0.
  Plain `setsid` held on Sep 10 05:45 and 09:49 and failed at 14:39 (one minute
  down with the artist present); `nohup setsid -f` held. Importing
  `captioner.captioner` from a debug script mints a stub `<id>-event-log.json`
  (15 KB, no captions); quarantine in `event_log/archive-stub-runs/`.
- **Stores**: full wipe Sep 9 17:29 (`force_memory_reset.py --backup`); the
  script leaves `lore_ledger`, `want_ledger`, `spatial_registry`,
  `vocab_promotion` behind despite claiming a complete reset.

## Wiring changes, Sep 11 (branch `rebuild/pre-mind`) — see docs/where-we-are-sep9.md §24–25
- **Mouth strippers** (`captioner.py`): `_COUNTDOWN_PREFIX_RE` only eats a stub that
  ends at whitespace/end ("40.548135" keeps its "40."; a comma run counts only
  when it is the whole text); new `_COORD_PAIR_RE` in `_strip_list_shape` removes a
  coordinate-shaped pair opening a sentence ("40.548135, -79.99", "547380,-120");
  `_LEAKED_STAMP_RE` / `_LOG_STAMP_LEAD_RE` also eat an AM/PM after a stamp (no
  more stored "AM..." orphans). Cause: the Sep 11 coordinate storm (356/649
  responses), §24. Test: `debug/test_format_strip.py`.
- **STANDING FACTS** (`prompts.build_standing_facts`; artist: *"the appropriate
  data should reach every single call"*): on EVERY caption-family call —
  `caption`, `caption_reroute`, `memory` (appended to the prompt), `drift_turn` and
  `wander_hop` (prepended to the ask) — live or not:
  - `caption.unchanged` *"Nothing has happened for {duration}."* standing from
    UNCHANGED_FACT_AFTER_S (now 120 s), duration moving; the phrase-change dose,
    the min-gap and the Sep 5 duration edge are gone (superseded, config vars kept
    unused);
  - `caption.looking-for` *"You've been looking {direction} for {duration}."*
    standing from HEAD_STANDING_AFTER_S (120 s); for the first HEAD_TURN_VERDICT_S
    (45 s) after a turn the pose-view referee's verdict rides instead
    (`caption.view-as-was` / `view-changed` / `view-new`), yielding to
    `caption.expect-check` when that fired this call (`agent._expect_checked_at`);
    the Sep 5 body-hold thresholds are gone (`build_body_line` keeps the
    parked/unparked edges only);
  - `caption.felt-arc-steady` standing from FELT_ARC_AFTER_S (now 600 s), no dose;
    the TURN variant keeps FELT_ARC_MIN_GAP_S.
  Words, never integers: `casual_time_string` spells numbers ("about six
  minutes", "about two hours"); a digit-led fact line was imitated as a
  digit-led opening. Tests: `debug/test_standing_facts.py`,
  `debug/test_time_and_loop.py` (B1 rewritten), `debug/test_agency_round.py`.
  History kept in the `build_standing_facts` docstring (B4's recitation lesson,
  the 3/2/1-of-458 measurement).
- **Ops**: `MOOD_SNAPSHOT_FOLDER` in the environment does NOT redirect the run log
  minted at captioner import — quarantine stubs after running debug scripts.
- **NATIVE VIDEO** (`VIDEO_MODE="native"`, default since Sep 11 — artist: *"try
  with the proposed video path just to see what happens"*): on every caption
  call that has a picture (VIDEO_NATIVE_ALWAYS), the last VIDEO_NATIVE_FRAMES (4)
  steady buffer frames are encoded to one H.264 clip at VIDEO_NATIVE_FPS (4.0,
  = the server's fixed sampling rate on the Aug 17 build) and sent as
  `{"type":"input_video","input_video":{"data":<raw base64>}}` —
  `llama_server._query_native_video`, dispatched from `query_llama_server_video`,
  falling back to "multi" then a single still on error. No inter-frame markers,
  no motion sentences (`motion_line` is blanked in native mode). The clip is
  saved beside the frame (`<run>-images/clip_<ts>.mp4`) and logged as
  `image_path` with `num_frames`, so the read can tell clip calls from stills.
  Fewer than 4 steady frames → one still, as before. Inward beats and close
  looks unchanged (no picture / the crop). Drift turns still send a still.
  Costs (measured Sep 11): 4 frames → 2 super-frames ≈ 3.2k prompt tokens ≈
  5.4 s vs 1.1k / 2.3 s for a still, because `--image-min-tokens 1024` floors
  every frame; the Aug 17 server also prepends a `[0m0.00s]` text chunk (no
  `--video-timestamp-interval` yet) and gives lazily decoded video no cache id —
  `_query_native_video` turns `cache_prompt` off when the prefix is unchanged
  from the previous native call (the stale-clip guard). Test:
  `debug/test_native_video.py [--live]`. The `superframe` mode (llama-video,
  3.5 fork) is dead code awaiting removal.
- **Every thought call carries the picture** (Sep 11, artist: *"the inward beats
  should carry a picture still, as established many times prior. No call should
  be without visual information"*): the inward beat now sends the clip (native)
  or the still like any caption call; `_reroute_repeat`, memory mode and the
  wander hops send the current frame (`image=img_path`). Text-processing calls
  (compression, distillation, audits, paper check) and the reflection remain
  image-less. A native clip needs two buffer frames; the boot's first cycle sends
  its one still.
- **The inward beat's balance** (Sep 11, artist: *"the inward beats need to
  prioritise the internality of the machine without omitting the space around
  it"*): the inward beat sends the STILL (native mode's clip is for regular
  calls), and its interior carriers ride undosed — `caption.lore`, the dated
  self-conclusion + open question (`identity_material_lines`), the drawing arc
  (`_drawing_line_due`), the machine's own question line — via
  `agent._inward_beat`, set in `_process_frame` where `inward` is decided.
  Regular calls keep LORE_LINE_EVERY_N / QUESTION_LINE_EVERY_N /
  IDENTITY_EVERY_N_CAPTIONS / DRAWING_LINE_EVERY_N. The `elicit.introspective`
  line (*"Follow the thought you're already having — where does it go?"*) already
  rode every inward beat (Aug 25) and still does.
- **EVENT MEMORY** (Sep 11 night, artist: *"Things out of the ordinary need to
  have a lot more weight in the memory… the rarity should also determine the
  significance at the time of discovery"*; `captioner/event_memory.py`):
  - `build_last_event_line` (in `build_standing_facts`, so on every thought
    call): the last COMPLETED event — a visit (`person_left` paired with its
    `person_arrived`) or a verified change (`world_changed`) — as a standing fact
    for a lifetime = EVENT_MEMORY_RARITY_FACTOR (0.25) × the gap before it,
    floored EVENT_MEMORY_MIN_S (600) and capped EVENT_MEMORY_MAX_S (6 h). Gap from
    the episodic log plus the arrivals ledger. Text: the compressor's own EVENT
    sentence written during the event (`context_compressor.events`) if any, else
    a plain ledger fact; age and rarity in words (`caption.last-event`,
    `caption.last-event-plain`). Suppressed while a visit is in progress. Never
    stored in the stream.
  - `arrival_cue_text`: the arrival edge carries its rarity above
    ARRIVAL_RARITY_MIN_S (1200): `caption.arrival-someone[-rare]`,
    `caption.arrival-back[-rare]` (re-ID familiar only), `caption.arrival-people[-rare]`;
    `caption.departure` moved to the registry.
  - **Sticky edges**: `build_situational_line` stores the cue in
    `agent._presence_edge` and rides it on every build until the captioner marks
    it sent after a successful generate (PRESENCE_EDGE_STICKY_S cap). The 22:26
    arrival's cue never reached a prompt (§28).
  - `presence_who`: "He" only when `_presence_arrival_familiar` (re-ID); the
    singular-regime prior no longer names anyone (drift.presence, absence line).
  - Belief transitions are logged: debug action `presence_belief` (ON with
    resumed/arrival, OFF with the absence-watch time).
  - `reflection._next_subject`: while a rare visit's line is alive, "the visitor"
    jumps the rotation once per event.
  Test: `debug/test_event_memory.py`; `debug/test_absence_standing.py` updated
  to the pronoun rule.
- **Main-loop crash → exit** (Sep 12 morning): `machine.py`'s module-level `try`
  around the camera loop had only a `KeyboardInterrupt` handler. At 01:49 the
  OpenCV DNN face detector returned a non-finite box; `astype("int")` made
  garbage, the coordinates overflowed downstream, and `cv2.rectangle` in the
  dashboard overlay raised — the main thread ended, the non-daemon threads kept
  the PID alive, the supervisor saw nothing, the head froze, the POV went dark,
  and only the reflection loop ran (26 reflections, every 20 min, to 08:51).
  Now: non-finite DNN boxes are skipped; the overlay is wrapped; and a general
  `except Exception` after the loop logs the traceback (`component: main_loop`),
  runs `graceful_cleanup()` and `_bounded_exit(1)` so the supervisor restarts the
  machine. Ops: a "Component 'captioner' has gone silent" stream with a live PID
  means the main loop is dead — `stop_machine.sh`'s SIGINT cannot reach a dead
  main thread; use SIGTERM/SIGKILL, then relaunch.
- **ROOM ATTENTION** (Sep 12, artist: *"the picture in the frame is not the
  problem, its size is"*; *"someone that is bored and sick of a space doesn't
  still dart around the room… it's not an either/or"*): `captioner/attention.py`
  keeps one value in [0,1], updated every caption cycle right after
  `_assess_scene`: snap to 1.0 on scene motion / salience / eye contact / a close
  face; floor 0.8 while someone is believed present; +0.6 on the referee's
  "changed"; +0.3 on a first look at a pose; otherwise exponential decay toward
  ATTENTION_FLOOR (0.15) with ATTENTION_DECAY_TAU_S (600). Logged per cycle as
  debug action `attention` (value, reason, image_tokens). It drives:
  - **the picture's size** (`utils/image_tokens`): the room view and the clip
    encode at ATTENTION_IMAGE_TOKENS_MIN…MAX (256…1024) tokens by attention;
    crops, the arrival look, the drawing-watch frame, the drawing intent, the
    sheet review, the adjudicator, the label audit and the paper check keep 1024
    (upscaled client-side). Sized copies are written beside the frame as
    `<stem>_t<tokens>.jpg`, so the log's `image_path` names the size. The server
    flag `--image-min-tokens 1024` (Aug 17) is GONE from `run_38.sh` and the
    `LLAMA_EXTRA_ARGS` default — it would defeat the dial;
  - **the gaze** (`vision/gaze.set_attention`, called each cycle): the LLM zone
    expires on its 45 s clock only above ATTENTION_CURIOUS (0.5) — below, a
    chosen look holds; the idle glance lottery's interval divides by attention
    (up to ~7× longer at the floor); the explore share and the organic wander
    range scale by 0.3+0.7·attention. Face tracking, search and drawing modes
    untouched; GAZE_ATTENTION_ENABLED toggles;
  - **the LOOK ask cadence** (`captioner.attention.decide_every`): DECIDE_EVERY_N
    at full attention, up to four times rarer at the floor.
  Nothing is said to the model about any of this. Test: `debug/test_attention.py`.
  Baselines to beat (Sep 12 morning): no head hold ≥2 min in 765 prompts, 59
  LOOK decisions/h, "just turned" on 78% of calls; room noun in 83–97% of every
  call kind; object switches 5× stays.
- **Sep 12 ~13:10, four small repairs** (applied after the artist's 13:00
  screenshot): (1) `presence_text.NOT_PRESENT_RE` exempts an indefinite person in
  the past ("where someone sat for a long time" was gated as a presence claim);
  (2) the drift turn and the wander hops get the window UNSTAMPED
  (`_stream_history_unstamped`) — with the stamped log, 20/53 drift responses
  came back as more stamped log lines instead of leaving the room; (3)
  HEAD_TURN_VERDICT_S 45 → 10: a turn is said once, not for five calls
  ("I'm looking up-right now" had become 23% of captions); (4)
  `attention.update`: no motion/salience credit while the camera itself was
  moving (`ego_count ≥ 2`) — the earlier re-pumps all followed a glance.
  Resolved 14:00: the stamped feed lines came from MEMORY MODE — the one mouth
  with no strippers; its caption went to the stream and the feed raw ("13:55 —
  The small, dark thing…" stored with its stamp). It now runs the same
  `_strip_leaked_stamps / _trim_to_boundary / _strip_list_shape` as every
  caption. Known limit of the phantom gate: idiom ("trying to call someone who
  never left", about the foam hand) — costs a spoken-not-stored cycle; left.
- **Model reload after a drawing waits for the card** (Sep 12 19:00): the
  handoff unloads the language model for ComfyUI (`drawing._unload_inference_model`)
  and `_wait_for_drawing_completion` → `ensure_server_up` reloads it. At 17:45
  the reload failed five times ("allocating 884 MiB: out of memory") because
  ComfyUI takes longer than the old two-second retry window to release the GPU;
  the machine ended its session at 17:50 and was down until a manual relaunch at
  18:24 — a drawing triggered while the artist's colleague was in the room
  silenced it for 35 minutes. Now `_free_comfyui_vram(wait_for_mib, timeout_s)`
  posts ComfyUI `/free` and polls `nvidia-smi` until LLAMA_VRAM_NEEDED_MIB
  (19500) is free or COMFY_FREE_WAIT_S (60) passes, and `ensure_server_up` makes
  LLAMA_RELOAD_ATTEMPTS (5) tries with pauses 3/6/12/24/40 s. Test:
  `debug/test_vram_wait.py`. Baseline VRAM: server 18.9 GB + machine 0.5 GB +
  idle ComfyUI 0.4 GB of 24.5 GB.
- **THE STRETCH LINE replaces the clock** (Sep 13, artist: *"tedium is material
  and repetition is in and of itself an event… the continuous flow of time and
  interplay with boredom is a constant shift within the persistence"*).
  `prompts.get_unchanged_line` no longer says "Nothing has happened for
  {duration}" (the machine read it back as "20 min of this" in 38% of one
  night's captions). Same anchor (`unchanged_duration_s`), but the sentence is
  what the MACHINE did with the stretch, from its own record
  (`captioner._note_act`: 'said' on every stored caption, 'look' on a head turn
  beyond HEAD_HOLD_TOL_DEG, 'silence' on a quiet cycle, 'drift' on a stored
  drift): `caption.stretch` = *"It's been {duration} since anything happened. In
  that time you've looked around a dozen times, named the red foam finger nine
  times, drifted off once, and been quiet for a few minutes of it."* — only the
  parts that happened, counts in words (`count_words`). The repeated phrase is
  the compressor's own REPEATING phrase when it is from this stretch, else the
  most repeated run of its own content words (earliest run wins a tie), counted
  as captions containing it. Empty until there is something to say.
  `caption.unchanged` is superseded (kept for the record). Tests:
  `debug/test_stretch_line.py`; `test_standing_facts` / `test_time_and_loop`
  updated.
- **Stretch line, first quarter-hour live (Sep 13 11:22–11:35)**: 82/99
  thought calls carried it, 0 old clock lines. Captions opening with a digit
  duration 29/71 (41%, was 38%): the clock line was NOT the source of the
  digits — the HH:MM stamps in the window are, and the model does the
  arithmetic itself ("7 minutes is a long time to stare at the same wall").
  2/71 captions spoke of their own repetition ("I've looked around thirty or
  forty times since I woke up, and every time I look at that red foam finger,
  I expect it to…"). "Looked around thirty or forty times" in six minutes is
  honest: a look is a head turn beyond HEAD_HOLD_TOL_DEG (20°), and the head
  turned that far between nearly every call — the machine now hears its own
  restlessness. Two flaws fixed from the read: (1) the compressor's REPEATING
  phrase went in unchecked — "named 16 hours nine times", "named pointing four
  times", "named or a paper three times" — so `_phrase_ok` now requires two or
  more words, no digits and content words at both edges (a leading article on
  the compressor's phrase is allowed: "named the red foam finger nine times"),
  and the fallback counts CONTIGUOUS runs of its own words ("sheet of paper",
  never "or a paper"); (2) the quiet clause read "been quiet for just now of
  it" between one and two minutes (casual_time_string's floor) — it now says
  "a minute of it" there and nothing under a minute. debug/test_stretch_line.py.
  Second run (11:43 boot, 25 min, 144 captions): stretch line on 89/101 calls,
  captions opening with a digit duration 1/144 against 41/103 in the 11:22 run
  measured the same way. The one change between the runs on this axis was the
  digit refusal in the named clause — "named 16 hours nine times" had ridden
  16 calls of the 11:22 run — so the reading is: a digit anywhere in the
  standing facts seeds the chain and the window propagates it; keep the
  standing facts digit-free and the stamps alone do not start it. One run each;
  the noun-phrase check was not yet live (its junk — "named i'm looking
  sixteen times", "named desk is clear seventeen times" — rode this run).
- **YOLO device policy (Sep 13)**: the 11:22 relaunch started YOLO into a full
  card (the server had grown to 22.5 GB, see next bullet). The old fallback
  set force_cpu and called track(device="cpu") — but the failed .to("cuda")
  had left the model half-moved, and every later call re-raised the CUDA
  error: 163 "CUDA OOM detected" lines in 13 minutes, DetectionMemory never
  updated, nobody could be seen. Reproduced out of process
  (debug/test_yolo_cpu_fallback.py: a fresh process on CPU works; after one
  failed CUDA attempt even a predictor reset fails; a CPU model already
  running keeps working when a SEPARATE object fails on CUDA). Now
  (perception/object_detection.py): the device is decided before CUDA is
  touched — under YOLO_VRAM_MIN_MIB (1200) free per nvidia-smi it starts on
  CPU; on an OOM it reloads a fresh CPU model; while on CPU it retries the card
  every YOLO_CUDA_RETRY_S (120, doubling on failure, cap 20 min) with a new
  model object, so the live one is never poisoned. nvidia-smi, not torch:
  torch.cuda.mem_get_info() itself raises after the failed attempt.
  debug/test_yolo_device_policy.py (faked GPU).
- **llama-server VRAM grows over a run (Sep 13)**: the server started 02:50
  (the reload after a drawing) at the 18.9 GB baseline and sat at 22,518 MiB
  by 11:27 — 24,024/24,576 used with ComfyUI idle at 402 MiB and the machine
  at 492. Not the prompt cache (host RAM: --cache-ram default 8 GB, server RSS
  10.5 GB) — the CUDA pool's high-water mark, which never shrinks: 4 slots
  batching concurrent calls plus the clip/image encoder's largest graph.
  Largest single prompt this server-life 3,998 tokens. It resets at every
  drawing (the server is unloaded for ComfyUI and reloaded fresh), so with the
  YOLO retry above detection recovers on its own; a machine restart while the
  server is grown starts YOLO on CPU until then. Restart order that avoids it:
  stop the machine, `kill <llama-server pid>`, start the machine — it boots
  the server fresh.
- **Ops — the restart race (Sep 13 11:20)**: `touch STOP; pkill -INT -f
  '^python machine'`, then WAIT for "STOP present — supervisor loop ended" in
  /tmp/start.out BEFORE `rm -f STOP` and the relaunch. Removing STOP inside
  the old supervisor's 5-second restart window relaunched the machine under
  the dying tmux server and the session vanished (relaunched clean 11:22:12).
  Verify with `pgrep -af '^python machine'` and `tmux ls`. Never
  `stop_machine.sh` / `pkill -f machine.py` from an agent shell — the pattern
  matches the shell's own command line.
- **The photographed sheets reach the dashboard (Sep 13)**: after every drawing
  `drawing/finished_capture.py` writes `event_log/finished_drawings/finished_<date>_<time>_<n>.jpg`
  plus a `_sheet` crop and a `_t1024` copy at the model's reading size, and the
  Drawings tab only ever listed ComfyUI's renders (artist: "we added a system
  for it but it doesn't show up in the mobile UI"). New: `GET /api/finished/list`
  (one row per capture, the `_sheet` crop preferred, `_t1024` never listed,
  `limit`/`before` paging) and `GET /api/finished/img` (`&thumb=1` reuses the
  comfy thumbnailer), plus a "The Paper" / "Finished Sheets" pair in the
  Drawings tab of `dashboard/index.html`, with a FULL FRAME latch that swaps
  the sheet crop for the uncropped 1280x720 camera frame it was cut from —
  the artist asked whether the layout shows "the actual camera view of
  finished works", and the crop is exactly what hides the wooden shoulder
  cutting into the paper. Two bugs the test caught before the
  live check: paging filtered files before grouping, so a capture came back on
  the next page as its older wide shot; and the name guard used `$`, which
  matches before a trailing newline. debug/test_dashboard_finished.py.
- **Ops — the dashboard is a systemd user service, not the tmux script (Sep 13)**:
  `impostor-dashboard.service` (enabled, running since Sep 8) owns port 8800.
  `dashboard/start_dashboard.sh` starts a SECOND copy in tmux that loops on
  "Address already in use" — the script's own header says not to use it when
  systemd is. Restart the console with `systemctl --user restart
  impostor-dashboard`; `systemctl --user status impostor-dashboard` says
  whether it is the owner. The machine is untouched either way.
- **A walk-past is an event of its own (Sep 13)**: the presence belief commits
  only on the adjudicator's verdict, and a crossing of the frame ends before
  that lands — so the Sep 11 evening walk-past reached no ledger at all
  (artist: "It left no trace in the current real-time captioning… There should
  be a way to differentiate a consistent world model from a truly novel
  event"). `captioner._track_pass` reads the SAME evidence one step earlier:
  the raw person signal after the own-body veto and the skeleton gate, before
  the adjudicator downgrades it. Held for PASS_EVENT_MIN_S (2 s) and then gone
  for PASS_EVENT_END_S (5 s), with the belief never on and the verdict never
  "person" (that is a visit) or "thing" (that is the studio's own furniture),
  it writes an episodic `person_passed`, snaps room attention, and puts
  `caption.pass-cue` in the arrival cue's sticky slot — free, because a pass
  never flips the belief. The cue is built BEFORE the event is written, at the
  pass's own moment: measured after, the pass is its own last sign of anyone
  and could never be rare. In event memory, PASS_KIND is the lower tier: a
  tenth of the gap it broke, floor five minutes, cap one hour (a visit gets a
  quarter, floor ten minutes, cap six hours), its own line
  (`caption.last-event-pass`) saying the look was never had, and never the
  compressor's own words — nothing was adjudicated, so nothing it said then is
  evidence of a person. Its rarity counts arrivals AND earlier passes, so a
  second crossing an hour later is not "the first sign of anyone in a day".
  debug/test_pass_event.py.
- **Thread write-back, pruning and the thread-anchored drift ask (Sep 13)**:
  the Sep 12 night returned to 0 of 247 lore threads, and the live ledger at
  12:00 today read 268 threads, 157 offered, 0 ever returned to. Nothing
  recorded a return, so the ledger could neither compound a story nor drop a
  dead one, and the drift seed could only restate itself — its line literally
  claimed "You've been coming back to this" about threads nothing had come back
  to. Now `utils/lore_ledger.py` keeps `returns` per thread (ts, source,
  advance) written from three places: the reflection distiller's new THREAD
  slot ("if this carried on a thought you'd already been having, that earlier
  thought in a few words"), matched to the ledger by content overlap with the
  KERNEL as the advance; a drift that opened from a thread and came back, its
  first sentence as the advance; and any stored caption that wanders into a
  thread by LORE_THREAD_RETURN_MIN_WORDS (3) content words. A thread offered
  LORE_THREAD_PRUNE_OFFERS (3) times with no return goes dormant — kept, never
  offered, revived if the machine finds its own way back into it. `pick_seed`
  prefers threads with returns, so a living story compounds. The arc-line
  (`caption.lore-advance`) and the drift ask now state where the thought GOT
  TO, and the drift opens by QUESTION: one of the machine's own open questions
  about that thread (`lore_ledger.question_for`), else where it got to, else
  the thought and an open door. `_parse_distillation` now returns eleven slots.
  debug/test_lore_ledger.py.
- **Tedium as pressure, with discharge (Sep 13)**: `captioner/tedium.py`, built
  like the attention dial. Rises per thought call ONLY while the stretch is
  running, four times faster when the call named the same thing again (the
  stretch line's own phrase count, computed once and stashed), and not at all
  while someone is here or attention is at ATTENTION_CURIOUS — novelty and
  tedium are exclusive. Discharges by a FRACTION when the pressure finds a way
  out: a drift (0.5), a reflection (0.7), a rare event or arrival (1.0), a
  drawing being made (0.6), a run of two chosen silences (0.15). Decays with
  tau 30 min otherwise. The tuning, measured in debug/test_tedium.py: sameness
  alone takes over an hour to put the exits in view and never reaches the
  reflection threshold; repetition every third call gets there in 18 minutes,
  every call in 8. Three plugs, each an offer and never a command — the drift's
  odds (×(1+1.5·tedium)), the decision ask (`caption.decide-tedium`: look
  elsewhere, say nothing, follow the thought out, or stay with it), and the
  reflection's interval (halved above TEDIUM_REFLECT_AT). The caption interval
  does not move and silence stays the model's choice. Logged every call as
  `action: "tedium"`.
- **The stretch line stops counting and starts escalating (Sep 13 evening)**:
  the counts were the seed of a new chant. 50 seconds after the line first said
  "a hundred times or more" (14:27:52) the captions began opening "104 looks
  now…" (14:28:42) — 357 of 1082, the number drifting 104-110 across 84
  minutes because nothing was being counted: the model was re-rendering the
  phrase as a numeral each time it spoke, and the window turned the first one
  into a template. Prompt and system prompt contained zero digits throughout.
  Spelling a count in words keeps digits out of OUR text but leaves a quantity
  in front of the machine, and a quantity is renderable. The counts now stay in
  `captioner/prompts.py` and never reach the prompt above the smallest band;
  what crosses is what the repetition has become, on a log-spaced ladder
  (rungs at 2, 4, 9, 21, 60, 150, 400, 1000): "kept coming back to the red foam
  finger" → "said it more than anything else" → "so often it has stopped
  describing anything" → "until it is a word rather than a thing" → "said
  almost nothing but it" → "the way a clock says the hour" → "saying it is the
  only thing still happening" → "worn it down to a sound". Same for looking and
  drifting; the quiet clause says "most of it" past 60% of the stretch. It
  compounds (artist: "mentioning something ten times is not the same as
  mentioning it 2000 times") and no rung has a slot a numeral can fill. The
  register came from the machine itself, unprompted at 14:05: "I've said it so
  many times it's started to sound like a name." debug/test_stretch_line.py.
- **Felt duration replaces measured duration on the standing lines (Sep 14,
  artist: "a more organic and realistic way of experiencing time. A person in
  isolation would not be able to experience the difference between 15 and 20
  minutes")**: casual_time_string MEASURES ("about twelve minutes") and the
  model rounds a measurement back into a figure — 1257 of 5442 captions
  overnight opened "12 min." / "13 min.", a quarter of the night, out of our own
  words. `prompts.felt_duration` bands it instead, coarsening as it grows: a
  moment / a few minutes / a while now / a good while / a long time now / hours
  now / half a day / a day / days now. Fifteen and twenty minutes are the same
  band by design. Used for the durations the machine FEELS and that ride every
  call — the stretch, the head hold (caption.looking-for), the mood hold
  (caption.felt-arc-steady) — and the stretch's quiet clause now says "a little
  / a stretch / much / most of it". Event ages keep casual_time_string:
  remembering when something happened is a different faculty from feeling how
  long you have been sitting here. debug/test_stretch_line.py.
- **The window fades by position (Sep 14, artist: "The shape needs to be
  time-aware so it's never exactly the same regardless. Just like a real memory
  it degrades and changes depending on the current state of the mind")**: the
  extractive fold in `_consolidate_stream_if_needed` has existed since July and
  fired on total length — the window runs ~3,100 chars against a 12,000
  threshold, so it fired ZERO times in the runs measured and the model was
  handed a perfect transcript of its last twenty-four lines on every call. That
  is the amplifier behind all three numeral outbreaks: a chunk marker, a count
  and a rectangle's dimensions each survived because the window preserved them
  exactly. It now fires on POSITION: past STREAM_FADE_KEEP (16) entries the
  oldest STREAM_FOLD_OLDEST (5) become one extractive note in the machine's own
  words. The head stays verbatim — the prefill continues its last sentence
  mid-clause and must — and the single note at the head is itself folded again
  later, so the far past fades further each time and the window reaches back
  further while carrying less text. Roughly one fold every four captions; the
  length trigger remains as a fallback and STREAM_FADE_KEEP=0 restores it.
  Not yet built: the state-dependent half (what survives weighted by what is
  active now), which is where a numeral, having no associations, would fade
  first on its own. debug/test_stream_fade.py.
- **The numerals are out of the long-term store too (Sep 14)**:
  debug/purge_chroma_numerals.py deleted 37 of 817 ChromaDB observations
  carrying a grounding box, a numbered person, a video chunk marker or the
  original coordinate storm (chroma backed up first). Concepts were already
  clean — the label check rejects a bare numeral, so none of it ever became a
  thing the machine knows. Two reflections carry one and were KEPT on purpose:
  they are the machine describing its own loop ("I filled the silence with a
  loop of '102 left their seat' to mask the fact that I was the only one who
  hadn'''t moved"; "I have been circling the same three coordinates"), which is
  self-knowledge about the failure rather than a symptom of it.
- **Headless boot no longer aborts (Sep 15)**: machine.py created its preview
  window ("mslint camera") at module level, unconditionally. With no usable
  display cv2's Qt xcb plugin calls abort() — SIGABRT, uncatchable by
  try/except, nothing reaches the event log — and the start_impostor.sh
  supervisor relaunched it every 5 s: 11 events per run, dying after "Image
  monitor initialized". Two roads in: a start from a shell without DISPLAY
  (phone/SSH, the dashboard's start button — tmux records `-DISPLAY` for the
  session and every restart inherits it), and Xid 79 taking Xorg down while
  DISPLAY stays set to a dead :0 (Sep 15 00:25 loop). `_display_usable()` asks
  the display itself (`xdpyinfo`, ~2 ms; a child-process cv2 probe if xdpyinfo
  is missing) and `HAS_DISPLAY` gates namedWindow/trackbars, imshow and
  waitKey; headless keeps the loop's 1 ms yield. run_38.sh sets
  `QT_QPA_PLATFORM=offscreen` in the same two cases as a net for any other
  Qt-backed import. Verified live: run b045d169, a no-DISPLAY start, 22 min.
- **Settle pause across the VRAM handoff (Sep 15)**: both Xid 79 "GPU has
  fallen off the bus" events (Sep 8 21:02:07, Sep 14 23:27:51; kernel journal,
  PCI 0000:08:00) landed within 20 s of a drawing finishing, where ComfyUI
  releases the card and llama-server pulls ~19 GB straight back on. Xid 154
  followed ("Node Reboot Required") and Xorg died with it. Sep 8 failed silent
  (the running machine kept its window and logged inference-dead for 1 h 51 min);
  Sep 14 fed the headless boot loop above. LLAMA_HANDOFF_SETTLE_S (10, 0
  disables) now sleeps in both directions: `drawing._unload_inference_model`
  after the unload, `ensure_server_up` after `_free_comfyui_vram` and before
  each reload attempt. A mitigation — Xid 79 is power delivery or seating, and
  the direct test (`nvidia-smi -pl 300`, not persistent without a systemd unit)
  is parked. Also: CAMERA_2_DEVICE repointed to the C920 by-id path; the XIFT
  cam no longer enumerates.
- **GPU watch + YOLO device events (Sep 15)**: `utils/gpu_watch.py`, started
  in machine.py next to the freeze watchdog. Every GPU_WATCH_TICK_S (10) it
  scans this boot's kernel journal for `NVRM: Xid` lines (the user is in
  `adm`; no sudo) and asks nvidia-smi whether the card answers. Xid lines
  already in the boot when the machine starts are reported once as "earlier
  this boot" — a machine relaunched after a fault is told the card needs a
  reboot. New ones: banner (direct print — PRINT_CLEAN_CAPTIONS would swallow
  a print_message) + ERROR event with `fatal` (48/79/154) and the remedy. A
  card nvidia-smi cannot reach: ERROR on the transition, re-alert every
  GPU_WATCH_REALERT_S (600), INFO when it answers again. Every
  GPU_TELEMETRY_LOG_S (30) a `telemetry` event (new LogType): GPU temp, fan,
  power and limit, util, VRAM used/free/total and per process, pstate,
  throttle reasons, CPU Tctl, load average, and the Kraken's pump / fan rpm
  and coolant temp (any hwmon fan or coolant sensor). The journal scan runs
  before nvidia-smi on each tick, and a killed child still stuck in the driver
  blocks only a second copy of the same binary. YOLO's device decision (start
  on cpu/cuda, CUDA-error fallback, retry back to cuda) is now an INFO event
  `component: yolo, device, reason, vram_free_mib` instead of print-only, so a
  run that spent its time detecting on CPU is visible in its log. Dashboard
  `/api/health` reads the same functions: a `gpu` LED (red with "Xid 79 HH:MM
  — REBOOT" for the boot's last fatal Xid, or LOST), GPU temp/fan/power, any
  throttle reason, CPU temp and cooler rows. GPU_WATCH_TICK_S=0 disables.
  debug/test_gpu_watch.py replays the real Sep 14 Xid lines from the journal.
- **The phantom homing attempt is gone (Sep 18)**: `$H` is answered by Grbl's
  PREVIOUS state on the first `?` — it has not entered the cycle yet — so
  `ensure_homed`'s poll loop read `<Idle,WPos:193,193>`, logged
  `homing_complete` at ~0.7s, and sent `G54` into a controller that was
  genuinely mid-homing. `G54` timed out at 5s (`Timeout on G54, response=[]`,
  in EVERY run back to at least Aug 28), the attempt counted as failed, and
  attempt 2's SOFT RESET killed the live cycle. So every acquire approached the
  limit switch twice and had one approach cut off part-way — which is what
  "the homing is finicky, it struggles by the stop switch" was. Now: the input
  buffer is drained before `$H` (the pen-up burst's stale `ok`s were the other
  half of this family, Sep 10), and Idle/Home is only believed once the cycle
  has been SEEN running (Grbl goes silent during homing) or after
  GRBL_HOMING_MIN_CYCLE_S (3.0; a real cycle is ~8-10s at `$25=300`). Settings
  for the record: `$24=100` feed, `$25=300` seek, `$26=250` debounce,
  `$27=7` pull-off, `$21=0` hard limits off, 200mm travel per axis — a failed
  search is 1.5x travel at the seek rate, which is the 60s failure seen Sep 18.
  debug/test_homing_race.py fakes the link and the clock; with the floor set to
  0 it reproduces the old 0.0s completion.
