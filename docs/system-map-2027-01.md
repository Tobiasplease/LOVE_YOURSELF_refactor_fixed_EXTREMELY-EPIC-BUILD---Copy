# System map, Jan 1 2027: what is live, what is not, what to clean

A whole-repo liveness audit (four read-only sweeps: voice and memory; senses and
body; drawing and CNC; config, scripts, docs and disk). "Live" means reachable
at runtime **with the live launcher** (`start_impostor.sh` → `run_38.sh` →
`machine.py`, with its `VOICE_ENV` switches). Nothing was removed; section 7 is
a proposed order of work. `docs/runtime-map.md` stays the per-change history;
this file is the structure.

Scale, roughly: **~8,000 lines of Python never run** under the live settings
(dead, switched off, or only reached through paths the live settings bypass),
**~70,000 lines of old fixtures and dumps** in the tree, **111 GB** in
`event_log/` (107 GB of it per-run image folders), and **13 wrong claims in
CLAUDE.md**.

---

## 1. The live machine

### Processes and threads

| What | Where | Notes |
|---|---|---|
| Launcher | `start_impostor.sh` (tmux, auto-restart, STOP file) → `run_38.sh` → `machine.py` | The voice switches live only here. A bare `python machine.py` is **not** the same machine (section 5). |
| llama-server | `utils/llama_server.py` starts `~/llama.cpp-38` with Qwen3.8-27B, `--parallel 1` | Patched locally: no clock stamp in clips (`tools/patches/`). |
| ComfyUI | `utils/comfy_launcher.py` (auto-start on :8188) | Takes the GPU during a drawing; llama-server is stopped and restarted around it. |
| Main loop | `machine.py` | Camera → detectors → gaze → servos, lung, bulb, overlays. |
| Caption thread | `captioner/captioner.py` `_caption_worker` | The monologue (section 2). |
| Compression thread | `captioner/context_compression.py` | Every N captions: mood read, felt phrase, concepts, journal, distillation. |
| Reflection loop | `captioner/reflection.py` | Long thoughts on rotating subjects when quiet. |
| Mood thread | `machine.py` `mood_update_thread` (10 s) | MoodEngine read, situation mood tick, state save. |
| Detectors | YOLO (pose), open-vocab (YOLO-World, CPU), face DNN, ArUco frame thread, presence adjudicator, label audit, vocab promotion | |
| Kinetic bus | `motor_panel/kinetic_bus.py` (+ gantry, arms_markov, session, devices, safe_envelope) | Left hand servos and the gantry's idle walk between drawings. |
| Image monitor | `image_monitor/image_monitor.py` | ComfyUI PNG → centerline SVG → G-code → GRBL. |
| Dashboards | `dashboard/machine_api.py` (:8801, in-process); `dashboard/server.py` (:8800, separate sidecar) | |
| Caption monitor | `debug/caption_monitor.py` (spawned by `machine.py`) | A live dependency living in `debug/`. |

### Hardware (all present Jan 1)

Pan/tilt + lung (`/dev/arduino_lunggaze`), left hand (`/dev/arduino_lefthand`, via
the kinetic bus), GRBL arm (`/dev/arduino_cnc`), lightbulb (`/dev/arduino_lightbulb`),
LCD (`/dev/arduino_lcd`), uArm (`/dev/arduino_uarm`: startup play and post-drawing
paper removal, load-bearing). Room camera (C920): not connected; only the dashboard
sidecar would use it.

### The caption cycle (live path)

`_caption_worker` → `_eye_before_cycle` (hold, settled clip) → `_process_frame` →
`_assess_scene` (presence belief, scene motion, salience) → mode
(`determine_prompt_mode`: belief → relational; head down → workspace; else
introspective; awakening / memory / drift / wander / drawing-watch beats forced
elsewhere) → `build_simple_caption_prompt` (+ `build_situational_line`: presence
edges, gaze line, view time; `build_standing_facts`) → native video call with the
hybrid stream and seam prefill (`_query_native_video`) + private gaze follow-up →
gates (`_caption_reject_reason`, echo, refrain, salad, phantom gates) →
`_stream_push` (stored form: `utils/stream_form.py`) → `observe` (concept ledger,
boredom) → `_eye_after_cycle`.

### Gaze (GAZE_MODE=fixation)

`vision/gaze.py` `_update_gaze` → drawing lock (kept) → `_fixation_update` →
`vision/fixation.py` (one owner: face, body, motion reflexes; the model's
follow-up) → physics, sway, micro-glances. Everything after the early return in
`_update_gaze` (~1,000 lines) does not run (section 3).

### Mood and body (MOOD_BODY_SOURCE=situation)

`mood/situation.py` (situation inputs, inertia, wander, daily temperament, waking
state) → `machine.body_emotion()` / `body_arousal()` → gaze physics, sway and
micro-glances, breathing, kinetic bus. The voice gets no mood words; the
compression read still shapes the token budget (`utils/felt_loop.py`).

### Drawing (live chain)

Trigger (`DrawingController.should_draw`, desire mode: startup / 2 h hunger /
a drawing want at least 10 min old) → paper check → stocktake, intent (with the
live frame), render (`stream_drawing_analysis`) → drawing memory → second paper
check → ComfyUI (`impostor-template-impostor-bot-svg.json`) → PNG → DSV centerline
(`bcnc/dsv_hybrid.py`, CUDA 768 → 512 → CPU; skeleton walk as the fallback) →
vpype → servo-format G-code with feed optimisation → home → post-home paper check
(last gate before ink) → per line: TPS warp → reach clamp → send → drawing watch
(`_watch_drawing`, sheet crop) → completion ritual (pen up ×5, paper replay,
finished capture, home, critique, uArm paper removal, `register_drawing`).

---

## 2. Live defects found by the audit

| # | Defect | Where | Status |
|---|---|---|---|
| 1 | `body_emotion()` called itself as its fallback | `machine.py` | **Fixed** (6942f38) |
| 2 | Dashboard showed the engine's emotion, not the body's | `dashboard/machine_api.py` | **Fixed** (6942f38) |
| 3 | Startup servo centring never runs: `TILT_MIN/TILT_MAX` not imported, NameError swallowed | `machine.py` ~252-263 | open |
| 4 | Camera not released on a clean shutdown: `_global_cap` reset to None after assignment | `machine.py` 192 / 357 | open |
| 5 | A caption-monitor window leaks on every restart (4 running now): graceful cleanup sets the flag, emergency cleanup then exits before terminating it | `machine.py` ~374 / 690 | open |
| 6 | Two connections write the lightbulb port during a drawing (`state_manager.lightbulb` is never set, so grbl_utils opens its own) | `grbl/grbl_utils.py` 83-91 | open (UNCERTAIN whether opening resets the Arduino) |
| 7 | The "undated last event" check is inverted: presence lines carry "That was about six minutes ago", which the Oct 23 fix meant to remove | `captioner/prompts.py` 492 / 1018 | **Decision** (see 8.1) |
| 8 | Absence checks are requested but never looked for in fixation mode, and the sweep rule for departures cannot complete; only the 180 s timeout marks people absent | `person_detection_state.py`, captioner ~1327 | open (folds into the presence redesign) |
| 9 | `tedium` never sees repetition: its `repeated` input is only set inside a switched-off line builder | `captioner/tedium.py` | open |
| 10 | Bare `python machine.py` runs a different machine: legacy gaze, engine mood, no `--parallel 1` (the Oct 19 OOM fix), none of the voice switches | config defaults vs `start_impostor.sh` / `run_38.sh` | open (7.1) |
| 11 | `DECIDE_EVERY_N=8` in the launcher does nothing (the ask is off in fixation mode) | `start_impostor.sh` | open |

Safety notes (not defects in the live path, but traps):
- The legacy quad warp fallback in `grbl/warp_transform.py` runs if
  `warp_calibration.json` is missing or scipy fails, and it has **no reach clamp**.
- `grbl/manual_motor_control_gui.py` and `grbl/grid_drawing_ui.py` send raw,
  unclamped moves; `grid_drawing_ui.py` is also broken (imports that no longer exist).
- `FINISHED_CAPTURE_GANTRY_PARK`, if ever set, sends an unwarped, unclamped G0.
- `gcode_optimizer.create_optimizer_from_config`'s except-fallback turns stroke
  filtering **on**.
- The non-optimizer branch of `convert_gcode_to_servo_format` has no pen settle
  dwells (turning feed optimisation off would bring the dotted-line bug back).

---

## 3. What does not run, by area

Status words: **DEAD** (no caller), **OFF** (a live switch disables it),
**BYPASSED** (only reachable through a path the live settings skip), **DEBUG**
(only `debug/` uses it), **TOOL** (run by hand; keep).

### 3.1 Gaze and its satellites (~1,500 lines, BYPASSED by GAZE_MODE=fixation)

| Item | Lines | Status |
|---|---|---|
| `vision/gaze.py` legacy state machine: hold branch, tracking/grace/aware with look-away, idle, search, stillness, Perlin drift, LLM zone, nudge | ~390 | BYPASSED |
| `gaze.py` search mode (`activate/deactivate_search_mode`, targets, progress) + `machine.py` call sites | ~220 | BYPASSED |
| `gaze.py` Perlin organic movement, LLM-zone globals; `set_llm_zone` | ~160 | BYPASSED / DEAD |
| `gaze.py` room-attention hookup, concept nudge | ~115 | BYPASSED (captioner still pushes values into them) |
| `gaze.py` registry glance lottery, chosen and absence-check glances, `get_glance_info/get_last_glance` | ~130 | BYPASSED |
| `gaze.py` `_held_pose`, `is_held`, `startup_sequence_active`, sighting-gap prints, `update_paper_search_target` | ~100 | BYPASSED / DEAD |
| `utils/chosen_glance.py` (whole module) | 194 | BYPASSED |
| captioner LOOK/EXPECT parse and act, close look | ~215 | BYPASSED |
| prompts: `build_decision_ask`, legacy glance/expectation block, legacy head line (`get_head_line`, `_head_line_from`, `_view_verdict_line`) | ~195 | BYPASSED |
| `perception/spatial_registry.py` glance API (`pick_glance_target`, `_explore_target`, `note_mentions`, `note_glance_result`, `pop_absence_event`) | ~110 | BYPASSED |
| `open_vocab_detector.py` glance-check block; `person_detection_state` absence-check pair | ~50 | BYPASSED |
| `attention.decide_every`, `tedium.pressing`; 12 registry fragments; ~13 config settings | small | BYPASSED |

### 3.2 Voice and memory (~1,400 lines OFF or DEAD)

| Item | Lines | Status (switch) |
|---|---|---|
| "Stretch" line `get_unchanged_line` and its ladders, `felt_duration`, `count_words`, `get_tenure_line`, felt-arc STEADY half | ~320 | OFF (`CAPTION_DURATION_LINES=false`, Oct 18 ablation) |
| Identity, durable and challenged blocks in the caption system prompt; `identity_material_lines`, `_identity_due`, `_coarse_when` | ~120 | OFF (`CAPTION_IDENTITY_LINES=false`, `DURABLE_IN_FRAME=false`) |
| Felt frame and felt-delta lines; `get_felt_state_delta` | ~50 | OFF (`CAPTION_FELT_WORDS=false`) |
| Desire block on captions (+7 fragments) | ~80 | OFF (`CAPTION_DESIRE_LINE=false`) |
| Reflection-echo and lore caption lines; `lore_ledger.thread_pool` | ~140 | OFF (not in `CAPTION_MEMORY_SOURCES`) |
| Compression self-note and loop-notice slots | ~80 | OFF (Oct 18 ablation) |
| Non-hybrid stream modes (world, document, turns) in prompts and llama_server; `_document_prefill` | ~120 | OFF (`STREAM_MODE=hybrid`) |
| `_query_superframe`; non-native video branches in captioner | ~215 | OFF (`VIDEO_MODE=native`); `_query_multi_image` stays as the fallback |
| `prior_assistant_turn` plumbing | ~30 | DEAD |
| `_extract_character_insights`, `loading_animation`, detox branches, "A while's passed." | ~90 | DEAD / OFF |
| `semantic_memory` `get_concept_observations`, `delete_concept`, `merge_concepts` | ~70 | DEBUG |
| 4 registry fragments never referenced (`monologue.self-wrap`, `caption.duration-edge`, `caption.body-hold`, `caption.unchanged`) | ~50 | DEAD |
| `prompt_registry` STORES/PASSES (panel metadata) | ~430 | TOOL-only (the prompt panel), several entries describe switched-off paths |

### 3.3 Senses and body (~400 lines)

| Item | Lines | Status |
|---|---|---|
| `machine.py` reactivity "pause" system and its overlay bar | ~95 | DEAD (the hand Markov it paused was removed July 28) |
| `machine.py` `reactivity_with_view` extras + `get_consciousness_context` | ~50 | DEAD (only `face_box` is read) |
| `reactivity/camera_reactive.py` beyond `activity_level` | ~150 | DEAD (display only) |
| `presence_identity` re-ID half | ~60 | OFF (`PRESENCE_REID_ENABLED=False`) |
| `hand_control/` (hand_expression, quiet_print) | 233 | DEBUG/TOOL; `hand_control_v2/` is an empty pycache shell |
| `grbl/idle_movement_manager.py` class + `stop_idle_movements`; `hooks.ARM_CLEAR_SENTINEL` and its reader | ~40 | DEAD shims |
| `mood/mood.py` `get_emotion_for_hand_controller` | 40 | now only the fallback and (before 6942f38) the dashboard |

### 3.4 Drawing and CNC (~3,500 lines + artefacts)

| Item | Lines | Status |
|---|---|---|
| bCNC converter stack: `bcnc/svg_to_gcode.py`, `converters/{fengrave,inkscape,svg2gcode}`, `bcnc_utils.py` (+ the `bcnc/__init__` import and path hack) | ~600 | DEAD at runtime (vpype_converter is TOOL-only for `tools/svg_transform_ui.py`) |
| `grbl/gcode_segmenter.py`, `grbl/segmented_executor.py` | 604 | DEAD |
| `grbl/grid_drawing_ui.py` (broken), `grbl/setup_grbl.py` (duplicate of grbl_utils) | 693 | broken TOOL / duplicate |
| `warp_transform.py` legacy quad fallback | ~200 | fallback (unclamped, see 2) |
| `bcnc/svg_centerliner.py` (v1) | 121 | DEBUG |
| `PromptInterface` system prompt and options computed then discarded; `DRAWING_SYSTEM_PROMPT` | ~90 | DEAD work on every drawing |
| ArUco paper-search path + `update_paper_search_target` | ~150 | OFF (`PAPER_CHECK_METHOD=vlm`) |
| `gcode_optimizer` pen and stroke filtering | ~145 | OFF |
| `image_monitor` no-centerline branch | ~95 | OFF (`CENTER_LINE_SVG=True`) |
| `svg_centerliner_v2` `hatch_fills`/`_serpentine` | ~70 | OFF |
| `grbl_utils`: second `register_drawing` block, unreachable KeyboardInterrupt handler, centralized pen-up branch, no-op origin/offset, unused imports | ~190 | DUPLICATE / DEAD / OFF |
| `drawing_memory.get_arc_line`; `get_thematic_context` | ~50 | DEAD / DEBUG |
| ComfyUI templates `impostor-template-gpupeon.json` (dead), `impostor-template-impostor-bot.json` (debug) | 1,112 | DEAD / DEBUG |
| `grbl/test_files/` | ~56k | fixtures, no reference |
| `bcnc/docs/` (G-code dumps, a Windows pyautogui script, a pasted chat) | ~11k | artefacts |
| `warp-fix-lab/` (untracked) | 373 | abandoned |

Also in the drawing chain, not dead but worth knowing: three VLM paper checks per
drawing (pre-conception, early flow, post-home), about 8 s each plus arm moves;
`pause_for_drawing`/`resume_after_drawing` each fire twice per drawing
(UNCERTAIN whether the bus re-homes twice); the stocktake and the paper critique
log under the same `prompt_type="drawing_review"`.

### 3.5 Config (539 settings)

- **Unused anywhere:** `UNCHANGED_FACT_MIN_GAP_S`, `DURATION_EDGE_THRESHOLDS_MIN`,
  `BODY_HOLD_THRESHOLDS_MIN`, `FINISHED_CAPTURE_SHEET_MARGIN`; `CAMERA_AUTO_FOCUS`
  assigned twice.
- **Debug-only:** `LIGHTBULB_SENSITIVITY`, `SERIAL_PORT`, `UARM_PORT`,
  `UARM_MOVEMENT_NAMES`, `UARM_MOTION_STORAGE`.
- **Read only by dead code:** `GRBL_EXPERIMENTAL_SIMPLIFICATION`,
  `GRBL_SIMPLIFICATION_TOLERANCE`, `GRBL_MERGE_TOLERANCE`, `DEBUG_HAND_CONTROLLER`.
- **~24 feature switches that are off** and **~13 settings inert under fixation**
  (listed in 3.1-3.4 with their code).
- **Stale comments:** L49-52 (patched server, super-frames), L1022 (9B-era
  defaults), `BASE_VOICE_DETOX` (reads inverted).
- **Override JSONs:** `debug_captions_only.json` is `{}`; `qwen_experiment.json`
  is Ollama-era; `gpu-peon/debug_config_gpupeon.json` sets two keys that no
  longer exist; the other-machine JSONs point at other machines' paths.

### 3.6 Scripts, docs, disk

- **debug/ (233 scripts, 22 MB):** 91 active tools, 77 working but unreferenced,
  51 historical probes, **14 broken** (activation_memory, old uArm API, Ollama,
  deleted prompt builders). CLAUDE.md lists one of the broken ones
  (`test_drawing_introspection.py`). Data folders: `tone-centerliner-proto/`
  13 MB, `phase0_report/` 4.9 MB.
- **docs/ (60 files):** 9 current, 4 open plans, 5 reference, **42 historical**
  (candidates for `docs/archive/`). `runtime-map.md` is 224 KB; its older sections
  contradict current code in at least 8 places (header "last verified June 12",
  cadence, activation arrow, superframe, TRIGGER_PROMPT, ControlNet end, debug
  count, warp-fix-lab path).
- **Disk:** `event_log/` 111 GB (107 GB of per-run image folders; 1,779 orphaned
  `.lock` files; ~200 MB of wipe and chromadb backups; 52 MB old server log);
  duplicate YOLO weights at the repo root (22 MB, tracked) and an unreferenced
  `models/yolo11m.pt` (39 MB); `clone/` state trials (13 MB); `labs/` 7.5 MB
  (untracked); 25 `__pycache__` dirs.
- **Stale launchers and readmes:** `start_impostor_panes.sh`, `stop_impostor.sh`,
  `README.md` and `.github/copilot-instructions.md` (Ollama era), `run_9b.sh`
  comment, `grbl/*README*`.

### 3.7 Duplicate systems

| Job | Owners today | Proposed owner |
|---|---|---|
| Presence | captioner belief, `PersonDetectionState`, adjudicator, `fixation.set_presence` | the sightings record (presence plan) |
| "Person left" | captioner, `person_detection_state`, `state_manager` (restart) | the sightings record |
| Presence text | arrival/departure edges, standing absence, last event, gaze lines, `drift.presence` | the presence plan's literal duration lines |
| Mood | compression read, MoodEngine, situation mood, `memory.get_temporal_mood_modifier` (keyword hack) | situation mood (the read as one input) |
| Gaze lines / decisions | legacy head line + LOOK/EXPECT + chosen glance (off) vs fixation lines + private follow-up (live) | fixation |
| Video | native → multi → single, superframe dead | native with multi as fallback |
| Paper checks | three per drawing | keep the post-home gate; decide on the other two |

---

## 4. Never remove (load-bearing safety)

- **Reach clamp**: `grbl/warp_calibration.py` (`MEASURED_BOUNDARY`,
  `clamp_to_reach`, `_offset_polygon`, `_reach_inset`, `_point_in_polygon`,
  `WarpCalibration._clamp_command/to_command`) and `grbl/warp_calibration.json`.
- **Paper gate**: `safety/paper_detection.check_paper_before_drawing` (VLM,
  fail-closed) and the post-home check in `grbl_utils`.
- **Pen-up guarantees**: `ensure_homed` pen-up, `ensure_pen_up_critical_safety`
  and its emergency fallback, completion pen-up ×5, end-of-file pen-up,
  `GantryLink.release` pen-up, the `paper_gantry` buffer drain.
- **Gantry arbitration**: kinetic bus `is_drawing()` gates in `_send_plan` /
  `_send_step`, `KINETIC_GANTRY_PEN=False`, the pause/resume hooks, homing tuck
  hooks, `KINETIC_HOMING_MAX_HOLD_S`, safe_envelope, `HOMING_SENTINEL`.
- **Homing**: cycle silence check, arm-tuck sentinel wait, `_revive_link`.
- **Provenance**: `image_monitor._log_new_image` prefix check.
- **Process and clock**: single-instance port claim, clock guard, bounded exit,
  signal and fatal handlers, freeze watchdog, gpu_watch, headless display guard,
  NaN face-box guard.
- **Phantom people**: body_schema, effigy memory, the own-body tilt guard,
  the presence adjudicator.
- **Drawing gaze lock**: `gaze.set_drawing_mode` and the drawing branch in
  `_update_gaze`; `set_paper_search_mode`; `velocity_limited_step`.
- **uArm post-drawing hook** (removes the sheet); **low-energy gates**.
- **Voice fence**: the pen-parked / `phantom_drawing` gate (standing doctrine).
- **`debug/caption_monitor.py`** (a live dependency).

---

## 5. Why a bare `python machine.py` is a different machine

The code defaults are still the old ones: `GAZE_MODE=legacy`,
`GAZE_FOLLOWUP=off`, `MOOD_BODY_SOURCE=engine`, `AROUSAL_TEMP_SPAN=0.35`,
no voice switches, and llama-server without `--parallel 1`. The live machine is
`start_impostor.sh`. CLAUDE.md says otherwise. Fixing this (7.1) is also the
precondition for deleting the legacy gaze: until the defaults move, "switched
off" code is still what a bare boot runs.

---

## 6. CLAUDE.md corrections (13)

Prompt-mode routing (no observational, no activation state); data flow steps 3
(concept ledger, not activation), 6 (situation mood and kinetic bus), 7 (stream
pipeline, not 5 steps); `VIDEO_MODE` default `native`; YOLO default
`yolo11m-pose.pt`; `machine.py` vs `run_38.sh` vs `start_impostor.sh`;
`debug_captions_only.json` is empty; `test_drawing_introspection.py` is broken;
`hand_control` contents; `memory.py` and `build_simple_caption_prompt`
docstrings still say "activation"; missing modules (fixation, situation,
prompt_registry/panel, dashboard, motor_panel, comfy_launcher, image_tokens);
missing environment switches.

---

## 7. Proposed order of work

Each step is one commit, tested, with `docs/runtime-map.md` updated; nothing
from section 4 is touched.

1. **Make the live machine the default.** Move the launcher's switches into
   `config.py` defaults (fixation, follow-up, situation body, arousal span, the
   voice switches) and `--parallel 1` into `LLAMA_EXTRA_ARGS`; keep
   `start_impostor.sh` for the tmux loop. Drop the inert `DECIDE_EVERY_N`.
2. **Fix defects 3-6, 9.** Servo centring import, camera release, caption-monitor
   leak, lightbulb double writer, tedium's repetition input.
3. **CLAUDE.md and runtime-map header** corrected; runtime-map history before
   Dec split into `docs/archive/runtime-map-2026.md`.
4. **Mechanical dead code** (no behaviour change): the DEAD rows in 3.2-3.4,
   the bCNC stack, segmenter/executor, unused config, dead fragments, broken
   debug scripts, stale launchers and override JSONs, empty/abandoned folders,
   root YOLO duplicates.
5. **Switched-off features, one family per commit** (needs 8.2): superframe and
   non-hybrid stream modes; duration-line family; identity/durable/felt caption
   injections; desire caption line; lore and reflection-echo caption lines;
   compression ablated slots; ArUco paper path; gcode optimizer filters;
   hatch fills.
6. **Retire the legacy gaze** and everything in 3.1 (after step 1), keeping the
   drawing lock, paper-search setter and `velocity_limited_step`.
7. **Presence redesign** (its own plan) absorbs defect 8 and the presence
   duplicates; the mood duplicates fold into the situation mood.
8. **Disk**: prune or archive `event_log/*-images` older than N days, orphaned
   locks, old backups; move historical docs and debug data to archives.

---

## 8. Decisions for the artist

1. **The dated "last event" line (defect 7).** The Oct 23 fix meant presence
   memories to carry no "how long ago"; an inverted check means they still do.
   Under the Dec 18 "time is change" ruling the dated version may be the one you
   want. Keep dated (and delete the undated variants), or restore undated?
2. **Switched-off features: delete or keep as A/B arms?** The Oct 18 duration
   lines, identity lines, felt words on captions, desire line, lore and
   reflection echo, world/document stream modes. Each is a past experiment with a
   recorded verdict. Deleting them makes the code much easier to read; git keeps
   them.
3. **The legacy gaze as an A/B arm**, or retire it entirely once fixation is the
   default?
4. **The prompt panel** (`prompt_panel/`, not launched by the launcher): still
   used? If not, its ~430 lines of registry metadata can move out.
5. **Three paper checks per drawing:** keep all three, or only the post-home gate
   (the last check before ink)?
6. **Disk:** how many days of per-run image folders to keep (107 GB now)?
7. **Folders:** `labs/` (cereal-arm study), `clone/` (lean-mind trials),
   `calibration/` reference images, `arduino_src/` variants, the other-machine
   config JSONs: keep, archive, or delete?
