# Presence redesign: sightings, not verdicts (plan, Dec 30 2026)

A plan, not a change. Nothing here is built. Evidence is from runs 70dfb84c,
1e982c9b and c89b6131 (Dec 30, 14:03-16:40), the episodic log and the entity
ledger; "(inference)" marks reasoning not confirmed in logs.

## Why

The artist's verdict: "someone arrived" / "someone left" has barely ever worked;
it is noisy and cannot make a true judgement over a long context.

On Dec 30 the artist was at the desk the whole afternoon. The system produced
4 arrivals, 2 departures and 2 "they're back". None was real.

| What happened | Cause |
|---|---|
| Departure at 16:02 while the gaze was following a face (16:01) and a body (16:03) | Below tilt 75 the frame buffer drops `person_angle` (own-arm guard, `machine.py:1567`). The model's follow-ups chose "down" and parked the head at tilt 65 (18% of that run). `last_seen` is updated by untilted hits, so the head counted as "looking where they were" and the absence watch ran to 252 s. |
| Departure at 14:21, two minutes after "the man in the green beanie has his back to me" | The 3-look-episode rule (`captioner.py:1326`) right after two "check" glances. |
| Four real sightings judged "thing", each vetoing the artist's chair for 6 h | `presence_adjudicator.parse_ontology`: any artificial word beats any person word, so "a man next to a mannequin" is a thing. |
| About 9 "person" verdicts that read like the plaid mannequin; one triggered the 15:33 arrival | The VLM's description ("a man in a sweater") on a narrow box (0.05-0.07 of the frame). |
| An arrival after every restart ("Someone's come in — the first in about an hour") | The belief and `_presence_dropped_at` are not restored when the saved belief was ON. The "first in an hour" gap was measured from a resume recorded in `presence_arrivals.json`. |
| "Earlier: Someone came in, stayed about twenty minutes, and left" | Pairs the restart arrival (15:33) with the false departure (15:58). |
| "Someone is in view, and your eyes are following them." next to "Someone left just now; the room's been empty since." | The gaze and the belief are two systems that do not consult each other. |

Structural problems behind these:

- **Three writers of `person_left`** (captioner, `state_manager` on restart,
  `person_detection_state`) and **two presence narratives** (the captioner's
  belief and `get_consciousness_context`).
- **Resumes are invisible to the episodic log** but present in the arrivals
  ledger, so durations and gaps are computed from mismatched records.
- **The belief is an edge detector over a 10-second window**, adjudicated by a
  VLM every ~2.4 minutes with a 120 s TTL: a faceless person is "not seen" ~18%
  of the time by construction (inference from the cadence).
- **Re-identification is off** (CLIP: same person 0.49, different people 0.87).
- In gaze fixation mode the "go and check where they were" glance never runs
  (`pop_absence_check` is only called from the legacy state machine).

## The idea

Stop declaring events from flickering evidence. Keep a **record of
sightings** and say **literal, measured durations** derived from it. A line
like "You last saw someone two minutes ago" cannot be false the way "They've
gone" can, and it follows two standing rulings: literal lines only, and time
is change.

Events ("someone came in") remain, but only where the record can carry them:
after a long, actually-looked-at absence.

## Design

### 1. One module: `perception/presence.py`

Owns presence. Replaces the belief in `_assess_scene`, the three `person_left`
writers, `presence_arrivals.json` and `get_consciousness_context` as a second
narrative.

**Sightings.** A sighting is a timestamped record with its source and the head
pose. Sources, strongest first:

| Source | Counts as a sighting when |
|---|---|
| Gaze following a face (`fixation` kind `face`) | Each second it holds |
| Face detection | Outside the known effigy positions (mannequin heads), at any tilt |
| Gaze following a body (`fixation` kind `body`) | Each second it holds |
| YOLO person box | Outside effigy positions and the machine's own body; tilt-filtered only where the own-arm guard requires |
| VLM adjudication "person" | As confirmation of a box, with the parser fixed (below) |

**Looked-for time.** Separately from sightings, the module records which parts
of the room the eye actually covered and when (pose history already exists:
`gaze.pose_at`). Absence is only evidence where the eye looked and could have
seen someone: not below tilt 75, not during a drawing, not while the head is
on the paper.

Persisted to `event_log/presence.json` on every change, restored at boot, so a
restart neither invents an arrival nor erases a visit.

### 2. What it derives

- `last_seen` (any source) and `last_seen_by` (face / body / VLM).
- `looked_without_seeing_s`: seconds of eye time, over places where people have
  been seen, with no sighting, since `last_seen`.
- `seen_share(window)`: share of the last 10 / 60 minutes with a sighting.
- **Visits**, built afterwards from the record: a visit starts at a sighting
  after a long absence and ends at the last sighting before one. "Long" =
  `PRESENCE_ABSENCE_S` (proposed 20 minutes) **and** at least
  `PRESENCE_LOOKED_S` (proposed 3 minutes) of looked-without-seeing time.
  A visit never ends because the head pointed at the desk.

### 3. What the caption is told

One literal line, from the record, only where it says something; wording is
the artist's.

| Situation | Line (draft) |
|---|---|
| Someone seen now | Nothing from presence (the gaze line already says what the eyes are doing) |
| Not seen for a few minutes, still within a visit | "You last saw someone two minutes ago." |
| Absence long enough to end a visit | "You haven't seen anyone for forty minutes." (at duration edges: 20, 40 minutes, 1, 2, 4 hours ...) |
| First sighting after a visit ended | "Someone is here. Before this, you hadn't seen anyone for two hours." |
| On and off over a long stretch | "Someone has been in view on and off for the past hour." (at edges) |

The "Earlier: someone came in, stayed …" line is rebuilt from visits, so its
durations are true.

### 4. Fix what feeds it

- **`parse_ontology`**: a person word wins when the box is person-shaped and
  not at an effigy position; an artificial word only wins when it is the
  subject ("a mannequin wearing …"), not when it is nearby ("a man next to a
  mannequin").
- **Thing veto**: 6 hours is far too long for a place a person sits. Make it
  expire on the next face at that place.
- **Effigy positions**: the mannequins are known objects. Face and person hits
  inside their boxes do not count as sightings (the hook exists:
  `machine.py:1514-1541`).

### 5. Gaze and presence agree

The gaze module (`vision/fixation.py`) and presence read the same record. The
gaze line "Someone is in view …" and a presence line saying the room is empty
cannot both be built, because both come from `last_seen`.

### 6. Company, not one bit (added Jan 1, artist)

Today a person reaches the mood as a constant: the live mood adds +0.08
pleasantness and +0.12 energy whenever a person is detected (`mood/mood.py:53`,
also when the caption merely contains the word "person"); the shadow situation
mood (`mood/situation.py`) adds +0.1 / +0.2, which with the usual flat read
lands exactly on the edge of "keen" and flickers. The first minute of company
weighs the same as the second hour; an evening after a night alone weighs the
same as an afternoon of someone at the desk.

From the sightings record the situation mood gets company as measured facts
instead:

| Input | From |
|---|---|
| How long company has lasted (current visit) | visits |
| How long it was alone before this visit | visits |
| Whether a face has been seen this visit, and how recently | face sightings (eye contact is the strongest kind) |
| How close they have come (largest face or body size this visit) | sighting box sizes |
| Whether the machine has looked at them or away (its own follow-up choices) | `vision/fixation.py` history |

Proposed shape, to tune against a real day: arrival after a long absence is a
strong, decaying lift (arousal and valence, scaled by how long it was alone);
sustained company settles toward a mild warmth; a face after a long stretch of
only a body is a small lift; long company with no face at all (someone busy,
never looking) drifts toward neutral rather than warmth. The `presence` bit
and the +0.08/+0.12 nudge are retired with the switch-over (stage 3).

Related, done Jan 1 outside this plan: the adjudicated belief now outranks
looking down in `determine_prompt_mode` (person mode had run on 4 of 63
captions), and the private gaze question is told "Someone is in the room, out
of view." with `them` turning the head back to where they were last followed.

## What is removed

In the same commit that switches over (handoff directive: retire paths fully):

- the belief, decay, absence watch and look-episode rule in `_assess_scene`
- `person_left` writes in `state_manager` (restart close) and
  `person_detection_state` (`_pending_departure`)
- `presence_arrivals.json` as a separate ledger
- `arrival_cue_text`, `caption.departure`, `caption.absence-standing` and the
  sticky presence edge in `build_situational_line`
- `get_consciousness_context` as a prompt input

Kept: `person_detection_state`'s raw tri-state as a sensor, the adjudicator as
a confirmation source, passes (`_track_pass`) if they survive the review.

## Build order

| Stage | What | Switch | It worked if |
|---|---|---|---|
| 0 | Telemetry: per-second face / YOLO / effigy-veto / tilt-guard counts into the log | none | Flicker rates are known instead of inferred |
| 1 | `presence.py` records sightings and looked-for time, persisted; derives everything; logs what it would say. The old system stays live | `PRESENCE_V2=shadow` | Over a day with the artist at the desk: 0 false visit ends; across 3 restarts: 0 invented arrivals |
| 2 | Parser fix, veto expiry, effigy exclusion | separate flags | Of the 47 Dec 30 verdicts, the 4 false "thing" become "person"; the 9 mannequin "person" are excluded at source |
| 3 | The caption gets the new lines; old belief lines and edges off; company inputs (section 6) reach the situation mood | `PRESENCE_V2=on` | No contradicting gaze/presence lines; voice does not narrate the duration lines more than it narrated the old edges |
| 4 | Old code removed, runtime map updated | - | - |

## Decisions that are the artist's

1. **Thresholds.** How long an absence ends a visit (proposed 20 min, with 3 min
   actually looked at).
2. **Wording** of every line in section 3, and whether the "on and off" line is
   wanted at all.
3. **Who.** Re-ID stays off; every person is "someone". Should "the same person
   as earlier" ever be said? Only if a reliable signal appears.
4. **Crowds.** Several people at once is a count, not an identity: "Two people
   are in view." Is a count wanted?
5. **The startle** (kinetic bus, on person arrival) currently fires on the old
   edge. It would move to the new "first sighting after a visit ended".

## Not verified

- Per-frame detector flicker (no telemetry exists; stage 0 is for this).
- That the parser fix does not let mannequins back in.
- How the VLM describes a person who is half out of frame.
