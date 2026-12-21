# Lean caption frame — what each removed line was for (Dec 11)

Experiment: `debug/lean_frame.py` replays logged turns under the frame that ran and under a lean frame.
Line IDs are from `docs/prompt-inventory-dec11.md`. The test for every cut: does the problem it solved come
back, and does continuity survive? Continuity is the priority (artist, Dec 11).

## The lean frame

**System**
1. Situation — the artist's own approved sentences: S1, S2, S9, S11, plus "one thread moving through time".
2. The pen line, S7. Load-bearing: kept verbatim.
3. **What has happened lately** — up to 8 attested events across the last four days, oldest first, with time in
   words. Sources: the episodic ledger (arrivals and departures merged into visits, finished drawings) and the
   run logs (time switched off). Nothing in it is the machine's own interpretation.
4. The clock — weekday and time of day, in words.

**Cue** — plain sensory facts only, plus its own LOOK choice and the expectation check:
- the turn direction, without "you hadn't looked this way before"
- an arrival, without rarity
- the glance onset; a chosen look (not when the label is a direction word)
- an object in view; an object gone
- the paper state
- a short outage
- "…"

**Unchanged:** the stream window (its last 8 captions), the image, the sampler.

## Coverage ledger

| Removed | Problem it was added for | In the lean frame | Risk if the problem returns |
|---|---|---|---|
| S3 "keeping yourself company while you work" | Jul 28 reflexive frame: inner voice, not narration to an audience | "This is your inner voice" kept | low |
| S4 "the fragments… are your own senses reporting" | Jul 28: cue lines are senses, not a user talking | The cue is now only senses, so the claim is no longer needed | assistant-style replies to the cue — watch for "you" addressed outward |
| S5, S6 questions are self-addressed; "what you do next only ever comes from you" | Assistant reciprocation | Dropped; the frame asks fewer questions of it | reciprocation; the outward_address gate still exists downstream |
| S8, S10, S17 three "carry the thread forward" lines | Aug 1/22 continuation; Aug 25 inward beat | Merged into "one thread moving through time"; continuity comes from the window and the event list, not from instruction | restarting from zero each turn — the main thing to watch |
| S12 "Right now: {felt}" and C1 "{felt}, then {felt}" | Sep 4: the live felt state should set the register (emotional variance) | **Dropped in v1** — duplicated, frozen for an hour, and "corrected"/"observant" are not feelings | flatter emotion. Candidate to return as ONE channel of real feeling words |
| S13 "your last drawing reached the paper…" and C2/C3 drawing titles | Aug 17 drawing hunger legible; Sep 5 titles quoted as pictures | Finished drawings appear as dated events in the list | titles read as the scene (E2) — they are now dated and placed in a sequence |
| C27 "you haven't put pen to paper yet" | Jul 9 confabulated drawing history | The event list is the attested history | invented drawings — check replies |
| S14 dated self-thought, S16 "You call yourself Observer" | Sep 8 identity as a dated past thought; a name has somewhere to live | Dropped in v1 | identity continuity. ASK ARTIST: should the name return, and how |
| S15/C7 the question carried | Sep 4 questions outlive the window | Dropped in v1 (it was also doubled) | open threads lost. Candidate to return as ONE line |
| S18–S22 elicitations (relational, awakening, wonder, want) | Aug 25/28 thought kinds; reacting to arrivals | Dropped; the arrival is a fact in the cue | flat reaction to arrivals — watch arrival turns |
| C4/C5 "off since Wednesday… new day" | Jul 10 a new day must register | The event list carries the switch-off; the clock gives the day | none expected |
| C6 "hadn't looked this way before" | Sep 11 view referee | The direction stays; the false "before" goes | none (it was false) |
| C11 familiarity, C28 "still in the same spot", C31 "seen it many times" | Making familiarity visible | Dropped by the Dec 11 ruling: sameness must be inferred, not stated | every look a first look — what the room map is for |
| C12 "A while's passed" | Light time nudge | The clock line | none |
| C13 part of day | Inward-beat time anchor | The clock line | none |
| C23/C24/C30 last event, "no one since", rarity | Sep 11 rare events must weigh | The event list (a visit stays visible for days, not minutes) | none expected; the rarity exclamation is now the machine's to make |
| C29 close look "just it, up close" | Aug 28 crop beat | Dropped (echoed the "just a thing" thesis) | rare beat; low |
| C36 felt arc | Sep 4 | Dropped with the mood lines | see S12 |

Removed earlier today (9345804) and still off: lore threads, the reflection echo, the want line.

## Known gaps in the replay

- The window still holds captions written under the old frame, so v1 understates any change.
- Restarts write a spurious "they left"; today's 16:46, 16:58 and 17:08 departures are restarts.
- The portrait is still ruled a person (the 18:02 arrival); the event list reports what the presence code believes.
