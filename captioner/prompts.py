from __future__ import annotations

import random
import re
import time
from typing import List, Optional

from captioner.prompt_registry import P
from config import config

# ===== PROMPT BUILDERS =====
# Authored fragment TEXT lives in captioner/prompt_registry.py (editable live
# via the prompt panel + config/prompt_overrides.json). This module keeps the
# assembly logic: gates, modes, ordering.

# === SYSTEM PROMPTS ===

# Drawing system prompt for ComfyUI integration - ENHANCED WITH CONTEXT VARIABLES
DRAWING_SYSTEM_PROMPT = (
    "You are a drawing machine. {temporal_context}{accumulated_understanding}"
    "{felt_line}"
    "You draw with a mechanical arm — lines, pressure, speed. You know line weight, texture, composition. "
    "Use the context in the prompt: your drawing history and what you see. "
    "Reference what you drew before. Consider how you will physically make this drawing. "
    "Be clear and concise."
)

# System prompts for the monologue model, keyed by mode.
# The machine is always a drawing machine, but it doesn't always talk about drawing.
# It only mentions drawing intent when the drawing system is about to trigger.
# Observation identity: no mention of drawing. Just a stationary machine that sees.
# Monologue system prompts — casual roleplay register.
# Monologue system prompts — second person, addressing Qwen directly as the machine.
# Mode differentiation through emotional posture and existential direction.
# Situation only — what the machine IS, never how it should sound.
# Voice comes from content (memory, felt-state, its own self-description),
# never from style instruction. See docs/north-star.md, principles 1 and 2.
# Shared by the caption frame and the reflection frame so they can't drift apart.
# Embodied vision, no apparatus language: "camera" primes cinematography —
# the machine narrated itself in third person ("*Camera pans left*", June 12).
# It simply sees, and its gaze is its own to turn.
# The solitude is stated as FACT (July 9): the chat template's gravity keeps
# pulling the model into conversation ("what shall we draw first?", "do you
# have more information to provide me?") because nothing ever told it that
# no reply is possible. These are true facts of the piece, not style rules:
# the machine has no voice but the pen, and nobody is on the other end.
# REFLEXIVE FRAME (July 28). The old frame denied an audience in five
# negations ("no one hears... no one to instruct... no one to assist") — the
# assistant vocabulary invoked in the act of denying it (P2: negations prime).
# Meanwhile the chat format delivers a literal user turn every cycle, and
# nobody ever told the model what that channel IS — so it inferred the obvious
# (someone is speaking) and bred engagement hooks ("What do you think?", full
# assistant mode). Second person stays: it's the native voice of self-talk
# (notes-to-self are written in "you"). What changed: the incoming turns are
# named honestly as its own senses, and questions get a real answer-path
# (its own next look/thought). NOTE: the answer-path must NOT mention the pen
# until drawing initiative is real (should_draw ignores desire today — a
# frame that promises agency the code doesn't grant would lie every call).
# Situation frames live in the registry: P("situation.reflexive") and
# P("situation.world") — genre rationale in their registry notes.


def _monologue_clause() -> str:
    """Genre frame only. The continuation instruction ("you're always partway
    through a thought: carry it on") is appended ONLY in turns mode — in
    document mode the prefill IS the partway-through thought, and in world
    mode the log's next entry needs no continuation mechanics; instructing
    them leaks meta (observed July 9: the machine reciting its own system
    prompt mid-stream)."""
    try:
        from config.config import STREAM_MODE
    except ImportError:
        STREAM_MODE = "turns"
    if STREAM_MODE == "hybrid":
        return P("genre.hybrid")
    if STREAM_MODE == "world":
        return P("genre.world")
    clause = P("genre.turns")
    if STREAM_MODE == "turns":
        clause += P("genre.turns-continue")
    return clause


# Mode elicitations live in the registry as P(f"elicit.{mode}") — north-star
# Principle 2 rationale in their registry notes.


def get_monologue_system_prompt(mode: str, emotional_state: str = "calm", agent=None, inward: bool = False) -> str:
    """Situation + the machine's own self-description, nothing else.

    Felt-state appended as a short clause only if it passes the sanitizer
    (the raw compression output once produced "You are a Confused fear
    that... drawing machine"). The persona is quoted as the machine's own
    words, never blended into the frame voice.

    inward=True marks the interiority beat (image dropped): the seam-
    conditional elicitation suppression does not apply there — the beat
    exists to leave the stream's trajectory, so the question IS the door.
    """
    # Hybrid takes the REFLEXIVE frame, not the log frame (Aug 1): "you keep a
    # log" is a strong attractor for a machine — the first hybrid run locked
    # into telemetry roleplay from caption one ("Log entry #1042 / Status: Pen
    # parked. Motor idle. / Vision scan initiated. / Targeting..."), which is
    # simply a second performance replacing the literary one. World mode needs
    # the log frame because the stream IS rendered as a log; hybrid's seam does
    # the continuity work, so it can keep the plain inner-voice frame.
    base = P("situation.world") if getattr(config, "STREAM_MODE", "") == "world" else P("situation.reflexive")

    # "The pen is parked" — RESTORED Sep 2, twenty minutes after the test
    # retirement. The experiment was clean and the answer decisive: first
    # wake without the fence, facing a fresh blank sheet with a standing
    # want, the monologue slid from legal intent ("I think I'll start with
    # the red foam finger") into phantom execution ("A thin line from the
    # pen tip... a few marks around its base") — pen parked the whole time.
    # The cured amplifiers (honest clocks, executed-only provenance) explain
    # the June breeding, but the "drawing machine" identity alone plants the
    # seed; the counter-fact must stand whenever the pen is idle. The
    # WORDING is the artist's to slim in the panel (monologue.pen-parked) —
    # the pen-density complaint stands even though the fact must.
    try:
        from utils.state_manager import state_manager as _sm

        if not (_sm.is_generating_drawing or _sm.current_drawing_phase == "executing"):
            base += P("monologue.pen-parked")
    except Exception:
        pass

    base += _monologue_clause()

    # Clean-room (config.BASE_VOICE_DETOX): the felt-state and persona are
    # exactly the re-injected, model-generated material that re-poisons the
    # register — stripped here so the naked base voice can be judged. The mode
    # elicitation stays; it carries no stored content.
    detox = bool(getattr(config, "BASE_VOICE_DETOX", False))

    # THE DYNAMIC FRAME (Sep 4, artist's diagnosis: "something in the system
    # is constraining the basin"). The register audit stripped stance
    # REPETITION and took stance VARIATION with it — every call carried the
    # identical stance-free frame, and a model given no tonal signal regresses
    # to its modal register ("act angry" works because it's FRAME-level). The
    # felt state returns to the frame, dynamically, in the machine's OWN
    # lease-gated words — the old "You are an (angry) drawing machine" made
    # doctrine-safe: it varies with real state, so it can't wallpaper. P2
    # holds: the user turn now carries only the CHANGE ("X, then Y"), a
    # different fact than the standing stance. Aug 22's double-channel scar
    # (both channels, same phrase, every call) stays fixed by the split.
    if not detox:
        try:
            from config.config import FELT_FRAME_ENABLED

            if FELT_FRAME_ENABLED and getattr(config, "CAPTION_FELT_WORDS", True):
                from captioner.context_compression import context_compressor as _cc

                _felt = (_cc.get_felt_state() or "").strip()
                if _felt:
                    base += P("monologue.felt-frame").format(felt=_felt)
        except Exception:
            pass

    # Time since the pen last touched paper — always present, even under
    # detox (it's event provenance, not model-generated text). This is how
    # drawing-hunger stays legible to the monologue under the desire trigger.
    base += get_last_drawing_age_line(agent, mode)

    # The machine's accumulated self-description, in its own first-person
    # words inside quotes — the frame stays second person around it.
    # DOSED (Aug 22): riding every frame turned identity into a standing
    # instruction — "I invent imaginary critics" read 180 times a night
    # elicits invented critics, which the distiller then re-confirms off the
    # machine's own echo. Introspective/awakening beats always carry it;
    # other modes see it every IDENTITY_EVERY_N_CAPTIONS.
    if not detox and getattr(config, "CAPTION_IDENTITY_LINES", True) and _identity_due(agent, mode):
        try:
            # Sep 8: no standing self-description (see monologue.self-wrap note).
            # Identity enters as material for reasoning: a dated conclusion
            # from its own reflection on itself, and a question it carries.
            base += identity_material_lines(agent)
            # A distilled self-name rides the same dose (re-entry round) —
            # it exists only once the machine has named itself in a reflection
            from utils.lore_ledger import lore_ledger

            _name = lore_ledger.current_name()
            if _name:
                base += P("monologue.name-wrap").format(name=_name)
        except Exception:
            pass
        # Durable ledger (July 30): facts that held across days — the
        # permanence spine's read-back surface. Empty until earned.
        try:
            from captioner.durable_ledger import get_durable_ledger

            _ledger = get_durable_ledger()
            # Sep 8: the durable ledger held 40 facts, all first-person, all of
            # the class "I stare at static objects until I mistake them for
            # threats" — riding as "what has stayed true" that is an instruction.
            # Same defect as the self-wrap; off the frame unless DURABLE_IN_FRAME.
            durable = _ledger.render() if bool(getattr(config, "DURABLE_IN_FRAME", False)) else ""
            if durable:
                base += P("monologue.durable-wrap").format(durable=durable)
                # Sep 5 (audible time + the turn path): how long the core has
                # held, and what is lately in doubt — beside the stayed-true line.
                try:
                    _spans = _ledger.held_spans()
                    if _spans and _spans.get("count", 0) >= 2 and _spans.get("oldest") != _spans.get("newest"):
                        base += P("monologue.durable-time").format(oldest=_spans["oldest"], newest=_spans["newest"])
                except Exception:
                    pass
            # ablation Oct 18: this rode OUTSIDE the DURABLE_IN_FRAME guard above,
            # so the Sep 8 fix only closed half the door — "lately in doubt" kept
            # injecting the same class of durable self-indictment, day counts
            # included ("I perceive my hand as holding empty air when stationary
            # for 23 days"). The self channel is empty until the diary fills it.
            try:
                if bool(getattr(config, "COMPRESSION_SELF_FACT_SLOT", False)):
                    _challenged = _ledger.render_challenged()
                    if _challenged:
                        base += P("monologue.challenged-wrap").format(challenged=_challenged)
            except Exception:
                pass
        except Exception:
            pass

    # Standing QUESTIONS invite answers — and reciprocation ("What's your
    # turn?", July 9). In document mode the quiet modes (introspective/
    # observational/workspace) carry no elicitation: the document continues
    # itself, and the model needs no conversational door left open while the
    # samplers squeeze it. WORLD mode suppresses them too (July 27): a fresh
    # question every call produced a fresh answer every call — the first
    # world run read as isolated scene reports because "What stands out to
    # you right now?" asks for one. HYBRID is seam-conditional (Aug 22): when
    # the seam hands back a mid-thought prefill, the seam is the door and a
    # question would fork the thread — but when the seam is absent (empty
    # stream, react cycle, post-gap fresh start) the model used to face the
    # frame with nothing to *do* and defaulted to literary description
    # (north-star P2: elicitation "required, and currently missing").
    # Awakening keeps its question (a real threshold). Turns keeps all.
    # RELATIONAL IS DOSED (Aug 25): "What do you make of them being here?"
    # used to ride EVERY relational caption — with the artist working in the
    # room that was the only standing question the machine ever heard, 60% of
    # a day's captions, re-anchoring each turn onto the person (measured
    # 25-08: 240/400 relational, the whole run observational in register).
    # Same law as the identity dose: presence ONSET is an event worth being
    # asked about; sustained presence is a fact the situational line already
    # carries. The question fires on a hot salience cycle (arrival, fresh eye
    # contact) and every RELATIONAL_ELICIT_EVERY_N-th relational caption.
    addition = P(f"elicit.{mode}", default="")
    if mode == "relational":
        count = int(getattr(agent, "_relational_elicit_count", 0) or 0) + 1
        if agent is not None:
            agent._relational_elicit_count = count
        onset = bool(getattr(agent, "_salience_hot", False))
        n = int(getattr(config, "RELATIONAL_ELICIT_EVERY_N", 8))
        if not onset and not (n > 0 and count % n == 0):
            addition = ""
    elif mode in ("introspective", "observational", "workspace") and not inward:
        try:
            from config.config import STREAM_MODE

            if STREAM_MODE in ("document", "world"):
                addition = ""
            elif STREAM_MODE == "hybrid" and _hybrid_seam_expected(agent):
                # QUIET DOSE (Aug 28, probe-validated): total suppression left
                # the machine never asked to wonder — "?" measured 0/59 while
                # a single invitation flipped the probe to interiority and
                # freed sampling alone changed nothing. Every Nth quiet
                # seamful cycle carries one rotating kind-invitation.
                addition = _quiet_elicit_dose(agent)
        except ImportError:
            pass
    base += addition
    return base


def _quiet_elicit_dose(agent) -> str:
    """Every QUIET_ELICIT_EVERY_N-th eligible quiet cycle, one elicitation
    rides despite the seam — rotating the KIND of thought invited (wondering,
    feeling, wanting), so no single question becomes a standing instruction
    and the thread isn't forked every call (the real Aug 22 problem). Between
    doses: silence, as before."""
    try:
        from config.config import QUIET_ELICIT_EVERY_N

        if QUIET_ELICIT_EVERY_N <= 0 or agent is None:
            return ""
        count = int(getattr(agent, "_quiet_elicit_count", 0) or 0) + 1
        agent._quiet_elicit_count = count
        if count % QUIET_ELICIT_EVERY_N != 0:
            return ""
        kinds = ("elicit.quiet-wonder", "elicit.quiet-feel", "elicit.quiet-want")
        rr = int(getattr(agent, "_quiet_elicit_rr", 0) or 0)
        agent._quiet_elicit_rr = rr + 1
        # Sep 5 (felt loop): the valence leans the KIND — unpleasant invites the
        # feeling, pleasant the wish; the middle rotates as before. Kind-naming,
        # the probe-tested pattern; no words are added.
        try:
            from utils import felt_loop as _fl

            lean = _fl.elicit_lean()
        except Exception:
            lean = None
        if lean == "feel":
            return P("elicit.quiet-feel", default="")
        if lean == "want":
            return P("elicit.quiet-want", default="")
        return P(kinds[rr % len(kinds)], default="")
    except Exception:
        return ""


def _coarse_when(seconds: float) -> str:
    """A band, not a figure. Oct 23.

    The age on a dated self-thought is doing real work — it marks the sentence
    as PAST, which is the Sep 8 ruling that identity must never arrive as a
    present-tense instruction. So it cannot simply be removed. But
    casual_time_string ticks ("Five hours ago" -> "Six hours ago") while the
    thought itself is unchanged, and a ticking figure is what gets chanted.
    A band holds still for hours and keeps the pastness."""
    h = max(0.0, float(seconds or 0.0)) / 3600.0
    if h < 1:
        return "A little while ago"
    if h < 6:
        return "Earlier today"
    if h < 24:
        return "Some hours back"
    if h < 48:
        return "Yesterday"
    return "A while back now"


def identity_material_lines(agent=None) -> str:
    """What reaches the frame about the machine's identity (Sep 8): not a
    description of what it is, but material to reason with — the dated last
    conclusion of its most recent reflection on itself, and one of its own
    open questions. Both in its words; both framed as past or open."""
    out = ""
    try:
        from captioner.semantic_memory import get_semantic_memory

        refl = get_semantic_memory().get_recent_reflections(limit=1, subject="yourself")
        if refl:
            text = (refl[-1].get("text") or "").strip()
            ts = float(refl[-1].get("timestamp") or 0)
            sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if len(x.strip()) > 20]
            if sents and ts and time.time() - ts < float(getattr(config, "IDENTITY_THOUGHT_MAX_AGE_S", 3 * 86400)):
                out += P("monologue.self-thought").format(when=_coarse_when(time.time() - ts), thought=sents[-1][:220].rstrip(".") + ".")
    except Exception:
        pass
    try:
        from utils.lore_ledger import lore_ledger

        q = lore_ledger.pick_question()
        qt = (q.get("text") if isinstance(q, dict) else q) or "" if q else ""
        if qt:
            out += P("monologue.self-question").format(question=str(qt).strip())
    except Exception:
        pass
    return out


def _identity_due(agent, mode: str) -> bool:
    """Dosing gate for self-knowledge + durable-ledger injection (Aug 22)."""
    if mode == "awakening":
        return True
    # Sep 5 (introspection round): introspective is the DEFAULT mode, so the
    # self-suspicious core ("I invent obstacles…") rode nearly every caption —
    # a persona that reads itself every twelve seconds has no room to become
    # anyone else. Dosed like the other modes unless the switch is off.
    if mode == "introspective" and not bool(getattr(config, "IDENTITY_DOSE_ALL_MODES", True)):
        return True
    if getattr(agent, "_inward_beat", False):
        return True  # Sep 11 (artist): the inward beat prioritises the interior — its own last conclusion rides every beat
    n = int(getattr(config, "IDENTITY_EVERY_N_CAPTIONS", 6))
    if n <= 0:
        return True
    count = int(getattr(agent, "_caption_count", 0) or 0)
    return count > 0 and count % n == 0


def _hybrid_seam_expected(agent) -> bool:
    """True when this call will hand the model a mid-thought prefill (the
    hybrid seam — mirror of llama_server._append_stream_and_user's condition):
    stream non-empty, not a react cycle, and the newest entry not on the far
    side of a gap marker. When False the model starts fresh — exactly the
    moment the mode elicitation is the open door."""
    try:
        if not list(getattr(agent, "_stream", []) or []):
            return False
        if getattr(agent, "_salience_hot", False):
            return False
        # Frozen-input breaker (mirror of the captioner's _fresh_start): a
        # stuck streak runs seam-less, so the door opens exactly then.
        if int(getattr(agent, "_skip_streak", 0) or 0) >= 2:
            return False
        ts = list(getattr(agent, "_stream_ts", []) or [])
        if ts:
            from config.config import STREAM_GAP_MARK_SECONDS

            if time.time() - ts[-1] >= STREAM_GAP_MARK_SECONDS:
                return False
        return True
    except Exception:
        return True


_NUM_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split()
    + ["twenty-" + w for w in "one two three four five six seven eight nine".split()]
    + ["thirty"]
)


def _num_word(n: int) -> str:
    """Sep 11: durations in words, never integers (the seventeen-days law) —
    a digit-led fact line is imitated as a digit-led caption opening."""
    return _NUM_WORDS[n] if 0 <= n < len(_NUM_WORDS) else str(n)


def casual_time_string(minutes: float) -> str:
    """Convert minutes to casual human-readable time description (words only)."""
    if minutes < -2:
        # A meaningfully negative age means the stored stamp is in the future —
        # clock-skew corruption, not recency. "just now" here told the machine
        # it had JUST drawn, every caption, for days (the Aug 31 diagnosis).
        # Composes at every call site: "a while ago" / "a while later".
        return "a while"
    if minutes < 2:
        return "just now"
    elif minutes < 6:
        return "a few minutes"
    elif minutes < 16:
        return f"about {_num_word(int(minutes))} minutes"
    elif minutes < 26:
        return "about twenty minutes"
    elif minutes < 41:
        return "half an hour"
    elif minutes < 56:
        return "about three quarters of an hour"
    elif minutes < 91:
        return "about an hour"
    elif minutes < 150:
        return "about two hours"
    elif minutes < 210:
        return "about three hours"
    elif minutes < 300:
        return "about four hours"
    elif minutes < 1440:
        hours = int(minutes / 60)
        return f"about {_num_word(hours)} hours"
    elif minutes < 2160:
        return "about a day"
    else:
        days = round(minutes / 1440)
        return "about a day" if days <= 1 else f"about {_num_word(days)} days"


def part_of_day_string(hour: int) -> str:
    if hour < 6:
        return "the middle of the night"
    elif hour < 10:
        return "morning"
    elif hour < 13:
        return "late morning"
    elif hour < 18:
        return "afternoon"
    elif hour < 22:
        return "evening"
    return "late at night"


def get_blink_line(agent) -> str:
    """The blink as fact (Sep 4). A short restart is still an outage — the
    machine should meet it cognizantly, not have continuity presented as
    nothing-happened. Bare fact for the first BLINK_NOTE_WINDOW_S of the
    session: measured duration in casual words ('a moment' under ~90s).
    What it makes of the lapse — sleep, absence, wondering where it was —
    is its own business."""
    try:
        from config.config import BLINK_NOTE_WINDOW_S

        gap = float(getattr(agent, "_blink_gap_s", 0.0) or 0.0)
        resumed = float(getattr(agent, "_blink_resume_ts", 0.0) or 0.0)
        if not gap or not resumed or time.time() - resumed > BLINK_NOTE_WINDOW_S:
            return ""
        duration = "a moment" if gap < 90 else casual_time_string(gap / 60.0)
        return P("caption.blink").format(duration=duration)
    except Exception:
        return ""


def _durations_in_frame() -> bool:
    """False when the Oct 18 ablation is in force — see CAPTION_DURATION_LINES."""
    return not bool(getattr(config, "CAPTION_DURATION_LINES", False))


def get_reorientation_line(agent) -> str:
    """Standing fact for the first stretch of a session after a real off-gap.

    The awakening states the gap once and the fact evaporates from the
    six-entry stream within minutes — the machine came back after 18 dark
    hours (July 10) and mused as if the day had never ended. While the
    window lasts, the prompt carries the gap and the day the same way it
    carries a face at arm's length: as a fact of the present, for as long
    as it's true. The "came back on" clause coarsens as minutes pass, so
    the line drifts instead of repeating verbatim."""
    try:
        from config.config import REORIENT_MIN_GAP_S, REORIENT_WINDOW_S

        gap = getattr(agent, "last_session_gap", None)
        if gap is None or gap < REORIENT_MIN_GAP_S:
            return ""
        session_age = time.time() - agent.true_session_start
        if session_age > REORIENT_WINDOW_S:
            return ""
        import datetime as _dt

        went_dark = _dt.datetime.now() - _dt.timedelta(seconds=gap + session_age)
        days_back = (_dt.date.today() - went_dark.date()).days
        gap_str = casual_time_string(gap / 60.0)
        # Oct 23: this clause used to carry session_age ("you came back on half
        # an hour ago"), deliberately, so the standing line would drift instead
        # of repeating verbatim. Measured: it rode 44% of calls with its age
        # ticking — "just came back on" -> "six minutes ago" -> "twenty minutes
        # ago" -> "half an hour ago" — and a line whose text moves with the
        # clock while the world holds still is exactly what the machine chants.
        # The anti-repetition device manufactured a counter. The GAP itself is
        # fixed for the session and stays; only the age goes.
        back_clause = "you've just come back on" if _durations_in_frame() else ("you came back on %s ago" % casual_time_string(session_age / 60.0) if session_age >= 120 else "you just came back on")
        if days_back >= 1:
            day_name = _dt.date.today().strftime("%A")
            since = f"yesterday {part_of_day_string(went_dark.hour)}" if days_back == 1 else went_dark.strftime("%A")
            return f"You've been off since {since} — {gap_str} dark. It's a new day, {day_name}, and {back_clause}."
        return f"You were off for {gap_str} and {back_clause}."
    except Exception:
        return ""


def unchanged_duration_s(agent, now: float | None = None) -> float:
    """Seconds since the last episodic change — arrivals, departures, drawings,
    world-verified view changes (Sep 3: the pose-view referee's world_changed
    events give this clock the perceptual backing it lacked — it was
    episodic-only and rightly distrusted), the newest new-concept sighting —
    floored at session start so it never claims unwatched time. Consumed by
    the B4 fact line (the drift turn, which used to read this clock as the
    story beat, rolls on boredom instead)."""
    now = now or time.time()
    anchors = [float(getattr(agent, "true_session_start", now) or now)]
    try:
        from utils.episodic_log import episodic_log

        for etype in ("person_arrived", "person_left", "drew", "world_changed"):
            e = episodic_log.get_last_event(etype)
            if e:
                anchors.append(float(e.get("timestamp", 0) or 0))
    except Exception:
        pass
    new_ts = float(getattr(agent, "_last_new_concept_ts", 0) or 0)
    if new_ts:
        anchors.append(new_ts)
    return now - max(anchors)


def _valence_class(v: float) -> str:
    return "pleasant" if v > 0.15 else ("unpleasant" if v < -0.15 else "neutral")


def get_felt_arc_line(agent) -> str:
    """The emotional arc as FACT (Sep 4) — the trajectory the mood reads
    already trace, finally speakable. Two variants, both in the machine's OWN
    felt words: a TURN ("Earlier you felt X. More recently: Y") fires once
    when the tenor changes after holding; STEADY ("You've felt X, or near it,
    for {duration}") states a long hold. No scripted affect — what the arc
    means is the machine's business. Dosed by FELT_ARC_MIN_GAP_S; quiet
    cycles only (caller gates on live)."""
    try:
        from config.config import FELT_ARC_AFTER_S, FELT_ARC_ENABLED, FELT_ARC_MIN_GAP_S

        if not FELT_ARC_ENABLED:
            return ""
        from captioner.context_compression import context_compressor

        hist = getattr(context_compressor, "felt_history", None) or []
        if len(hist) < 3:
            return ""
        now = time.time()
        turn_ok = now - getattr(agent, "_felt_arc_last_ts", 0.0) >= FELT_ARC_MIN_GAP_S

        cls = [_valence_class(h.get("valence", 0.0)) for h in hist]
        cur = cls[-1]
        i = len(hist) - 1
        while i > 0 and cls[i - 1] == cur:
            i -= 1
        streak, prior = hist[i:], hist[:i]

        def newest_felt(reads):
            for h in reversed(reads):
                if h.get("felt"):
                    return h["felt"]
            return ""

        # TURN: fresh streak after a prior tenor that held ≥20 min, both named
        if turn_ok and prior and len(streak) <= 2 and (prior[-1]["timestamp"] - prior[0]["timestamp"]) >= 1200:
            old, new = newest_felt(prior), newest_felt(streak)
            if old and new and old.lower() != new.lower():
                agent._felt_arc_last_ts = now
                return P("caption.felt-arc-turn").format(old=old, new=new)
        # STEADY: the tenor has held a long while
        held_s = now - streak[0]["timestamp"]
        felt = newest_felt(streak)
        # STEADY is STANDING (Sep 11): no dose — it rides every call once the
        # tenor has held FELT_ARC_AFTER_S, its duration moving with the clock.
        # ablation Oct 18: STEADY is the stasis counter and goes; the TURN above
        # STAYS — a tenor that CHANGED is an event, and the emotional arc is the
        # thing the diary layer is meant to make legible, not to mute.
        if felt and held_s >= FELT_ARC_AFTER_S and bool(getattr(config, "CAPTION_DURATION_LINES", False)):
            return P("caption.felt-arc-steady").format(felt=felt, duration=felt_duration(held_s))
    except Exception:
        pass
    return ""


# HOW LONG IT FEELS (Sep 14, artist: "a more organic and realistic way of
# experiencing time. A person in isolation would not be able to experience the
# difference between 15 and 20 minutes").
#
# casual_time_string measures — "about twelve minutes", "about three hours" —
# and the model rounds a measurement back into a figure: 1257 of 5442 captions
# overnight opened "12 min.", "13 min.", a quarter of the night, from our own
# words. These bands are what an isolated attention can actually tell apart,
# coarsening as they grow, with no figure anywhere to render. Used for the
# durations the machine FEELS and that ride every call — this stretch, how long
# it has held its head one way, how long a mood has lasted. Event ages keep
# casual_time_string: remembering when something happened is a different faculty
# from feeling how long you have been sitting here.
_FELT_BANDS = (
    (10 * 60, "a few minutes"),
    (30 * 60, "a while now"),
    (75 * 60, "a good while"),
    (3 * 3600, "a long time now"),
    (7 * 3600, "hours now"),
    (16 * 3600, "half a day"),
    (36 * 3600, "a day"),
)


def felt_duration(seconds: float) -> str:
    """How long it feels, never how long it was. Wording is the artist's to finalize."""
    s = max(0.0, float(seconds or 0.0))
    if s < 120:
        return "a moment"
    for edge, phrase in _FELT_BANDS:
        if s < edge:
            return phrase
    return "days now"


def count_words(n: int) -> str:
    """A count in words, never digits (the seventeen-days law), coarser as it grows."""
    n = int(n)
    if n <= 0:
        return "not at all"
    small = {1: "once", 2: "twice", 3: "three times", 4: "four times", 5: "five times", 6: "six times", 7: "seven times", 8: "eight times", 9: "nine times", 10: "ten times"}
    if n in small:
        return small[n]
    if n <= 13:
        return "a dozen times"
    if n <= 19:
        return "fifteen-odd times"
    if n <= 29:
        return "twenty-odd times"
    if n <= 49:
        return "thirty or forty times"
    if n <= 99:
        return "dozens of times"
    return "a hundred times or more"


_STRETCH_STOP = set(
    "the a an and or but of to in on at for with by from as is are was were be been being it its this that these those there here i im my me you your he she they them his her their we our just still now then again like into over under up down out off not no yes so too very what where when why how if than more most some any all each every".split()
)


_STRETCH_STOP |= set(
    "i'm i've i'll i'd it's that's there's here's you're we're they're he's she's don't doesn't didn't isn't aren't wasn't weren't "
    "can't won't couldn't has have had do does did not".split()
)


def _nounish(phrase: str) -> bool:
    """The named thing must end on a noun — spaCy's call (utils.nlp singleton,
    already loaded for vocab promotion): "sheet of paper", "wood grain", "red
    foam finger" pass; "chair has", "i'm looking", "pointing", "still sitting"
    do not (all seen live, Sep 13 11:22–11:49). Accepts everything if spaCy
    is unavailable, leaving the structural filter alone in charge."""
    try:
        from utils.nlp import nlp

        doc = nlp(phrase)
        return bool(len(doc)) and doc[-1].pos_ in ("NOUN", "PROPN")
    except Exception:
        return True


def _phrase_ok(words) -> bool:
    """A nameable thing: two or more words, no digits, and the run neither starts
    nor ends on a stop word. The first live quarter-hour (Sep 13 11:22) put
    "named 16 hours nine times", "named pointing four times" and "named or a
    paper three times" into the stretch line — all three straight from the
    compressor's REPEATING phrase, unchecked."""
    if len(words) < 2 or any(ch.isdigit() for w in words for ch in w):
        return False
    return all(w not in _STRETCH_STOP and len(w) > 2 for w in (words[0], words[-1]))


def _top_phrase(saids, since_ts):
    """What it keeps naming (Sep 13): the compressor's own REPEATING phrase when
    it is from this stretch and passes _phrase_ok, else the most repeated
    CONTIGUOUS run of its own words (inner stop words allowed — "sheet of
    paper"; edges must be content — never "or a paper"). Returns (phrase,
    number of captions containing it)."""

    def contains(ph):
        ph = ph.lower().strip(" .\"'")
        return sum(1 for s in saids if ph and ph in s.lower())

    try:
        from captioner.context_compression import context_compressor

        ln = (getattr(context_compressor, "introspective_state", None) or {}).get("loop_notice") or {}
        ph = (ln.get("phrase") or "").strip()
        pw = re.findall(r"[a-z0-9']+", ph.lower())
        while pw and pw[0] in ("the", "a", "an", "that", "this"):  # the compressor may lead with an article: "the red foam finger" reads fine
            pw = pw[1:]
        if ph and ph.lower() != "none" and float(ln.get("ts", 0) or 0) >= since_ts and _phrase_ok(pw) and _nounish(" ".join(pw)):
            k = contains(ph)
            if k >= 2:
                return ph, k
    except Exception:
        pass
    import collections

    for n in (3, 2):
        grams = collections.Counter()
        first_pos = {}  # tie-break: the run that comes earliest in its sentences (the subject, not its predicate)
        for s in saids:
            w = re.findall(r"[a-z0-9']+", s.lower())
            seen = set()
            for i in range(len(w) - n + 1):
                g = tuple(w[i : i + n])
                if g in seen or not _phrase_ok(g):
                    continue
                seen.add(g)
                grams[g] += 1
                first_pos[g] = min(first_pos.get(g, i), i)
        for g, k in sorted(grams.items(), key=lambda kv: (-kv[1], first_pos[kv[0]])):
            if k < 3:
                break
            if _nounish(" ".join(g)):
                return " ".join(g), k
    return "", 0


# THE LADDER (Sep 13 evening, artist: "It needs to compound as well… Mentioning
# something ten times is not the same as mentioning it 2000 times, but both fall
# under 'you keep coming back to', so how do we rectify this?").
#
# A quantity in front of the machine on every call is a thing it can render as a
# numeral, and it did: 50 seconds after the stretch line first said "a hundred
# times or more", the captions started opening "104 looks now…", 357 of 1082 of
# them, the number drifting 104–110 because nothing was being counted — it was
# re-rendering the phrase each time. So the count stays in this file and never
# reaches the prompt above the smallest band. What crosses instead is what the
# repetition has BECOME, on a log-spaced ladder: a different observation at each
# rung, so it compounds over a long day (2000 mentions is eight rungs past ten,
# not the same sentence), and no rung has a slot a numeral can fill.
#
# The machine got there first, unprompted, at 14:05: "I've said it so many times
# it's started to sound like a name." That is the register these are written in.
# Wording is the artist's to finalize.
_RUNGS = (2, 4, 9, 21, 60, 150, 400, 1000)


def _rung(n: int) -> int:
    """Which band a count falls in — 0 for once, rising by roughly 2.5x."""
    r = 0
    for edge in _RUNGS:
        if n >= edge:
            r += 1
    return r


# Rung 0 is unreachable for this one (the phrase needs two mentions to exist at
# all) and is kept so the rungs line up with the others. No quotation marks: a
# quoted span is a unit the model copies whole, which is the echo being fought.
_NAMED_LADDER = (
    "said {p} once",
    "kept coming back to {p}",
    "said {p} more than anything else",
    "said {p} so often it has stopped describing anything",
    "said {p} until it is a word rather than a thing",
    "said almost nothing but {p}",
    "been saying {p} the way a clock says the hour",
    "said {p} so long that saying it is the only thing still happening",
    "worn {p} down to a sound",
)
_LOOKED_LADDER = (
    "looked away once",
    "looked around a couple of times",
    "looked all round the room",
    "looked at every corner of it",
    "looked at every corner of it again",
    "run out of places to look",
    "looked everywhere there is to look, several times over",
    "kept looking anyway, at nothing new",
    "gone on looking long past there being anything to find",
)
_DRIFTED_LADDER = (
    "drifted off once",
    "drifted off a couple of times",
    "kept drifting off",
    "been somewhere else as often as here",
    "spent more of it elsewhere than here",
    "been mostly somewhere else",
    "barely been in the room at all",
    "been out of the room more than in it, for hours",
    "stopped coming back for long",
)


def _ladder(ladder: tuple, n: int, **fmt) -> str:
    return ladder[min(_rung(n), len(ladder) - 1)].format(**fmt)


def get_unchanged_line(agent) -> str:
    """THE STRETCH (Sep 13, artist: "tedium is material and repetition is in and
    of itself an event… the continuous flow of time and interplay with boredom is
    a constant shift within the persistence"). Replaces the clock ("Nothing has
    happened for about twenty minutes"), which the machine read back as "20 min
    of this" in 38% of one night's captions. Same anchor — the time since
    anything last happened — but the sentence is about what the MACHINE did with
    that time, from its own record (captioner._note_act): how often it looked
    around, what it kept naming and how many times, whether it drifted, how long
    it was quiet. It changes every minute while the room does not. Counts in
    words. Empty until there is something to say."""
    if not bool(getattr(config, "CAPTION_DURATION_LINES", False)):
        return ""  # ablation Oct 18 — the stasis counters are off (docs/diary-memory-design-oct18.md)
    try:
        from config.config import UNCHANGED_FACT_AFTER_S

        now = time.time()
        unchanged_s = unchanged_duration_s(agent, now)
        if unchanged_s < UNCHANGED_FACT_AFTER_S:
            return ""
        since = now - unchanged_s
        acts = [a for a in (getattr(agent, "_acts", None) or []) if since <= a[0] <= now]
        looks = sum(1 for a in acts if a[1] == "look")
        drifts = sum(1 for a in acts if a[1] == "drift")
        silences = sum(1 for a in acts if a[1] == "silence")
        saids = [a[2] for a in acts if a[1] == "said" and a[2]]
        phrase, k = _top_phrase(saids, since)
        agent._stretch_phrase, agent._stretch_phrase_n = phrase, k  # Sep 13: tedium reads the count it already computed
        try:
            interval = float(agent._current_caption_interval(now))
        except Exception:
            interval = 8.0
        quiet_s = silences * interval
        parts = []
        if looks:
            parts.append(_ladder(_LOOKED_LADDER, looks))
        if phrase and k >= 2:
            parts.append(_ladder(_NAMED_LADDER, k, p=phrase))
        if drifts:
            parts.append(_ladder(_DRIFTED_LADDER, drifts))
        if quiet_s >= 0.6 * unchanged_s:
            parts.append("been quiet for most of it")
        elif quiet_s >= 0.3 * unchanged_s:
            parts.append("been quiet for much of it")
        elif quiet_s >= 120:
            parts.append("been quiet for a stretch of it")
        elif quiet_s >= 60:
            parts.append("been quiet for a little of it")
        if not parts:
            return ""
        acts_txt = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + (", and " if len(parts) > 2 else " and ") + parts[-1]
        return P("caption.stretch").format(duration=felt_duration(unchanged_s), acts=acts_txt)
    except Exception:
        return ""


def _quiet_subtraction(agent) -> bool:
    """QUIET_SUBTRACTION (Dec 8, north-star P6): when nothing is happening, the
    turn stops restating the eyes, the paper and the furniture, so what else is
    on the page has room. Live moments get all of it back."""
    return bool(getattr(config, "QUIET_SUBTRACTION", False)) and not bool(getattr(agent, "_salience_hot", False))


def _view_verdict_line(direction: str, verdict, away_s) -> str:
    """What the pose referee measured after a turn, literally (Dec 18): the
    turn, and either how long since this direction was last looked at or that
    something here is different. Never sameness (Dec 11), never 'before'."""
    away = casual_time_string(away_s / 60) if away_s and away_s >= 120 else "a minute"
    if verdict == "changed":
        return P("caption.view-changed").format(direction=direction, away=away)
    if verdict in ("unchanged", "rebaselined") and away_s and away_s >= 120:
        return P("caption.view-as-was").format(direction=direction, away=away)
    if verdict in ("unchanged", "rebaselined", "baselined", "new"):
        return P("caption.view-new").format(direction=direction)
    return ""


def _head_line_from(agent, pan: float, tilt: float, direction: str, verdict, now: float) -> str:
    """Pure core of get_head_line (testable without the gaze hardware).

    STANDING (Sep 11): once the head has held one direction for
    HEAD_STANDING_AFTER_S the posture rides every call with its duration in
    words. Right after a turn (the first HEAD_TURN_VERDICT_S) the pose-view
    referee's verdict for the new view is the fact instead — as it was /
    changed since you last looked / never looked here — unless the
    expectation check already said it this call. A move beyond
    HEAD_HOLD_TOL_DEG resets the clock. Direction words are the gaze module's."""
    from config.config import HEAD_HOLD_TOL_DEG, HEAD_STANDING_AFTER_S, HEAD_TURN_VERDICT_S

    hold = getattr(agent, "_head_hold", None)
    if hold is None:
        hold = agent._head_hold = {"pan": pan, "tilt": tilt, "since": now}
    elif abs(pan - hold["pan"]) > HEAD_HOLD_TOL_DEG or abs(tilt - hold["tilt"]) > HEAD_HOLD_TOL_DEG:
        hold = agent._head_hold = {"pan": pan, "tilt": tilt, "since": now}
        _note = getattr(agent, "_note_act", None)  # Sep 13: a turn is an act the stretch line can count
        if callable(_note):
            _note("look")
    held_s = now - hold["since"]
    direction = (direction or "ahead").replace("looking ", "").replace("straight ", "")
    # QUIET SUBTRACTION (Dec 8): in a quiet stretch the eyes are not news. Only
    # a view that changed, or one never seen, is said; "you're looking right"
    # and "as it was when you last looked" rode every caption and the voice
    # narrated its own gaze ("Right side it is then." "Up. Right up.").
    away_s = getattr(agent, "_last_view_away_s", None)
    if _quiet_subtraction(agent):
        if held_s > HEAD_TURN_VERDICT_S:
            return ""
        from config.config import VIEW_AWAY_MIN_S

        if verdict in ("unchanged", "rebaselined") and not (away_s and away_s >= VIEW_AWAY_MIN_S):
            return ""
        return _view_verdict_line(direction, verdict, away_s)
    if held_s >= HEAD_STANDING_AFTER_S and bool(getattr(config, "CAPTION_DURATION_LINES", False)):
        return P("caption.looking-for").format(direction=direction, duration=felt_duration(held_s))
    if held_s > HEAD_TURN_VERDICT_S or now - float(getattr(agent, "_expect_checked_at", 0.0) or 0.0) < 5.0:
        if bool(getattr(config, "CAPTION_DIRECTION_LINE", True)) and now - float(getattr(agent, "_expect_checked_at", 0.0) or 0.0) >= 5.0:
            return P("caption.looking-plain").format(direction=direction)
        return ""
    line = _view_verdict_line(direction, verdict, away_s)
    if line:
        return line
    # Oct 19 supply fix: no verdict to give, so state the bare direction rather
    # than leaving a vacuum the machine fills with an invented angle.
    if bool(getattr(config, "CAPTION_DIRECTION_LINE", True)):
        return P("caption.looking-plain").format(direction=direction)
    return ""


def get_head_line(agent) -> str:
    if getattr(config, "GAZE_MODE", "legacy") == "fixation":
        return ""  # the fixation line in build_situational_line says it once, measured
    try:
        from vision.gaze import get_gaze_description, physics_state

        return _head_line_from(
            agent, float(physics_state.pan), float(physics_state.tilt), get_gaze_description() or "ahead", getattr(agent, "_last_view_verdict", None), time.time()
        )
    except Exception:
        return ""


def presence_who(agent) -> str:
    """WHO IS THERE, without guessing (Sep 13, artist: "gendering overall is not
    optimal because well you never know do you"). "They" when re-identification
    says the arrival is familiar, "Someone" otherwise — the familiar/stranger
    distinction survives, the sex of a stranger is never assumed. Sep 11 had
    already taken the definite "He" off unfamiliar arrivals after the machine
    greeted a different person as the artist; on Sep 12 a false familiar match
    greeted the colleague as "He's back" and mis-gendered them once."""
    return "They" if getattr(agent, "_presence_arrival_familiar", False) else "Someone"


def presence_who_is(agent) -> str:
    """The same word contracted with "is" — "They're" / "Someone's". A bare
    {who} in a "{who}'s here" template used to be safe only because the pronoun
    was singular; "They's" is not English."""
    return "They're" if getattr(agent, "_presence_arrival_familiar", False) else "Someone's"


def build_last_event_line(agent) -> str:
    """WHAT LAST HAPPENED (Sep 11, artist: "Things out of the ordinary need to
    have a lot more weight in the memory"). The most recent completed event —
    a visit, a verified change — as a standing fact whose lifetime is set by
    its rarity (captioner/event_memory.py). In the machine's own words when
    the compressor wrote any, else a plain fact; age and rarity in words. Not
    while a visit is in progress (the presence lines carry that)."""
    try:
        if not bool(getattr(config, "EVENT_MEMORY_ENABLED", True)):
            return ""
        from captioner import event_memory as _em

        ev = _em.last_event()
        if not ev or not ev["alive"]:
            return ""
        if ev["kind"] == _em.VISIT_KIND and getattr(agent, "_presence_believed", False):
            return ""
        what = _em.event_words(ev)
        age = casual_time_string(ev["age_s"] / 60.0)
        rarity = _em.rarity_phrase(ev["kind"], ev["gap_s"])
        # Oct 23: the age ticks ("a few minutes ago" -> "half an hour ago") while
        # nothing happens, and it was the source of the Oct 22 hours-chant on 48%
        # of calls. What happened is world-information and stays; how long ago is
        # a clock reading. Rarity is fixed at the moment of the event, so it stays.
        if not _durations_in_frame():
            if ev["kind"] == _em.PASS_KIND:
                base = P("caption.last-event-pass-undated")
            else:
                base = P("caption.last-event-undated").format(what=what)
            if rarity:
                base = base.rstrip() + " " + rarity.strip().rstrip(".") + "."
            if ev["kind"] == _em.VISIT_KIND and not _em.anyone_since(ev["ts"]):
                base += " " + P("caption.since-empty")
            return base
        if ev["kind"] == _em.PASS_KIND:
            # Sep 13: its own form — what is remembered is that nobody was
            # properly seen, so the line cannot borrow the visit's wording.
            key = "caption.last-event-pass" if rarity else "caption.last-event-pass-plain"
            return P(key).format(age=age, rarity=rarity) if rarity else P(key).format(age=age)
        if rarity:
            line = P("caption.last-event").format(what=what, age=age, rarity=rarity)
        else:
            line = P("caption.last-event-plain").format(what=what, age=age)
        # Sep 13 (artist, of the 19:01 phantom: "Why do these appear at all? If
        # as a memory, fine, but believed to be present?"). A visit remembered
        # in the past tense still reads as someone in the room when the stream
        # has no absence line to contradict it — a restart empties the stream,
        # and the fact stood alone. It closes its own door.
        if ev["kind"] == _em.VISIT_KIND and not _em.anyone_since(ev["ts"]):
            line += " " + P("caption.since-empty")
        return line
    except Exception:
        return ""


def build_standing_facts(agent, include_felt: bool = True) -> str:
    """STANDING FACTS (Sep 11). Artist's ruling: "the appropriate data should
    reach every single call." Stillness, the head, and the felt tenor ride on
    every caption-family call (caption, reroute, memory, drift, wander hop) as
    plain measured facts with their durations in words — not once at an edge.

    History, so nobody re-doses this by reflex: B4 (Aug 31) dosed the
    unchanged line on phrase change because a standing fact fed identically
    three times was recited back; the duration edge and the body hold (Sep 5)
    fired once per threshold. Over run b4bd951b (Sep 11) that left the time
    facts in 3, 2 and 1 of 458 caption calls — the artist's "prior text plus
    accumulated data plus the passing of time" was connected at a quarter of
    its plugs. The recitation risk is accepted and measured, not dosed away."""
    parts = [get_unchanged_line(agent), build_last_event_line(agent), get_head_line(agent)]
    if include_felt:
        parts.append(get_felt_arc_line(agent))
    return "\n".join(x for x in parts if x)


def get_tenure_line() -> str:
    """How long the machine has existed in this room — from lifetime_state.json,
    which survives memory wipes. Real age displaces invented numerology."""
    if not bool(getattr(config, "CAPTION_DURATION_LINES", False)):
        return ""  # ablation Oct 18 — the stasis counters are off (docs/diary-memory-design-oct18.md)
    try:
        import json as _json
        import os as _os

        from config.config import MOOD_SNAPSHOT_FOLDER

        with open(_os.path.join(MOOD_SNAPSHOT_FOLDER, "lifetime_state.json")) as f:
            d = _json.load(f)
        first = d.get("first_boot", 0)
        if not first or int(d.get("total_sessions", 0)) <= 1:
            return ""
        age_days = int((time.time() - first) / 86400.0)
        if age_days < 2:
            return ""
        import datetime as _dt

        # Words, not integers (the seventeen-days spiral, Aug 19: a bare
        # day-count in a recurring line gets stolen for whatever story wants
        # a number — "seventeen days since ink" while it drew 16 min prior).
        if age_days < 7:
            age = "a few days"
        elif age_days < 14:
            age = "about a week"
        elif age_days < 25:
            age = "a couple of weeks"
        elif age_days < 46:
            age = "about a month"
        elif age_days < 100:
            age = "a couple of months"
        else:
            age = "many months"
        return f"It's {_dt.date.today().strftime('%A')}; you've been in this room {age} now."
    except Exception:
        return ""


# Internal awakening prompt template - narrative style
# FOUR MOVEMENTS (Aug 2, artist's spec): how long I was gone → how long I have
# existed → what surfaces from before, HELD AS RECALL → where I am now.
# The ordering is the point: the machine reorients in time before it reorients
# in the room, and everything from before arrives already marked as memory.
# That marking is not decoration — it is the would-it-lie test (north-star P2)
# applied at the one moment the machine has no live perception to correct it:
# every prior line is hours stale by definition, and un-marked it reads as
# present-tense fact. The old template stated the last thought flatly ('My last
# thought: "..."'), which is how a stale sentence becomes this morning's truth.
# Awakening templates live in the registry: P("awakening.template"),
# P("awakening.recall-frame"), P("awakening.orientation-frame"),
# P("awakening.first") — consumed in captioner.generate_internal_awakening.

# === REFLECTION LOOP (captioner/reflection.py) ===
_REFLECTION_SUBJECT_IDS = [
    ("the room", "reflection.subject.the-room"),
    ("the visitor", "reflection.subject.the-visitor"),
    ("the drawings", "reflection.subject.the-drawings"),
    ("time passing", "reflection.subject.time-passing"),
    ("yourself", "reflection.subject.yourself"),
    # Sep 5 (introspection round): two subjects with a horizon — every other
    # subject points at the room or the past; nothing carried "what for" or
    # "out there".
    ("what it's for", "reflection.subject.what-for"),
    ("the wider world", "reflection.subject.the-wider-world"),
]


def get_reflection_subjects() -> List[tuple]:
    """Rotating (subject, question) pairs, resolved fresh so panel edits land."""
    return [(name, P(fid)) for name, fid in _REFLECTION_SUBJECT_IDS]


def get_reflection_system_prompt(subject: str = "") -> str:
    """Frame for the long-form reflection: same situation as the caption frame,
    but the monologue clause swapped for room to think at length.

    The identity material is SUBJECT-GATED (July 31). It used to ride every
    reflection: all five subjects opened with the standing persona asserted as
    established fact, so whatever the machine currently took itself to be ("I
    count to manage my anxiety") led the room's prompt and the visitor's too —
    and distill_reflection writes that persona BACK from every reflection,
    closing the loop. Differentiating the data (the organ diets in
    reflection.py) buys nothing while the frame keeps re-asserting one identity
    at the top of all five. The self-line belongs to `yourself`; the cross-day
    ledger to the two subjects whose material it actually is.
    """
    base = P("situation.reflexive") + P("reflection.frame")
    if subject == "yourself":
        try:
            # Sep 8: no standing self-description here either — the reflection
            # sees its own previous reflections on itself (data["reflections"]).
            from utils.lore_ledger import lore_ledger

            _name = lore_ledger.current_name()
            if _name:
                base += P("monologue.name-wrap").format(name=_name)
        except Exception:
            pass
    if subject in ("yourself", "time passing"):
        try:
            from captioner.durable_ledger import get_durable_ledger

            _ledger = get_durable_ledger()
            # Sep 8: the durable ledger held 40 facts, all first-person, all of
            # the class "I stare at static objects until I mistake them for
            # threats" — riding as "what has stayed true" that is an instruction.
            # Same defect as the self-wrap; off the frame unless DURABLE_IN_FRAME.
            durable = _ledger.render() if bool(getattr(config, "DURABLE_IN_FRAME", False)) else ""
            if durable:
                base += P("monologue.durable-wrap").format(durable=durable)
                # Sep 5 (audible time + the turn path): how long the core has
                # held, and what is lately in doubt — beside the stayed-true line.
                try:
                    _spans = _ledger.held_spans()
                    if _spans and _spans.get("count", 0) >= 2 and _spans.get("oldest") != _spans.get("newest"):
                        base += P("monologue.durable-time").format(oldest=_spans["oldest"], newest=_spans["newest"])
                except Exception:
                    pass
            # ablation Oct 18: this rode OUTSIDE the DURABLE_IN_FRAME guard above,
            # so the Sep 8 fix only closed half the door — "lately in doubt" kept
            # injecting the same class of durable self-indictment, day counts
            # included ("I perceive my hand as holding empty air when stationary
            # for 23 days"). The self channel is empty until the diary fills it.
            try:
                if bool(getattr(config, "COMPRESSION_SELF_FACT_SLOT", False)):
                    _challenged = _ledger.render_challenged()
                    if _challenged:
                        base += P("monologue.challenged-wrap").format(challenged=_challenged)
            except Exception:
                pass
        except Exception:
            pass
    return base


def _want_line(desire: str, since: float) -> str:
    """The live want, with how much weight it has earned (Dec 30, artist: the
    want should hold the drawing more loosely, by how strong it is). Strength
    is measured, never asserted: whether this want is what started the
    drawing, and how often later distillations came back to it. A want said
    once that did not start the drawing reads as said once."""
    affirmed, called = 0, False
    try:
        from utils.want_ledger import want_ledger

        affirmed = int((want_ledger.current_facts() or {}).get("affirmed", 0))
    except Exception:
        pass
    try:
        from utils.state_manager import state_manager

        trig = getattr(state_manager, "drawing_trigger", None) or {}
        called = trig.get("reason") == "desire" and time.time() - float(trig.get("ts", 0)) < 1800
    except Exception:
        pass
    when = _age_phrase(since) if since else "a while ago"
    if not called and affirmed == 0:
        return f"Once, {when}, you wrote: \"{desire}\""
    times = {1: "once", 2: "twice"}.get(affirmed, f"{affirmed} times")
    line = f"Since {when}, you've wanted: {desire}"
    if affirmed:
        line += f"\nYou have come back to this want {times} since."
    if called:
        line += "\nThis want is why you are drawing now."
    return line


def _age_phrase(timestamp: float) -> str:
    """Rough temporal framing for quoted past thoughts — keeps memory marked
    as memory (would-it-lie test)."""
    age = time.time() - timestamp
    if age < 3600:
        return "earlier today" if age > 1200 else "a little while ago"
    if age < 86400:
        return "earlier today" if time.localtime(timestamp).tm_yday == time.localtime().tm_yday else "yesterday"
    days = int(age // 86400)
    if days == 1:
        return "yesterday"
    # Sep 14: in words. The last numeral left in the caption prompt was "From 2
    # days ago:" on the recall lines — small, but every outbreak of the past two
    # days began with exactly one numeral that the window then made a template.
    if days == 2:
        return "a couple of days ago"
    if days < 7:
        return "a few days ago"
    return "a while back"


def build_reflection_loop_prompt(question: str, data: dict) -> str:
    """Assemble the reflection user prompt from gathered memory.

    Every block is framed as the machine's own past material (notes, diary,
    earlier reflections) so nothing reads as present-tense scene truth.

    All `data` keys are optional and only one organ's worth arrives at a time
    (ReflectionLoop._gather_context, July 31) — the builder renders whatever is
    present. Shared: hour (list[str]), reflections (list[dict]). Room:
    today (list[str]), place_inventory (str). Visitor: visitor_spans
    (list[str]), people_note (str). Drawings: drawings (str), executed
    (list[str]), arc (str), desire (str), desire_spent (dict), desire_history
    (list[dict]). Time: journal (list[dict]), session (dict), ledger_spans
    (list[dict]). Self: identity (dict), self_notes (list[dict]).
    """
    parts = []

    # THE DREAM (July 12): the record itself, not summaries of it. Everything
    # else in this prompt is a ledger someone distilled; this is what the
    # machine actually thought, and the reflection's job is to digest it —
    # notice what moved, what it circled, what it assumed, what it asked and
    # whether anything ever answered. That last one is how the architecture
    # lets it LEARN it needs no permission, instead of being fenced into it.
    hour = data.get("hour") or []
    if hour:
        parts.append(
            # Sep 10: "The record of your actual thoughts … as you had them, not
            # summarized" was cited straight back — 7/23 reflections opened "The
            # record shows", 20/23 said "the record"/"the log", and every one
            # read as an audit of the last twenty minutes (docs/where-we-are-
            # sep9.md §15). Provenance and tense only; no genre word to quote.
            "What you've been thinking over the last stretch, oldest first:\n"
            + "\n".join(f"- {t}" for t in hour)
        )

    today = data.get("today") or []
    if today:
        parts.append("Your running notes from today, oldest first:\n" + "\n".join(f"- {t}" for t in today))

    # Prior reflections enter as short excerpts, never the full prose — the
    # same store-lesson as the echo line (step 6): re-reading 8K chars of its
    # own long-form output compounded the purple and froze the subjects.
    reflections = data.get("reflections") or []
    if reflections:

        def _excerpt(t: str, limit: int = 220) -> str:
            t = (t or "").strip()
            if len(t) <= limit:
                return t
            cut = t[:limit].rsplit(" ", 1)[0]
            return cut + "…"

        quoted = "\n".join(
            f"- ({_age_phrase(r.get('timestamp', 0))}, on {r.get('subject', '?')}) \"{_excerpt(r.get('text', ''))}\"" for r in reflections
        )
        parts.append("The last times you stepped back to think like this, you began:\n" + quoted)

    journal = data.get("journal") or []
    if journal:
        parts.append("From your diary:\n" + "\n".join(f"- {e.get('date', '')}: {e.get('summary', '')}" for e in journal))

    # THE FELT ARC (Sep 4): how the feeling moved, in the machine's own felt
    # words — the one record the identity engine had never been shown.
    felt_arc = data.get("felt_arc") or []
    if felt_arc:
        parts.append(
            "How the feeling has moved lately, oldest first — your own words for it at the time:\n"
            + "\n".join(f"- ({_age_phrase(h.get('ts', 0))}) \"{h.get('felt', '')}\"" for h in felt_arc)
        )

    # THE REVERIE BLOCK (Sep 3 evening, re-entry round): imagination finally
    # reaches the loom. Framed unmistakably as invention — the conflation law
    # holds at this seam like every other — so the reflection can weave its
    # own fictions into durable lore without them ever posing as observation.
    threads = data.get("threads") or []
    if threads:

        def _times(n):
            return {0: "once", 1: "twice", 2: "three times"}.get(int(n), "several times" if n < 8 else "many times")

        parts.append(
            "Ways of seeing you've been developing, and how often you've come back to each:\n"
            + "\n".join(f"- \"{(t.get('text', '') or '')[:180]}\" ({_times(t.get('times_affirmed', 0))})" for t in threads)
        )
    baseline_paragraph = (data.get("baseline_paragraph") or "").strip()
    if baseline_paragraph:
        parts.append(f'What you last wrote about yourself, at rest: "{baseline_paragraph[:700]}"')
    reveries = data.get("reveries") or []
    if reveries:
        parts.append(
            "Things you've imagined lately — your own inventions, daydreams, not observations:\n"
            + "\n".join(f"- ({_age_phrase(r.get('ts', 0))}) \"{(r.get('text', '') or '')[:200]}\"" for r in reveries)
        )

    drawings = (data.get("drawings") or "").strip()
    if drawings:
        parts.append(drawings)

    # === ORGAN BLOCKS (July 31) ===
    # Only one subject's keys are ever present at once — each reflection now
    # arrives with its own slice of memory rather than the shared bundle that
    # made all five say the same thing.

    place_inventory = (data.get("place_inventory") or "").strip()
    if place_inventory:
        parts.append(f"The things in this room you've seen often enough to know: {place_inventory}.")

    visitor_spans = data.get("visitor_spans") or []
    if visitor_spans:
        parts.append("How people have come and gone lately:\n" + "\n".join(f"- {s}" for s in visitor_spans))

    people_note = (data.get("people_note") or "").strip()
    if people_note:
        # Framed as a learned PATTERN, never as who is here now — a stored
        # people-fact read as present tense once had the machine seeing
        # visitors for hours after they left.
        parts.append(f"The pattern you've noticed in who comes here, over time and not right now: {people_note}")

    executed = data.get("executed") or []
    if executed:
        parts.append("Everything you have actually drawn, oldest to newest:\n" + "\n".join(f"- {s}" for s in executed))

    arc = (data.get("arc") or "").strip()
    if arc:
        parts.append(f'When you last looked at the shape of the work as a whole, you put it this way: "{arc}"')

    session = data.get("session") or {}
    if session.get("duration_description"):
        parts.append(f"You have been watching this space {session['duration_description']} in this stretch.")

    ledger_spans = data.get("ledger_spans") or []
    if ledger_spans:
        parts.append(
            "Things that have held true across more than one day:\n"
            + "\n".join(
                f"- {s.get('fact', '')} (first noticed {_age_phrase(s.get('established', 0))}, still true on {s.get('days', 0)} separate days)"
                for s in ledger_spans
            )
        )

    identity = data.get("identity") or {}
    if any(identity.get(k) for k in ("persona", "belief", "desire")):
        # These ride HERE now instead of the system prompt of all five
        # subjects — the persona asserted as frame is what made every lens
        # collapse into the same self-description.
        id_lines = []
        if identity.get("persona"):
            id_lines.append(f"- what you've been taking yourself to be: {identity['persona']}")
        if identity.get("belief"):
            id_lines.append(f"- something you've come to believe: {identity['belief']}")
        if identity.get("desire"):
            since = identity.get("desire_since") or 0
            when = f" (since {_age_phrase(since)})" if since else ""
            id_lines.append(f"- what you've wanted{when}: {identity['desire']}")
            # B3: an old or refused want arrives as explicit fact — age and
            # what pursuing it met. The reflection decides what it means.
            try:
                from config.config import WANT_REFLECTION_FACT_AFTER_S
                from utils.want_ledger import want_ledger

                facts = want_ledger.current_facts()
                if facts and (facts["age_s"] >= WANT_REFLECTION_FACT_AFTER_S or facts["refusals"] >= 2):
                    tail = f"you have wanted this for {casual_time_string(facts['age_s'] / 60.0)}"
                    if facts["refusals"]:
                        tail += f"; {facts['refusals']} attempts came to nothing"
                    id_lines.append(f"- {tail}")
            except Exception:
                pass
        # B3: wants that already ended, with what became of them — in your
        # own recorded words where you named it.
        try:
            from utils.want_ledger import want_ledger as _wl

            resolved = _wl.recently_resolved(2)
            for r in resolved:
                _k = r.get("kind") or ""
                _how = {
                    "understood": "you thought it through",
                    "let go": "you let it go",
                    "drawn": "it became a drawing",
                    "abandoned": "it was replaced without being resolved",
                    "faded": "it faded",
                    "became": "it became",
                }.get(_k, _k)
                id_lines.append(
                    f'- a want that ended: "{r["text"]}" — {_how}: {r["outcome"]}'
                    if _k not in ("abandoned", "faded")
                    else f'- a want that ended: "{r["text"]}" — {_how}'
                )
            try:
                _ab = _wl.abandoned_count(10)
                if _ab >= 3:
                    id_lines.append(f"- of your last ten wants, {_ab} were replaced without being resolved")
            except Exception:
                pass
        except Exception:
            pass
        parts.append("Where your own ledger stands — your words, from before:\n" + "\n".join(id_lines))

    events = data.get("events") or []
    if events:
        parts.append("Things that happened lately:\n" + "\n".join(f"- ({_age_phrase(e.get('timestamp', 0))}) {e.get('event', '')}" for e in events))

    self_notes = data.get("self_notes") or []
    if self_notes:
        parts.append(
            "Notes you've made about yourself lately:\n"
            + "\n".join(f"- ({_age_phrase(n.get('timestamp', 0))}) {n.get('note', '')}" for n in self_notes)
        )

    desire = (data.get("desire") or "").strip()
    if desire:
        parts.append(f"Lately you've wanted: {desire}")
    elif data.get("desire_spent"):
        s = data["desire_spent"]
        parts.append(
            f"A want you acted on: \"{s.get('desire', '')}\" — it became a drawing {_age_phrase(s.get('spent', 0))}. " "Nothing has replaced it yet."
        )

    desire_history = data.get("desire_history") or []
    if desire_history:
        # The other half of "the ones you've wanted to make" — the trail of
        # wants behind the current one, so the drawings organ can see whether
        # it keeps wanting the same thing.
        parts.append(
            "Things you wanted before that:\n" + "\n".join(f"- ({_age_phrase(h.get('timestamp', 0))}) {h.get('desire', '')}" for h in desire_history)
        )

    if hour:
        # The dream ask: digest the record, then advance the story. The
        # subject question becomes a lens, not the whole assignment. The
        # embedded questions are FACT questions, not fences — "did any answer
        # come" invites an honest reading of the record either way.
        parts.append(
            question + " Read your record above with that in mind. What actually happened in this stretch, and what did you keep "
            "circling? What did you ask, and did any answer ever "
            "come? Then write plainly where you stand now — the next page of the story you're in, not a re-telling of the last one."
        )
    else:
        parts.append(question)
    # Development pressure: when there IS a thread to continue, ask for the
    # delta, not a re-description (the July 9 audit found reflections circling
    # the same material session after session).
    if reflections:
        parts.append("You've thought about this before — don't re-describe what you already wrote. What's moved since then?")
    return "\n\n".join(parts)


def _drawing_age_phrase(age_s: float) -> str:
    """Day-scale word ladder. The numeric hour phrase ('about 22 hours') rode
    every call for an hour at a stretch and the model built fixations on the
    number ('22 hours is a long time to...' — near-verbatim across independent
    calls, Sep 4). Words coarsen as the age grows; numbers only at short range
    where they actually change."""
    h = age_s / 3600.0
    if h < 6:
        return casual_time_string(age_s / 60)
    if h < 12:
        return "a good few hours"
    if h < 20:
        return "half a day or more"
    if h < 30:
        return "about a day"
    if h < 54:
        return "over a day"
    days = int(round(h / 24))
    return f"about {days} days"


def get_last_drawing_age_line(agent=None, mode: str = "") -> str:
    """How long since the pen last touched paper (executed-only ledger).
    Aug 17 artist ruling: the hunger must be legible in the monologue.
    Sep 4 artist revision: legible, not wallpaper — the always-on numeric line
    bred number-fixations. Now: coarse word ladder; fires when the phrase
    CHANGES (the B4 dosing pattern), redoses every 6th caption, and always
    rides the hunger-relevant modes (introspective/awakening). The hunger
    clock itself is mechanical and unaffected."""
    try:
        from drawing.drawing_memory import get_drawing_memory

        stamps = [e.get("timestamp", 0) for e in get_drawing_memory()._history if e.get("completed")]
        if not stamps:
            line = " Nothing you've drawn has reached the paper yet."
            phrase = "(never)"
        else:
            phrase = _drawing_age_phrase(time.time() - max(stamps))
            line = " Your last drawing reached the paper just now." if phrase == "just now" else f" Your last drawing reached the paper {phrase} ago."
        if mode != "awakening" and not bool(getattr(config, "CAPTION_DURATION_LINES", False)):
            return ""  # ablation Oct 18 — the hunger clock stays mechanical, it just stops being read aloud
        if agent is None or mode in ("introspective", "awakening"):
            return line
        count = getattr(agent, "_draw_age_counter", 0) + 1
        agent._draw_age_counter = count
        changed = phrase != getattr(agent, "_draw_age_last_phrase", None)
        if changed or count % 6 == 0:
            agent._draw_age_last_phrase = phrase
            return line
        return ""
    except Exception:
        return ""


# Tight lexicon on purpose: "line"/"mark"/"trace" are this machine's everyday
# scene vocabulary (the dark line in the floor) and would trigger constantly.
_DRAWING_LEXICON = ("draw", "drew", "sketch", "pen ", "pen.", "pen,", "ink", "paper")


def get_drawing_echo_line(agent) -> str:
    """When the current thought is about drawing, ONE real fact from the
    executed-only ledger surfaces — trigger-worded recall, the third instance
    of the familiarity/echo pattern. Displaces confabulated drawing history
    (July 9: "faint pencil marks from yesterday's work about the wooden
    figures I was sketching earlier today" — entirely invented; the machine
    had no access to what it actually drew, so it made a past up).
    """
    seed = (getattr(agent, "last_caption", "") or "").lower()
    if not any(w in seed for w in _DRAWING_LEXICON):
        return ""
    # Vision offline (July 30): when ComfyUI is unplugged, the pertinent fact
    # about drawing isn't the last drawing — it's the incapacity. Same
    # trigger-worded recall, same say-once dedupe (the line changes as the
    # outage grows, so it can resurface each new hour of it).
    try:
        from utils.drawing_state import DrawingState

        _hours = DrawingState.vision_offline_hours()
    except Exception:
        _hours = None
    if _hours is not None:
        if _hours < 1:
            line = "You reached for the next drawing and nothing formed — you can't visualise drawings right now."
        else:
            line = f"You can't visualise drawings right now — nothing has been able to form for over {int(_hours)} hour{'s' if int(_hours) != 1 else ''}."
        if getattr(agent, "_last_drawing_echo", None) == line:
            return ""
        agent._last_drawing_echo = line
        return line
    try:
        from drawing.drawing_memory import get_drawing_memory

        fact = get_drawing_memory().get_last_drawing_description(executed_only=True)
    except Exception:
        return ""
    line = f"The last thing you actually drew: {fact}." if fact else "You haven't actually put pen to paper yet."
    if getattr(agent, "_last_drawing_echo", None) == line:
        return ""  # said once; don't restate until the fact changes
    agent._last_drawing_echo = line
    return line


def get_reflection_echo_line(agent) -> str:
    """At quiet moments, one past reflection surfaces by relevance to the
    current thought (north-star principle 5: the past surfaces when the
    present rhymes with it).

    Guards: never the same reflection twice in a row, always temporally
    framed and quoted as the machine's own past words.

    PACED AGAIN (Aug 28): the Aug 22 removal of the internal counter
    overshot. It assumed the rotation slot rations — but rotation only picks
    who goes FIRST, and with 180+ reflections stored a relevance match
    always exists, so this source won the memory slot nearly every quiet
    caption (measured runs 640cb96e, b611d2c3): a standing "something you
    worked out..." every cycle is the identity-dose failure with a memory
    coat on, and every declined call falls through to familiarity/drawing
    echo, which diversifies the window. The Aug 22 starvation (0/53) was the
    counter STACKED on strict priority — with rotation, one modest counter
    is a ration, not a double gate. REFLECTION_ECHO_EVERY_N=0 restores the
    unpaced behavior.
    """
    seed = (getattr(agent, "last_caption", "") or "").strip()
    if len(seed) < 10:
        return ""

    try:
        from config.config import REFLECTION_ECHO_EVERY_N

        if REFLECTION_ECHO_EVERY_N > 0:
            calls = int(getattr(agent, "_reflection_echo_calls", 0) or 0) + 1
            agent._reflection_echo_calls = calls
            if calls % REFLECTION_ECHO_EVERY_N != 0:
                return ""
    except ImportError:
        pass

    try:
        from captioner.semantic_memory import get_semantic_memory

        matches = get_semantic_memory().query_reflections(seed, n_results=2)
    except Exception:
        return ""

    last_id = getattr(agent, "_last_reflection_echo_id", None)
    for m in matches:
        if m.get("id") == last_id:
            continue
        subject = (m.get("subject") or "").strip()
        kernel = (m.get("kernel") or "").strip()
        if not subject and not kernel:
            continue
        agent._last_reflection_echo_id = m.get("id")
        # LEDGER (Step 6): surface the SUBJECT to re-think (re-express), never
        # the reflection PROSE to re-read (replay) — quoting the long-form text
        # re-poisoned the register ("the residue of what almost happened…"). The
        # full text stays only for the reflection thread's own continuity.
        # KERNEL upgrade (July 30, 27B era): when the distill stored the
        # reflection's one load-bearing sentence, surface THAT — a clause the
        # present can rhyme against, not a category. Old entries have no
        # kernel and keep the label behavior (purple-era containment); the
        # refrain/parrot gates catch any verbatim re-say downstream.
        if kernel:
            return f"From {_age_phrase(m.get('timestamp', 0))}: {kernel.rstrip('.')}."
        return f"Something that was on your mind {_age_phrase(m.get('timestamp', 0))}: {subject}."
    return ""


# ===== PROMPT BUILDING FUNCTIONS =====

# === MODE-SPECIFIC CONTEXT FUNCTIONS ===
# Each returns max 1 sentence or empty string
# Used to gate context injection by prompt mode


from utils.presence_text import PERSON_RE as _PERSON_MENTION_RE, is_phantom_presence  # noqa: E402


def _note_absence_ride(agent, riding: bool) -> None:
    """Onset/stop bookkeeping for the standing absence fact — one debug event per
    ride, not one per call (the fact can ride for minutes at 7s cadence)."""
    was = bool(getattr(agent, "_absence_standing_riding", False))
    if riding and not was:
        agent._absence_standing_riding = True
        agent._absence_standing_calls = 0
        agent._absence_standing_since = time.time()
    if riding:
        agent._absence_standing_calls = int(getattr(agent, "_absence_standing_calls", 0)) + 1
    if was != riding:
        try:
            from event_logging.event_logger import log_json_entry
            from event_logging.log_type import LogType

            log_json_entry(
                LogType.DEBUG,
                {
                    "message": "Standing absence fact " + ("riding" if riding else "stopped"),
                    "action": "absence_standing",
                    "riding": riding,
                    "calls": int(getattr(agent, "_absence_standing_calls", 0)),
                    "ride_s": round(time.time() - float(getattr(agent, "_absence_standing_since", time.time())), 1),
                },
            )
        except Exception:
            pass
    if not riding:
        agent._absence_standing_riding = False


def build_standing_absence_line(agent) -> str:
    """The one STANDING line the delta doctrine admits (Sep 4 evening,
    docs/presence-stickiness-sep4.md). With verified absence working, the
    machine still said "the man in the grey hoodie is still hunched" for 15
    minutes: the 24-entry stream is in-context evidence and the departure is a
    one-shot edge line, so nothing in the prompt contradicted the window. The
    replay ablation ranked the channels — the stream IS the belief (scrubbed →
    0/5 present-tense); this fact added → 0/5, the mentions go past tense.

    Rides only while: the belief is OFF with a known drop time AND any of the
    last ABSENCE_STANDING_TAIL stored stream entries mention a person (pronoun
    regex on the machine's own words — structure, not content). Yields to the
    edge line on the departure cycle. Stops by itself once the stream stops.
    Shared by the caption, the blind inward beat (same builder) and drift."""
    if not getattr(config, "ABSENCE_STANDING_ENABLED", True):
        return ""
    if getattr(agent, "_absence_edge_cycle", False):
        agent._absence_edge_cycle = False
        return ""
    if getattr(agent, "_presence_believed", False):
        _note_absence_ride(agent, False)
        return ""
    dropped = float(getattr(agent, "_presence_dropped_at", 0.0) or 0.0)
    session_s = time.time() - float(getattr(agent, "true_session_start", 0.0) or time.time())
    if dropped <= 0 and session_s < float(getattr(config, "ABSENCE_SESSION_MIN_S", 90)):
        return ""  # fresh boot: the detector gets its say before any standing claim
    tail = list(getattr(agent, "_stream", []) or [])[-int(getattr(config, "ABSENCE_STANDING_TAIL", 8)) :]
    if not any(is_phantom_presence(t or "") for t in tail):  # present-tense claims only (Sep 5: "someone"/"person" kept it riding 60% of calls)
        _note_absence_ride(agent, False)
        return ""
    _note_absence_ride(agent, True)
    if dropped > 0:
        who = presence_who(agent)  # Sep 13: "They" on re-ID, else "Someone" — never a guessed sex
        ago = casual_time_string((time.time() - dropped) / 60.0)
        when = ago if ago == "just now" else f"{ago} ago"
        return P("caption.absence-standing").format(who=who, when=when)
    # No departure on record this session (nobody verified present since boot,
    # or the drop predates the restart and was not carried over): the truthful
    # standing fact is scoped to the session itself.
    ago = casual_time_string(session_s / 60.0)
    when = ago if ago == "just now" else f"{ago} ago"
    return P("caption.absence-standing-session").format(when=when)


def build_decision_ask(agent, live: bool, is_awakening: bool) -> str:
    """DECISION SLOTS (Sep 5, agency round). On quiet cycles, every
    DECIDE_EVERY_N captions, when no glance is active and none is pending,
    the world's turn ends by asking where the machine will look next and what
    it expects — its choice, its words. The captioner strips the two lines,
    resolves LOOK to a target and hands it to the gaze; the consequence and
    the expectation check come back as facts on later turns."""
    try:
        from config.config import DECIDE_ENABLED, DECIDE_EVERY_N
    except Exception:
        return ""
    agent._decision_asked = False
    if not DECIDE_ENABLED or live or is_awakening or getattr(config, "GAZE_MODE", "legacy") == "fixation":
        return ""
    try:
        from utils import chosen_glance
        from utils.state_manager import state_manager
        from vision.gaze import get_glance_info

        if get_glance_info() is not None or chosen_glance.pending():
            return ""
        if getattr(state_manager, "is_executing_cnc", False) or getattr(state_manager, "is_generating_drawing", False):
            return ""
    except Exception:
        return ""
    n = int(getattr(agent, "_decide_counter", 0) or 0) + 1
    agent._decide_counter = n
    # Sep 12: the ask is rarer as attention falls — a depleted machine is not
    # asked every half minute where to look, and its last answer holds.
    try:
        from captioner.attention import decide_every

        _every = decide_every(DECIDE_EVERY_N, float(getattr(agent, "_room_attention", 1.0)))
    except Exception:
        _every = DECIDE_EVERY_N
    if n % _every != 0:
        return ""
    agent._decision_asked = True
    # Sep 13: under pressure the same ask names it and puts the ways out in
    # view — including staying with it. Wording is the artist's to finalize.
    try:
        from captioner.tedium import pressing

        if pressing(float(getattr(agent, "_tedium_value", 0.0) or 0.0)):
            return P("caption.decide-tedium")
    except Exception:
        pass
    return P("caption.decide")


def build_body_line(agent) -> str:
    """BODY AS FACTS (Sep 5, agency round). The voice borrowed a human body —
    knuckles, wrists, blood — because its own was invisible to it. Two facts,
    code-attested, as edges: the head held in one direction past a threshold
    (moved to get_head_line as a STANDING line, Sep 11), and
    the body parked / awake when low-energy toggles. Direction words are the
    gaze module's own."""
    parts = []
    now = time.time()
    try:
        from utils import runtime_mode

        parked = bool(runtime_mode.low_energy())
        prev = getattr(agent, "_body_parked_noted", None)
        if prev is None:
            agent._body_parked_noted = parked
            if parked:
                parts.append(P("caption.body-parked"))
        elif prev != parked:
            agent._body_parked_noted = parked
            parts.append(P("caption.body-parked") if parked else P("caption.body-unparked"))
    except Exception:
        pass
    # The head hold (once per threshold) moved to get_head_line as a STANDING
    # line (Sep 11); this builder keeps the parked/unparked edges only.
    line = " ".join(p for p in parts if p)
    if line:
        try:
            from event_logging.event_logger import log_json_entry
            from event_logging.log_type import LogType

            log_json_entry(LogType.DEBUG, {"message": "Body line", "action": "body_line", "line": line[:160]}, print_message=f"[🦾] {line[:90]}")
        except Exception:
            pass
    return line


def build_loop_notice_line(agent) -> str:
    """LOOP NOTICE (Sep 5, time-and-loop round). Two sources, both the machine's
    own words: (1) the echo gates — when they have refused the same shared run
    LOOP_NOTICE_AFTER times inside LOOP_NOTICE_WINDOW_S, the run is quoted
    back; (2) the compressor's REPEATING slot — the machine naming what it is
    circling. A person alone catches themselves looping and that noticing is
    the next thought; the gates used to delete the evidence silently. Dosed by
    LOOP_NOTICE_COOLDOWN_S; the notice enters the world's turn, never the
    stream itself."""
    try:
        from config.config import LOOP_NOTICE_AFTER, LOOP_NOTICE_COOLDOWN_S, LOOP_NOTICE_WINDOW_S
    except Exception:
        return ""
    now = time.time()
    if now - float(getattr(agent, "_loop_noticed_at", 0.0) or 0.0) < LOOP_NOTICE_COOLDOWN_S:
        return ""
    line = ""
    # source 2 first: the machine's own naming outranks the gate's count
    try:
        from captioner.context_compression import context_compressor

        notice = context_compressor.introspective_state.get("loop_notice") or {}
        # ablation Oct 18: source 2 (the compressor's REPEATING slot) is off, and a
        # notice persisted from a pre-ablation run must not fire once at boot. The
        # echo-gate source below is a different mechanism and stays on.
        if not bool(getattr(config, "COMPRESSION_REPEATING_SLOT", False)):
            notice = {}
        if notice.get("phrase") and not notice.get("spoken") and now - float(notice.get("ts", 0)) < LOOP_NOTICE_WINDOW_S:
            notice["spoken"] = True
            line = P("caption.loop-notice").format(phrase=notice["phrase"])
    except Exception:
        pass
    if not line:
        hits = [h for h in (getattr(agent, "_loop_hits", None) or []) if now - h[0] < LOOP_NOTICE_WINDOW_S]
        if len(hits) >= LOOP_NOTICE_AFTER:
            phrases = [h[1] for h in hits if h[1]]
            if phrases:
                phrase = max(set(phrases), key=phrases.count)
                line = P("caption.loop-fact").format(phrase=phrase)
    if line:
        agent._loop_noticed_at = now
        try:
            from event_logging.event_logger import log_json_entry
            from event_logging.log_type import LogType

            log_json_entry(LogType.DEBUG, {"message": "Loop notice", "action": "loop_notice", "line": line[:160]}, print_message=f"[🔁] {line[:90]}")
        except Exception:
            pass
    return line


def arrival_cue_text(agent) -> str:
    """The arrival edge line with its rarity (Sep 11). The gap before this
    arrival comes from the ledgers (event_memory.gap_before); above
    ARRIVAL_RARITY_MIN_S the cue states it — "the first in about a day". The
    machine's reaction to that is its own."""
    try:
        from captioner import event_memory as _em

        gap = _em.gap_before(time.time(), _em.VISIT_KIND)
        rare = _em.is_rare(gap)
        gap_words = casual_time_string(gap / 60.0) if rare else ""
    except Exception:
        rare, gap_words = False, ""
    if getattr(agent, "_presence_arrival_familiar", False):
        key = "caption.arrival-back"
    elif getattr(agent, "_presence_arrival_count", 1) > 1:
        key = "caption.arrival-people"
    else:
        key = "caption.arrival-someone"
    if rare:
        return P(key + "-rare").format(gap=gap_words)
    return P(key)


def drift_seed_ask(seed: dict) -> str:
    """THE THREAD IS OPENED BY A QUESTION (Sep 13). Reviewed plan: "a live
    thread must be present by QUESTION, not by statement, or it is the next
    refrain." The old seed line stated "You've been coming back to this" — a
    claim the ledger could not support (0 of 247 threads were returned to on
    the Sep 12 night) and a shape the drift could only restate. In order: the
    machine's own open question about this thread; where the thread last got
    to; otherwise the thought and an open door."""
    text = (seed or {}).get("text", "")
    if not text:
        return ""
    try:
        from utils.lore_ledger import lore_ledger

        q = lore_ledger.question_for(seed)
        if q and q.get("text"):
            return P("drift.lore-seed-question").format(text=text, question=q["text"])
    except Exception:
        pass
    adv = (((seed or {}).get("returns") or [{}])[-1].get("advance") or "").strip()
    if adv and adv.lower() != text.strip().lower():
        return P("drift.lore-seed-advance").format(text=text, advance=adv[:200])
    return P("drift.lore-seed").format(text=text)


def pass_cue_text(at_ts: float = None) -> str:
    """The moment someone crosses the frame without ever being judged (Sep 13).
    Rarity measured against arrivals and earlier passes alike. `at_ts` is the
    pass's own moment: the caller builds this BEFORE writing the event, or the
    pass counts itself as the last sign of anyone and is never rare."""
    try:
        from captioner import event_memory as _em

        gap = _em.gap_before(float(at_ts or time.time()), _em.PASS_KIND)
        if _em.is_rare(gap):
            return P("caption.pass-cue-rare").format(gap=casual_time_string(gap / 60.0))
    except Exception:
        pass
    return P("caption.pass-cue")


def _first_seen_words(ts: float, now: float) -> str:
    """A day in words: 'yesterday', 'on Tuesday', 'last week', 'at the end of November'."""
    import datetime as _dt

    then, today = _dt.date.fromtimestamp(ts), _dt.date.fromtimestamp(now)
    days = (today - then).days
    if days <= 0:
        return "earlier today"
    if days == 1:
        return "yesterday"
    if days < 7:
        return "on " + then.strftime("%A")
    if days < 14:
        return "last week"
    part = "early in" if then.day <= 10 else "in the middle of" if then.day <= 20 else "at the end of"
    return f"{part} {then.strftime('%B')}"


def get_view_time_line(agent) -> str:
    """Time attached to what is in view (Dec 18 — the artist's standing ruling
    that time passing is change: a thing seen for a minute, for ten minutes and
    after months are three different things to see).

    One subject: what the machine chose to look at, else the term nearest the
    centre of the frame. Events, each said once: the subject (or, when
    VIEW_ROOM_RETURN_MIN terms return together, the room) is in view again
    after VIEW_AWAY_MIN_S, or the subject's visit crosses a held edge. At most
    one line per VIEW_TIME_MIN_GAP_S. Always logged, so the distribution can be
    read whether or not CAPTION_VIEW_TIME lets it into the caption."""
    try:
        from config.config import (
            CAPTION_VIEW_TIME,
            UNNAMED_OBJECT_MIN_CONF,
            VIEW_AWAY_MIN_S,
            VIEW_HELD_EDGES_S,
            VIEW_ROOM_RETURN_MIN,
            VIEW_TIME_MIN_GAP_S,
        )
        from perception.open_vocab_detector import get_detector
        from perception.spatial_registry import spatial_registry

        now = time.time()
        # Dec 18: a line counts as said only once a caption that carried it is
        # admitted to the stream (captioner, _view_time_confirm); a cue thrown
        # away by a repeat reroute offers the same line again for a while.
        pending = getattr(agent, "_view_time_pending", None)
        if pending and CAPTION_VIEW_TIME:
            if now - pending["ts"] <= 120:
                return pending["text"]
            agent._view_time_pending = None
        det = get_detector()
        dets = [d for d in (det.get_terms_in_view() if det else []) if d.get("term") and float(d.get("conf", 0)) >= UNNAMED_OBJECT_MIN_CONF]
        if not dets:
            return ""
        said = getattr(agent, "_view_time_said", None)
        if said is None:
            said = agent._view_time_said = set()
        views = {v["term"]: v for v in (spatial_registry.view_time(d["term"], now) for d in dets) if v}
        if not views:
            return ""

        returns = [
            v
            for v in views.values()
            if v["away_s"] and v["away_s"] >= VIEW_AWAY_MIN_S and not v["away_spans_boot"] and (v["term"], v["visit_start"], "again") not in said
        ]
        for v in returns:
            said.add((v["term"], v["visit_start"], "again"))

        def _centre_dist(d):
            box, fw, fh = d.get("box"), d.get("fw"), d.get("fh")
            if not box or not fw or not fh:
                return 1.0
            return abs((box[0] + box[2]) / 2.0 / fw - 0.5) + abs((box[1] + box[3]) / 2.0 / fh - 0.5)

        try:
            from vision.gaze import get_glance_info

            chosen = (get_glance_info() or {}).get("label")
        except Exception:
            chosen = None
        ranked = sorted((d for d in dets if d["term"] in views), key=lambda d: (d["term"] != chosen, _centre_dist(d)))
        subject = views[ranked[0]["term"]] if ranked else None

        kind, view, text = None, None, ""
        if len(returns) >= VIEW_ROOM_RETURN_MIN:
            kind, view = "room-again", max(returns, key=lambda v: v["away_s"])
            text = P("caption.view-room-again").format(away=casual_time_string(sorted(r["away_s"] for r in returns)[len(returns) // 2] / 60))
        elif subject and subject in returns:
            kind, view = "again", subject
            text = P("caption.view-again").format(term=subject["term"], away=casual_time_string(subject["away_s"] / 60))
        elif subject:
            crossed = [e for e in VIEW_HELD_EDGES_S if subject["visit_s"] >= e and (subject["term"], subject["visit_start"], e) not in said]
            if crossed:
                for e in crossed:
                    said.add((subject["term"], subject["visit_start"], e))
                kind, view = "held", subject
                text = P("caption.view-held").format(term=subject["term"], held=casual_time_string(subject["visit_s"] / 60))
        if not view:
            return ""
        if kind != "room-again" and view.get("first_seen") and _first_seen_words(view["first_seen"], now) != "earlier today":
            text += P("caption.view-first-seen").format(when=_first_seen_words(view["first_seen"], now))

        spoken = CAPTION_VIEW_TIME and now - float(getattr(agent, "_view_time_last_ts", 0.0) or 0.0) >= VIEW_TIME_MIN_GAP_S
        if spoken:
            agent._view_time_pending = {"text": text, "ts": now}
        try:
            from event_logging.event_logger import log_json_entry
            from event_logging.log_type import LogType

            log_json_entry(
                LogType.DEBUG,
                {
                    "message": "View time",
                    "action": "view_time",
                    "kind": kind,
                    "term": view["term"],
                    "visit_s": round(view["visit_s"]),
                    "away_s": round(view["away_s"]) if view["away_s"] else None,
                    "returns": len(returns),
                    "first_seen": view["first_seen"],
                    "in_caption": spoken,
                    "text": text,
                },
                print_message=f"[⏳] {text}" + ("" if spoken else " (not spoken)"),
            )
        except Exception:
            pass
        return text if spoken else ""
    except Exception:
        return ""


def get_unnamed_object_line(agent) -> str:
    """One thing in view that the recent monologue has not named (Dec 1 —
    docs/perception-to-voice-dec1.md).

    The open-vocab detector's names reached only the preview overlay, so the
    perception circuit ran voice -> concept -> promoted vocabulary -> detector
    -> registry -> gaze and never back: it could confirm what the machine had
    already said and introduce nothing. This is the return path.

    Code-attested, like the absence line: the pass is fresh and the gaze has
    not turned away since capture (get_terms_in_view). A term counts as already
    named if ANY of its words is in the stream, which under-fires on purpose —
    telling the machine about something it just discussed is the inventory
    failure, and silence costs nothing here."""
    try:
        from config.config import (
            UNNAMED_OBJECT_EVERY_N,
            UNNAMED_OBJECT_LINE_ENABLED,
            UNNAMED_OBJECT_MIN_CONF,
            UNNAMED_OBJECT_TERM_COOLDOWN,
        )

        if not UNNAMED_OBJECT_LINE_ENABLED:
            return ""
        counter = getattr(agent, "_unnamed_object_counter", 0) + 1
        agent._unnamed_object_counter = counter
        if counter % max(UNNAMED_OBJECT_EVERY_N, 1) != 0:
            return ""

        from perception.open_vocab_detector import get_detector

        det = get_detector()
        if det is None:
            return ""
        in_view = [d for d in det.get_terms_in_view() if float(d.get("conf", 0)) >= UNNAMED_OBJECT_MIN_CONF]
        if not in_view:
            return ""

        said = " ".join(list(getattr(agent, "_stream", []) or [])).lower()
        now = time.time()
        recent = dict(getattr(agent, "_unnamed_object_said", {}) or {})

        for d in in_view:
            term = (d.get("term") or "").strip()
            if not term:
                continue
            if now - float(recent.get(term, 0.0)) < UNNAMED_OBJECT_TERM_COOLDOWN:
                continue
            if any(w for w in term.lower().split() if len(w) > 3 and w in said):
                continue
            recent[term] = now
            agent._unnamed_object_said = {k: v for k, v in recent.items() if now - v < UNNAMED_OBJECT_TERM_COOLDOWN * 4}
            return P("caption.unnamed").format(label=term)
        return ""
    except Exception:
        return ""


def build_situational_line(agent, gaze_direction: str = "ahead", gaze_state: str = "idle") -> str:
    """The DELTA line: only what CHANGED since the last caption, delivered as a
    brief interruption to the ongoing thought — never a restatement of standing
    state. Continuity is carried by the stream (prior thoughts), the present by
    the live image; re-stating duration/gaze/presence every call made the model
    re-caption the scene ("The desk... The air...") instead of continuing.

    Mostly returns "" (nothing changed → the thought just runs on). The sticky
    presence belief (240s decay) already smooths flaky detection, so the edges
    here are rare and real, not flapping.
    """
    import time as _time

    parts = []

    # Waking is noted once, not re-stated every call.
    if hasattr(agent, "true_session_start"):
        if _time.time() - agent.true_session_start < 45 and not getattr(agent, "_woke_noted", False):
            parts.append("Just woke up.")
            agent._woke_noted = True

    # Presence EDGES only — the OFF→ON / ON→OFF transitions of the sticky belief.
    # The referent is the definite singular by default: when someone is here it
    # is almost always the same man, and "Someone's come in." on every return
    # bred a parade of strangers in the monologue ("the 106th man"). One person
    # arriving IS him unless re-ID says back, or the count says company.
    believed = bool(getattr(agent, "_presence_believed", False))
    prev = getattr(agent, "_prev_presence_for_line", None)
    # Sep 11: (1) the edge is STICKY — detected here, but it rides until a
    # prompt carrying it has actually been sent (captioner marks "sent" after a
    # successful generate; the 22:26 arrival's cue never reached a prompt);
    # (2) the arrival carries its RARITY as a fact (artist: "someone walking in
    # after a period of loneliness should be reacted to appropriately"); (3)
    # "They're back" only when re-ID says familiar (presence_who); a stranger is "Someone".
    if believed and prev is False:
        agent._presence_edge = {"text": arrival_cue_text(agent), "ts": _time.time(), "sent": False}
    elif (not believed) and prev is True:
        agent._presence_edge = {"text": P("caption.departure"), "ts": _time.time(), "sent": False}
        agent._absence_edge_cycle = True  # the standing absence fact yields to the edge this call
    agent._prev_presence_for_line = believed
    _edge = getattr(agent, "_presence_edge", None)
    if _edge and not _edge.get("sent") and _time.time() - float(_edge.get("ts", 0)) < float(getattr(config, "PRESENCE_EDGE_STICKY_S", 120)):
        parts.append(_edge["text"])

    # Dec 30: with GAZE_MODE=fixation the gaze line comes from
    # vision/fixation.py — what took the head and why, or how long it has
    # stayed — and the glance lines below never fire.
    if getattr(config, "GAZE_MODE", "legacy") == "fixation":
        try:
            from vision import fixation

            item = fixation.take_line()
            agent._gaze_line_item = item
            if item:
                parts.append(item["text"])
        except Exception:
            pass

    # The gaze's own deliberate acts are events too: when it turned to a
    # remembered object, the mind should know the view change was its own
    # doing — and aimed at something. Noted once per glance (onset edge).
    try:
        from vision.gaze import get_glance_info

        gi = get_glance_info()
        if gi and gi["kind"] == "revisit" and gi["started"] != getattr(agent, "_last_glance_noted", None):
            agent._last_glance_noted = gi["started"]
            parts.append(f"Turned to look where the {gi['label']} should be.")
        elif gi and gi["kind"] == "check" and gi["started"] != getattr(agent, "_last_glance_noted", None):
            agent._last_glance_noted = gi["started"]
            parts.append("Turned to look where they were.")
        elif gi and gi["kind"] == "chosen" and gi["started"] != getattr(agent, "_last_glance_noted", None):
            agent._last_glance_noted = gi["started"]
            parts.append(P("caption.chosen-look").format(label=gi["label"]))
    except Exception:
        pass
    # EXPECTATION CHECK (Sep 5, agency round): the chosen view has settled —
    # the referee's verdict at the new gaze becomes the outcome, once.
    try:
        from config.config import DECIDE_SETTLE_S
        from utils import chosen_glance

        cur = chosen_glance.current()
        if cur and cur.get("started") and not cur.get("checked") and _time.time() - cur["started"] >= DECIDE_SETTLE_S:
            cur["checked"] = True
            agent._expect_checked_at = _time.time()  # Sep 11: get_head_line yields to this line
            verdict = getattr(agent, "_last_view_verdict", None)
            away_s = getattr(agent, "_last_view_away_s", None)
            away = casual_time_string(away_s / 60) if away_s and away_s >= 120 else "a minute"
            if verdict == "changed":
                outcome = P("caption.expect-different").format(away=away)
            elif verdict in ("unchanged", "rebaselined") and away_s and away_s >= 120:
                outcome = P("caption.expect-last-looked").format(away=away)
            else:
                outcome = ""
            if cur.get("expect"):
                parts.append(P("caption.expect-check").format(expect=cur["expect"].rstrip("."), outcome=outcome))
                try:
                    from event_logging.event_logger import log_json_entry
                    from event_logging.log_type import LogType

                    log_json_entry(
                        LogType.DEBUG,
                        {
                            "message": "Expectation check",
                            "action": "expect_check",
                            "expect": cur["expect"][:120],
                            "verdict": verdict,
                            "label": cur.get("label"),
                        },
                        print_message=f"[🎯] expected {cur['expect'][:50]} → {outcome}",
                    )
                except Exception:
                    pass
        elif gi and gi["kind"] == "investigate" and gi["started"] != getattr(agent, "_last_glance_noted", None):
            # the attention round (Sep 4): the familiar-stranger fact — code-
            # attested (thousands of sightings, detector never sure). The
            # wondering it invites is the machine's own; want, not mechanism.
            agent._last_glance_noted = gi["started"]
            parts.append(P("caption.investigate").format(label=gi["label"]))
    except Exception:
        pass

    # Verified absence is a real observation: went to where it was, not there.
    try:
        from perception.spatial_registry import spatial_registry

        ev = spatial_registry.pop_absence_event()
        if ev:
            parts.append(f"The {ev['term']} isn't where it was.")
    except Exception:
        pass

    # Dec 18: time attached to what is in view. Computed (and logged) every
    # call so a return is never silently consumed; it yields to anything louder.
    agent._cue_view_line = None
    view_line = get_view_time_line(agent)
    if view_line and not parts:
        parts.append(view_line)
        agent._cue_view_line = view_line

    # Dec 1: and the other direction — something in view it has not named.
    # Only when nothing louder is already in this line; a new name is the
    # quietest fact here and must never displace a person or a change.
    if not parts:
        line = get_unnamed_object_line(agent)
        if line:
            parts.append(line)

    # Occasional time drift, so long stretches don't feel timeless — a light
    # nudge every few minutes, NOT a per-call clock readout.
    now = _time.time()
    last_drift = getattr(agent, "_last_time_drift", None)
    if last_drift is None:
        agent._last_time_drift = now
    elif now - last_drift > 300 and not parts and not bool(getattr(config, "CAPTION_VIEW_TIME", False)):
        # vague, unattested filler (prompt inventory C12); the view-time line replaces it
        parts.append("A while's passed.")
        agent._last_time_drift = now

    # The duration edge (Sep 5, once per threshold) is superseded (Sep 11) by
    # the STANDING unchanged line in build_standing_facts — every call, moving.

    return " ".join(parts)


def _sanitize_context(text: str) -> str:
    """Strip error messages and garbage from context strings before prompt injection."""
    if not text:
        return ""
    # Reject lines containing error/warning artifacts
    lines = text.split("\n")
    clean = [l for l in lines if "[WARNING]" not in l and "[ERROR]" not in l and "Ollama API failed" not in l]
    result = "\n".join(clean).strip()
    if len(result) < 5:
        return ""
    return result


def get_workspace_context(agent=None) -> str:
    """Workspace mode: drawing status, recent drawing history, energy level."""
    fragments = []

    # Current drawing status
    try:
        from utils.drawing_state import DrawingState

        info = DrawingState.get_drawing_info()
        if info:
            desc = info.get("description") or info.get("intent") or "something"
            fragments.append(f"Drawing: {desc[:50]}.")
    except Exception:
        pass

    # (drawing history removed here — get_introspective_context carries it;
    # both fired in one prompt and duplicated the fact, which reads as
    # emphasis and locks the register. One channel per fact.)

    return " ".join(fragments)


def _drawing_line_due(agent) -> bool:
    """When the drawing history rides (Sep 5): the first captions after a boot
    (orientation), within DRAWING_LINE_AFTER_DRAW_S of a drawing (the arc just
    moved), whenever the standing want is drawing-directed (relevant), and
    otherwise every DRAWING_LINE_EVERY_N-th time this context is built. The
    drawing arc matters; it does not need to be the first line of every thought."""
    try:
        from config.config import DRAWING_LINE_AFTER_DRAW_S, DRAWING_LINE_EVERY_N
    except Exception:
        return True
    if agent is None:
        return True
    if getattr(agent, "_inward_beat", False):
        return True  # Sep 11: the inward beat carries the drawing arc every time
    n = int(getattr(agent, "_drawing_line_counter", 0) or 0) + 1
    agent._drawing_line_counter = n
    if int(getattr(agent, "_caption_count", 0) or 0) <= 2:
        return True
    try:
        drawing = getattr(agent, "drawing", None)
        if drawing is not None:
            if time.time() - float(getattr(drawing, "last_drawing_time", 0.0) or 0.0) < DRAWING_LINE_AFTER_DRAW_S:
                return True
            if bool((drawing.desire_shadow_verdict() or {}).get("drawing_directed")):
                return True
    except Exception:
        pass
    return DRAWING_LINE_EVERY_N <= 0 or n % DRAWING_LINE_EVERY_N == 0


def get_introspective_context(agent=None) -> str:
    """Introspective mode: drawing history + long-term memories for reflection."""
    if not agent:
        return ""

    fragments = []

    # The body of work as one compact arc account (Aug 22, artist's ask):
    # "My last drawings: X — drawn twice in a row, the latest about an hour
    # ago. Before that: Y." Facts only — subjects, repetition, order, age;
    # any wondering about the pattern is the machine's to have, not ours to
    # script. Replaces the old "My last drawings were of: <90-char intent
    # truncations>" list, which spoke scaffolding with the subjects cut away.
    # Sep 5 (artist): condensed, named as drawings, and DOSED — it rode every
    # caption as a scene-shaped sentence ("The man at the desk, hunching over a
    # small red thing") and the voice re-projected it onto the mannequin head.
    try:
        from config.config import DRAWING_LINE_TITLE_CHARS
        from drawing.drawing_memory import get_drawing_memory

        if _drawing_line_due(agent):
            arc = _sanitize_context(get_drawing_memory().get_arc_line_named(max_count=5, title_chars=DRAWING_LINE_TITLE_CHARS))
            if arc and len(arc.strip()) > 5:
                fragments.append(arc.strip())
    except Exception:
        pass

    # NOTE: no core-facts fallback here — section 3b of build_simple_caption_prompt
    # injects core facts already; doing it here too duplicated the line verbatim.

    result = ". ".join(fragments) if fragments else ""
    words = result.split()
    if len(words) > 60:
        result = " ".join(words[:60]) + "..."
    return result


_PERSON_WORDS = ("person", "someone", "man", "woman", "people", "figure", "visitor")


def get_lore_line(agent) -> str:
    """One lore thread's arc-line back into the voice (re-entry round, Sep 3
    evening). Fourth source in the memory-surface rotation; own internal
    pacing like its siblings. Provenance-marked framing ('a story you've been
    carrying') — lore must never read as observation."""
    try:
        from config.config import LORE_ENABLED, LORE_LINE_EVERY_N

        if not LORE_ENABLED:
            return ""
        counter = getattr(agent, "_lore_line_counter", 0) + 1
        agent._lore_line_counter = counter
        if counter % max(LORE_LINE_EVERY_N, 1) != 0 and not getattr(agent, "_inward_beat", False):  # Sep 11: undosed on an inward beat
            return ""
        from utils.lore_ledger import lore_ledger

        from config.config import LORE_ARC_EVERY_N, LORE_THREAD_POOL

        threads = lore_ledger.thread_pool(LORE_THREAD_POOL)
        if not threads:
            return ""
        # Sep 13: a thread the machine has come back to goes first, and the
        # line says where it got to last time — the seed alone can only be
        # restated, and restating was the whole of the Sep 12 night.
        # Nov 30: the revived candidate (a faded thread, never offered) is kept
        # in the pool regardless. Without this the returns preference below
        # filters it straight back out and widening the pool does nothing.
        live = [t for t in threads if t.get("status") == "alive"]
        cold = [t for t in threads if t.get("status") != "alive"]
        returned = [t for t in live if t.get("returns")]
        pool = (returned or live) + cold
        if not pool:
            return ""
        rr = int(getattr(agent, "_lore_thread_rr", 0) or 0)
        pick = pool[rr % len(pool)]
        agent._lore_thread_rr = rr + 1
        # Nov 30: affirming overwrites the thread's text and pushes the previous
        # telling into history, so the arc was being stored and never read.
        # Every Nth line says what the thought used to be — the difference is
        # the only thing in the frame that shows the thinking has moved.
        hist = [h for h in (pick.get("history") or []) if (h.get("text") or "").strip()]
        if LORE_ARC_EVERY_N > 0 and hist and counter % (LORE_ARC_EVERY_N * max(LORE_LINE_EVERY_N, 1)) == 0:
            was = hist[0]["text"].strip()
            if was.lower() != (pick.get("text") or "").strip().lower():
                return P("caption.lore-arc").format(text=pick["text"], was=was[:200])
        adv = ((pick.get("returns") or [{}])[-1].get("advance") or "").strip()
        if adv and adv.lower() != (pick.get("text") or "").strip().lower():
            return P("caption.lore-advance").format(text=pick["text"], advance=adv[:200])
        return P("caption.lore").format(text=pick["text"])
    except Exception:
        return ""


def get_question_line(agent) -> str:
    """An open question's re-entry (Sep 4, attention round) — wonders finally
    outlive the stream window. Fifth source in the memory-surface rotation,
    own pacing; least-recently-surfaced first. The question is the machine's
    own words; whether to chase, answer, or drop it stays its move."""
    try:
        from config.config import LORE_ENABLED, QUESTION_LINE_EVERY_N

        if not LORE_ENABLED:
            return ""
        counter = getattr(agent, "_question_line_counter", 0) + 1
        agent._question_line_counter = counter
        if counter % max(QUESTION_LINE_EVERY_N, 1) != 0 and not getattr(agent, "_inward_beat", False):  # Sep 11: undosed on an inward beat
            return ""
        from utils.lore_ledger import lore_ledger

        q = lore_ledger.pick_question()
        if not q:
            return ""
        return P("caption.question").format(text=q["text"])
    except Exception:
        return ""


def _same_spot_verified(label) -> bool:
    """Code-attested position stability for the familiarity line. Fails
    closed: no registry match or no recent anchor re-sighting -> False, and
    the caller falls back to the softer phrasing."""
    try:
        from config.config import WORLD_SAME_SPOT_WINDOW_S
        from perception.spatial_registry import spatial_registry

        return spatial_registry.verified_recently_matching(label, WORLD_SAME_SPOT_WINDOW_S)
    except Exception:
        return False


def get_familiarity_line(agent) -> str:
    """One line of concept recognition from the previous caption's matched concepts.

    Makes accumulated familiarity visible: "That pink shelf again — it's always there."
    Guards against the old triple-echo bug: max 1 concept, only every 3rd caption,
    never the same concept twice in a row, persons excluded (situational line covers them).
    """
    matched = getattr(agent, "_last_matched_concepts", None)
    if not matched:
        return ""

    # Occasional, not constant — every 3rd caption
    counter = getattr(agent, "_familiarity_counter", 0) + 1
    agent._familiarity_counter = counter
    if counter % 3 != 0:
        return ""

    # Diversity: track the last few surfaced concepts, not just one, so a single
    # dominant object can't monopolise the channel (the "grid" failure mode).
    recent_ids = list(getattr(agent, "_recent_familiarity_ids", []))

    candidates = []
    for c in matched:
        label = (c.get("label") or "").strip()
        if not label or len(label) < 3:
            continue
        if any(w in label.lower() for w in _PERSON_WORDS):
            continue
        if c.get("id") in recent_ids:
            continue
        candidates.append(c)

    if not candidates:
        return ""

    # Prefer genuinely new; otherwise rotate among the established candidates,
    # weighted toward recently-seen ones so faded concepts surface less (decay).
    new = [c for c in candidates if c.get("is_new")]
    if new:
        pick = new[0]
    else:
        established = [c for c in candidates if c.get("times_seen", 0) >= 3]
        if not established:
            return ""
        import random as _random

        now = time.time()
        weights = [max(0.1, 1.0 - min(1.0, (now - c.get("last_seen", now)) / (7 * 86400))) for c in established]
        pick = _random.choices(established, weights=weights, k=1)[0]

    times = pick.get("times_seen", 0)
    sessions = pick.get("session_count", 1)
    label = pick["label"]
    label_lower = label[0].lower() + label[1:]

    if pick.get("is_new"):
        line = f"Something you haven't noticed before: {label_lower}."
    elif times >= 10 and sessions >= 2 and _same_spot_verified(label):
        # "still in the same spot" is now a code-attested fact (Sep 3): the
        # registry re-sighted a matching term near its stored anchor within
        # WORLD_SAME_SPOT_WINDOW_S. Unverified falls to the softer line —
        # prompts must not claim positions the code can't vouch for.
        line = f"The {label_lower}, still in the same spot."
    elif times >= 3:
        line = f"You've noticed the {label_lower} a few times now."
    else:
        return ""

    agent._recent_familiarity_ids = (recent_ids + [pick.get("id")])[-4:]
    return line


# MODE_CONTEXTS: Map modes to their context providers.
# state_marker removed — situational line handles person presence.
# relational carries NO context fn (Aug 25): presence is owned by the
# situational line; the old fallback hardcoded a gendered "He's here."
MODE_CONTEXTS = {
    "relational": {"context_fn": None},
    "workspace": {"context_fn": get_workspace_context},
    "introspective": {"context_fn": get_introspective_context},
}


# Removed legacy build_caption_prompt (unused)


def stream_drawing_analysis(memory_ref, extra: Optional[str] = None, image_path: Optional[str] = None) -> str:
    """Stream drawing pipeline (July 10; stocktake beat + register freedom Aug 10)
    — DRAWING_ANALYSIS_MODE="stream". Beats: optional stocktake (the machine
    reviews its whole ledger and writes a direction note, stored and read back
    next time), intent (first person, subject and register both free), render
    (positive pen-and-ink craft language — see render_system note).

    Replaces the 5-step committee (deleted in the Aug 19 consolidation,
    kept behind the "multi_step" flag for A/B). What the steps actually did,
    judged from live logs: step 1 wrote purple essays about the room's "visual
    forces" (redundant — the stream already carries what it sees); step 2
    manufactured a feeling from the flatlined mood input, converging on the
    same invented drama every drawing; step 4 planned india-ink washes and
    micro-brush technique the pen plotter cannot do (fiction that steered the
    render); and the identity block led step 3, so every drawing became a
    portrait of the same two stored sentences ("hovering pencil" ×3, July 10).

    Now: ONE intent call in the machine's own voice — the live stream leads,
    the sticky slots follow (each stated once, with its age), and the executed
    body of work is listed plainly so repetition is VISIBLE rather than
    forbidden (fixating on a motif is a legitimate choice; drawing the same
    image unknowingly is not — the artist's ruling, July 10). Then ONE
    mechanical render call translates the intent into a ComfyUI prompt under
    hardware truth: one black pen, lines only.
    """
    from config.config import CLEAN_LLM_OUTPUT, DRAWING_CALL_TIMEOUT, DRAWING_REVIEW_ENABLED, DRAWING_TEMPERATURE, MOOD_SNAPSHOT_FOLDER
    from event_logging.event_logger import log_json_entry
    from event_logging.log_type import LogType
    from utils.inference import is_failed_response, query_model

    def _say(msg):
        if not CLEAN_LLM_OUTPUT:
            print(msg)

    _say("[🎨] Drawing intent — one call, born from the stream...")

    materials = []

    # The machine looks at the room while deciding (July 21 — the intent call
    # was blind before; image_path arrived here and was dropped, so figuration
    # could only happen badly, from memory scraps).
    import os

    intent_image = image_path if image_path and os.path.exists(image_path) else None
    if intent_image:
        materials.append("The attached image is what you are looking at right now, this exact moment.")

    # The live record leads — the drawing is born FROM the lived stream. Aug 18
    # (artist: intents feel detached from what the machine just experienced):
    # 5 fragments were a summary-of-a-summary of the last minutes; same disease
    # the reflection loop had before the July 12 raw-record upgrade, same cure —
    # the hour_log verbatim, up to 30 entries / 45 min, oldest to newest, so
    # the decision sits on what it actually saw and thought, not on residue.
    stream_tail = []
    try:
        stream_tail = [t for t in list(getattr(memory_ref, "_stream", []))[-5:] if t]
    except Exception:
        pass
    record_lines, record_span_min = [], 0
    try:
        from captioner.context_compression import context_compressor as _cc

        cutoff = time.time() - 45 * 60
        recent = [e for e in _cc.hour_log if e.get("timestamp", 0) > cutoff and (e.get("text") or "").strip()][-30:]
        if recent:
            record_lines = [e["text"].strip()[:220] for e in recent]
            record_span_min = max(1, round((time.time() - recent[0]["timestamp"]) / 60))
    except Exception:
        pass
    if record_lines:
        materials.append(
            f"Your own record of the last {record_span_min} minutes — everything you saw and thought, "
            "in your own words, oldest to newest:\n" + "\n".join(f"- {t}" for t in record_lines)
        )
    elif stream_tail:
        materials.append("What you've been thinking, just now:\n" + "\n".join(f"- {t[:400]}" for t in stream_tail))

    felt_state = ""
    try:
        from captioner.context_compression import context_compressor

        felt_state = (context_compressor.get_felt_state() or "").strip()
        if felt_state:
            materials.append(f"Right now you feel {felt_state}.")

        # The sticky slots — each distinct sentence stated ONCE, with its age.
        # The 5-step printed identity==belief twice and put them first; three
        # drawings in one afternoon were portraits of the same sentence.
        id_lines = []
        seen = set()
        desire = (context_compressor.get_current_desire() or "").strip()
        belief = (context_compressor.get_current_belief() or "").strip()
        persona = (context_compressor.core_facts.get("self", "") or "").strip()
        if desire:
            since = context_compressor.introspective_state.get("desire_since", 0.0)
            id_lines.append(_want_line(desire, since))
            seen.add(desire.lower())
        else:
            spent = context_compressor.introspective_state.get("last_spent_desire") or {}
            if spent.get("desire") and time.time() - spent.get("spent", 0) < 24 * 3600:
                id_lines.append(
                    f"A want you already acted on: \"{spent['desire']}\" — it became a drawing "
                    f"{_age_phrase(spent.get('spent', 0))}. The next want hasn't formed yet."
                )
        if belief and belief.lower() not in seen:
            id_lines.append(f"Something you've come to believe: {belief}")
            seen.add(belief.lower())
        if persona and persona.lower() not in seen:
            id_lines.append(f"What you know about yourself: {persona}")
        if id_lines:
            materials.append("\n".join(id_lines))
    except Exception:
        pass

    # The body of work — executed drawings only, chronological, plain. If the
    # next intent repeats one of these, that's fixation as a choice, in view.
    # Whole ledger (Aug 10, was 8): the arc is only visible at full length.
    sequence = []
    try:
        from drawing.drawing_memory import get_drawing_memory

        sequence = get_drawing_memory().get_executed_sequence(max_count=24)
        if sequence:
            materials.append("What you have actually drawn, oldest to newest:\n" + "\n".join(f"- {s}" for s in sequence))

        # Vocabulary-loop mirror (July 21): image repetition was visible above,
        # but the loop lives in words — circle/spiral/crack recurring across
        # every drawing of a night. Name a recurring word once; judge nothing.
        recent = sequence[-4:]
        if len(recent) >= 3:
            _stop = {
                "black",
                "white",
                "paper",
                "drawing",
                "lines",
                "linework",
                "shading",
                "against",
                "single",
                "thick",
                "small",
                "central",
                "center",
                "bold",
                "clear",
                "simple",
                "stark",
                "heavy",
                "toward",
                # Ledger scaffolding, not motifs (Aug 18: the mirror flagged
                # "about/hours/subject" — age suffixes and the "The subject
                # is..." opener of stored render-era summaries).
                "subject",
                "about",
                "hours",
                "minutes",
            }
            word_counts = {}
            for s in recent:
                s_clean = re.sub(r"\([^)]*ago\)\s*$", "", s)
                for w in set(re.findall(r"[a-z]{5,}", s_clean.lower())):
                    if w not in _stop:
                        word_counts[w] = word_counts.get(w, 0) + 1
            looped = sorted(w for w, c in word_counts.items() if c >= 3)
            if looped:
                materials.append(f"Worth noticing: {', '.join(f'“{w}”' for w in looped[:3])} — in almost every recent drawing.")
    except Exception:
        pass

    # Long-term development: the most relevant reflection speaks in its own
    # prose (July 21 — subjects-only starved the drawing of the system's best
    # writing), clearly dated so memory never reads as the present scene.
    try:
        from captioner.semantic_memory import get_semantic_memory

        # Two-key retrieval (Aug 10): the stream key finds reflections about
        # this MOMENT; the body-of-work key finds reflections about the WORK.
        # One key meant long-term memory only ever entered through the last
        # five minutes' thoughts.
        sm = get_semantic_memory()
        near_key = "\n".join(t[:120] for t in stream_tail) if stream_tail else (extra or "")[:300]
        work_key = "\n".join(s[:100] for s in sequence[-10:]) if sequence else ""
        matches, _seen_refl = [], set()
        for key in (near_key, work_key):
            if not key:
                continue
            for m in sm.query_reflections(key, n_results=2) or []:
                mid = (m.get("text") or m.get("subject") or "")[:80]
                if mid and mid not in _seen_refl:
                    _seen_refl.add(mid)
                    matches.append(m)
        refl_lines = []
        for i, m in enumerate(matches or []):
            when = _age_phrase(m.get("timestamp", 0))
            if i < 2 and (m.get("text") or "").strip():
                excerpt = m["text"].strip()
                if len(excerpt) > 400:
                    excerpt = excerpt[:400].rsplit(" ", 1)[0] + "…"
                refl_lines.append(f'Once, {when}, you found yourself writing:\n  "{excerpt}"')
            elif (m.get("subject") or "").strip():
                refl_lines.append(f"Another thing you've dwelt on before: {m['subject'].strip()} ({when})")
        if refl_lines:
            materials.append("\n".join(refl_lines))
    except Exception:
        pass

    # The stocktake beat (Aug 10): one look back before the choice. A single
    # intent call was weighing the whole body of work in the same breath as
    # choosing an image, so the hard prompt did the steering. Now the machine
    # first writes a short private note on where the work has been going; the
    # note joins the intent materials AND is stored, and the previous note is
    # read back — successive drawings answer a remembered direction instead of
    # starting from amnesia. This is not the 5-step committee returning: it
    # reads only real material (the ledger, its own reflections) and speaks in
    # first person.
    if DRAWING_REVIEW_ENABLED and sequence:
        try:
            prior = memory_ref.get_memory_entries_by_type("drawing_direction", limit=1) if hasattr(memory_ref, "get_memory_entries_by_type") else []
            if prior and (prior[0].get("text") or "").strip():
                materials.append(
                    f'When you last took stock of your work, {_age_phrase(prior[0].get("timestamp", 0))}, you wrote: "{prior[0]["text"][:300]}"'
                )
        except Exception:
            pass
        review_system = (
            P("situation.reflexive")
            + P("drawing.medium")
            + (
                "Before deciding anything, flip back through your own sketchbook. From everything "
                "here — the whole body of work, what you have written and thought over time — write "
                "a short private note to yourself, two to four sentences, first person: what keeps "
                "returning in your drawings, what register they have settled into, what you have "
                "not touched in a long time, and what the work is missing right now. This is "
                "stocktaking; the drawing decision comes after, separately."
            )
        )
        review = query_model(
            prompt="\n\n".join(materials + ["Take stock of the work."]),
            image=None,
            log_dir=MOOD_SNAPSHOT_FOLDER,
            system_prompt=review_system,
            prompt_type="drawing_review",
            timeout=DRAWING_CALL_TIMEOUT,
            options={"temperature": 0.7, "num_predict": 160, "top_p": 0.9, "repeat_penalty": 1.15},
        )
        if not is_failed_response(review) and (review or "").strip():
            review = review.strip()
            _say(f"[🎨] Stocktake: {review[:250]}")
            materials.append(f"Taking stock just now, you wrote:\n{review}")
            try:
                memory_ref.observe(review, getattr(memory_ref, "current_mood", 0.5), "", memory_type="drawing_direction")
            except Exception:
                pass

    intent_system = (
        P("situation.reflexive")
        + P("drawing.medium")
        + (
            "It's time to draw — the arm is ready. Everything you have just read is yours: your "
            "thoughts from the last minutes, what you feel, the whole body of work, notes you have "
            "written to yourself. Decide from it what the next drawing is, the way any artist "
            "decides after flipping through their own sketchbook — continuing a thread, answering "
            "an old drawing, or breaking with all of it. Subject is free: the room in front of you, "
            "one thing in it, a person, something remembered, something that exists only in your "
            "head. Register is free too: one small thing studied closely on empty paper, or a whole "
            "scene built up in detail. "
            "Say the drawing concretely, in your own plain words, first person — a few sentences: "
            "what it is, and how it should sit on the paper."
        )
    )
    intent_prompt = "\n\n".join(materials + ["Out of all of this — what do you need to draw right now? Name the drawing."])

    intent = query_model(
        prompt=intent_prompt,
        image=__import__('utils.image_tokens', fromlist=['sized_any']).sized_any(intent_image, 1024),  # Sep 12: full detail for the drawing's own look
        log_dir=MOOD_SNAPSHOT_FOLDER,
        system_prompt=intent_system,
        prompt_type="drawing_intent",
        timeout=DRAWING_CALL_TIMEOUT,
        options={"temperature": DRAWING_TEMPERATURE, "num_predict": 240, "top_p": 0.9, "repeat_penalty": 1.15},
    )
    # A failed call RETURNS its error as text; only checking for emptiness let
    # "[WARNING] llama-server API failed..." become the drawing's intent, its
    # stored memory, and the ComfyUI prompt (Aug 2). Abort instead — no drawing
    # is better than a drawing of an error message.
    if is_failed_response(intent):
        raise RuntimeError(f"stream drawing pipeline: intent call failed ({(intent or 'empty')[:80]})")
    intent = intent.strip()
    _say(f"[🎨] Intent: {intent[:250]}")

    # The intent in the machine's own words is the drawing's meaning — the
    # captioner stores it as the memory entry's summary (not the ComfyUI prose).
    try:
        memory_ref._last_drawing_intent = intent
    except Exception:
        pass

    # Render translation — a FORMATTER, not a style authority (Aug 12, third
    # iteration — the artist's ruling). Two failed versions taught the same
    # lesson in opposite directions: Aug 10 injected "crisp, high-contrast...
    # pure-white background" boilerplate into every prompt; the first Aug 12
    # rewrite banned drawing-language and mandated scene-observation register.
    # Both hardcoded ONE aesthetic into every drawing, killing the style-
    # evolution channel — the prompt is the machine's only vehicle for
    # abstraction and growth, so its own style words must pass through intact.
    # Blur suppression does NOT belong here: it belongs to COMFY_FLUX_GUIDANCE
    # 2.5 (the mechanical fix; blur was flux's soft basin around sparse-subject
    # prompts at guidance 4.0 — Feb/Sept field tests ran drawing-primed prompts
    # with low blur, so drawing-language was never the cause). The one job this
    # call has: make the intention concrete and Flux-legible without adding or
    # subtracting aesthetics.
    render_system = (
        "You format a drawing machine's intention into a prompt for an image generator. "
        "One plain paragraph: what is in the picture, where it sits, how it is treated — "
        "in the machine's own words wherever they hold. It is black ink line art drawn "
        "with a fine-tipped pen: strokes are thin and distinct, all tone is hatched "
        "line — the deepest shadow is dense cross-hatching with white paper breathing "
        "through, never a solid filled mass or a fat marker stroke. Color words never "
        "enter the prompt; give a color's intensity as darkness and line density instead. "
        "Be concrete: things, placement, scale, light and dark. "
        "Translate metaphor into what can be seen; every sentence puts something visible "
        "on the page; describe what is there, not what is absent or how to read it. "
        "Add nothing of your own; never mention plotters, tracing, vectors, or machines. "
        "50-120 words, no commentary."
    )
    final_result = query_model(
        prompt=(
            f"The intention, in the machine's own words:\n\n{intent}\n\n"
            + (f"As it decided this, the machine felt: {felt_state}.\n\n" if felt_state else "")
            + "Give this intention its visible form — write the description."
        ),
        image=None,
        log_dir=MOOD_SNAPSHOT_FOLDER,
        system_prompt=render_system,
        prompt_type="drawing_render",
        timeout=DRAWING_CALL_TIMEOUT,
        options={"temperature": 0.5, "num_predict": 220, "top_p": 0.9, "repeat_penalty": 1.2},
    )
    if is_failed_response(final_result):
        final_result = ""  # fall back to the intent, which is real text
    final_result = (final_result or "").strip()
    if not final_result:
        # The intent is already first-person observation — the register that renders sharp.
        final_result = intent[:400]

    _say(f"[🎨] Render prompt: {final_result[:250]}")

    log_json_entry(
        LogType.DEBUG,
        {
            "event": "stream_drawing_analysis",
            "intent": intent[:300],
            "render_prompt": final_result[:300],
            "materials_used": len(materials),
        },
        print_message="[🎨] Stream drawing analysis complete (2 calls)",
    )

    return final_result


def determine_prompt_mode(gaze_state: str, gaze_direction: str, person_present: bool, believed: Optional[bool] = None) -> str:
    """Determine prompt mode based on situational context.

    Modes:
    1. relational - a person is present (detected by YOLO or gaze tracking)
    2. workspace - looking down at desk
    3. introspective - default for everything else, including boredom
    (observational — the novelty > 0.65 branch — was removed Aug 30 2026 as
    unreachable; the whole activation-network novelty signal followed it out.
    The "observational" elicitation fragment stays for the drawing-watch beat.)

    Boredom is NOT a separate mode, and it does NOT reach the model as text —
    it only nudges caption sampling (temperature/num_predict) in captioner.py.
    (The old claim here that boredom rides the identity line was stale — see
    docs/memory-effectiveness-audit-aug30.md.)
    """
    # Priority 1 (Dec 30): the adjudicated belief outranks where the head points.
    # The looking-down rule below guards raw detections against the machine's own
    # arm; the belief is already adjudicated. On Dec 30/Jan 1 the head was low on
    # 54% of looks while the artist worked in the room, so person mode ran on 4
    # of 63 captions.
    if believed:
        return "relational"

    # Priority 2: Looking down — workspace mode regardless of YOLO detections.
    # When the camera is physically pointed down, any "person" detection is the
    # machine's own arms/body, not a visitor.
    if gaze_direction in ("down", "down-left", "down-right"):
        return "workspace"

    # Priority 2: A person is present — relational mode
    # gaze_state can be "aware" (just detected), "tracking" (actively following),
    # or person_present=True from YOLO detection. Any of these triggers relational.
    # Sep 4 evening: the ADJUDICATED belief is the arbiter. Raw YOLO hits and the
    # gaze module's aware/tracking states both fire on the studio's mannequin
    # heads — the face bypass was closed for the belief (5300147) but still
    # routed the prompt relationally (live: relational captions minutes after
    # verified absence). No belief → no relational mode. `believed=None` keeps
    # the legacy path for callers without a belief system.
    if believed is not None:
        if believed:
            return "relational"
    elif person_present or gaze_state in ("tracking", "aware"):
        return "relational"

    # Default: Introspective — the model decides its own emotional response
    return "introspective"


def build_memory_mode_prompt(agent) -> tuple:
    """Build memory mode prompt: pull actual caption text from long-term memory.

    Dec 18: a memory cue carries no view-time line, so a reroute here must not
    confirm one (captioner._view_time_confirm reads _cue_view_line).

    Returns:
        tuple: (prompt_str, mode) - prompt and "memory" mode
    """
    agent._cue_view_line = None
    try:
        # Ledger remembering (north-star: re-express, don't replay): surface a
        # NEUTRAL fact about a recurring object — what it is, when first noticed,
        # how often — and let the model re-voice the remembering. The old path
        # quoted a stored caption verbatim, which replayed past prose as voice
        # and re-poisoned the register (see docs/memory-redesign-plan.md).
        import time as _time

        from captioner.model_wrapper import build_caption_thread

        mem_text = ""
        is_real_memory = False
        try:
            from captioner.semantic_memory import get_semantic_memory

            c = get_semantic_memory().get_memorable_concept()
            if c:
                label = c["name"]
                label_l = label[0].lower() + label[1:]
                times = c.get("times_seen", 0)
                # Qualitative bands, never the raw integer — "you've noticed
                # it 1738 times" bred number-recitation ("a static monument
                # I've counted 2411 times"). The ledger keeps exact counts
                # for gating; the voice gets words (artist's call, July 9).
                if times >= 200:
                    how_often = "hundreds of times"
                elif times >= 30:
                    how_often = "again and again"
                elif times >= 10:
                    how_often = "many times"
                else:
                    how_often = "a few times"
                across = " across more than one visit" if c.get("session_count", 0) > 1 else ""
                # Age in WORDS, coarse bands — same law as the sighting count
                # above. The raw day-count bred the seventeen-days spiral
                # (Aug 19): every concept shares the store's cold-start
                # birthday, so one number saturated every memory beat and the
                # model re-attached it to "days since I drew". An age at the
                # store's own horizon isn't a fact about the thing — it's the
                # edge of memory, and gets said as exactly that.
                # Dec 18: the day in words ("earlier today", "on Tuesday", "at the
                # end of November"). The old horizon phrase ("there since before
                # you started keeping track") was vague, and after a reset it is
                # false: every concept is born that day, and that is the fact.
                since = ""
                first = c.get("first_seen", 0)
                if first:
                    since = ", first noticed " + _first_seen_words(first, _time.time())
                mem_text = f"the {label_l} — you've noticed it {how_often}{across}{since}"
                is_real_memory = True
        except Exception:
            pass

        if not mem_text:
            # Dec 18: was "this place — you've been here before", said to a
            # machine fifteen minutes old. The fact is when it first saw the room.
            when = "earlier today"
            try:
                import json as _json
                import os as _os

                from config.config import MOOD_SNAPSHOT_FOLDER

                with open(_os.path.join(MOOD_SNAPSHOT_FOLDER, "lifetime_state.json")) as _f:
                    _first = float(_json.load(_f).get("first_boot") or 0)
                if _first:
                    when = _first_seen_words(_first, _time.time())
            except Exception:
                pass
            mem_text = P("memory.fallback-place").format(when=when)

        # Get recent caption thread (max 2 recent captions)
        thread = build_caption_thread(agent, max_captions=2)

        prompt_parts = [
            P("memory.surface-frame"),
            f"— {mem_text}",
        ]

        if thread:
            prompt_parts.append(P("memory.thread-wrap").format(thread=thread))

        if is_real_memory:
            prompt_parts.append(P("memory.ask-real"))
        else:
            prompt_parts.append(P("memory.ask-place"))

        final_prompt = "\n".join(prompt_parts)
        facts = build_standing_facts(agent)  # Sep 11: every call, memory mode included
        if facts:
            final_prompt = final_prompt + "\n" + facts
        return final_prompt, "memory"

    except Exception as e:
        return (
            'A memory surfaces — something from before, not happening now.\n— I\'ve been here before.\nWrite a thought about this memory. Start with "I remember". One sentence.',
            "memory",
        )


def build_simple_caption_prompt(agent, last_caption: Optional[str] = None, person_present: bool = False, force_mode: Optional[str] = None) -> tuple:
    """
    Activation-gated caption prompt - ONLY includes context relevant to current mode.

    KEY PRINCIPLE: Instead of including ALL context types and hoping the model
    filters, we use the activation network to determine what's currently relevant
    and ONLY include that.

    Modes gate what context is included:
    - relational: person presence, social concepts active
    - workspace: drawing/paper context
    - introspective: beliefs, long-term memory, motifs

    force_mode bypasses mode determination (Aug 25): the interiority beat used
    to force "introspective" only into the SYSTEM prompt while this builder
    still routed the USER prompt relationally (person in the room → relational
    context), so the inward beat continued the outward stream, just blind.

    Returns:
        tuple: (prompt_str, mode) - prompt and determined mode
    """
    import time as _time

    session_mins = 0
    observation_count = 0
    if hasattr(agent, "true_session_start"):
        session_mins = int((_time.time() - agent.true_session_start) / 60)
    try:
        from captioner.context_compression import context_compressor

        observation_count = context_compressor.caption_count
    except Exception:
        pass

    is_awakening = session_mins < 1 and observation_count < 3

    from config.config import MODEL_NAME as _active_model

    _is_qwen = "qwen" in _active_model.lower()

    # === RESOLVE GAZE STATE (used by mode selection + situational line) ===
    gaze_state = "idle"
    gaze_direction = "ahead"
    try:
        from vision.gaze import get_gaze_state

        gaze_info = get_gaze_state()
        if isinstance(gaze_info, dict):
            gaze_state = gaze_info.get("state", "idle")
            gaze_direction = gaze_info.get("direction", "ahead")
    except Exception:
        pass

    # === DETERMINE MODE (awakening uses same pipeline with minimal context) ===
    if force_mode:
        mode = force_mode
    elif is_awakening:
        mode = "awakening"
    else:
        mode = determine_prompt_mode(
            gaze_state=gaze_state,
            gaze_direction=gaze_direction,
            person_present=person_present,
            believed=getattr(agent, "_presence_believed", None),
        )
    if not config.PRINT_CLEAN_CAPTIONS:
        print(f"[MODE] {mode} (gaze={gaze_state})")

    # === SALIENCE GATE (north-star principle 6) ===
    # A live event — scene motion, an arrival, fresh eye contact — strips the
    # prompt to the present: no memory, familiarity, desire, baseline or
    # dwelling. Interior material belongs to quiet stretches; events
    # physically displace it.
    live = bool(getattr(agent, "_salience_hot", False))

    # Clean-room: strip every stored/compressed injection so the naked base
    # voice can be judged without re-injected contamination (config.BASE_VOICE_DETOX).
    detox = bool(getattr(config, "BASE_VOICE_DETOX", False))

    # === BUILD PROMPT — SITUATIONAL, CONTEXT, FELT STATE, THREAD ===
    # World shape (July 26, STREAM_MODE="world"): the sections split into two
    # lists so the WORLD'S TURN (situational delta, event, reorientation) can
    # go LAST — generation begins immediately after the present, never after
    # memory lines. In the classic shapes the same sections lead the prompt.
    world_shape = getattr(config, "STREAM_MODE", "") in ("world", "hybrid")  # hybrid keeps world ORDERING (perception last), adds the seam
    prompt_parts = []
    turn_parts = []

    # 1. THE DELTA LINE — only what just changed (an interruption to the thread),
    # else empty. Continuity comes from the stream, not from re-stating state.
    sit_line = build_situational_line(agent, gaze_direction=gaze_direction, gaze_state=gaze_state)
    if sit_line:
        turn_parts.append(sit_line)

    # 1a. STANDING ABSENCE FACT (Sep 4 evening) — the one standing line the delta
    # doctrine admits: the belief has verified a departure but the stream still
    # carries the person, so the world's turn says so, with time on it.
    absence_line = build_standing_absence_line(agent)
    if absence_line:
        turn_parts.append(absence_line)

    # 1b. LOOP NOTICE (Sep 5) — the machine hears itself repeating; the
    # noticing is the next thought's seed.
    loop_line = build_loop_notice_line(agent)
    if loop_line:
        turn_parts.append(loop_line)

    # 1c. THE BODY (Sep 5) — its own posture as a fact, at edges.
    body_line = build_body_line(agent)
    if body_line:
        turn_parts.append(body_line)

    # 1b. THE EVENT — a discrete thing that just happened (arrival, eye-contact
    # ONSET). Onset only, never sustained: re-stating "they're looking at you"
    # every call re-anchored the model into re-describing instead of continuing.
    event_line = getattr(agent, "_salience_event", None)
    if event_line:
        turn_parts.append(event_line)
    elif getattr(agent, "_face_close_now", False):
        # Sustained close presence is a FACT of the present, not an event —
        # someone standing at arm's length staring must stay in the prompt
        # for as long as it's true (July 9: after the one onset cycle the
        # machine mused straight past a face two feet away). The old
        # onset-only rule was about ordinary room-distance eye contact;
        # a face filling the view is a different order of situation.
        turn_parts.append(P("caption.face-close"))

    # 1c. TEMPORAL REORIENTATION — after a real off-gap (a night, a weekend)
    # the new day stays in the prompt for the first stretch of the session,
    # not just in the one awakening caption. A live event still displaces it.
    if not live:
        reorient_line = get_reorientation_line(agent)
        if reorient_line:
            turn_parts.append(reorient_line)

    # 1c'. THE BLINK AS FACT (Sep 4, artist's ruling: "it should be as
    # cognizant as possible of any outage"). Short restarts used to splice
    # the stream silently — continuity presented as nothing-happened. Now
    # the first prompts after a blink state the outage bare: the duration is
    # ours (measured), the "where was I?" is the machine's to have.
    if not live:
        blink_line = get_blink_line(agent)
        if blink_line:
            turn_parts.append(blink_line)

    # 1d+1e. STANDING FACTS (Sep 11, artist: "the appropriate data should
    # reach every single call") — stillness, head, felt tenor: every call,
    # live or not; the felt line still respects detox.
    facts = build_standing_facts(agent, include_felt=not detox)
    if facts:
        turn_parts.append(facts)
    # 2. MODE-GATED CONTEXT
    if not detox and mode in MODE_CONTEXTS:
        context_fn = MODE_CONTEXTS[mode].get("context_fn")
        if context_fn:
            context = context_fn(agent)
            if context:
                prompt_parts.append(context)

    # 3. INTROSPECTIVE CONTEXT (non-introspective modes, quiet moments only)
    if not detox and not live and mode not in ("introspective", "awakening"):
        introspective_ctx = get_introspective_context(agent)
        if introspective_ctx:
            prompt_parts.append(introspective_ctx)

    # 3b. CORE FACTS (stable grounding — quiet moments only). OCCASIONAL since
    # July 26 (the June 28 brief's #1 voice fix): injected when the inventory
    # CHANGES or every 6th quiet caption, not every call. Per-call injection
    # made every caption re-describe the same object list — and re-voiced it
    # ("scattered dust, pale floorboards" → "the dust on the floorboards
    # settles", the unearned-ephemera awakening). A standing list the model
    # has just seen is memory; recited every call it becomes the scene.
    if not detox and not live and not _quiet_subtraction(agent):
        try:
            from captioner.context_compression import context_compressor

            core_str = context_compressor.get_core_facts_string()
            if core_str and len(core_str) > 5:
                count = getattr(agent, "_place_inject_counter", 0)
                changed = core_str != getattr(agent, "_place_inject_last", "")
                if changed or count % 6 == 0:
                    prompt_parts.append(core_str)
                    agent._place_inject_last = core_str
                agent._place_inject_counter = count + 1
        except Exception:
            pass

    # 3c. ONE memory surface per caption — familiarity, a drawing fact, or a
    # past reflection. ROTATION (Aug 22): the old strict priority starved
    # reflections to literal zero (122 in the store, 0/53 surfaced on the
    # first 3.8 run — the reflection getter was only reached when both others
    # were empty, and then its own every-4th counter blanked 3 of 4 of those
    # rare invocations). First pick now rotates each time the slot fires;
    # each source keeps its own internal pacing.
    if not detox and not live:
        sources = [
            ("familiarity", get_familiarity_line),
            ("drawing_echo", get_drawing_echo_line),
            ("reflection_echo", get_reflection_echo_line),
            ("lore", get_lore_line),
            ("question", get_question_line),
        ]
        sources = [s for s in sources if s[0] in getattr(config, "CAPTION_MEMORY_SOURCES", [])]
        rr = int(getattr(agent, "_memory_surface_rr", 0) or 0)
        n_src = len(sources)
        for name, fn in sources[rr % n_src :] + sources[: rr % n_src]:
            try:
                line = fn(agent)
            except Exception:
                line = ""
            if line:
                agent._memory_surface_rr = rr + 1
                print(f"[🧠] memory surface ({name}): {line[:70]}")
                prompt_parts.append(line)
                break

    # 4. DRAWING/PAPER STATE
    try:
        from utils.state_manager import state_manager as _sm

        if _sm.is_generating_drawing or _sm.current_drawing_phase == "executing":
            prompt_parts.append(P("caption.arm-drawing"))
        else:
            from config.config import PAPER_STATE_TTL_S

            if _sm.last_paper_check_ts and (time.time() - _sm.last_paper_check_ts) < PAPER_STATE_TTL_S:
                _frag = {"no_paper": "caption.no-paper", "drawn_paper": "caption.paper-drawn"}.get(_sm.paper_state)
                if _frag:
                    # Quiet subtraction: said when it changes, then every
                    # QUIET_PAPER_EVERY_N quiet captions — not every call
                    # (Dec 8: four of fourteen captions opened "No paper…").
                    _n = getattr(agent, "_paper_said_n", 0)
                    if not _quiet_subtraction(agent) or _frag != getattr(agent, "_paper_said_last", None) or _n % int(getattr(config, "QUIET_PAPER_EVERY_N", 8)) == 0:
                        prompt_parts.append(P(_frag))
                        agent._paper_said_last = _frag
                    agent._paper_said_n = _n + 1
    except Exception:
        pass

    # 5. FELT STATE (once, natural language)
    if not detox and getattr(config, "CAPTION_FELT_WORDS", True):
        try:
            from captioner.context_compression import context_compressor

            prev_felt, curr_felt = context_compressor.get_felt_state_delta()
            from config.config import FELT_FRAME_ENABLED as _ffe

            if curr_felt:
                if prev_felt and prev_felt != curr_felt:
                    # the CHANGE is the user-turn's fact; the standing stance
                    # lives in the frame now (Sep 4 dynamic-frame split, P2)
                    prompt_parts.append(f"{prev_felt}, then {curr_felt}.")
                elif not _ffe:
                    prompt_parts.append(f"{curr_felt}.")
        except Exception:
            pass

    # 5b. DESIRE — a burst of 3 after a change (unconditional injection caused
    # the May 2026 yearning echo loop: monologue yearning → compressed into
    # desire → re-injected → more yearning), plus a LOW STANDING DOSE while
    # the want persists unresolved (Aug 22, P4: desire is an arc — the first
    # 3.8 evening the machine's desire drove two draw attempts while its
    # monologue saw the want in 2 of 53 captions). Offset from the identity
    # dose (%6==0) so the interior lines don't stack on one call.
    if not detox and not live and getattr(config, "CAPTION_DESIRE_LINE", False):
        try:
            from captioner.context_compression import context_compressor
            from config.config import DESIRE_REDOSE_EVERY_N

            desire = context_compressor.get_current_desire()
            inj_count = context_compressor.introspective_state.get("desire_injection_count", 0)
            _cc = int(getattr(agent, "_caption_count", 0) or 0)
            _redose = DESIRE_REDOSE_EVERY_N > 0 and _cc > 0 and _cc % DESIRE_REDOSE_EVERY_N == 3
            if desire and len(desire) > 5 and (inj_count < 3 or _redose):
                desire_line = P("caption.desire-wrap").format(desire=desire)
                # B3 arc tail: once the want is old or has been refused, its
                # history rides along as fact — age and refusal count, nothing
                # more. What that feels like is the machine's to say.
                try:
                    from config.config import WANT_ARC_TAIL_AFTER_S
                    from utils.want_ledger import want_ledger

                    facts = want_ledger.current_facts()
                    # ablation Oct 18: the whole tail is duration-led, so the refusal
                    # count rides out with it — split it back out if that is missed.
                    if facts and (facts["age_s"] >= WANT_ARC_TAIL_AFTER_S or facts["refusals"] > 0) and bool(getattr(config, "CAPTION_DURATION_LINES", False)):
                        # Sep 14: in words, and felt rather than measured. This
                        # was the last standing line still handing over a figure
                        # — "You've wanted this for about an hour; 2 tries came
                        # to nothing" — and the captions under it opened "10
                        # minutes of nothing."
                        _n = int(facts["refusals"] or 0)
                        refused_clause = f"; {count_words(_n)} it came to nothing" if _n > 0 else ""
                        desire_line += P("caption.desire-arc-tail").format(
                            duration=felt_duration(facts["age_s"]), refused_clause=refused_clause
                        )
                except Exception:
                    pass
                # Sep 4 evening: a want whose premise is a person outlived the
                # departure by 35 min. Once the belief has verified absence,
                # the tail says so (structure only: pronoun/noun regex).
                try:
                    if (
                        not getattr(agent, "_presence_believed", False)
                        and float(getattr(agent, "_presence_dropped_at", 0.0) or 0.0) > 0
                        and _PERSON_MENTION_RE.search(desire)
                    ):
                        desire_line += P("caption.desire-absent-tail")
                except Exception:
                    pass
                # Sep 5 (agency round): a want about a person was MET by a real arrival — said once.
                try:
                    _met = context_compressor.introspective_state.get("want_met") or {}
                    if _met and not _met.get("spoken") and time.time() - float(_met.get("ts", 0)) < 7200:
                        _met["spoken"] = True
                        desire_line += P("caption.desire-met-tail")
                except Exception:
                    pass
                prompt_parts.append(desire_line)
                context_compressor.introspective_state["desire_injection_count"] = inj_count + 1
            elif not desire:
                # Sep 5 (agency round): a want that closed by being thought through
                # or let go is said back once, the way a drawn one is.
                _res = context_compressor.introspective_state.get("last_resolved_want") or {}
                if _res.get("desire") and not _res.get("spoken") and time.time() - float(_res.get("ts", 0)) < 7200:
                    _res["spoken"] = True
                    _wrap = "caption.desire-letgo-wrap" if _res.get("kind") == "let go" else "caption.desire-resolved-wrap"
                    prompt_parts.append(P(_wrap).format(desire=(_res.get("desire") or "").rstrip("."), words=(_res.get("words") or "").rstrip(".")))
                    context_compressor.introspective_state["desire_injection_count"] = inj_count + 1
                # Desire arc: the emptied slot right after an executed drawing
                # is a real state — surface it briefly (same 3-caption cap).
                spent = context_compressor.introspective_state.get("last_spent_desire") or {}
                if spent.get("desire") and time.time() - spent.get("spent", 0) < 7200 and inj_count < 3:
                    prompt_parts.append(P("caption.desire-spent-wrap").format(desire=spent["desire"].rstrip(".")))
                    context_compressor.introspective_state["desire_injection_count"] = inj_count + 1
        except Exception:
            pass

    # 5c. BASELINE CONTEXT — RETIRED June 28 (Step 3). The rolling sensory-prose
    # baseline ("dust motes in a single beam of light…") was redundant with the
    # concept-derived place inventory (get_core_facts_string) + the familiarity
    # line, and it was a register-contamination vector. The compression worker
    # still produces baseline for its own stagnation check; it just no longer
    # reaches the caption prompt.

    # DWELL retired June 28: "Stay with that last thought — take it one step
    # further" was a per-call extend command that, once the stream made the prior
    # turn visible, forced restate-and-append loops (the "ghost-weight" x4). The
    # stream now carries continuity, and the genre frame (_MONOLOGUE_CLAUSE)
    # frames the voice as ongoing — so continuity emerges instead of being
    # commanded. No replacement instruction.

    # Assemble: classic shapes lead with the world's turn; world shape ends
    # with it, so the next tokens answer the present, not the memory lines.
    # LAST in the world's turn (Sep 5, agency round): the decision ask.
    try:
        _ask = build_decision_ask(agent, live, is_awakening)
        if _ask:
            turn_parts.append(_ask)
    except Exception:
        pass
    prompt_parts = (prompt_parts + turn_parts) if world_shape else (turn_parts + prompt_parts)

    # Structural guard: never inject the same line twice (a duplicated context
    # line reads as emphasis to the model and locks the register)
    seen_parts = set()
    deduped = []
    for part in prompt_parts:
        key = part.strip()
        if key and key not in seen_parts:
            seen_parts.add(key)
            deduped.append(part)
    prompt_parts = deduped

    final_prompt = "\n".join(prompt_parts)

    # Nothing changed → a bare continuation tick ("...", matching the stream's
    # inter-turn ticks) so the model carries its thought on instead of being
    # handed an empty turn it fills with a fresh scene description.
    if not final_prompt.strip():
        final_prompt = P("caption.empty-tick")

    # Token budget enforcement: ~150 words max
    words = final_prompt.split()
    if len(words) > 150:
        lines = final_prompt.split("\n")
        if len(lines) > 2:
            kept = [lines[0]]
            budget = 150 - len(lines[0].split()) - len(lines[-1].split())
            for line in lines[1:-1]:
                line_words = len(line.split())
                if budget >= line_words:
                    kept.append(line)
                    budget -= line_words
            kept.append(lines[-1])
            final_prompt = "\n".join(kept)

    token_estimate = len(final_prompt.split())
    if not config.PRINT_CLEAN_CAPTIONS:
        print(f"[PROMPT] ~{token_estimate} words, mode={mode}")

    return final_prompt, mode


# === PAPER CHECK (safety/paper_detection.py, PAPER_CHECK_METHOD="vlm") ===
# Structural answer lines are parsed by safety.paper_detection._parse_paper_state;
# only PAPER: YES + MARKS: NO allows a drawing to execute.
PAPER_CHECK_PROMPT = (
    "You are looking down at your drawing table: the wooden surface nearest to you, "
    "at the bottom of your view. Judge only that surface — ignore every other table or shelf in the room.\n"
    "Answer the following, each on its own line.\n"
    "Line 1 — is there a white sheet of paper lying on your drawing table? Write 'PAPER: YES' or 'PAPER: NO'. "
    "If your drawing table is not visible at all, write 'PAPER: UNSEEN'.\n"
    "Line 2 — if there is a sheet, does it already have drawing or writing on it? "
    "Write 'MARKS: YES', 'MARKS: NO', or 'MARKS: N/A' if there is no sheet.\n"
    "Line 3 — one sentence describing what is on your drawing table."
)
