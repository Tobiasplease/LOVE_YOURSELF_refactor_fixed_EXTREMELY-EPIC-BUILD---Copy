#!/usr/bin/env python3
"""Complete memory reset — wipe everything the machine has accumulated.

Covers ALL persistent memory (June 2026 audit; re-audited Aug 1 2026):
  - machine_identity.json   persona (core_facts.self), desires, beliefs, journal
  - chromadb/               concepts, observations, reflections
  - drawing_memory.json     past drawing summaries
  - durable_ledger.json     cross-day facts  (MISSED until Aug 1)
  - episodic_events.json    arrivals/departures/drew  (MISSED until Aug 1)
  - activation_snapshot.json visualizer state  (MISSED until Aug 1)
  - system_state.json, lifetime_state.json, last_session.txt, last_caption.txt
  - live_captions.txt       running caption mirror
  - lore_ledger.json, want_ledger.json, mind_thread.json, entity_ledger.json,
    effigy_memory.json, presence_arrivals.json, drawing_drive.json
                            (all MISSED until Dec 8 — the lore ledger alone held
                            619 threads and the self-name, and would have seeded
                            the "blank" machine through the identity dose)

Kept on purpose: vocab_promotion.json and spatial_registry.json (the room's
object vocabulary and positions — perception, not story) and every calibration
file (body_schema, arm_*, gaze/motor directions, camera_settings). EXCEPT
(Dec 18): terms the vocabulary learned from the monologue (origin
"monologue") are the old voice's words, not the room's. "kid" and "striped
sweater" were promoted that way and the detector then "saw a kid" and handed
it back to a blank machine through the unnamed-object and view-time lines.
They are pruned from both files; audit-confirmed terms stay. A real object
among them re-promotes once the new voice names it.

The three MISSED stores all postdate the June audit. Leaving the durable
ledger behind was the consequential one — it survives a "complete" reset and
its facts re-promote into the reflection frame, so a supposedly blank machine
resumed asserting the identity it was wiped to forget.

STOP machine.py before running this — on shutdown it writes a journal entry
and re-saves identity, which would partially undo the reset.

Usage:
    python debug/force_memory_reset.py           # asks for confirmation
    python debug/force_memory_reset.py --yes     # no confirmation
    python debug/force_memory_reset.py --backup  # move aside instead of delete
"""

import os
import shutil
import subprocess
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import MOOD_SNAPSHOT_FOLDER


def _prune_voice_vocabulary(backup: bool, suffix: str) -> None:
    """Drop monologue-promoted terms from the vocabulary and the spatial map."""
    import json

    vocab_path = os.path.join(MOOD_SNAPSHOT_FOLDER, "vocab_promotion.json")
    reg_path = os.path.join(MOOD_SNAPSHOT_FOLDER, "spatial_registry.json")
    if not os.path.exists(vocab_path):
        return
    with open(vocab_path) as f:
        vocab = json.load(f)
    voice = {p["term"] for p in vocab.get("promoted", []) if p.get("origin") == "monologue"}
    if not voice:
        print("Vocabulary: no monologue-promoted terms")
        return
    for path in (vocab_path, reg_path):
        if os.path.exists(path):
            shutil.copy2(path, f"{path}.{suffix}")
    vocab["promoted"] = [p for p in vocab["promoted"] if p["term"] not in voice]
    vocab.setdefault("history", []).append({"event": "reset_prune", "terms": sorted(voice), "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2)
    print(f"Vocabulary: pruned {len(voice)} monologue-promoted terms: {', '.join(sorted(voice))}")
    if os.path.exists(reg_path):
        with open(reg_path) as f:
            reg = json.load(f)
        gone = [t for t in list(reg.get("entries", {})) if t in voice]
        for t in gone:
            del reg["entries"][t]
        with open(reg_path, "w") as f:
            json.dump(reg, f, indent=2)
        print(f"Spatial registry: removed {len(gone)} of their entries")
    if not backup:
        print(f"  (copies kept as *.{suffix})")


def force_memory_reset(backup: bool = False):
    print("Complete Memory Reset" + (" (backup mode — moving aside, not deleting)" if backup else ""))
    print("=" * 50)
    print(f"Memory root: {MOOD_SNAPSHOT_FOLDER}\n")

    files = [
        "machine_identity.json",
        "drawing_memory.json",
        "durable_ledger.json",
        "episodic_events.json",
        "activation_snapshot.json",
        "system_state.json",
        "lifetime_state.json",
        "last_session.txt",
        "last_caption.txt",
        "live_captions.txt",
        "lore_ledger.json",
        "want_ledger.json",
        "mind_thread.json",
        "entity_ledger.json",
        "effigy_memory.json",
        "presence_arrivals.json",
        "drawing_drive.json",
    ]
    dirs = [
        "chromadb",
    ]
    # The durable ledger resolves relative to the repo root, not the memory
    # root (captioner/durable_ledger.py) — check both so a non-default
    # MOOD_SNAPSHOT_FOLDER can't leave it behind.
    extra = [os.path.join("event_log", "durable_ledger.json")]

    suffix = time.strftime("wipe-bak-%Y%m%d_%H%M%S")
    removed = 0

    def _clear(path, label):
        nonlocal removed
        if backup:
            shutil.move(path, f"{path}.{suffix}")
            print(f"Moved aside: {label} -> {os.path.basename(path)}.{suffix}")
        elif os.path.isdir(path):
            shutil.rmtree(path)
            print(f"Removed directory: {label}/")
        else:
            os.remove(path)
            print(f"Removed: {label}")
        removed += 1

    for name in files:
        path = os.path.join(MOOD_SNAPSHOT_FOLDER, name)
        if os.path.exists(path):
            _clear(path, name)
        else:
            print(f"Not found (already clean): {name}")

    for name in dirs:
        path = os.path.join(MOOD_SNAPSHOT_FOLDER, name)
        if os.path.isdir(path):
            _clear(path, name)
        else:
            print(f"Not found (already clean): {name}/")

    _prune_voice_vocabulary(backup, suffix)

    for path in extra:
        if os.path.exists(path) and os.path.abspath(path) != os.path.abspath(os.path.join(MOOD_SNAPSHOT_FOLDER, os.path.basename(path))):
            _clear(path, path)

    print("\n" + "=" * 50)
    if removed:
        print(f"SUCCESS: cleared {removed} items. Next startup is a true first awakening:")
        print("- no persona ('What you've come to know about yourself' line absent)")
        print("- no desires, beliefs, journal, core facts")
        print("- no concepts/observations/reflections in ChromaDB")
        print("- no durable facts, no episodic arrivals, no drawing history")
        print("- no last thought; FIRST_AWAKENING_PROMPT path will be used")
    else:
        print("INFO: nothing to clear (already clean)")
    print("=" * 50)


if __name__ == "__main__":
    # Dec 8: this ran once under a live machine. Refuse, like clear_sticky_slots.
    _probe = subprocess.run(["pgrep", "-f", "python machine.py"], capture_output=True, text=True)
    _alive = [p for p in _probe.stdout.split() if p.strip() and int(p) != os.getpid()]
    if _alive:
        print(f"REFUSING: machine.py is running (pid {', '.join(_alive)}) — its shutdown save would undo the reset.")
        sys.exit(1)
    backup = "--backup" in sys.argv
    if "--yes" not in sys.argv:
        verb = "moves aside" if backup else "PERMANENTLY wipes"
        answer = input(f"This {verb} ALL accumulated memory. Type 'yes' to continue: ")
        if answer.strip().lower() != "yes":
            print("Aborted.")
            sys.exit(1)
    force_memory_reset(backup=backup)
