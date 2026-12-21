#!/usr/bin/env python3
"""Quick read of one run's voice: does it wonder, want, ask — or inventory?

    python debug/voice_scan.py              # newest run
    python debug/voice_scan.py --run ce776e46
    python debug/voice_scan.py --since 16:36 --tail 20

Counts over stored captions (the stream), plus what the caption turns carried,
so a prompt change can be judged against the output it was meant to move.
Dec 8: written while iterating the quiet subtraction / caption thinking.
"""

import argparse
import collections
import glob
import json
import os
import re

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "event_log")

MARKERS = {
    "questions (?)": r"\?",
    "wonder": r"\bwonder",
    "I want / I wish": r"\bI (?:want|wish)\b",
    "maybe / perhaps": r"\b(?:maybe|perhaps)\b",
    "remember / earlier": r"\b(?:remember|earlier|before)\b",
    "I feel / I think": r"\bI (?:feel|think)\b",
    "gaze narration": r"\b(?:right side|left side|looking (?:this way|up|down|left|right)|turn(?:ed|ing)? (?:left|right|up))\b|^(?:Up|Left|Right)\b",
    "paper / pen parked": r"\bno paper\b|\bpen (?:is |stays |still )?parked\b",
}
TURN_LINES = {
    "gaze line": r"You're looking|You've just turned|Turned to look",
    "paper line": r"No paper on the desk|paper on the desk",
    "inventory": r"^[a-z][a-z ]+(?:, [a-z][a-z ]+){3,}\.",
    "LOOK/EXPECT ask": r"LOOK —",
    "loop fact": r"several times",
}


def events(path):
    with open(path) as f:
        for line in f:
            if line.startswith("{"):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--since", help="HH:MM, same day as the run")
    ap.add_argument("--tail", type=int, default=12)
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(LOG_DIR, "*-event-log.json")), key=os.path.getmtime)
    if args.run:
        paths = [p for p in paths if os.path.basename(p).startswith(args.run)]
    path = paths[-1]
    caps, calls = [], []
    for e in events(path):
        t = (e.get("iso_timestamp") or "")[11:16]
        if args.since and t < args.since:
            continue
        if e.get("type") == "caption" and e.get("stored") != "False" and e.get("stored") is not False and e.get("caption"):
            caps.append(e)
        elif e.get("type") == "llm_api_call" and e.get("prompt_type") in ("caption", "caption_reroute"):
            calls.append(e)
    text = [c["caption"] for c in caps]
    print(f"{os.path.basename(path)[:8]}  {len(caps)} captions, {len(calls)} caption calls")
    if not caps:
        return
    words = sorted(len(t.split()) for t in text)
    print(f"words per caption: median {words[len(words) // 2]}, max {words[-1]}")
    print("\nin the voice (captions containing):")
    for name, pat in MARKERS.items():
        n = sum(1 for t in text if re.search(pat, t, re.I | re.M))
        print(f"  {name:22} {n:3d}  ({100 * n // len(text)}%)")
    print("\nin the caption turns (calls carrying):")
    for name, pat in TURN_LINES.items():
        n = sum(1 for c in calls if re.search(pat, c.get("prompt") or "", re.M))
        print(f"  {name:22} {n:3d}  ({100 * n // max(1, len(calls))}%)")
    ends = collections.Counter(re.split(r"(?<=[.!?])\s+", (c.get("system_prompt") or "").strip())[-1][:60] for c in calls)
    print("\nelicitations:", "; ".join(f"{v}× {k}" for k, v in ends.most_common(5)))
    print(f"\nlast {args.tail}:")
    for c in caps[-args.tail :]:
        print(f"- {c['iso_timestamp'][11:19]} | {c['caption'].strip()}")


if __name__ == "__main__":
    main()
