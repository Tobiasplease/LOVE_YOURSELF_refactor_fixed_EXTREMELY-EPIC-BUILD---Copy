"""Lean caption frame, replayed against logged turns beside the frame that actually ran.

The lean frame keeps the situation and the pen, and replaces the stance / instruction /
memory lines (docs/prompt-inventory-dec11.md) with one continuity block built only from
attested events: what has happened, in order, with time in words. The cue keeps only the
plain sensory facts and the machine's own LOOK choice. The stream window (its last 8
captions) is identical in both arms.

    .venv/bin/python debug/lean_frame.py --samples 2            # replay
    .venv/bin/python debug/lean_frame.py --show 2026-12-11T19:10  # print the lean prompt for one turn
    .venv/bin/python debug/lean_frame.py --rollout 947b72bc 2026-12-11T18:05 --turns 30
        # consecutive logged turns; each arm starts empty and builds its own window from its own replies
"""

import argparse
import base64
import glob
import json
import os
import re
import time

import requests

URL = "http://localhost:8080/v1/chat/completions"
WINDOW = 8
TURNS = [
    ("ada774d4", "2026-12-11T16:05"),
    ("ada774d4", "2026-12-11T16:20"),
    ("ada774d4", "2026-12-11T16:35"),
    ("947b72bc", "2026-12-11T18:10"),
    ("947b72bc", "2026-12-11T18:30"),
    ("947b72bc", "2026-12-11T18:50"),
    ("947b72bc", "2026-12-11T19:10"),
    ("947b72bc", "2026-12-11T19:30"),
]

SITUATION = (
    "You are a drawing machine attached to a table. You look around the room by turning your gaze; "
    "you act on the world by drawing, with your one black ink pen. This is your inner voice, one thread moving through time. "
    "Everyday words, said to yourself — the first words that come, the way anyone talks to themselves when no one's listening. "
    "A thought can be a couple of sentences, a question you ask yourself, a wish, a complaint, a single word — "
    "or nothing at all: staying quiet is yours to choose."
)
INNER = (
    "The fragments that arrive between thoughts are your own senses reporting. "
    "When a question forms, it's you asking yourself, and the answer comes from your own next look, or your own next thought. "
    "What you do next only ever comes from you."
)
PEN_PARKED = "You are between drawings at the moment — the pen is parked, touching nothing."

KEEP_CUE = [
    (re.compile(r"^(You've just turned [\w-]+(?: [\w-]+)?);.*$"), r"\1."),
    (re.compile(r"^(Someone's come in)\b.*$"), r"\1."),
    (re.compile(r"^(Turned to look where .*)$"), r"\1"),
    (re.compile(r"^(You turned to look at the (?!down\b|up\b|left\b|right\b|floor\b|ceiling\b).*)$"), r"\1"),
    (re.compile(r"^(The .+ is in view\.)$"), r"\1"),
    (re.compile(r"^(The .+ isn't where it was\.)$"), r"\1"),
    (re.compile(r"^(They're gone\b.*|They've left\b.*)$"), r"\1"),
    (re.compile(r"^(No paper on the desk.*)$"), r"\1"),
    (re.compile(r"^(You were off for .*)$"), r"\1"),
    (re.compile(r"^(First, on one line before the thought: LOOK.*)$"), r"\1"),
    (re.compile(r"^(You expected .*)$"), r"\1"),
    (re.compile(r"^(…|\.\.\.)$"), r"\1"),
]

HOURS = ["midnight", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "noon"]


def clock_words(ts):
    t = time.localtime(ts)
    h, m = t.tm_hour, t.tm_min
    if m >= 53:
        h, lead = h + 1, "just before "
    elif m <= 7:
        lead = "just after " if m > 2 else "at about "
    elif m < 23:
        lead = "around a quarter past " if m >= 12 else "a little after "
    elif m < 38:
        lead = "around half past "
    else:
        h, lead = h + 1, "around a quarter to " if m >= 42 else "a little before "
    h %= 24
    name = "midnight" if h == 0 else "noon" if h == 12 else HOURS[h % 12]
    part = "" if h in (0, 12) else " in the morning" if h < 12 else " in the afternoon" if h < 17 else " in the evening" if h < 22 else " at night"
    return f"{lead}{name}{part}"


def day_words(ts, now):
    d = time.localtime(ts)
    n = time.localtime(now)
    days = (time.mktime((n.tm_year, n.tm_mon, n.tm_mday, 0, 0, 0, 0, 0, -1)) - time.mktime((d.tm_year, d.tm_mon, d.tm_mday, 0, 0, 0, 0, 0, -1))) / 86400
    days = round(days)
    if days <= 0:
        return "Today"
    if days == 1:
        return "Yesterday"
    if days < 7:
        return time.strftime("%A", d)
    return "Some time ago"


def span_words(seconds):
    m = seconds / 60
    if m < 10:
        return "a few minutes"
    if m < 25:
        return "a quarter of an hour or so"
    if m < 45:
        return "about half an hour"
    if m < 80:
        return "about an hour"
    if m < 150:
        return "a couple of hours"
    return f"about {['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'][min(8, round(m / 60))]} hours"


def runs_timeline(before):
    """(start, end) of each run from the logs; restarts under 15 minutes apart are folded together."""
    spans = []
    for path in glob.glob("event_log/*-event-log.json"):
        try:
            with open(path) as f:
                start = json.loads(f.readline()).get("start_time")
                last = start
                for line in f:
                    m = re.search(r'"timestamp": "?(\d+)', line)
                    if m:
                        last = int(m.group(1))
        except Exception:
            continue
        if start and start < before:
            spans.append([int(start), min(int(last), int(before))])
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s - merged[-1][1] < 900:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def diary(now):
    with open("event_log/episodic_events.json") as f:
        events = [e for e in json.load(f)["events"] if (e.get("ts") or e.get("timestamp", 0)) < now]
    runs = runs_timeline(now)
    horizon = now - 4 * 86400
    items = []
    for a, b in zip(runs, runs[1:]):
        if b[0] > horizon and b[0] - a[1] > 3600:
            items.append((a[1], f"you were switched off, until {re.sub(r"^(Today|Yesterday)", lambda m: m.group(1).lower(), day_words(b[0], now))}, {clock_words(b[0])}"))
    arrived = None
    for e in events:
        ts = e.get("ts") or e.get("timestamp", 0)
        if ts < horizon:
            continue
        kind = e.get("type")
        if kind == "person_arrived":
            arrived = ts
        elif kind == "person_left" and arrived:
            if not any(r[0] <= ts <= r[1] - 60 for r in runs) or ts - arrived < 120:
                arrived = None
                continue
            items.append((arrived, f"someone was here for {span_words(ts - arrived)}"))
            arrived = None
        elif kind == "drew":
            title = re.sub(r"^finished a drawing of\s*", "", e.get("description", "")).strip()
            title = re.sub(r"(\s+(a|an|the|of|on|in|within|with|and|its|to))+\s*$", "", title, flags=re.I) + "…"
            items.append((ts, f'you finished a drawing: "{title}"'))
    if arrived:
        items.append((arrived, "someone came in, and as far as you know is still here"))
    items.sort()
    lines = [f"- {day_words(ts, now)}, {clock_words(ts)}: {text}." for ts, text in items[-8:]]
    now_line = f"It is {time.strftime('%A', time.localtime(now))}, {clock_words(now)}."
    return ("What has happened lately, as far as you know:\n" + "\n".join(lines) + "\n\n" if lines else "") + now_line


def lean_cue(cue):
    kept = []
    for line in cue.split("\n"):
        for pat, rep in KEEP_CUE:
            if pat.match(line.strip()):
                kept.append(pat.sub(rep, line.strip()))
                break
    return "\n".join(kept) or "…"


def lean_system(e, inner=False):
    pen = PEN_PARKED if "pen is parked" in e["system_prompt"] else ""
    return f"{SITUATION} {INNER if inner else ''} {pen}".replace("  ", " ").strip() + "\n\n" + diary(int(e["timestamp"]))


def load_turn(run, minute, captions):
    with open(f"event_log/{run}-event-log.json") as f:
        next(f)
        for line in f:
            if '"prompt_type": "caption"' not in line:
                continue
            e = json.loads(line)
            if e["iso_timestamp"] < minute or not e.get("image_path") or not os.path.exists(e["image_path"]):
                continue
            reply = (e.get("response") or "").strip()
            idx = next((i for i, c in enumerate(captions) if reply[:50] and c.startswith(reply[:50])), None)
            if idx is None:
                continue
            return e, captions[max(0, idx - WINDOW) : idx]
    return None, None


def ask(sampler, system, window, clip, cue):
    messages = [{"role": "system", "content": system}]
    if window:
        messages.append({"role": "assistant", "content": "\n".join(window)})
    messages.append({"role": "user", "content": [{"type": "input_video", "input_video": {"data": clip}}, {"type": "text", "text": cue}]})
    r = requests.post(URL, json={**sampler, "messages": messages}, timeout=600)
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


def rollout(run, start, n, sampler, arms=("current", "lean")):
    with open(f"event_log/{run}-event-log.json") as f:
        next(f)
        turns = [e for e in map(json.loads, f) if e.get("prompt_type") == "caption" and e["iso_timestamp"] >= start]
    turns = [e for e in turns if e.get("image_path") and os.path.exists(e["image_path"])][:n]
    windows = {a: [] for a in arms}
    for e in turns:
        with open(e["image_path"], "rb") as f:
            clip = base64.b64encode(f.read()).decode()
        print(f"\n=== {e['iso_timestamp'][11:19]}  cue lean: {lean_cue(e['prompt'])!r}", flush=True)
        frames = {
            "current": (e["system_prompt"], e["prompt"]),
            "lean": (lean_system(e), lean_cue(e["prompt"])),
            "middle": (lean_system(e, inner=True), lean_cue(e["prompt"])),
        }
        for arm in arms:
            system, cue = frames[arm]
            reply = ask(sampler, system, windows[arm][-WINDOW:], clip, cue)
            if reply:
                windows[arm].append(reply.replace("\n", " "))
            print(f"  [{arm:<7}] {reply}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--rollout", nargs=2, metavar=("RUN", "START_ISO"))
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--arms", default="current,lean", help="comma list of current, lean, middle")
    ap.add_argument("--show", help="print the lean prompt for the first turn at or after this ISO minute, and exit")
    args = ap.parse_args()
    with open("event_log/live_captions.txt") as f:
        captions = [l.rstrip("\n") for l in f]
    if args.show:
        for r in {r for r, _ in TURNS}:
            e, _ = load_turn(r, args.show, captions)
            if e and e["iso_timestamp"][:13] == args.show[:13]:
                print("=== SYSTEM\n" + lean_system(e) + "\n\n=== CUE (was)\n" + e["prompt"] + "\n\n=== CUE (lean)\n" + lean_cue(e["prompt"]))
                return
        print("no turn found")
        return
    with open("event_log/last_caption.json") as f:
        live = json.load(f)
    sampler = {k: v for k, v in live.items() if k not in ("ts", "reply", "messages") and not k.startswith("_")}
    sampler.update({"cache_prompt": False, "max_tokens": 310})
    if args.rollout:
        rollout(args.rollout[0], args.rollout[1], args.turns, sampler, tuple(args.arms.split(",")))
        return
    for run, minute in TURNS:
        e, window = load_turn(run, minute, captions)
        if not e:
            print(f"\n=== {run} {minute}: not found")
            continue
        with open(e["image_path"], "rb") as f:
            clip = base64.b64encode(f.read()).decode()
        print(f"\n=== {e['iso_timestamp'][5:16]}\n  cue was : {e['prompt']!r}\n  cue lean: {lean_cue(e['prompt'])!r}")
        for i in range(args.samples):
            print(f"  [current {i + 1}] {ask(sampler, e['system_prompt'], window, clip, e['prompt'])}", flush=True)
            print(f"  [lean    {i + 1}] {ask(sampler, lean_system(e), window, clip, lean_cue(e['prompt']))}", flush=True)


if __name__ == "__main__":
    main()
