"""Replay logged caption turns against whatever model llama-server has loaded, for model A/B.

Each turn is rebuilt from the event log (system prompt, cue, clip) plus the 8 captions
before it in live_captions.txt as the stream window, with the sampler settings of the
live request in event_log/last_caption.json. Run once per loaded model with a label;
prompt_tokens is printed so a model that silently drops the clip shows up.

    .venv/bin/python debug/model_ab.py --label base --samples 2
"""

import argparse
import base64
import json

import requests

URL = "http://localhost:8080/v1/chat/completions"
WINDOW = 8
MEMORY_LINES = ("A thought you've been developing", "From ", "Preoccupied with")
TURNS = [
    ("ada774d4", "2026-12-11T16:02"),
    ("ada774d4", "2026-12-11T16:07"),
    ("ada774d4", "2026-12-11T16:24"),
    ("ada774d4", "2026-12-11T16:37"),
    ("7cee4e8f", "2026-12-11T17:00"),
    ("aac35505", "2026-12-08T21:42"),
    ("aac35505", "2026-12-08T21:48"),
]


def load_turn(run, minute, captions):
    with open(f"event_log/{run}-event-log.json") as f:
        next(f)
        for line in f:
            if '"prompt_type": "caption"' not in line:
                continue
            e = json.loads(line)
            if not e["iso_timestamp"].startswith(minute):
                continue
            reply = (e.get("response") or "").strip()
            idx = next((i for i, c in enumerate(captions) if reply[:50] and c.startswith(reply[:50])), None)
            if idx is None or not e.get("image_path"):
                continue
            return e, captions[max(0, idx - WINDOW) : idx]
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--strip-memory", action="store_true", help="drop the cue lines that bring back old thoughts")
    args = ap.parse_args()
    with open("event_log/live_captions.txt") as f:
        captions = [l.rstrip("\n") for l in f]
    with open("event_log/last_caption.json") as f:
        live = json.load(f)
    sampler = {k: v for k, v in live.items() if k not in ("ts", "reply", "messages") and not k.startswith("_")}
    sampler["cache_prompt"] = False
    sampler["max_tokens"] = 310  # the full beat; the last live request may have been a scaled-down short one
    for run, minute in TURNS:
        e, window = load_turn(run, minute, captions)
        if not e:
            print(f"\n=== {run} {minute}: not found")
            continue
        with open(e["image_path"], "rb") as f:
            clip = base64.b64encode(f.read()).decode()
        messages = [{"role": "system", "content": e["system_prompt"]}]
        if window:
            messages.append({"role": "assistant", "content": "\n".join(window)})
        cue = e["prompt"]
        if args.strip_memory:
            cue = "\n".join(l for l in cue.split("\n") if not l.startswith(MEMORY_LINES)) or "..."
        messages.append({"role": "user", "content": [{"type": "input_video", "input_video": {"data": clip}}, {"type": "text", "text": cue}]})
        print(f"\n=== {e['iso_timestamp'][5:16]}  cue: {cue[:160]!r}")
        print(f"  live: {(e.get('response') or '').strip()[:400]}")
        for i in range(args.samples):
            r = requests.post(URL, json={**sampler, "messages": messages}, timeout=600)
            r.raise_for_status()
            d = r.json()
            msg = d["choices"][0]["message"]
            think = (msg.get("reasoning_content") or "").strip().replace("\n", " ")
            print(f"  --- {args.label} {i + 1} [{d['choices'][0].get('finish_reason')}, prompt_tokens {d.get('usage', {}).get('prompt_tokens')}]")
            print(f"    think: …{think[-250:]}")
            print(f"    reply: {(msg.get('content') or '').strip()}", flush=True)


if __name__ == "__main__":
    main()
