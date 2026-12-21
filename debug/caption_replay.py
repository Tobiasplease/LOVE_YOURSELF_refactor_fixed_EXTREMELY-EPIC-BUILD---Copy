"""Replay the last caption request (event_log/last_caption.json + its clip) under variant settings.

Same page, same clip, N samples per arm, printed side by side with the hidden thinking.
Talks to llama-server directly; the live run's logs are untouched.

    .venv/bin/python debug/caption_replay.py --samples 3
"""

import argparse
import base64
import copy
import glob
import json
import os

import requests

URL = os.getenv("LLAMA_SERVER_URL", "http://localhost:8080") + "/v1/chat/completions"
DUMP = "event_log/last_caption.json"


def thinking_off(p):
    p["chat_template_kwargs"] = {"enable_thinking": False}
    p.pop("reasoning_budget_tokens", None)
    p.pop("reasoning_budget_message", None)
    p["max_tokens"] = 110


def window(n):
    def edit(p):
        for m in p["messages"]:
            if m["role"] == "assistant" and isinstance(m["content"], str):
                m["content"] = "\n".join(m["content"].split("\n")[-n:])

    return edit


def room(p):
    p["reasoning_budget_tokens"] = 600
    p["max_tokens"] = 710


ARMS = {
    "A as-is": lambda p: None,
    "B thinking off": thinking_off,
    "C window 3": window(3),
    "D thinking room": room,
}


def clip_for(dump_path):
    """The clip saved just before the dumped request: newest clip older than the dump."""
    t = os.path.getmtime(dump_path)
    clips = [c for c in glob.glob("event_log/*-images/clip_*.mp4") if os.path.getmtime(c) <= t]
    return max(clips, key=os.path.getmtime)


def build(dump, clip_b64):
    payload = {k: v for k, v in dump.items() if k not in ("ts", "reply", "messages") and not k.startswith("_")}
    payload["cache_prompt"] = False
    messages = []
    for m in dump["messages"]:
        content = m["content"]
        if isinstance(content, list):
            content = [{"type": "input_video", "input_video": {"data": clip_b64}} if c.get("omitted") else c for c in content]
        messages.append({"role": m["role"], "content": content})
    payload["messages"] = messages
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()
    with open(DUMP) as f:
        dump = json.load(f)
    clip = clip_for(DUMP)
    with open(clip, "rb") as f:
        clip_b64 = base64.b64encode(f.read()).decode()
    print(f"request {dump['ts']}  clip {clip}\nlive reply: {dump['reply']}\n")
    base = build(dump, clip_b64)
    for name, edit in ARMS.items():
        print(f"\n######## {name}")
        for i in range(args.samples):
            p = copy.deepcopy(base)
            edit(p)
            r = requests.post(URL, json=p, timeout=600)
            r.raise_for_status()
            choice = r.json()["choices"][0]
            msg = choice["message"]
            think = (msg.get("reasoning_content") or "").strip().replace("\n", " ")
            print(f"--- {i + 1} [{choice.get('finish_reason')}]")
            if think:
                print(f"  think: {think[-300:]}")
            print(f"  reply: {(msg.get('content') or '').strip()}")


if __name__ == "__main__":
    main()
