"""Replay logged reflection distillations with alternative WANT / RESOLVED wording.

Takes the exact distill prompts a run logged, swaps the two slot lines, and asks
the loaded model again — side by side with what the run actually produced.
Talks to llama-server directly so nothing lands in the live event log.

    .venv/bin/python debug/want_replay.py 97d79fe1 69de8172
    .venv/bin/python debug/want_replay.py --reflect   # regenerate the reflections without the audit question first
"""

import json
import os
import re
import sys

import requests

URL = os.getenv("LLAMA_SERVER_URL", "http://localhost:8080") + "/v1/chat/completions"

OLD_WANT = "WANT — one plain thing you want (if any).\n"
OLD_RESOLVED = "RESOLVED — if that want has been answered, met, thought through, or let go, say how in a few plain words — or 'none'.\n"

VARIANTS = {
    "blunt": {
        OLD_WANT: 'WANT — something you want and don\'t have. Start with "I want".\n',
        OLD_RESOLVED: "RESOLVED — only if something actually happened that answered that want, or you gave up on it: say what — or 'none'. "
        "Thinking about it doesn't count.\n",
    },
}


def slot(text, name):
    m = re.search(rf"^{name}\s*[—:-]\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


AUDIT = "Where did you assume something the record doesn't show? "

REFLECT_ARMS = {
    "no-audit": lambda p: p.replace(AUDIT, ""),
    "no-audit+ask": lambda p: p.replace(AUDIT, "").replace(
        "not a re-telling of the last one.", "not a re-telling of the last one. And what do you want?"
    ),
}


def ask(system, prompt, temperature=0.3, max_tokens=110, top_p=None):
    payload = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    r = requests.post(URL, json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def swap_reflection(distill_prompt, reflection):
    head, _, rest = distill_prompt.partition('Here is a reflection you just had:\n"')
    _, _, tail = rest.partition('"\n\n')
    return f'{head}Here is a reflection you just had:\n"{reflection[:1500]}"\n\n{tail}'


def reflect_mode(run_ids):
    """Regenerate each reflection with the audit question removed, then distill it with the blunt slots."""
    for run_id in run_ids:
        with open(f"event_log/{run_id}-event-log.json") as f:
            next(f)
            events = [e for e in map(json.loads, f) if e.get("prompt_type") in ("reflection", "reflection_distill")]
        pairs = [(a, b) for a, b in zip(events, events[1:]) if a["prompt_type"] == "reflection" and b["prompt_type"] == "reflection_distill"]
        for refl, dist in pairs:
            print(f"\n=== {refl['iso_timestamp'][5:16]}")
            print(f"  logged        WANT: {slot(dist['response'], 'WANT')}")
            for arm, edit in REFLECT_ARMS.items():
                text = ask(refl["system_prompt"], edit(refl["prompt"]), temperature=0.75, max_tokens=320, top_p=0.9).strip().strip('"')
                prompt = swap_reflection(dist["prompt"], text)
                for old, new in VARIANTS["blunt"].items():
                    prompt = prompt.replace(old, new)
                out = ask(dist["system_prompt"], prompt)
                print(f"  {arm:<13} WANT: {slot(out, 'WANT')}")
                print(f"  {arm:<13} RESOLVED: {slot(out, 'RESOLVED')}")
                print(f"  {arm:<13} ends: …{text[-260:]}")
            sys.stdout.flush()


def main(run_ids):
    for run_id in run_ids:
        with open(f"event_log/{run_id}-event-log.json") as f:
            next(f)
            calls = [e for e in map(json.loads, f) if e.get("prompt_type") == "reflection_distill"]
        for e in calls:
            print(f"\n=== {e['iso_timestamp'][5:16]}")
            print(f"  logged   WANT: {slot(e['response'], 'WANT')}")
            print(f"  logged   RESOLVED: {slot(e['response'], 'RESOLVED')}")
            for name, swaps in VARIANTS.items():
                prompt = e["prompt"]
                for old, new in swaps.items():
                    prompt = prompt.replace(old, new)
                out = ask(e["system_prompt"], prompt)
                print(f"  {name:<8} WANT: {slot(out, 'WANT')}")
                print(f"  {name:<8} RESOLVED: {slot(out, 'RESOLVED')}")
            sys.stdout.flush()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--reflect":
        reflect_mode(args[1:] or ["97d79fe1", "69de8172"])
    else:
        main(args or ["97d79fe1", "69de8172"])
