#!/usr/bin/env python3
"""
Does the surface form of the stored window decide the form of the next caption?
(Dec 21 2026)

Replays the last caption request (event_log/last_caption.json) against the
running llama-server with one still image, swapping only the assistant turn
that carries the machine's own recent lines, and counts doubled marks, questions
and lowercase openings in what comes back.

    python debug/test_stream_form.py                 # the live window, raw vs single marks
    python debug/test_stream_form.py <run_id> [mode] # the last 8 lines of that run (optionally one caption mode)

Dec 21 result, 6 samples an arm: the drawing-watch window of run d6b7d6fb gave
7 doubled marks and 15 questions; the same text with single marks gave 0 and 6.
"""
import base64
import glob
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "event_log")
URL = os.getenv("LLAMA_SERVER_URL", "http://localhost:8080") + "/v1/chat/completions"
KEEP = (
    "cache_prompt chat_template_kwargs temperature top_p min_p repeat_penalty dry_multiplier dry_base dry_allowed_length dry_penalty_last_n presence_penalty"
).split()


def single_marks(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", re.sub(r"([?!])[?!]+", r"\1", text))


def main() -> None:
    request = json.load(open(os.path.join(LOG, "last_caption.json")))
    window = request["messages"][1]["content"]
    if len(sys.argv) > 1:
        mode = sys.argv[2] if len(sys.argv) > 2 else None
        rows = [json.loads(line) for line in open(os.path.join(LOG, f"{sys.argv[1]}-event-log.json")) if '"type": "caption"' in line]
        window = "\n".join(r["caption"] for r in rows if r.get("caption") and (mode is None or r.get("mode") == mode))
        window = "\n".join(window.split("\n")[-8:])
    frames = [p for p in glob.glob(os.path.join(LOG, "*-images", "mood_*.jpg")) if "closelook" not in p]
    image = base64.b64encode(open(max(sorted(frames, key=os.path.getmtime)[-40:], key=os.path.getsize), "rb").read()).decode()
    sampling = {k: request[k] for k in KEEP if k in request}

    def ask(stream: str, seed: int) -> str:
        user = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}, {"type": "text", "text": "..."}]
        body = dict(sampling, max_tokens=110, seed=seed)
        body["messages"] = [request["messages"][0], {"role": "assistant", "content": stream}, {"role": "user", "content": user}]
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]["content"]

    for name, stream in (("as stored", window), ("single marks", single_marks(window))):
        out = [ask(stream, 200 + i) for i in range(6)]
        text = " ".join(out)
        words = max(1, len(text.split()))
        print(
            f"\n{name}: doubled marks {len(re.findall(r'[?!]{2,}', text))}, questions {text.count('?')}, "
            f"sentence marks per 100 words {len(re.findall(r'[.?!]+', text)) * 100 / words:.1f}, "
            f"lowercase openings {sum(1 for x in out if x.lstrip('. ')[:1].islower())}/6"
        )
        for x in out[:2]:
            print("   -", x[:220].replace("\n", " / "))


if __name__ == "__main__":
    main()
