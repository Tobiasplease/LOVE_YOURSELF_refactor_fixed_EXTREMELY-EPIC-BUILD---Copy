#!/usr/bin/env python3
"""The lean mind — a clone of the monologue with no body, built to test
whether a full rewrite could develop where the year-old system went stationary.

  WAKE    two beats, as the main system's awakening: a first thought with the
          eyes still closed, then the eyes open and it checks what it
          remembered against what is there. The awakening opens the first
          scene, so the voice begins from waking, not from the assistant.
  SCENES  a short real conversation with the room. The room's turn is the
          image and a plain statement of time; the mind's turn is its reply,
          kept as a real assistant turn so the voice carries. A scene ends
          after a few exchanges, or early when its replies start repeating
          each other; the next opens with the last exchange as a bridge.
          Its own words can never pile up (self-conditioning: the share of
          its own text in context is what drags it to a fixed point).
  NOTES   append-only, raw, never summarised. Summaries of summaries contract.
  PAGE    one page the mind keeps, rewritten every ~45 min by a slow pass with
          thinking on, from raw notes, one stretch from far back, and its own
          older pages. It reaches the look dated, as something written
          earlier, never as a description of what the mind is.

Every prompt is live-editable from the panel (clone/ui.py, localhost:8810).
docs/lean-mind-clone.md has the why and the measurements.

    ./clone/run_clone.sh                 # refuses while machine.py runs
    python debug/diary_metrics.py --log-dir clone/state
"""

import base64
import datetime
import difflib
import json
import os
import random
import re
import signal
import sys
import threading
import time
import uuid

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STATE = os.getenv("CLONE_STATE_DIR", os.path.join(HERE, "state"))
SERVER = os.getenv("LLAMA_SERVER_URL", "http://localhost:8080")

CAMERA_INDEX = int(os.getenv("CLONE_CAMERA_INDEX", 0))
# The sensor's full MJPG mode, sent as captured: 80×45 = 3600 vision tokens at
# 32 px per token. Dec 8: both systems had opened it at 1280×720 YUYV — a
# quarter of the pixels — and a sculpted head on a shelf got ~9 tokens.
CAPTURE_W, CAPTURE_H = int(os.getenv("CLONE_CAPTURE_W", 2560)), int(os.getenv("CLONE_CAPTURE_H", 1440))
IMAGE_W, IMAGE_H = int(os.getenv("CLONE_IMAGE_W", CAPTURE_W)), int(os.getenv("CLONE_IMAGE_H", CAPTURE_H))
# Earlier room turns inside a scene ride as small pictures: ~144 tokens each,
# enough to see what moved between turns without the context filling up.
THUMB_W, THUMB_H = 512, 288

MIN_GAP_S = float(os.getenv("CLONE_MIN_GAP_S", 15))
QUIET_GAP_START_S = float(os.getenv("CLONE_QUIET_GAP_START_S", 60))
QUIET_GAP_MAX_S = float(os.getenv("CLONE_QUIET_GAP_MAX_S", 1200))
CHANGE_THRESHOLD = float(os.getenv("CLONE_CHANGE_THRESHOLD", 6.0))

EDIT_EVERY_S = float(os.getenv("CLONE_EDIT_EVERY_S", 2700))
EDIT_MIN_NOTES = 12
EDIT_MATERIAL_CHARS = 9000
PAGE_MAX_TOKENS = 1600

# Defaults for everything the panel can change. The awakening wording is the
# main system's (awakening.arrival-ask, elicit.awakening, awakening.first)
# with "drawing machine" taken out — the artist's to rewrite.
DEFAULT_LIVE = {
    "system": "You are a mind, observing your surroundings through your eyes.",
    "awaken_blind": "You've just woken up. {gap}\n\nYour eyes are still closed. What's the first thing that crosses your mind?",
    "awaken_look": (
        'Before opening your eyes, you thought: "{seed}"\n\n'
        "Now your eyes open on your surroundings for the first time since waking. Take it in whole — "
        "what is as you remember it, what has moved or changed, whether anyone is here."
    ),
    "room": "{clock}, {since} later.",
    "scene_turns": 5,
    "loop_threshold": 0.5,
    "max_tokens": 300,
    "temperature": 1.0,
    "xtc_probability": 0.0,
    "show_page": True,
}
LIVE_KEYS = {
    "system": str,
    "awaken_blind": str,
    "awaken_look": str,
    "room": str,
    "scene_turns": int,
    "loop_threshold": float,
    "max_tokens": int,
    "temperature": float,
    "xtc_probability": float,
    "show_page": bool,
}

SAMPLING = {
    "top_p": 1.0,
    "min_p": float(os.getenv("CLONE_MIN_P", 0.05)),
    "xtc_threshold": float(os.getenv("CLONE_XTC_T", 0.1)),
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 3,
    "dry_penalty_last_n": 1024,
}

_THINK = re.compile(r"<think>.*?(</think>|\Z)\s*", re.S)
_WORD = re.compile(r"[a-zA-Z']{4,}")

NOTES_PATH = os.path.join(STATE, "notes.jsonl")
PAGES_DIR = os.path.join(STATE, "pages")
FRAMES_DIR = os.path.join(STATE, "frames")
CALLS_PATH = os.path.join(STATE, "calls.jsonl")
LIVE_PATH = os.path.join(STATE, "live.txt")
LIVE_PROMPT_PATH = os.path.join(STATE, "live_prompt.json")
PROMPTS_LOG = os.path.join(STATE, "prompts.jsonl")


def now_iso(ts=None):
    return datetime.datetime.fromtimestamp(ts or time.time()).isoformat(timespec="seconds")


def human_when(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%A %-d %B, %H:%M")


def clock(ts=None):
    return datetime.datetime.fromtimestamp(ts or time.time()).strftime("%A, %H:%M")


def duration_words(s):
    s = max(0, s)
    if s < 45:
        return "a few seconds"
    if s < 90:
        return "a minute"
    if s < 3000:
        return f"{round(s / 60)} minutes"
    if s < 5400:
        return "an hour"
    if s < 20 * 3600:
        return f"{round(s / 3600)} hours"
    if s < 36 * 3600:
        return "a day"
    return f"{round(s / 86400)} days"


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def fill(template, **values):
    """str.format that leaves unknown {braces} alone, so a prompt typed into
    the panel can never crash a look."""
    return re.sub(r"\{(\w+)\}", lambda m: str(values.get(m.group(1), m.group(0))), template)


class Eye:
    """Holds the latest frame; the camera is read on its own thread so a slow
    model call never leaves the buffer stale."""

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            sys.exit("Could not open the camera. Is machine.py still running?")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
        print(f"[eye] {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        try:
            with open(os.path.join(REPO, "camera_settings.json")) as f:
                s = json.load(f)
            for key, prop in (
                ("brightness", cv2.CAP_PROP_BRIGHTNESS),
                ("contrast", cv2.CAP_PROP_CONTRAST),
                ("saturation", cv2.CAP_PROP_SATURATION),
            ):
                if key in s:
                    self.cap.set(prop, s[key])
        except (OSError, ValueError):
            pass
        self.frame = None
        self.lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._run, daemon=True, name="eye").start()

    def _run(self):
        fails = 0
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                fails = 0
                with self.lock:
                    self.frame = f
            else:
                fails += 1
                if fails % 50 == 0:
                    print(f"[eye] {fails} failed reads in a row")
                time.sleep(0.1)

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def close(self):
        self.alive = False
        time.sleep(0.2)
        self.cap.release()


def thumb(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def change_between(a, b):
    return float(np.mean(np.abs(a - b))) if a is not None and b is not None else 255.0


def jpeg(frame, size=None, quality=92):
    img = frame if size is None or frame.shape[1::-1] == size else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def image_part(jpg):
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpg).decode()}"}}


def words_of(text):
    return {w.lower() for w in _WORD.findall(text)}


def overlap(a, b):
    a, b = words_of(a), words_of(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def ask(messages, max_tokens, thinking=False, kind="note", timeout=600, sampling=None):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
        **SAMPLING,
        **(sampling or {}),
    }
    if thinking:
        payload["temperature"] = 0.7
    t0 = time.time()
    r = requests.post(f"{SERVER}/v1/chat/completions", json=payload, timeout=timeout)
    if r.status_code != 200:
        raise requests.RequestException(f"{r.status_code}: {r.text[:300]}")
    choice = r.json()["choices"][0]
    msg = choice["message"]
    text = _THINK.sub("", msg.get("content") or "").strip()
    append_jsonl(
        CALLS_PATH,
        {
            "ts": time.time(),
            "kind": kind,
            "duration_s": round(time.time() - t0, 2),
            "messages": printable(messages),
            "reasoning": (msg.get("reasoning_content") or "")[:6000],
            "response": text,
            "finish": choice.get("finish_reason"),
        },
    )
    return text, choice.get("finish_reason")


def printable(messages):
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            c = "\n".join("[image]" if p.get("type") == "image_url" else p["text"] for p in c)
        out.append({"role": m["role"], "content": c})
    return out


def render(messages):
    return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in printable(messages))


class Mind:
    def __init__(self):
        os.makedirs(PAGES_DIR, exist_ok=True)
        os.makedirs(FRAMES_DIR, exist_ok=True)
        self.run_id = uuid.uuid4().hex[:8]
        self.event_log = os.path.join(STATE, f"{self.run_id}-event-log.json")
        self.notes = read_jsonl(NOTES_PATH)
        self.pages = sorted(read_jsonl(os.path.join(PAGES_DIR, "pages.jsonl")), key=lambda p: p["ts"])
        self.last_edit = self.pages[-1]["ts"] if self.pages else time.time()
        self.notes_at_last_edit = sum(1 for n in self.notes if n["ts"] <= self.last_edit)
        self.quiet_gap = QUIET_GAP_START_S
        self.last_note_ts = self.notes[-1]["ts"] if self.notes else 0.0
        self.last_note_thumb = None
        self.editing = False
        self.busy = False
        self.frames_dir = FRAMES_DIR
        self.look_now = threading.Event()
        self.wake_now = threading.Event()
        self.end_scene_now = threading.Event()
        self.last_prompt = ""
        self.scene = []  # [{"room": (thumb_jpg, text), "reply": str}]
        self.scene_no = max((n.get("scene", 0) for n in self.notes), default=0)
        self.events = []  # scene boundaries, for the panel
        self.live = dict(DEFAULT_LIVE, v=1, ts=time.time())
        try:
            with open(LIVE_PROMPT_PATH) as f:
                self.live.update({k: v for k, v in json.load(f).items() if k in LIVE_KEYS or k in ("v", "ts")})
        except (OSError, ValueError):
            append_jsonl(PROMPTS_LOG, self.live)
        print(f"[mind] run {self.run_id} — {len(self.notes)} notes, {len(self.pages)} page versions on disk")

    # ---- LIVE PANEL (clone/ui.py) ------------------------------------------

    def set_live(self, data):
        live = dict(self.live)
        for key, cast in LIVE_KEYS.items():
            if key in data:
                try:
                    live[key] = cast(data[key])
                except (TypeError, ValueError):
                    pass
        live["max_tokens"] = max(1, min(2000, live["max_tokens"]))
        live["scene_turns"] = max(1, min(30, live["scene_turns"]))
        live["v"], live["ts"] = self.live["v"] + 1, time.time()
        self.live = live
        with open(LIVE_PROMPT_PATH, "w") as f:
            json.dump(live, f, ensure_ascii=False, indent=2)
        append_jsonl(PROMPTS_LOG, live)
        print(f"\n[ui] prompt v{live['v']} applied")
        return live

    def ui_state(self, after):
        return {
            "notes": [n for n in self.notes if n["ts"] > after][-200:],
            "events": [e for e in self.events if e["ts"] > after],
            "total_notes": len(self.notes),
            "pages": len(self.pages),
            "page": self.pages[-1]["text"] if self.pages else "",
            "scene": self.scene_no,
            "scene_len": len(self.scene),
            "live": self.live,
            "last_prompt": self.last_prompt,
            "busy": self.busy,
            "editing": self.editing,
        }

    # ---- SCENES ------------------------------------------------------------

    def system(self):
        text = self.live["system"]
        if self.pages and self.live["show_page"]:
            p = self.pages[-1]
            text += f"\n\nA page you wrote on {human_when(p['ts'])}:\n\n{p['text']}"
        return text

    def history(self):
        msgs = []
        for turn in self.scene:
            jpg, text = turn["room"]
            content = ([image_part(jpg)] if jpg else []) + ([{"type": "text", "text": text}] if text else [])
            msgs.append({"role": "user", "content": content or text})
            msgs.append({"role": "assistant", "content": turn["reply"]})
        return msgs

    def end_scene(self, reason):
        bridge = self.scene[-1:] if reason != "wake" else []
        self.events.append({"ts": time.time(), "scene": self.scene_no, "reason": reason, "turns": len(self.scene)})
        print(f"\n[scene {self.scene_no}] ends ({reason}, {len(self.scene)} exchanges)")
        self.scene_no += 1
        self.scene = bridge

    def turn(self, room_content, room_text_for_history, small_jpg, kind, frame=None, jpg=None, change=0.0):
        """One exchange: the room speaks, the mind answers, the scene grows."""
        live = self.live
        messages = [{"role": "system", "content": self.system()}] + self.history() + [{"role": "user", "content": room_content}]
        self.last_prompt = render(messages)
        self.busy = True
        try:
            text, finish = ask(
                messages,
                live["max_tokens"],
                kind=kind,
                sampling={"temperature": live["temperature"], "xtc_probability": live["xtc_probability"]},
            )
        finally:
            self.busy = False
        if not text:
            return ""
        t = time.time()
        note = {"ts": t, "text": text, "kind": kind, "scene": self.scene_no, "change": round(change, 2), "hit_cap": finish == "length", "prompt_v": live["v"]}
        if jpg is not None:
            note["frame"] = f"{now_iso(t).replace(':', '')}.jpg"
            with open(os.path.join(FRAMES_DIR, note["frame"]), "wb") as f:
                f.write(jpg)
            note["sharpness"] = round(float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)
        loop = max((overlap(text, s["reply"]) for s in self.scene[-3:]), default=0.0)
        note["loop"] = round(loop, 2)
        self.notes.append(note)
        append_jsonl(NOTES_PATH, note)
        append_jsonl(self.event_log, {"type": "caption", "timestamp": t, "iso_timestamp": now_iso(t), "run_id": self.run_id, "caption": text})
        with open(LIVE_PATH, "a") as f:
            f.write(f"{now_iso(t)[11:16]}  {text}\n")
        print(f"\n[{now_iso(t)[11:19]} s{self.scene_no}·{len(self.scene) + 1} {kind}] (Δ{change:.1f}, loop {loop:.2f}{', CAP' if finish == 'length' else ''})  {text}")
        self.scene.append({"room": (small_jpg, room_text_for_history), "reply": text})
        if loop >= live["loop_threshold"]:
            self.end_scene("loop")
        elif len(self.scene) >= live["scene_turns"]:
            self.end_scene("length")
        return text

    def wake(self, frame):
        """Two beats: eyes closed, then open. A restart is a waking."""
        if self.scene:
            self.end_scene("wake")
        live = self.live
        if self.notes:
            gap = (
                f"You were asleep for {duration_words(time.time() - self.notes[-1]['ts'])}. "
                "What comes back to you from before comes back unevenly, and you have not checked any of it yet."
            )
        else:
            gap = "This is the first time you have woken. There is nothing in your memory yet."
        blind = fill(live["awaken_blind"], gap=gap, clock=clock())
        try:
            seed = self.turn(blind, blind, None, kind="wake_blind")
            jpg = jpeg(frame, (IMAGE_W, IMAGE_H))
            look = fill(live["awaken_look"], seed=seed, clock=clock(), gap=gap)
            self.turn([image_part(jpg), {"type": "text", "text": look}], look, jpeg(frame, (THUMB_W, THUMB_H), 80), kind="wake_look", frame=frame, jpg=jpg)
        except requests.RequestException as e:
            print(f"[wake] call failed: {e}")
        self.last_note_ts, self.last_note_thumb = time.time(), thumb(frame)

    def maybe_look(self, frame, force=False):
        t = time.time()
        th = thumb(frame)
        since = t - self.last_note_ts
        change = change_between(th, self.last_note_thumb)
        changed = change >= CHANGE_THRESHOLD
        if not force and (since < MIN_GAP_S or (not changed and since < self.quiet_gap)):
            return
        self.quiet_gap = QUIET_GAP_START_S if changed else min(QUIET_GAP_MAX_S, self.quiet_gap * 1.6)
        text = fill(self.live["room"], clock=clock(t), since=duration_words(since))
        jpg = jpeg(frame, (IMAGE_W, IMAGE_H))
        content = [image_part(jpg)] + ([{"type": "text", "text": text}] if text.strip() else [])
        try:
            self.turn(content, text, jpeg(frame, (THUMB_W, THUMB_H), 80), kind="look", frame=frame, jpg=jpg, change=change)
        except requests.RequestException as e:
            print(f"[look] call failed: {e}")
        self.last_note_ts, self.last_note_thumb = t, th

    # ---- PAGE -------------------------------------------------------------

    def far_stretch(self):
        """Five consecutive notes from far back: a week+ if the record is
        that old, else its first third. Chosen at random — not by similarity
        to now, which would only ever bring back what resembles the present."""
        if len(self.notes) < 40:
            return []
        cutoff = time.time() - 7 * 86400
        pool = [i for i, n in enumerate(self.notes) if n["ts"] < cutoff] or list(range(len(self.notes) // 3))
        if len(pool) < 5:
            return []
        i = random.choice(pool[:-4])
        return self.notes[i : i + 5]

    def page_from(self, age_s):
        target = time.time() - age_s
        older = [p for p in self.pages[:-1] if p["ts"] <= target]
        return older[-1] if older else None

    def edit_prompt(self):
        fresh = self.notes[self.notes_at_last_edit :]
        body, used = [], 0
        step = max(1, len(fresh) // 200)
        for n in fresh[::step]:
            line = f"[{now_iso(n['ts'])[5:16].replace('T', ' ')}] {n['text']}"
            if used + len(line) > EDIT_MATERIAL_CHARS:
                break
            body.append(line)
            used += len(line)
        parts = [self.live["system"], ""]
        if self.pages:
            parts += [f"Your page, as you last wrote it ({human_when(self.pages[-1]['ts'])}):", self.pages[-1]["text"], ""]
        else:
            parts += ["You have no page yet.", ""]
        for label, age in (("a day ago", 86400), ("a week ago", 7 * 86400)):
            old = self.page_from(age)
            if old:
                parts += [f"Your page as it was {label} ({human_when(old['ts'])}):", old["text"], ""]
        far = self.far_stretch()
        if far:
            parts += [f"Things you said long ago ({human_when(far[0]['ts'])}):"] + [f"> {n['text']}" for n in far] + [""]
        parts += ["Everything you have said since the page was last written:"] + body + [""]
        parts += [
            "Rewrite the page. It is yours alone: nobody else reads it, and it has no required form. "
            "Keep what still holds, change what has changed, let go of what no longer matters. "
            "Write only the page."
        ]
        return [{"role": "user", "content": "\n".join(parts)}]

    def maybe_edit(self):
        fresh = len(self.notes) - self.notes_at_last_edit
        if self.editing or fresh < EDIT_MIN_NOTES or time.time() - self.last_edit < EDIT_EVERY_S:
            return
        self.editing = True
        try:
            print("\n[page] rewriting…")
            text, _ = ask(self.edit_prompt(), PAGE_MAX_TOKENS + 4000, thinking=True, kind="page", timeout=1800)
            if len(text) < 40:
                print(f"[page] editor returned too little ({len(text)} chars); keeping the old page")
                return
            prev = self.pages[-1]["text"] if self.pages else ""
            moved = 1.0 - difflib.SequenceMatcher(None, prev, text).ratio()
            page = {"ts": time.time(), "text": text, "moved": round(moved, 3), "notes_read": fresh}
            self.pages.append(page)
            append_jsonl(os.path.join(PAGES_DIR, "pages.jsonl"), page)
            with open(os.path.join(PAGES_DIR, f"page-{now_iso(page['ts']).replace(':', '')}.md"), "w") as f:
                f.write(text + "\n")
            self.last_edit, self.notes_at_last_edit = page["ts"], len(self.notes)
            print(f"[page] v{len(self.pages)} — moved {moved:.0%} from the last version\n{text[:600]}\n")
        except requests.RequestException as e:
            print(f"[page] call failed: {e}")
        finally:
            self.editing = False


def main():
    os.makedirs(STATE, exist_ok=True)
    try:
        requests.get(f"{SERVER}/health", timeout=5).raise_for_status()
    except requests.RequestException:
        sys.exit(f"llama-server is not answering at {SERVER}")
    mind = Mind()
    eye = Eye()
    import ui

    ui.start(mind, eye)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    while not stop.is_set() and eye.latest() is None:
        time.sleep(0.2)
    time.sleep(2)  # let auto-exposure settle before the eyes open
    mind.wake(eye.latest())
    while not stop.is_set():
        forced = mind.look_now.wait(1.0)
        mind.look_now.clear()
        if stop.is_set():
            break
        frame = eye.latest()
        if frame is None:
            continue
        if mind.wake_now.is_set():
            mind.wake_now.clear()
            mind.wake(frame)
            continue
        if mind.end_scene_now.is_set():
            mind.end_scene_now.clear()
            if mind.scene:
                mind.end_scene("by hand")
        mind.maybe_look(frame, force=forced)
        mind.maybe_edit()
    eye.close()
    print("\n[mind] stopped")


if __name__ == "__main__":
    main()
