"""
utils/llama_server.py
---------------------
THE inference backend (sole backend since July 9 2026 — utils/ollama.py
retired). Talks to the patched llama-server directly: single-image captioning,
multi-frame video via the llama-video super-frame pipeline, and document-mode
assistant prefill (the stream).

Usage:
    # Single image:
    from utils.llama_server import query_llama_server
    result = query_llama_server(prompt="Describe this.", image="/path/to/frame.jpg")

    # Multi-frame video (new capability):
    from utils.llama_server import query_llama_server_video
    result = query_llama_server_video(
        prompt="What happened in this sequence?",
        frames=[frame1_bytes, frame2_bytes, ...],
        fps=2.0,
        system_prompt="You are a drawing machine..."
    )

    # VRAM management:
    from utils.llama_server import start_server, stop_server
    stop_server()   # before ComfyUI
    start_server()  # after ComfyUI
"""

import base64
import json
import os
import re
import subprocess
import time
from typing import List, Optional, Union

import requests

from config.config import MOOD_SNAPSHOT_FOLDER
from event_logging.event_logger import LogType, log_json_entry
from utils.progress_bar import ProgressBar

# Server configuration
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://localhost:8080")
# DEFAULTS ARE THE 27B HYBRID STACK (Aug 5) — the configuration we actually
# landed on, so a bare `python machine.py` runs it. These used to point at the
# 9B, and the live setup existed only inside run_27b.sh: which launcher you
# reached for decided what you measured. NOTE the binary — the older
# ~/llama.cpp build predates the MTP head and cannot load this model at all
# ("missing tensor blk.64.ssm_conv1d.weight"). The 9B remains one env away
# (see run_9b.sh) for A/B.
# Defaults = Qwen3.8-27B, the primary since Aug 19 (bare `python machine.py`
# boots it; run_27b.sh re-pins the parked 3.6 arm). 3.8 REQUIRES the
# llama.cpp-38 build — older CUDA builds run it without error but emit
# garbage (DeltaNet CUDA path fixed ~build 10450).
LLAMA_SERVER_BIN = os.getenv("LLAMA_SERVER_BIN", os.path.expanduser("~/llama.cpp-38/build/bin/llama-server"))
LLAMA_MODEL_PATH = os.getenv("LLAMA_MODEL_PATH", os.path.expanduser("~/models/qwen3.8-27b/Qwen3.8-27B-Q4_K_M.gguf"))
LLAMA_MMPROJ_PATH = os.getenv("LLAMA_MMPROJ_PATH", os.path.expanduser("~/models/qwen3.8-27b/mmproj-F16.gguf"))
LLAMA_CTX_SIZE = int(os.getenv("LLAMA_CTX_SIZE", "16384"))
LLAMA_GPU_LAYERS = int(os.getenv("LLAMA_GPU_LAYERS", "99"))

SHOW_PROGRESS = os.getenv("LLAMA_SHOW_PROGRESS", "true").lower() == "true"

# Captured at IMPORT, before any in-process library can mutate it (Aug 9).
# ultralytics sets a process-global CUDA_VISIBLE_DEVICES="-1" to implement
# device="cpu" and never restores it; the open-vocab detector calls that on a
# 4s cadence. Any llama-server spawned afterwards — notably a watchdog restart
# mid-run — inherited "-1", found no GPU, and loaded the 27B into system RAM at
# ~2 tok/s. The detector now restores the variable itself; this is the backstop,
# because a silent 15x slowdown is far too expensive to leave to one caller's
# good manners. None means "was unset" — which must be passed on as unset, not
# as an empty string (empty also means no devices to CUDA).
_PRISTINE_CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")

# Sampler keys forwarded verbatim to llama-server beyond the basic temp/top_p/
# repeat_penalty. DRY (anti-repetition over SEQUENCES, not single tokens) is the
# only thing that stops the model reproducing a whole prior caption from the
# stream — plain repeat_penalty only looks back repeat_last_n=64 tokens by
# default, far short of the stream's length, so a verbatim prior caption sits
# outside its window entirely.
_SAMPLER_PASSTHROUGH = (
    "repeat_last_n",
    "min_p",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    # Vendor-shaped arm (Sep 2): Qwen's official recipe uses presence_penalty
    # as the repetition control (with repetition_penalty at 1.0). Forwarded
    # only when a caller sets it — CAPTION_PRESENCE_PENALTY, default off.
    "presence_penalty",
    "frequency_penalty",
)


def _forward_sampler_options(payload: dict, options: dict) -> None:
    for k in _SAMPLER_PASSTHROUGH:
        if k in options:
            payload[k] = options[k]



# Dec 8: drift, wander and memory speak into the same stream and, with the
# prefill, continued the stream log verbatim — all three of the day's exact
# copies came from them. With thinking on they look first and reply fresh too.
_CAPTION_TYPES = ("caption", "caption_reroute", "drift_turn", "wander_hop", "memory")


def _apply_caption_thinking(messages: list, payload: dict, prefill: str, prompt_type: str) -> str:
    """CAPTION_THINKING (Dec 8): a short look before speaking. The clone, in
    assistant mode, scrutinised ("a figure that strongly resembles a corpse or
    a very realistic dummy"); the voice glances and takes a mannequin for a
    person. Thinking lets it look carefully where nobody reads, then answer in
    its own voice — one call, one picture. The budget is a hard cap: when it
    runs out the server closes the thinking block and the reply begins.

    The server refuses an assistant prefill with thinking on, so the seam is
    folded back into the stream as an ordinary past thought and the reply
    starts fresh. Returns the prefill the response should be cleaned against
    (none, once folded)."""
    from config import config as _c

    if prompt_type not in _CAPTION_TYPES or not getattr(_c, "CAPTION_THINKING", False):
        return prefill
    if prompt_type not in getattr(_c, "CAPTION_THINKING_TYPES", _CAPTION_TYPES):
        return prefill
    if messages and messages[-1].get("role") == "assistant":
        # Only up to its last whole sentence: a seam cut mid-word at the token
        # cap ("…which way it po") was completed as the next reply's opening
        # ("ints.") — four "points." openings in one run (Dec 8).
        seam = _trim_to_sentence(messages.pop().get("content") or "").rstrip()
        if seam and not seam.endswith((".", "!", "?", "…", '"', "”")):
            seam += "…"
        prev = next((m for m in reversed(messages[:-1]) if m.get("role") == "assistant"), None)
        if prev is not None and isinstance(prev.get("content"), str):
            prev["content"] = (prev["content"].rstrip() + " " + seam).strip()
        elif seam.strip():
            messages.insert(len(messages) - 1, {"role": "assistant", "content": seam})
    budget = int(getattr(_c, "CAPTION_THINKING_BUDGET", 200))
    payload["chat_template_kwargs"] = {"enable_thinking": True}
    payload["reasoning_budget_tokens"] = budget
    # Dec 8: cut off mid-sentence, the thinking spilled into the reply ("Let me
    # re-look. In frame 1 (the first image)…", a literal "</thinking>"). This
    # line ends the hidden thought cleanly before the server closes it; it is
    # in the reasoning, never in the voice.
    payload["reasoning_budget_message"] = str(getattr(_c, "CAPTION_THINKING_BUDGET_MESSAGE", " That's enough looking."))
    payload["max_tokens"] = int(payload.get("max_tokens", 110)) + budget
    payload["_caption_thinking"] = True
    return ""


_ENDS = (".", "!", "?", "…", '"', "”", "'", "’", ")")
_STRAY_THINK_TAG = re.compile(r"</?think(?:ing)?>\s*", re.I)


def _settle_thinking_reply(payload: dict, text: str) -> str:
    """A thinking-mode reply that ran into its cap ends on its last whole
    sentence (Dec 8). The captioner scales the reply budget down to 14 tokens
    on some beats; after the thinking, that cut a fresh sentence at nine words
    ("Oh. Right. There's no paper on that desk anyway,") and the next call
    completed the fragment. Trimmed, the short beat stays short and whole
    ("Oh. Right."). A reply with no sentence end at all trails off instead."""
    if not payload.get("_caption_thinking"):
        return text
    t = _STRAY_THINK_TAG.sub("", text or "").strip()
    if not t or t.endswith(_ENDS):
        return t
    cut = max(t.rfind(". "), t.rfind("! "), t.rfind("? "), t.rfind("… "), t.rfind(".\n"), t.rfind("?\n"), t.rfind("!\n"))
    return t[: cut + 1] if cut > 0 else t + "…"


def _log_thinking(payload: dict, reasoning: str, response: str, data: Optional[dict] = None) -> None:
    """The look nobody reads, kept where the artist can (event_log/caption_thinking.jsonl)."""
    if not payload.get("_caption_thinking"):
        return
    try:
        import os as _os

        with open(_os.path.join(MOOD_SNAPSHOT_FOLDER, "caption_thinking.jsonl"), "a") as fh:
            row = {"ts": time.time(), "reasoning": reasoning, "response": response, "max_tokens": payload.get("max_tokens")}
            if data:
                row["finish"] = (data.get("choices") or [{}])[0].get("finish_reason")
                row["usage"] = data.get("usage")
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


_server_process = None

# Wedge watchdog (July 30): the 27B server can hang mid-generation while
# /health still answers ok — observed 3x in one session, always on
# multi-image calls (suspected mtmd+MTP interaction). is_server_running()
# cannot see this failure class, so the machine sat timing out until an
# operator killed the process. Consecutive read-timeouts are the only
# signal: two in a row force a full stop/start. Connection-refused errors
# don't count (that's the drawing handoff's intentional unload).
import threading as _threading

_timeout_streak = 0
_recovery_lock = _threading.Lock()

# ---------------------------------------------------------------------------
# The inference gate — ONE REQUEST AT A TIME (Aug 3, twice corrected Aug 5)
# ---------------------------------------------------------------------------
# Two wrong turns are recorded here because both were plausible and neither
# survived measurement.
#
# First I assumed one server slot and built an exclusive lock, believing a
# caption could queue behind a reflection and burn its timeout. Queue waits
# measured 0.0s; the wedges were a 64KB stderr pipe nobody drained.
#
# Then the server's own log said "n_slots = 4, n_ctx_slot = 16384" and I read
# that as 4x capacity, so I opened it to three concurrent. Also wrong: slots
# are concurrent SESSIONS, but a single GPU still serialises the compute. The
# log settles it — a 272-token request took 27.9s while a 4810-token one took
# 8.9s. The small one was not slow, it was starved by the requests beside it.
#
# So: one at a time. Every call then runs at its true speed (3-7s) and nothing
# comes near the 60s timeout. Realtime calls (captions, memory) SKIP rather
# than queue, which is free — they are periodic, and the cadence already skips
# constantly. Background work waits its turn. The starvation this caused after
# a drawing is fixed at the source instead: that burst is smaller now the
# critique is gone.
INFERENCE_CONCURRENCY = int(os.getenv("INFERENCE_CONCURRENCY", "1"))
_inference_sem = _threading.BoundedSemaphore(INFERENCE_CONCURRENCY)
_inflight_lock = _threading.Lock()
_inflight = []  # what is running, for logging


def _acquire_inference(prompt_type: str, wait: bool):
    """Take a slot. Returns (acquired, seconds_waited)."""
    t0 = time.time()
    got = _inference_sem.acquire(blocking=wait, timeout=30 if wait else None) if wait else _inference_sem.acquire(blocking=False)
    if got:
        with _inflight_lock:
            _inflight.append(prompt_type)
    return got, time.time() - t0


def _release_inference(prompt_type: str = ""):
    with _inflight_lock:
        if prompt_type and prompt_type in _inflight:
            _inflight.remove(prompt_type)
        elif _inflight:
            _inflight.pop()
    try:
        _inference_sem.release()
    except ValueError:
        pass


def _is_realtime(prompt_type: str) -> bool:
    """Calls that are better skipped than queued."""
    return prompt_type in ("caption", "caption_blind", "memory")


def busy_with() -> Optional[str]:
    with _inflight_lock:
        return ", ".join(_inflight) if _inflight else None


def _note_query_outcome(error_msg: Optional[str] = None) -> None:
    """Call with None on success, the error string on failure."""
    global _timeout_streak
    if error_msg is None:
        _timeout_streak = 0
        return
    if "timed out" not in error_msg.lower():
        return
    _timeout_streak += 1
    if _timeout_streak < 2:
        return
    if not _recovery_lock.acquire(blocking=False):
        return  # another thread is already recovering
    try:
        _timeout_streak = 0
        print("[llama-server] WEDGED — 2 consecutive read-timeouts with health ok; forcing restart")
        stop_server()
        ensure_server_up()
    finally:
        _recovery_lock.release()


# ---------------------------------------------------------------------------
# Logging (reuse existing infrastructure)
# ---------------------------------------------------------------------------

from utils.llm_log import log_llm_call

# ---------------------------------------------------------------------------
# The stream: how prior captions reach the model (docs/continuity-plan.md)
# ---------------------------------------------------------------------------

# Qwen3.5 emits empty <think></think> blocks even with enable_thinking=false —
# and not only leading ones: when it regurgitates a poisoned document it can
# emit several (a ^-anchored sub only removed the first; the survivor entered
# the stream and bred). Strip ALL blocks plus any dangling unclosed tag.
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*\Z", re.DOTALL)


def _stream_mode() -> str:
    from config import config as _c

    return getattr(_c, "STREAM_MODE", "turns")


# Hybrid seam: the log lines arrive stamped ("14:02 — ..."); the prefill must
# be raw voice, or the model continues a timestamp instead of a thought.
_LOG_STAMP_RE = re.compile(r"^\s*\d{1,2}:\d{2}\s*[—–-]\s*")
# Unstamped gap lines the captioner renders into the log ("(about 20 minutes
# later)", captioner._stream_history Aug 20). A trailing one means the newest
# REAL entry sits on the far side of a silence — it must not become the hybrid
# seam (continuing a pre-gap thought mid-clause would lie about continuity).
_GAP_LINE_RE = re.compile(r"^\(.+ later\)$")


def _hybrid_prefill_chars() -> int:
    from config import config as _c

    return int(getattr(_c, "HYBRID_PREFILL_CHARS", 220))


# Sentence boundary, used to cut the seam at a coherent joint.
_SENTENCE_END_RE = re.compile(r"[.!?…]['\")\]]?\s+")


def _seam_of(entry: str, budget: int) -> str:
    """The tail of `entry` to hand back as continuation prefill.

    CUT AT A SENTENCE BOUNDARY (Aug 1). A raw char-slice starts mid-word, and
    a model handed a partial assistant turn that begins mid-word does not
    continue it — it RE-TYPES the passage properly from an earlier point and
    appends a few words. Measured: the model reproduced a whole prior entry
    and added "It's good.", the exact-prefix stripper could not match, and the
    re-typed text was stored as a mid-word slice ("rocessing over there at his
    screens..."), which then became the next seam. That is the "very truncated"
    feed: each entry a shifted window of the same passage.

    Starting at the last sentence boundary keeps the seam a coherent unit. If
    the previous thought was itself cut off mid-sentence, the seam is that
    partial sentence — so genuine mid-clause continuation still happens, it is
    just never mid-WORD.
    """
    entry = (entry or "").strip()
    if not entry:
        return ""
    marks = [m.end() for m in _SENTENCE_END_RE.finditer(entry)]
    seam = entry[marks[-1] :] if marks else entry
    if not seam.strip():  # entry ended exactly on a boundary — keep its final sentence
        seam = entry[marks[-2] :] if len(marks) > 1 else entry
    if len(seam) > budget:
        seam = seam[-budget:]
        cut = seam.find(" ")
        if cut > 0:
            seam = seam[cut + 1 :]
    return seam.strip()


def _trim_to_sentence(text: str) -> str:
    """Cut to the last complete sentence (keeps text intact if none found)."""
    cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"), text.rfind("…"))
    return text[: cut + 1] if cut > 20 else text


def _document_prefill(history: Optional[List[str]]) -> str:
    """Join the stream into one flowing monologue text for assistant prefill.

    Older entries are trimmed to complete sentences — token-budget cuts left
    mid-sentence breaks INSIDE the document, which the model then repaired in
    assistant register ("(Note: the final line was cut off mid-sentence. I
    will continue from where I left off.)", July 9). The NEWEST entry stays
    raw: a mid-sentence tail is the good kind of unfinished — the model picks
    it up and completes it (the original document-mode magic).

    Ends with a single space (not a paragraph break) so the model continues
    the same flow instead of opening a fresh, list-shaped item.
    """
    parts = [p for p in ((h or "").strip() for h in history or []) if p]
    if not parts:
        return ""
    parts = [_trim_to_sentence(p) for p in parts[:-1]] + [parts[-1]]
    return " ".join(p for p in parts if p) + " "




_FRAMES_DUMPED = [0]


def _dump_frame(messages, prompt_type, response, log_dir) -> None:
    """Write the complete assembled frame for the first LLM_LOG_FULL_FRAMES
    calls (see the config note). Everything the model actually receives,
    including the assistant-role stream log that no prompt-field metric sees."""
    try:
        from config import config as _c

        cap = int(getattr(_c, "LLM_LOG_FULL_FRAMES", 0) or 0)
        if cap <= 0 or _FRAMES_DUMPED[0] >= cap:
            return
        _FRAMES_DUMPED[0] += 1
        import os as _os

        run = ""
        try:
            with open(_os.path.join(log_dir, "last_session.txt")) as fh:
                run = fh.read().strip()
        except Exception:
            pass
        path = _os.path.join(log_dir, f"{run or 'frames'}-frames.txt")
        with open(path, "a") as fh:
            fh.write(f"\n{'=' * 78}\nFRAME {_FRAMES_DUMPED[0]}/{cap}  type={prompt_type}  {time.strftime('%H:%M:%S')}\n{'=' * 78}\n")
            for m in messages:
                content = m.get("content")
                if isinstance(content, list):
                    content = " ".join(str(part.get("text", f"<{part.get('type', 'part')}>")) for part in content)
                fh.write(f"\n--- [{m.get('role')}] ---\n{content}\n")
            fh.write(f"\n--- [RESPONSE] ---\n{response}\n")
    except Exception:
        pass

def _append_stream_and_user(messages: list, history: Optional[List[str]], user_message: dict, react: bool = False) -> str:
    """Append the stream + current user message per STREAM_MODE.

    "document": user message first, then the monologue-so-far as ONE trailing
    assistant message — llama-server continues it (assistant prefill; the
    payload must set enable_thinking=false or the server rejects the request).
    The model's next tokens continue its own thought.

    react=True (salience hot — arrival, eye contact, scene motion): the shape
    flips. The monologue (truncated to the last two thoughts) comes FIRST and
    the event+frames come LAST, so the model answers the moment instead of
    continuing past it. Attention capture truncates rehearsal; the reaction is
    stored into the stream, so the interruption becomes part of the document.

    "world" (July 26, the inversion): the stream rides as ONE assistant
    message of timestamped log lines (formatted upstream by the captioner),
    and the user message — frames + the world's turn — always comes LAST.
    Generation begins right after the present, never after the machine's own
    prose: every call answers the world instead of extending an essay. The
    react ordering made the default; react needs no special case here,
    salience only changes how much interior material rides in the user prompt.

    "hybrid" (Aug 1): world ORDERING with a document SEAM. The older log rides
    as an assistant message, the world's turn (frames + present) comes next —
    so perception stays last and grounding is preserved — and then the tail of
    the machine's own latest thought is appended as a SHORT assistant prefill,
    so generation begins inside its own voice mid-turn instead of composing a
    fresh caption. Motivation (measured, Aug 1 world run): perception-last
    maximised grounding AND the image-captioning prior — 72-76% of entries
    opened "The ___", 69% carried a semicolon, length pinned at 37-61 words.
    You cannot open with "The" when you are handed your own unfinished clause.
    Poison exposure stays bounded: the prefill is ONE short tail, never the
    whole document (the Aug 1 deadlock came from prefilling a poisoned
    document 187 times). react drops the prefill entirely — an interruption
    should be answered, not continued.

    "turns": legacy turn-pairs, then the user message.

    Returns the prefill text ("" in world/turns/react modes) for seam cleaning + logging.
    """
    if _stream_mode() == "hybrid":
        lines = [p for p in ((h or "").strip() for h in history or []) if p]
        prefill = ""
        if lines and not react and not _GAP_LINE_RE.match(lines[-1]):
            tail = _LOG_STAMP_RE.sub("", lines.pop())  # newest entry leaves the log, becomes the seam
            seam = _seam_of(tail, _hybrid_prefill_chars())
            if seam:
                prefill = _seam_prefill(seam)
        if lines:
            messages.append({"role": "assistant", "content": "\n".join(lines)})
        messages.append(user_message)
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
        return prefill
    if _stream_mode() == "world":
        lines = [p for p in ((h or "").strip() for h in history or []) if p]
        if lines:
            messages.append({"role": "assistant", "content": "\n".join(lines)})
        messages.append(user_message)
        return ""
    if _stream_mode() == "document":
        if react:
            recent = [p for p in ((h or "").strip() for h in history or []) if p][-2:]
            if recent:
                messages.append({"role": "assistant", "content": " ".join(recent)})
            messages.append(user_message)
            return ""
        prefill = _document_prefill(history)
        messages.append(user_message)
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
        return prefill
    if history:
        for past in history:
            past = (past or "").strip()
            if past:
                messages.append({"role": "user", "content": "..."})
                messages.append({"role": "assistant", "content": past})
    messages.append(user_message)
    return ""


def _seam_prefill(seam: str) -> str:
    """The trailing space on the seam is conditional (Sep 8, probe-measured).
    After a full stop the space is what keeps the model going — without it a
    finished sentence reads as a finished turn (2/8 empty replies). But after
    a MID-CLAUSE seam the space makes the model emit a token without its own
    leading space, i.e. a word fragment ("a bright, " → "icky spot",
    "it " → "is  different"). Mid-clause, the model supplies the space."""
    s = (seam or "").rstrip()
    return s + (" " if s.endswith((".", "!", "?", "…", '"', "'", ")")) else "")


def _clean_continuation(text: str, prefill: str = "") -> str:
    """Strip ALL think blocks (and a dangling unclosed one), then any verbatim
    re-typing of the prefill seam (the model occasionally re-says the tail it
    was continuing)."""
    text = _THINK_RE.sub("", text or "")
    text = _THINK_OPEN_RE.sub("", text).strip()
    if prefill:
        # Sep 8: the seam is stored with curly quotes, the model re-types it
        # with straight ones ("hasn’t" vs "hasn't") — neither strip matched and
        # three consecutive entries opened "It hasn't." Compare on one alphabet.
        _norm = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
        text = text.translate(_norm)
        tail = prefill.rstrip().translate(_norm)
        for n in range(min(len(tail), 120), 11, -1):
            if text.startswith(tail[-n:]):
                text = text[n:].lstrip(" ,;:.—–-\n\t")
                break
        else:
            # RE-TYPING (Aug 1): the model doesn't always resume at the seam —
            # it reproduces the passage from an earlier point and appends its
            # new words at the END ("...And him working...  It's good."). The
            # prefix test above can't see that, so the whole re-typed passage
            # was stored as a caption, arriving as a mid-word slice and then
            # becoming the next seam — the shifted-window feed that read as
            # "very truncated". If the seam's own ending appears anywhere in
            # the output, everything up to and including it is the model
            # catching up, and only what follows is new.
            key = tail[-40:]
            if len(key) >= 12:
                idx = text.find(key)
                if idx >= 0:
                    text = text[idx + len(key) :].lstrip(" ,;:.—–-\n\t")  # the joint may leave a dangling comma
                else:
                    # WORD-WISE OVERLAP (Sep 8): with a whole-document prefill the
                    # model re-types the tail with small differences (spacing,
                    # punctuation, a changed word), so neither exact test fires and
                    # the entire re-typed passage was stored as the new thought —
                    # which reads as the machine repeating itself when it was in
                    # fact continuing. Compare words, ignoring case and punctuation.
                    def _w(x):
                        return [re.sub(r"[^\w]", "", t).lower() for t in x.split()]

                    tw, xw = _w(tail), _w(text)
                    raw = text.split()
                    for k in range(min(len(tw), len(xw), 60), 3, -1):
                        if tw[-k:] == xw[:k]:
                            text = " ".join(raw[k:]).lstrip(" ,;:.—–-\n\t")
                            break
                    else:
                        # a SHORT re-typed sentence ("It hasn't.") is under the
                        # 4-word floor above; accept 2–3 words only when they are
                        # the seam's entire last sentence — that is a re-typing,
                        # not a coincidence (Sep 8, three entries opened "It hasn't.")
                        last_sent = [p for p in re.split(r"[.!?]+", tail) if p.strip()]
                        lw = _w(last_sent[-1]) if last_sent else []
                        k = len(lw)
                        if 2 <= k <= 3 and xw[:k] == lw and len(xw) > k:
                            text = " ".join(raw[k:]).lstrip(" ,;:.—–-\n\t")
    return text


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------


def _warn_if_running_on_cpu(log_path: str) -> bool:
    """A CPU-loaded server answers /health perfectly and generates at ~2 tok/s,
    so every downstream symptom is a timeout and nothing names the cause. Read
    the server's own startup lines and say it out loud. Returns True if healthy."""
    try:
        with open(log_path, "rb") as f:
            f.seek(max(0, os.path.getsize(log_path) - 200_000))
            tail = f.read().decode("utf-8", errors="replace")
    except Exception:
        return True  # never let a diagnostic stop the machine
    start = tail.rfind("build: ")  # each launch banner; look only at the newest
    recent = tail[start:] if start != -1 else tail
    if "failed to initialize CUDA" in recent or "no CUDA-capable device" in recent:
        print("[llama-server] *** RUNNING ON CPU — no CUDA device visible. Generation will be ~15x slower and calls will time out. ***")
        print(f"[llama-server] *** CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}; see {log_path} ***")
        return False
    return True


def start_server(model_path: str = None, mmproj_path: str = None, ctx_size: int = None) -> bool:
    """Start llama-server as a subprocess. Returns True if started successfully."""
    global _server_process

    if _server_process and _server_process.poll() is None:
        print("[llama-server] Already running")
        return True

    model = model_path or LLAMA_MODEL_PATH
    mmproj = mmproj_path or LLAMA_MMPROJ_PATH
    ctx = ctx_size or LLAMA_CTX_SIZE

    if not model or not os.path.exists(model):
        print(f"[llama-server] Model not found: {model}")
        return False

    cmd = [
        LLAMA_SERVER_BIN,
        "-m",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--ctx-size",
        str(ctx),
        "-ngl",
        str(LLAMA_GPU_LAYERS),
        "--jinja",
    ]
    if mmproj and os.path.exists(mmproj):
        cmd.extend(["--mmproj", mmproj])
    # Extra launch flags via env (July 28) — the Qwen3.6-27B experiment needs
    # MTP speculative decoding ("--spec-type draft-mtp --spec-draft-n-max 2
    # -fa on") without hardcoding model-specific flags here. See run_27b.sh.
    # -fa on by default with the 27B stack (run_27b.sh set it explicitly before
    # the defaults moved). MTP speculative decoding stays OFF: it is a variable
    # the 9B never had and the voice question is a distribution question —
    # LLAMA_MTP=1 ./run_27b.sh re-enables it for the ~1.7x decode speed.
    # --image-min-tokens 1024 was here from Aug 17 (Qwen-VL wants >=1024 image
    # tokens for grounding; frames encoded at ~600). Sep 12: the floor moved to
    # the CLIENT (utils/image_tokens) — every call sizes its own picture, the
    # crops and reviews keep 1024, the room view follows attention. The server
    # flag would defeat that, so the default no longer carries it.
    extra = os.getenv("LLAMA_EXTRA_ARGS", "-fa on --parallel 1").split()  # Jan 1 2027: --parallel 1 (the Oct 19 OOM fix) is the default, not only run_38.sh's
    if extra:
        cmd.extend(extra)

    print(f"[llama-server] Starting: {' '.join(cmd)}")
    # STDERR GOES TO A FILE, NEVER A PIPE (Aug 5). It was subprocess.PIPE and
    # nothing in this codebase ever read it — a latent deadlock with a fuse:
    # the pipe buffer is 64KB, llama-server logs every request, and once it
    # fills, the writing thread BLOCKS in write(). Generation stops; /health
    # keeps answering because that is a different thread. That is exactly the
    # failure the wedge watchdog was written for ("hangs mid-generation while
    # /health still answers ok"), and exactly the shape the artist described:
    # works for a while, then hangs forever, restart fixes it. Time-to-wedge is
    # however long it takes to emit 64KB of logs — which is why multi-image
    # calls, being the chattiest, appeared to be the culprit.
    # A file has no such limit, and it also gives us the server's own account
    # of what happened, which we have wanted several times this week.
    log_path = os.path.join(MOOD_SNAPSHOT_FOLDER, "llama_server.log")
    try:
        os.makedirs(MOOD_SNAPSHOT_FOLDER, exist_ok=True)
        if os.path.exists(log_path) and os.path.getsize(log_path) > 50 * 1024 * 1024:
            os.replace(log_path, log_path + ".1")  # one generation of rotation is plenty
        _server_log = open(log_path, "ab", buffering=0)
    except Exception:
        _server_log = subprocess.DEVNULL  # never let logging stop the machine
    # Hand the child the GPU visibility this process started with, not whatever
    # an imported library has since done to os.environ (see the constant).
    env = os.environ.copy()
    if _PRISTINE_CUDA_VISIBLE_DEVICES is None:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = _PRISTINE_CUDA_VISIBLE_DEVICES
    if os.environ.get("CUDA_VISIBLE_DEVICES") != _PRISTINE_CUDA_VISIBLE_DEVICES:
        print(f"[llama-server] restoring CUDA_VISIBLE_DEVICES for the child (process had it as {os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    _server_process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=_server_log,
        env=env,
    )

    # Wait for the server to be ready. A big model on -ngl loads for many
    # seconds — longer on a contended GPU — and the poll is silent, so a slow
    # load looks exactly like a freeze. Print a heartbeat, bail fast if the
    # subprocess actually died (port in use / OOM), and allow up to 150s.
    for i in range(150):
        try:
            resp = requests.get(f"{LLAMA_SERVER_URL}/health", timeout=2)
            if resp.ok:
                print(f"[llama-server] Ready after {i + 1}s")
                _warn_if_running_on_cpu(log_path)
                return True
        except requests.ConnectionError:
            pass
        if _server_process and _server_process.poll() is not None:
            print("[llama-server] process exited during load — check stderr (port in use? VRAM OOM?)")
            return False
        if i and i % 10 == 0:
            print(f"[llama-server] still loading model... ({i}s)")
        time.sleep(1)

    print("[llama-server] Failed to become ready within 150s")
    return False


def stop_server() -> None:
    """Stop llama-server to free VRAM — by process pattern, not just our own
    handle. After a machine.py restart the running server is an adopted
    orphan (started by a previous process; no handle), and terminating
    nothing silently left ~10GB on the GPU: ComfyUI OOM'd on every drawing
    until the 5-minute timeout (July 9)."""
    global _server_process
    if _server_process and _server_process.poll() is None:
        _server_process.terminate()
        try:
            _server_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _server_process.kill()
    _server_process = None

    # Orphan sweep: anything still answering the port is holding the VRAM
    # this call exists to free
    if is_server_running():
        try:
            subprocess.run(["pkill", "-f", LLAMA_SERVER_BIN], timeout=10)
            for _ in range(20):
                if not is_server_running():
                    break
                time.sleep(0.5)
        except Exception as e:
            print(f"[llama-server] Orphan kill failed: {e}")

    if is_server_running():
        print("[llama-server] WARNING: a server is still responding after stop — VRAM not freed")
    else:
        print("[llama-server] Stopped (VRAM freed)")


def is_server_running() -> bool:
    """Check if llama-server is responding."""
    try:
        resp = requests.get(f"{LLAMA_SERVER_URL}/health", timeout=2)
        return resp.ok
    except Exception:
        return False


def _parse_free_mib(text: str):
    """First integer in nvidia-smi's '--query-gpu=memory.free' output, or None."""
    import re as _re

    m = _re.search(r"\d+", text or "")
    return int(m.group(0)) if m else None


def _gpu_free_mib():
    """Free VRAM on device 0 in MiB via nvidia-smi, or None if unknown."""
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        return _parse_free_mib(out)
    except Exception:
        return None


def _free_comfyui_vram(wait_for_mib: int = 0, timeout_s: float = 0.0) -> bool:
    """Ask ComfyUI to release its models/VRAM, and — Sep 12 — WAIT until the
    card actually has room before anyone tries to load the model.

    Sep 12 17:45: a drawing was rendered while the artist's colleague was in
    the room; the handoff unloaded the model for ComfyUI, and the reload
    afterwards failed five times in a row ("allocating 884 MiB: out of
    memory") because ComfyUI takes longer than the two-second retry window to
    let go of the GPU. The machine ended its session at 17:50 and stayed down
    until a manual relaunch at 18:24. Harmless (caught) if ComfyUI isn't
    running. Returns True when the requested room is free (or no wait asked)."""
    try:
        requests.post(
            "http://localhost:8188/free",
            json={"unload_models": True, "free_memory": True},
            timeout=10,
        )
    except Exception:
        pass
    if wait_for_mib <= 0 or timeout_s <= 0:
        return True
    t0 = time.time()
    while True:
        free = _gpu_free_mib()
        if free is None or free >= wait_for_mib:
            if free is not None:
                print(f"[VRAM] {free} MiB free — enough for the model ({wait_for_mib} MiB needed)")
            return True
        if time.time() - t0 >= timeout_s:
            print(f"[VRAM] still only {free} MiB free after {timeout_s:.0f}s (need {wait_for_mib}) — trying anyway")
            return False
        time.sleep(2.0)


def ensure_server_up() -> bool:
    """Bring llama-server back up robustly: free ComfyUI's VRAM and WAIT for the
    room, then start; several attempts with growing pauses (Sep 12: two
    attempts two seconds apart lost the machine for 35 minutes after a
    drawing). The bare start_server() failed 'during GRBL execution' — a
    query hit a down server while Flux still held the VRAM, so -ngl couldn't
    allocate and the 60s health check timed out."""
    if is_server_running():
        return True
    try:
        from config.config import COMFY_FREE_WAIT_S, LLAMA_HANDOFF_SETTLE_S, LLAMA_RELOAD_ATTEMPTS, LLAMA_VRAM_NEEDED_MIB
    except Exception:
        COMFY_FREE_WAIT_S, LLAMA_RELOAD_ATTEMPTS, LLAMA_VRAM_NEEDED_MIB = 60.0, 5, 19500
        LLAMA_HANDOFF_SETTLE_S = 10.0
    pauses = [3, 6, 12, 24, 40, 60]
    for attempt in range(max(1, int(LLAMA_RELOAD_ATTEMPTS))):
        _free_comfyui_vram(wait_for_mib=int(LLAMA_VRAM_NEEDED_MIB), timeout_s=float(COMFY_FREE_WAIT_S))
        # The card has just been let go of; don't pull 19GB straight back on.
        # This is the exact instant both Xid 79 crashes happened.
        if float(LLAMA_HANDOFF_SETTLE_S) > 0:
            print(f"[VRAM] settling {float(LLAMA_HANDOFF_SETTLE_S):.0f}s before the model reload (Xid 79 guard)")
            time.sleep(float(LLAMA_HANDOFF_SETTLE_S))
        if start_server():
            return True
        pause = pauses[min(attempt, len(pauses) - 1)]
        print(f"[llama-server] reload attempt {attempt + 1}/{LLAMA_RELOAD_ATTEMPTS} failed — waiting {pause}s")
        time.sleep(pause)
    return False


# ---------------------------------------------------------------------------
# Drawing completion wait
# ---------------------------------------------------------------------------


def _wait_for_drawing_completion() -> None:
    """Wait for ComfyUI generation to complete before making LLM calls."""
    try:
        from utils.state_manager import state_manager
    except ImportError:
        return

    if not state_manager.is_generating_drawing:
        return

    log_json_entry(
        LogType.INFO,
        {"message": "llama-server call paused - waiting for ComfyUI generation"},
        print_message="llama-server paused - ComfyUI generating",
    )

    while state_manager.is_generating_drawing:
        time.sleep(1.0)

    log_json_entry(
        LogType.INFO,
        {"message": "ComfyUI generation completed - resuming llama-server calls"},
        print_message="llama-server resumed",
    )

    # Restart llama-server if it was stopped for VRAM (frees ComfyUI VRAM first).
    if not is_server_running():
        print("[llama-server] Restarting after ComfyUI...")
        ensure_server_up()


# ---------------------------------------------------------------------------
# Single-image query
# ---------------------------------------------------------------------------


def _cache_log_on() -> bool:
    try:
        from config.config import LLM_CACHE_LOG

        return bool(LLM_CACHE_LOG)
    except Exception:
        return False


def _usage_tokens(data) -> tuple:
    """(prompt_tokens, cached_tokens) from an OAI-compatible response, or
    (None, None). llama-server reports the reused prefix as
    usage.prompt_tokens_details.cached_tokens; the native-video path has read
    it since August, every other path threw the whole usage block away."""
    try:
        u = (data or {}).get("usage") or {}
        pt = u.get("prompt_tokens")
        ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        return (int(pt) if pt is not None else None, int(ct) if ct is not None else None)
    except Exception:
        return (None, None)


def query_llama_server(
    prompt: str,
    model: str = "",
    image: Optional[Union[str, bytes]] = None,
    timeout: int = 30,
    log_dir: str = MOOD_SNAPSHOT_FOLDER,
    system_prompt: Optional[str] = None,
    strict_evaluation: bool = False,
    options: Optional[dict] = None,
    show_progress: bool = SHOW_PROGRESS,
    prompt_type: str = "general",
    skip_generation_wait: bool = False,
    prior_assistant_turn: Optional[str] = None,
    history: Optional[List[str]] = None,
    react: bool = False,
) -> str:
    """
    Query llama-server with a prompt and optional image.

    history: prior outputs of the same voice, included as the model's own
    assistant turns — each call then CONTINUES a visible stream of thought
    instead of restarting one (CoT-style continuity). Text only; past
    images are never re-sent.
    """
    if not skip_generation_wait:
        _wait_for_drawing_completion()

    # Auto-restart if llama-server has crashed. ensure_server_up frees ComfyUI
    # VRAM first + retries — a bare start_server() failed during the GRBL draw
    # phase when Flux still held the GPU.
    if not is_server_running():
        print("[llama-server] Server not responding — attempting restart...")
        if not ensure_server_up():
            return f"[WARNING] llama-server unavailable and restart failed"

    # Encode image
    img_b64 = None
    image_path = None
    if image is not None:
        if isinstance(image, str):
            if os.path.exists(image):
                image_path = image
                with open(image, "rb") as f:
                    img_b64 = base64.b64encode(f.read()).decode("utf-8")
            else:
                img_b64 = image
        elif isinstance(image, bytes):
            img_b64 = base64.b64encode(image).decode("utf-8")

    # Build messages (OpenAI chat format)
    messages = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})

    # prior_assistant_turn: a single anchor thought (turns mode only — in
    # document mode the prefill IS the prior thought, so the anchor is skipped)
    if prior_assistant_turn and _stream_mode() != "document":
        messages.append({"role": "user", "content": "..."})
        prior_clean = prior_assistant_turn.strip()
        sent_end = min(
            (prior_clean.find(c) for c in ".?!" if prior_clean.find(c) > 8),
            default=-1,
        )
        prior_anchor = prior_clean[: sent_end + 1] if sent_end > 0 else prior_clean[:80]
        messages.append({"role": "assistant", "content": prior_anchor})

    if img_b64:
        user_message = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }
    else:
        user_message = {"role": "user", "content": prompt}

    # In document mode, prior_assistant_turn doubles as the stream when no
    # history was passed (memory-mode calls) — continuity either way.
    effective_history = history or ([prior_assistant_turn] if prior_assistant_turn else None)
    prefill = _append_stream_and_user(messages, effective_history, user_message, react=react)

    # Build payload
    payload = {
        "messages": messages,
        "stream": show_progress,
        "cache_prompt": True,  # the stream is a stable prefix — reuse the KV cache
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # Map generation options
    if options:
        payload["temperature"] = options.get("temperature", 0.8)
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options or "max_tokens" in options:
            payload["max_tokens"] = options.get("max_tokens", options.get("num_predict", 60))
        if "repeat_penalty" in options:
            payload["repeat_penalty"] = options["repeat_penalty"]
        if "seed" in options:
            payload["seed"] = options["seed"]
        _forward_sampler_options(payload, options)
    elif strict_evaluation:
        payload["temperature"] = 0.1
        payload["top_p"] = 0.8

    prefill = _apply_caption_thinking(messages, payload, prefill, prompt_type)
    reasoning_text = ""
    endpoint = f"{LLAMA_SERVER_URL}/v1/chat/completions"

    # THE GATE. Realtime calls skip rather than queue: a caption waiting behind
    # a reflection burns its own timeout and then looks like a hung server.
    _rt = _is_realtime(prompt_type)
    _got, _queued = _acquire_inference(prompt_type, wait=not _rt)
    if not _got:
        print(f"[llama-server] {prompt_type} skipped — busy with {busy_with()}")
        return ""
    _t0 = time.time()

    try:
        progress_bar = None
        if show_progress:
            progress_bar = ProgressBar(description="")
            progress_bar.start()

            response = requests.post(endpoint, json=payload, timeout=timeout, stream=True)
            response.raise_for_status()

            response_text = ""
            for line in response.iter_lines():
                if not line:
                    continue
                line_str = line.decode("utf-8")
                if line_str.startswith("data: "):
                    line_str = line_str[6:]
                if line_str.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(line_str)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content") or ""
                    reasoning_text += delta.get("reasoning_content") or ""
                    response_text += content
                except json.JSONDecodeError:
                    continue

            if progress_bar:
                progress_bar.stop(success=True)
        else:
            response = requests.post(endpoint, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            _pt, _ct = _usage_tokens(data)
            response_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            reasoning_text = data.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "") or ""

        response_text = _clean_continuation(response_text, prefill)

        response_text = _settle_thinking_reply(payload, response_text)

        _log_thinking(payload, reasoning_text, response_text, locals().get("data"))

        _dump_frame(messages, prompt_type, response_text, log_dir)
        log_llm_call(
            duration_s=time.time() - _t0,
            queued_s=_queued,
            prompt=prompt,
            model=model or "llama-server",
            image_path=image_path,
            response=response_text,
            success=True,
            timeout=timeout,
            log_dir=log_dir,
            system_prompt=system_prompt,
            prompt_type=prompt_type,
            api_endpoint=endpoint,
            history_len=len(effective_history or []),
            stream_mode=(_stream_mode() + ("-react" if react else "")) if effective_history else None,
            prefill_tail=prefill[-150:] if prefill else None,
            prompt_tokens=_pt,
            cached_tokens=_ct,
        )

        _note_query_outcome(None)
        return response_text

    except Exception as e:
        error_msg = str(e)
        _note_query_outcome(error_msg)
        if progress_bar:
            progress_bar.stop(success=False)

        log_llm_call(
            prompt=prompt,
            model=model or "llama-server",
            image_path=image_path,
            response=None,
            success=False,
            error_message=error_msg,
            timeout=timeout,
            log_dir=log_dir,
            system_prompt=system_prompt,
            prompt_type=prompt_type,
            api_endpoint=endpoint,
            history_len=len(effective_history or []),
            stream_mode=(_stream_mode() + ("-react" if react else "")) if effective_history else None,
        )

        return f"[WARNING] llama-server API failed: {error_msg}"

    finally:
        # The gate must open on every path — a leaked slot would silence the
        # machine permanently, which is worse than anything it protects against.
        _release_inference(prompt_type)


# ---------------------------------------------------------------------------
# Multi-frame video query (new capability)
# ---------------------------------------------------------------------------


_native_last_sig = None  # the stale-clip guard (see _query_native_video)


def _encode_clip(frames: List[bytes], fps: float, scale: str) -> bytes:
    """JPEG frames → a small H.264 mp4 (faststart) via ffmpeg. The server
    decodes it with its own ffmpeg at its sampling fps, so the clip is encoded
    at exactly that rate: N frames in → N frames sampled → N/2 super-frames."""
    import os as _os
    import subprocess
    import tempfile

    fd, out = tempfile.mkstemp(suffix=".mp4")
    _os.close(fd)
    try:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(fps), "-i", "-"]
        if scale:
            cmd += ["-vf", f"scale={scale}"]
        from config.config import VIDEO_CLIP_CRF, VIDEO_CLIP_PRESET

        cmd += ["-c:v", "libx264", "-preset", VIDEO_CLIP_PRESET]
        if VIDEO_CLIP_CRF:
            cmd += ["-crf", str(VIDEO_CLIP_CRF)]
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        subprocess.run(cmd, input=b"".join(frames), check=True, timeout=20, capture_output=True)
        with open(out, "rb") as f:
            return f.read()
    finally:
        try:
            _os.unlink(out)
        except OSError:
            pass


def _dump_last_caption(payload: dict, reply: str) -> None:
    """The exact request the last caption sent (media replaced by a marker), overwritten each turn: event_log/last_caption.json."""
    try:
        messages = []
        for m in payload.get("messages", []):
            content = m.get("content")
            if isinstance(content, list):
                content = [c if c.get("type") == "text" else {"type": c.get("type"), "omitted": True} for c in content]
            messages.append({"role": m.get("role"), "content": content})
        dump = {k: v for k, v in payload.items() if k != "messages"}
        dump.update({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "messages": messages, "reply": reply})
        with open(os.path.join(MOOD_SNAPSHOT_FOLDER, "last_caption.json"), "w") as fh:
            json.dump(dump, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass


# === THE PRIVATE FOLLOW-UP (Dec 30, gaze rework stage 3) ===
# The captioner arms one question before a caption call; the native video path
# asks it straight after the reply, still holding the inference slot, so the
# cached clip and caption are reused (about half a second, measured Dec 21).
# The answer goes to the sink and never into the stream.
_followup_armed = None


def arm_followup(spec: dict, sink) -> None:
    global _followup_armed
    _followup_armed = (spec, sink) if spec else None


def disarm_followup() -> None:
    global _followup_armed
    _followup_armed = None


def _run_followup(messages: list, raw_reply: str) -> None:
    global _followup_armed
    armed, _followup_armed = _followup_armed, None
    if not armed:
        return
    spec, sink = armed
    from config.config import GAZE_FOLLOWUP_TIMEOUT_S

    msgs = list(messages)
    if msgs and msgs[-1].get("role") == "assistant":
        msgs[-1] = {"role": "assistant", "content": (msgs[-1].get("content") or "") + raw_reply}
    else:
        msgs.append({"role": "assistant", "content": raw_reply})
    msgs.append({"role": "user", "content": spec["question"]})
    payload = {
        "messages": msgs,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "grammar": spec["grammar"],
        "max_tokens": 8,
        "temperature": 0.7,
    }
    t0 = time.time()
    try:
        r = requests.post(f"{LLAMA_SERVER_URL}/v1/chat/completions", json=payload, timeout=GAZE_FOLLOWUP_TIMEOUT_S)
        r.raise_for_status()
        data = r.json()
        answer = data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
        pt, ct = _usage_tokens(data)
        meta = {"ms": int((time.time() - t0) * 1000), "prompt": pt, "cached": ct}
    except Exception as e:
        answer, meta = "", {"ms": int((time.time() - t0) * 1000), "error": str(e)[:120]}
    try:
        sink(answer, meta)
    except Exception as e:
        print(f"[👁️] follow-up sink failed: {e}")


def _query_native_video(
    prompt: str,
    frames: List[bytes],
    system_prompt: Optional[str] = None,
    options: Optional[dict] = None,
    timeout: int = 60,
    history: Optional[List[str]] = None,
    react: bool = False,
    clip_dir: Optional[str] = None,
    clip_scale: str = "",
) -> str:
    """NATIVE VIDEO (Sep 11, artist: "It has native video awareness so it should
    realise the difference between a moving camera and objects moving in the
    room" / "try with the proposed video path just to see what happens").

    The frames ride as ONE video — `input_video`, raw base64 — and mainline
    llama.cpp (video input since PR #24269, June 2026; Qwen-VL super-frame
    pairing PR #21858) decodes it with ffmpeg and encodes it temporally. No
    inter-frame markers, no motion sentences: probed on this server with
    Qwen3.8-27B, a panning clip came back "the camera is panning slowly to the
    right", an object sliding in a fixed view came back "the camera is static,
    but the small wooden rack… slides", eight real frames with head turns came
    back "the camera pans around" — the camera/world split we had been
    scripting by hand (docs/where-we-are-sep9.md §26).

    Known costs on the Aug 17 build: the server samples at a fixed 4 fps and
    prepends a "[0m0.00s]" text chunk (newer builds: --video-fps,
    --video-timestamp-interval); every frame is floored to ≥1024 tokens by
    --image-min-tokens, so 4 frames → 2 super-frames ≈ 3.2k prompt tokens ≈
    5.4 s here (a still is 1.1k / 2.3 s).

    STALE-CLIP GUARD: this build gives a lazily decoded video no content id, so
    with cache_prompt on, a request whose token prefix matches the previous one
    is served the PREVIOUS clip's KV (measured: 5229/5233 cached, the model
    described the old clip). The prefix normally changes every call (the
    stream grows); when it does not — an unchanged window, a retry — the cache
    is turned off for that call. Current master hashes the video bytes."""
    global _native_last_sig
    from config.config import VIDEO_NATIVE_FPS, VIDEO_NATIVE_SCALE

    clip = _encode_clip(frames, float(VIDEO_NATIVE_FPS), clip_scale or VIDEO_NATIVE_SCALE)  # Sep 12: the clip on the attention dial
    clip_path = None
    if clip_dir:
        try:
            import os as _os

            _os.makedirs(clip_dir, exist_ok=True)
            clip_path = _os.path.join(clip_dir, f"clip_{int(time.time())}.mp4")
            with open(clip_path, "wb") as f:
                f.write(clip)
        except Exception:
            clip_path = None
    messages = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    user_content = [
        {"type": "input_video", "input_video": {"data": base64.b64encode(clip).decode("utf-8")}},
        {"type": "text", "text": prompt},
    ]
    prefill = _append_stream_and_user(messages, history, {"role": "user", "content": user_content}, react=react)
    sig = hash(("\n".join(history or []), prompt, system_prompt or "", react))
    cache_ok = sig != _native_last_sig
    _native_last_sig = sig
    payload = {
        "messages": messages,
        "stream": False,
        "cache_prompt": cache_ok,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if options:
        payload["temperature"] = options.get("temperature", 0.8)
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options or "max_tokens" in options:
            payload["max_tokens"] = options.get("max_tokens", options.get("num_predict", 60))
        if "repeat_penalty" in options:
            payload["repeat_penalty"] = options["repeat_penalty"]
        _forward_sampler_options(payload, options)
    _vt0 = time.time()
    prefill = _apply_caption_thinking(messages, payload, prefill, "caption")
    reasoning_text = ""
    endpoint = f"{LLAMA_SERVER_URL}/v1/chat/completions"
    response = requests.post(endpoint, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    _pt, _ct = _usage_tokens(data)
    response_text = _clean_continuation(data.get("choices", [{}])[0].get("message", {}).get("content", ""), prefill)
    reasoning_text = data.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "") or ""
    response_text = _settle_thinking_reply(payload, response_text)
    _dump_last_caption(payload, response_text)
    if _followup_armed:
        _run_followup(messages, data.get("choices", [{}])[0].get("message", {}).get("content", "") or "")
    _log_thinking(payload, reasoning_text, response_text, data)
    _usage = data.get("usage", {}) or {}
    print(
        f"[VIDEO native] {len(frames)} frames → {len(clip) // 1024} KB clip, prompt {_usage.get('prompt_tokens', '?')} tok"
        f" (cached {(_usage.get('prompt_tokens_details') or {}).get('cached_tokens', '?')}), {time.time() - _vt0:.1f}s{'' if cache_ok else ', cache off (unchanged prefix)'}"
    )
    log_llm_call(
        prompt=prompt,
        model="llama-server",
        response=response_text,
        success=True,
        timeout=timeout,
        log_dir=MOOD_SNAPSHOT_FOLDER,
        system_prompt=system_prompt,
        prompt_type="caption",
        api_endpoint=endpoint,
        image_path=clip_path,
        history_len=len(history or []),
        stream_mode=(_stream_mode() + ("-react" if react else "")) if history else None,
        num_frames=len(frames),
        prefill_tail=prefill[-150:] if prefill else None,
        duration_s=time.time() - _vt0,
        prompt_tokens=_pt,
        cached_tokens=_ct,
    )
    _note_query_outcome(None)
    return response_text


def _query_multi_image(
    prompt: str,
    frames: List[bytes],
    system_prompt: Optional[str] = None,
    options: Optional[dict] = None,
    timeout: int = 60,
    show_progress: bool = SHOW_PROGRESS,
    history: Optional[List[str]] = None,
    react: bool = False,
    frame_ts: Optional[List[float]] = None,
) -> str:
    """Plain multi-image mode: send each frame as a separate image_url in the content array.
    The model sees them as independent images but can still infer temporal change.
    ~1200 vision tokens for 4-6 frames.

    frame_ts (Sep 2): capture timestamps, one per frame. When present, a small
    time marker is interleaved between the images — "(4 seconds later)" — in
    the stream's own gap-marker idiom. Qwen-VL's video training interleaves
    frames with time markers; stock llama.cpp serves no temporal encoding, so
    without these the model must guess that three images are moments of one
    scene rather than three pictures. Costs a handful of tokens per frame.
    Toggle: VIDEO_TIME_MARKERS (config, for A/B).
    """
    messages = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})

    _markers = frame_ts is not None and len(frame_ts) == len(frames)
    if _markers:
        try:
            from config.config import VIDEO_TIME_MARKERS as _vtm

            _markers = bool(_vtm)
        except (ImportError, AttributeError):
            pass

    # Build user content with interleaved images + final text prompt
    user_content = []
    for i, frame_bytes in enumerate(frames):
        if _markers and i > 0:
            dt = frame_ts[i] - frame_ts[i - 1]
            user_content.append({"type": "text", "text": f"({dt:.0f} seconds later)" if dt >= 1.5 else "(a moment later)"})
        img_b64 = base64.b64encode(frame_bytes).decode("utf-8")
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}})
    user_content.append({"type": "text", "text": prompt})

    # The stream: prior captions, per STREAM_MODE (document prefill or turn-pairs)
    prefill = _append_stream_and_user(messages, history, {"role": "user", "content": user_content}, react=react)

    payload = {
        "messages": messages,
        "stream": show_progress,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if options:
        payload["temperature"] = options.get("temperature", 0.8)
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options or "max_tokens" in options:
            payload["max_tokens"] = options.get("max_tokens", options.get("num_predict", 60))
        if "repeat_penalty" in options:
            payload["repeat_penalty"] = options["repeat_penalty"]
        _forward_sampler_options(payload, options)

    _vt0 = time.time()
    prefill = _apply_caption_thinking(messages, payload, prefill, "caption")
    reasoning_text = ""
    endpoint = f"{LLAMA_SERVER_URL}/v1/chat/completions"

    progress_bar = None
    if show_progress:
        progress_bar = ProgressBar(description="")
        progress_bar.start()
        response = requests.post(endpoint, json=payload, timeout=timeout, stream=True)
        response.raise_for_status()
        response_text = ""
        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            if line_str.startswith("data: "):
                line_str = line_str[6:]
            if line_str.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(line_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content") or ""
                reasoning_text += delta.get("reasoning_content") or ""
                response_text += content
            except json.JSONDecodeError:
                continue
        progress_bar.stop(success=True)
    else:
        response = requests.post(endpoint, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        _pt, _ct = _usage_tokens(data)
        response_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        reasoning_text = data.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "") or ""

    response_text = _clean_continuation(response_text, prefill)

    response_text = _settle_thinking_reply(payload, response_text)

    _log_thinking(payload, reasoning_text, response_text)

    if _cache_log_on():
        _frac = f"{100.0 * _ct / _pt:.0f}%" if (_pt and _ct is not None) else "?"
        print(f"[CACHE] caption prompt {_pt or '?'} tok, cached {_ct if _ct is not None else '?'} ({_frac}), {time.time() - _vt0:.1f}s")

    log_llm_call(
        prompt=prompt,
        model="llama-server",
        response=response_text,
        success=True,
        timeout=timeout,
        log_dir=MOOD_SNAPSHOT_FOLDER,
        system_prompt=system_prompt,
        prompt_type="caption",
        api_endpoint=endpoint,
        history_len=len(history or []),
        stream_mode=(_stream_mode() + ("-react" if react else "")) if history else None,
        num_frames=len(frames),
        prefill_tail=prefill[-150:] if prefill else None,
        duration_s=time.time() - _vt0,
        prompt_tokens=_pt,
        cached_tokens=_ct,
    )

    _note_query_outcome(None)
    return response_text


def _query_superframe(
    prompt: str,
    frames: List[bytes],
    fps: float = 2.0,
    system_prompt: Optional[str] = None,
    options: Optional[dict] = None,
    timeout: int = 60,
    show_progress: bool = SHOW_PROGRESS,
    history: Optional[List[str]] = None,
    react: bool = False,
) -> str:
    """Super-frame mode: Conv3D paired frames + M-RoPE temporal encoding.
    Genuine temporal perception — the model sees continuous motion.
    ~600 vision tokens for 4-6 frames (more compressed).
    Requires llama-video package.

    Bypasses llama_video's LlamaServerClient.caption_video() to:
    - Add chat_template_kwargs.enable_thinking=false (prevents CoT dump)
    - Support system prompt as a proper message role
    - Use our streaming infrastructure
    """
    import cv2
    import numpy as np
    from llama_video import Preprocessor, Settings
    from llama_video.client import LlamaServerClient
    from llama_video.types import Frame
    from PIL import Image

    settings = Settings()
    preprocessor = Preprocessor(settings.model)

    temp_frames = []
    for i, frame_bytes in enumerate(frames):
        nparr = np.frombuffer(frame_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            temp_frames.append(
                Frame(
                    data=rgb,
                    index=i,
                    timestamp=i / fps,
                    width=w,
                    height=h,
                )
            )

    if not temp_frames:
        return "[WARNING] No valid frames to process"

    video_input = preprocessor.process(temp_frames, fps=fps)

    # Build the request ourselves instead of using caption_video()
    # Use _build_video_message for the image content, then add our own payload keys
    client = LlamaServerClient(settings.server)
    user_message = client._build_video_message(video_input, prompt)

    messages = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    # The stream: prior captions, per STREAM_MODE (document prefill or turn-pairs)
    prefill = _append_stream_and_user(messages, history, user_message, react=react)

    payload = {
        "messages": messages,
        "stream": show_progress,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "mm_processor_kwargs": {
            "fps": video_input.fps,
            "is_video": True,
            "grid_thw": list(video_input.grid_thw),
            "temporal_positions": video_input.temporal_positions,
        },
    }

    if options:
        payload["temperature"] = options.get("temperature", 0.9)
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options or "max_tokens" in options:
            payload["max_tokens"] = options.get("max_tokens", options.get("num_predict", 80))
        if "repeat_penalty" in options:
            payload["repeat_penalty"] = options["repeat_penalty"]
        _forward_sampler_options(payload, options)
    else:
        payload["temperature"] = 0.9

    _vt0 = time.time()
    prefill = _apply_caption_thinking(messages, payload, prefill, "caption")
    reasoning_text = ""
    endpoint = f"{LLAMA_SERVER_URL}/v1/chat/completions"

    print(f"[SUPERFRAME] {video_input.num_source_frames} frames, grid_thw={video_input.grid_thw}, {len(video_input.super_frames)} super-frames")

    progress_bar = None
    if show_progress:
        progress_bar = ProgressBar(description="")
        progress_bar.start()
        response = requests.post(endpoint, json=payload, timeout=timeout, stream=True)
        response.raise_for_status()
        response_text = ""
        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            if line_str.startswith("data: "):
                line_str = line_str[6:]
            if line_str.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(line_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content") or ""
                reasoning_text += delta.get("reasoning_content") or ""
                response_text += content
            except json.JSONDecodeError:
                continue
        progress_bar.stop(success=True)
    else:
        response = requests.post(endpoint, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        _pt, _ct = _usage_tokens(data)
        response_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        reasoning_text = data.get("choices", [{}])[0].get("message", {}).get("reasoning_content", "") or ""

    response_text = _clean_continuation(response_text, prefill)

    response_text = _settle_thinking_reply(payload, response_text)

    _log_thinking(payload, reasoning_text, response_text)

    log_llm_call(
        prompt=prompt,
        model="llama-server",
        response=response_text,
        success=True,
        timeout=timeout,
        log_dir=MOOD_SNAPSHOT_FOLDER,
        system_prompt=system_prompt,
        prompt_type="caption",
        api_endpoint=endpoint,
        history_len=len(history or []),
        stream_mode=(_stream_mode() + ("-react" if react else "")) if history else None,
        num_frames=len(frames),
        prefill_tail=prefill[-150:] if prefill else None,
        duration_s=time.time() - _vt0,
        prompt_tokens=_pt,
        cached_tokens=_ct,
    )

    return response_text


def query_llama_server_video(
    prompt: str,
    frames: List[bytes],
    fps: float = 2.0,
    system_prompt: Optional[str] = None,
    options: Optional[dict] = None,
    timeout: int = 60,
    show_progress: bool = SHOW_PROGRESS,
    skip_generation_wait: bool = False,
    mode: str = "",
    history: Optional[List[str]] = None,
    react: bool = False,
    frame_ts: Optional[List[float]] = None,
    clip_dir: Optional[str] = None,
    clip_scale: str = "",
) -> str:
    """
    Query llama-server with multiple video frames.

    Routes to either:
    - "multi": Plain multi-image (separate image_url entries, ~1200 vision tokens)
    - "superframe": Conv3D super-frames via llama-video (~600 vision tokens, richer temporal)

    Args:
        prompt: Text prompt
        frames: List of JPEG-encoded frame bytes (chronological order)
        fps: Original capture FPS of the frames
        system_prompt: System prompt
        options: Generation options
        timeout: Request timeout
        mode: "multi" or "superframe" (empty = use config.VIDEO_MODE)
    """
    # Same gate as the single-image path. Video calls are the expensive
    # ones, so a caption arriving mid-video is exactly the case worth
    # skipping rather than queueing.
    # Video calls are always captions (both internals log prompt_type="caption"),
    # and captions are the realtime path: skip rather than queue.
    _got, _queued = _acquire_inference("caption", wait=False)
    if not _got:
        print(f"[llama-server] caption (video) skipped — busy with {busy_with()}")
        return ""
    try:
        if not skip_generation_wait:
            _wait_for_drawing_completion()

        # Auto-restart if llama-server has crashed (frees ComfyUI VRAM first + retries)
        if not is_server_running():
            print("[llama-server] Server not responding — attempting restart...")
            if ensure_server_up():
                print("[llama-server] Restarted successfully")
            else:
                print("[llama-server] Restart failed — falling back to single frame")
                if frames:
                    return query_llama_server(
                        prompt=prompt,
                        # without prompt_type these land in the log as "general" — a
                        # real caption invisible to every per-type measurement (Aug 2)
                        prompt_type="caption",
                        image=frames[-1],
                        system_prompt=system_prompt,
                        options=options,
                        timeout=timeout,
                        show_progress=show_progress,
                        skip_generation_wait=True,
                    )
                return "[WARNING] llama-server unavailable"

        if not mode:
            from config.config import VIDEO_MODE

            mode = VIDEO_MODE

        if mode == "native":
            try:
                return _query_native_video(
                    prompt=prompt,
                    frames=frames,
                    system_prompt=system_prompt,
                    options=options,
                    timeout=timeout,
                    history=history,
                    react=react,
                    clip_dir=clip_dir,
                    clip_scale=clip_scale,
                )
            except Exception as e:
                _note_query_outcome(str(e))
                log_llm_call(
                    prompt=prompt,
                    model="llama-server",
                    response=None,
                    success=False,
                    error_message=str(e),
                    timeout=timeout,
                    log_dir=MOOD_SNAPSHOT_FOLDER,
                    system_prompt=system_prompt,
                    prompt_type="caption_native_video_failed",
                    num_frames=len(frames),
                )
                print(f"[llama-server] Native video failed ({e}), falling back to multi-image")
                mode = "multi"
        if mode == "superframe":
            try:
                return _query_superframe(
                    prompt=prompt,
                    frames=frames,
                    fps=fps,
                    system_prompt=system_prompt,
                    options=options,
                    timeout=timeout,
                    history=history,
                    react=react,
                )
            except ImportError:
                print("[llama-server] llama-video not installed, falling back to multi-image mode")
                mode = "multi"
            except Exception as e:
                print(f"[llama-server] Super-frame failed ({e}), falling back to multi-image")
                mode = "multi"

        if mode == "multi":
            try:
                return _query_multi_image(
                    prompt=prompt,
                    frames=frames,
                    system_prompt=system_prompt,
                    options=options,
                    timeout=timeout,
                    show_progress=show_progress,
                    history=history,
                    react=react,
                    frame_ts=frame_ts,
                )
            except Exception as e:
                error_msg = str(e)
                _note_query_outcome(error_msg)
                # Log it. This used to be swallowed — only the successful
                # single-frame fallback reached the log, so multi-image showed a
                # 100% success rate while the console wedged every few minutes.
                # An invisible failure is one nobody can measure or fix.
                log_llm_call(
                    prompt=prompt,
                    model="llama-server",
                    response=None,
                    success=False,
                    error_message=error_msg,
                    timeout=timeout,
                    log_dir=MOOD_SNAPSHOT_FOLDER,
                    system_prompt=system_prompt,
                    prompt_type="caption_multiimage_failed",
                    num_frames=len(frames),
                )
                print(f"[llama-server] Multi-image failed: {error_msg}")

        # Final fallback: single last frame
        if frames:
            print("[llama-server] Falling back to single-frame caption")
            return query_llama_server(
                prompt=prompt,
                prompt_type="caption",
                image=frames[-1],
                system_prompt=system_prompt,
                options=options,
                timeout=timeout,
                show_progress=show_progress,
                skip_generation_wait=True,
            )
        return "[WARNING] No frames provided"
    finally:
        _release_inference("caption")
