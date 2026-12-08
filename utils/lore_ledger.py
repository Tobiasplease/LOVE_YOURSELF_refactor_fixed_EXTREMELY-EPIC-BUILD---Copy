"""The lore ledger — the machine's own inventions, with memory (Sep 3).

Two stores, one file (event_log/lore_ledger.json):

- REVERIES: the raw imagination record — clean drift-turn output, rolling,
  ~day-scale. Read by the reflection spine as "things you've imagined lately
  — your own inventions, not observations". Never read by concepts,
  compression, events, or any world-fact path.
- THREADS: durable lore distilled by the reflection's cold pass — an ongoing
  story/theory in the machine's own words, with the want-ledger's proven
  lifecycle shape: affirmations extend a thread, new material opens one,
  old ones fade. Re-enters the voice as a dosed arc-line and as an
  occasional drift seed — never as verbatim prose.
- THE NAME: a single self-name slot with history. A distilled name replaces
  the standing one (the old name is kept in history); identity surfaces it
  through the existing dose.

Doctrine (feedback_lore_vs_facts): lore is not world-state. Nothing here
attests anything about the room; everything re-enters marked as the
machine's own telling, so it can never override live perception.
"""

import json
import os
import threading
import time
from typing import Dict, List, Optional

from config.config import MOOD_SNAPSHOT_FOLDER
from utils.invented_numerals import refuse

_LEDGER_PATH = os.path.join(MOOD_SNAPSHOT_FOLDER, "lore_ledger.json")

_STOP_WORDS = frozenset(
    "the a an and or but of to in on at by for with from as is are was were be been it its "
    "this that i you he she they we my your their about into over under have has had".split()
)


def _content_words(text: str) -> set:
    words = [w.strip(".,;:!?\"'()—-") for w in (text or "").lower().split()]
    return {w for w in words if len(w) > 2 and w not in _STOP_WORDS}


_embedder = None
_embedder_dead = False


def _embed(texts: List[str]) -> Optional[List[List[float]]]:
    """Chroma's own default embedder, lazily. Returns None on any failure so
    every caller falls back to the word-overlap test (Nov 30)."""
    global _embedder, _embedder_dead
    if _embedder_dead or not texts:
        return None
    try:
        if _embedder is None:
            from chromadb.utils import embedding_functions

            _embedder = embedding_functions.DefaultEmbeddingFunction()
        return [list(v) for v in _embedder(texts)]
    except Exception:
        _embedder_dead = True
        return None


def _cosine(a, b) -> float:
    try:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        return dot / (na * nb) if na and nb else 0.0
    except Exception:
        return 0.0


class LoreLedger:
    def __init__(self, state_path: str = None):
        self._lock = threading.Lock()
        self.state_path = state_path or _LEDGER_PATH
        self._data = {"reveries": [], "threads": [], "name": None, "name_history": [], "questions": []}
        self._load()

    def _load(self):
        try:
            if os.path.exists(self.state_path):
                with open(self.state_path) as f:
                    stored = json.load(f)
                for k in self._data:
                    if k in stored:
                        self._data[k] = stored[k]
        except Exception:
            pass

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            with open(self.state_path, "w") as f:
                json.dump(self._data, f, indent=2)
        except Exception:
            pass

    # -- reveries: the imagination record --------------------------------

    def note_reverie(self, text: str) -> None:
        """One clean drift output. Echo-gated drifts must not arrive here —
        a borrowed refrain re-taught at reflection level is the same disease."""
        from config.config import LORE_REVERIES_MAX

        text = (text or "").strip()
        if len(text) < 12 or refuse(text, "reverie"):
            return
        with self._lock:
            self._data["reveries"].append({"ts": time.time(), "text": text[:400]})
            self._data["reveries"] = self._data["reveries"][-LORE_REVERIES_MAX:]
            self._save()

    def recent_reveries(self, n: int = 5) -> List[Dict]:
        with self._lock:
            return [dict(r) for r in self._data["reveries"][-n:]]

    # -- threads: durable lore with lifecycle ----------------------------

    def note_lore(self, text: str) -> str:
        """A distilled ongoing imagining. If it continues an existing thread it
        affirms and extends it (the thread's text becomes the newest telling,
        the previous one goes to history); otherwise a new thread opens.
        Returns "affirmed"|"opened". Nov 30: the continues-it test is
        _affirm_target_locked, by meaning rather than word overlap."""
        from config.config import LORE_AFFIRM_BY_MEANING, LORE_THREADS_MAX

        text = (text or "").strip()
        if len(text) < 8 or refuse(text, "lore thread"):
            return ""
        if LORE_AFFIRM_BY_MEANING and _embedder is None and not _embedder_dead:
            _embed(["warm"])  # the first load reads an ONNX model from disk; not under the lock
        now = time.time()
        with self._lock:
            match = self._affirm_target_locked(text)
            if match is not None:
                match["history"] = (match.get("history") or [])[-11:] + [{"ts": now, "text": match["text"]}]
                match["text"] = text[:300]
                match["last_ts"] = now
                match["times_affirmed"] = match.get("times_affirmed", 0) + 1
                if match.get("status") != "alive":
                    match["status"] = "alive"
                self._save()
                return "affirmed"
            self._data["threads"].append(
                {"text": text[:300], "first_ts": now, "last_ts": now, "times_affirmed": 0, "times_surfaced": 0, "status": "alive", "history": []}
            )
            alive = [t for t in self._data["threads"] if t.get("status") == "alive"]
            if len(alive) > LORE_THREADS_MAX:
                oldest = min(alive, key=lambda t: t.get("last_ts", 0))
                oldest["status"] = "faded"
            self._save()
            return "opened"

    def _affirm_target_locked(self, text: str) -> Optional[Dict]:
        """Which existing thread, if any, this telling continues. Candidates are
        of any status: a thread restated in the machine's own words is its own
        vote to take it up again, not a rival (the Sep 13 revival rule).

        Nov 30: by MEANING, not word overlap. The Jaccard test at 0.25 was
        cleared by a restatement and failed by a development, so a theory that
        moved opened a competitor and evicted something. Falls back to the
        original test whenever the embedder is unavailable."""
        from config.config import LORE_AFFIRM_BY_MEANING, LORE_AFFIRM_SIMILARITY

        cands = [t for t in self._data["threads"] if t.get("status") in ("alive", "dormant", "faded")]
        if not cands:
            return None

        if LORE_AFFIRM_BY_MEANING:
            vecs = _embed([text] + [t.get("text", "") for t in cands])
            if vecs and len(vecs) == len(cands) + 1:
                scored = [(_cosine(vecs[0], vecs[i + 1]), t) for i, t in enumerate(cands)]
                best_score, best = max(scored, key=lambda x: x[0])
                return best if best_score >= LORE_AFFIRM_SIMILARITY else None

        new_words = _content_words(text)
        for t in cands:
            old_words = _content_words(t.get("text", ""))
            if old_words and len(new_words & old_words) / max(1, len(new_words | old_words)) >= 0.25:
                return t
        return None

    def thread_pool(self, n: int = 5) -> List[Dict]:
        """What the caption line may reach. Alive threads newest-first, plus at
        most ONE revived candidate: a FADED thread, least-surfaced first.

        Before this the line read alive_threads(3) sorted by last_ts, so the
        reachable set was the three most recently touched — a thread left alone
        stopped surfacing and could never earn a return.

        DORMANT is deliberately excluded. The two exits are not alike: dormant
        means offered PRUNE_OFFERS times and ignored, and the Sep 13 ruling is
        that only the machine wandering back revives those. Faded means evicted
        by cap pressure, which 58% of threads met without ever being surfaced
        once — those never had a chance, and this is the slot that gives them
        one."""
        with self._lock:
            alive = sorted(
                [dict(t) for t in self._data["threads"] if t.get("status") == "alive"],
                key=lambda t: -t.get("last_ts", 0),
            )[: max(1, n)]
            cold = [dict(t) for t in self._data["threads"] if t.get("status") == "faded"]
        if cold:
            alive.append(min(cold, key=lambda t: (int(t.get("times_surfaced", 0)), t.get("last_surfaced_ts", 0.0))))
        return alive

    # -- returns: a thread taken up again (Sep 13) -----------------------

    def _thread_by_key(self, key) -> Optional[Dict]:
        """A thread by its first_ts, which is stable for its whole life."""
        if key is None:
            return None
        k = float(key.get("first_ts", 0)) if isinstance(key, dict) else float(key)
        for t in self._data["threads"]:
            if abs(float(t.get("first_ts", 0)) - k) < 0.001:
                return t
        return None

    def note_return(self, key, source: str, advance: str = "") -> bool:
        """The machine came back to this thread. `source` is how it came back
        (reflection | drift | caption); `advance` is where it got to, in its
        own words. A dormant thread returned to wakes up — the machine
        wandering back into a story of its own accord is the only vote that
        counts (Sep 13: nothing recorded returns, so 0 of 247 threads were
        ever continued)."""
        with self._lock:
            t = self._thread_by_key(key)
            if t is None:
                return False
            rs = t.setdefault("returns", [])
            rs.append({"ts": time.time(), "source": str(source)[:20], "advance": (advance or "").strip()[:200]})
            t["returns"] = rs[-8:]
            t["last_ts"] = time.time()
            if t.get("status") in ("dormant", "faded"):
                t["status"] = "alive"
            self._save()
            return True

    def note_return_by_overlap(self, text: str, source: str = "caption", min_words: int = None, advance: str = None) -> Optional[Dict]:
        """Did this text wander back into a thread on its own? Content-word
        overlap only — no call, no model. Returns the thread it landed in."""
        from config.config import LORE_THREAD_RETURN_MIN_WORDS

        need = int(min_words or LORE_THREAD_RETURN_MIN_WORDS)
        words = _content_words(text)
        if len(words) < need:
            return None
        best, best_n = None, 0
        with self._lock:
            for t in self._data["threads"]:
                n = len(words & _content_words(t.get("text", "")))
                if n >= need and n > best_n:
                    best, best_n = t, n
        if best is None:
            return None
        key = float(best.get("first_ts", 0))
        return dict(best) if self.note_return(key, source, advance if advance is not None else text) else None

    def _prune_locked(self) -> int:
        """Offered and never returned to, PRUNE_OFFERS times over: dormant.
        Kept in the file — a thread the machine finds its own way back to
        wakes up (note_return)."""
        from config.config import LORE_THREAD_PRUNE_OFFERS

        n = 0
        for t in self._data["threads"]:
            if t.get("status") != "alive":
                continue
            if not t.get("returns") and int(t.get("times_surfaced", 0)) >= int(LORE_THREAD_PRUNE_OFFERS):
                t["status"] = "dormant"
                n += 1
        return n

    def thread_stats(self) -> Dict:
        """For the measurement: offered, returned to, dormant."""
        with self._lock:
            ts = self._data["threads"]
            return {
                "threads": len(ts),
                "alive": sum(1 for t in ts if t.get("status") == "alive"),
                "dormant": sum(1 for t in ts if t.get("status") == "dormant"),
                "faded": sum(1 for t in ts if t.get("status") == "faded"),
                "affirmed": sum(1 for t in ts if int(t.get("times_affirmed", 0)) > 0),
                "never_surfaced": sum(1 for t in ts if not int(t.get("times_surfaced", 0))),
                "offered": sum(1 for t in ts if int(t.get("times_surfaced", 0)) > 0),
                "returned": sum(1 for t in ts if t.get("returns")),
                "returns": sum(len(t.get("returns") or []) for t in ts),
            }

    def alive_threads(self, n: int = 6) -> List[Dict]:
        with self._lock:
            alive = [dict(t) for t in self._data["threads"] if t.get("status") == "alive"]
        return sorted(alive, key=lambda t: -t.get("last_ts", 0))[:n]

    def pick_seed(self) -> Optional[Dict]:
        """One alive thread for a drift to open from — least-recently
        surfaced first, so no single story monopolizes the daydreams. Sep 13:
        threads the machine has actually come back to are preferred, so a
        living story compounds instead of competing with the ones nothing ever
        returned to; those go dormant after LORE_THREAD_PRUNE_OFFERS offers."""
        with self._lock:
            self._prune_locked()
            alive = [t for t in self._data["threads"] if t.get("status") == "alive"]
            if not alive:
                return None
            pool = [t for t in alive if t.get("returns")] or alive
            pick = min(pool, key=lambda t: t.get("last_surfaced_ts", 0.0))
            pick["times_surfaced"] = pick.get("times_surfaced", 0) + 1
            pick["last_surfaced_ts"] = time.time()
            self._save()
            return dict(pick)

    # -- open questions (Sep 4, attention round) -------------------------

    def note_question(self, text: str) -> bool:
        """A question the reflection is still carrying — harvested by the
        distiller, never invited. Near-duplicates refresh the standing one;
        the store caps at QUESTIONS_MAX with the oldest fading."""
        from config.config import QUESTIONS_MAX

        text = (text or "").strip()
        if len(text) < 8 or "?" not in text or refuse(text, "question"):
            return False
        now = time.time()
        new_words = _content_words(text)
        with self._lock:
            qs = self._data.setdefault("questions", [])
            for q in qs:
                if q.get("status") == "open":
                    old_words = _content_words(q.get("text", ""))
                    if old_words and len(new_words & old_words) / max(1, len(new_words | old_words)) >= 0.4:
                        q["last_ts"] = now
                        q["times_affirmed"] = q.get("times_affirmed", 0) + 1
                        self._save()
                        return True
            qs.append({"text": text[:220], "first_ts": now, "last_ts": now, "times_affirmed": 0, "times_surfaced": 0, "status": "open"})
            open_qs = [q for q in qs if q.get("status") == "open"]
            if len(open_qs) > QUESTIONS_MAX:
                min(open_qs, key=lambda q: q.get("last_ts", 0))["status"] = "faded"
            self._save()
            return True

    def open_questions(self, n: int = 8):
        with self._lock:
            qs = [dict(q) for q in self._data.get("questions", []) if q.get("status") == "open"]
        return sorted(qs, key=lambda q: -q.get("last_ts", 0))[:n]

    def question_for(self, thread, min_words: int = 2) -> Optional[Dict]:
        """One of the machine's OWN open questions that belongs to this thread —
        content-word overlap, most overlap wins (Sep 13). The drift opens a
        thread by asking, and the best question is one it already asked."""
        words = _content_words((thread or {}).get("text", "") if isinstance(thread, dict) else str(thread or ""))
        if not words:
            return None
        best, best_n = None, 0
        with self._lock:
            for q in self._data.get("questions", []):
                if q.get("status") != "open":
                    continue
                n = len(words & _content_words(q.get("text", "")))
                if n >= int(min_words) and n > best_n:
                    best, best_n = q, n
            if best is not None:
                best["times_surfaced"] = best.get("times_surfaced", 0) + 1
                best["last_surfaced_ts"] = time.time()
                self._save()
                return dict(best)
        return None

    def pick_question(self):
        """Least-recently surfaced open question, for the re-entry line."""
        with self._lock:
            qs = [q for q in self._data.get("questions", []) if q.get("status") == "open"]
            if not qs:
                return None
            pick = min(qs, key=lambda q: q.get("last_surfaced_ts", 0.0))
            pick["times_surfaced"] = pick.get("times_surfaced", 0) + 1
            pick["last_surfaced_ts"] = time.time()
            self._save()
            return dict(pick)

    # -- the name --------------------------------------------------------

    def note_name(self, name: str) -> bool:
        """A distilled self-name. Replaces the standing one (history kept).
        Structural only — whether it is a GOOD name is the machine's business —
        plus the numeral gate (Dec 8): a bare number is never somebody, and
        this slot is where the Oct 22 chain ended up. "Unit 7" is a name and
        passes; "1928" is not and does not. Note the strip() runs first and
        removes the trailing punctuation the gate's sentence patterns look for,
        which is half of why this got through — the whole-string case in
        utils/invented_numerals is the other half."""
        name = (name or "").strip().strip(".\"'")
        if not name or len(name) > 40 or len(name.split()) > 4 or name.lower() in ("none", "nothing"):
            return False
        if refuse(name, "self-name"):
            return False
        with self._lock:
            if self._data["name"] and self._data["name"].get("name", "").lower() == name.lower():
                self._data["name"]["last_ts"] = time.time()
                self._data["name"]["times_affirmed"] = self._data["name"].get("times_affirmed", 0) + 1
                self._save()
                return True
            if self._data["name"]:
                self._data["name_history"] = (self._data["name_history"] or [])[-9:] + [self._data["name"]]
            self._data["name"] = {"name": name, "first_ts": time.time(), "last_ts": time.time(), "times_affirmed": 0}
            self._save()
            return True

    def current_name(self) -> str:
        with self._lock:
            return (self._data["name"] or {}).get("name", "")


lore_ledger = LoreLedger()
