"""Is the KV cache doing anything? (Dec 21 2026)

`cache_prompt` has been True since the stream landed, with a comment saying the
stream is a stable prefix. But a prefix cache ends at the first CHANGED token,
and the SYSTEM prompt sits at position zero and moves — the mode elicitation,
"You are between drawings", the every-IDENTITY_EVERY_N_CAPTIONS identity dose.
If it moves, everything behind it is re-read, however stable the stream is.

Nobody could say either way: only the native-video path read `usage`, and only
to print it. The llm_api_call events now carry prompt_tokens / cached_tokens /
cached_frac; this adds them up.

Why it matters beyond speed: prompt eval is the cost that sets the 8s cadence,
and that cadence is the reason CAPTION_NUM_PREDICT is 38 — one or two
sentences, 7,000 times a day, on a 27B with 16k loaded. If the cache is cold,
the budget was cut to pay for re-reading the same self-description all day.

Run: python debug/cache_stats.py [--since 2026-12-21] [--run <id>] [--by-type]
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.environ.get("MOOD_SNAPSHOT_FOLDER") or os.path.join(REPO, "event_log")


def events(paths):
    for path in paths:
        try:
            handle = open(path, errors="replace")
        except OSError:
            continue
        with handle:
            for line in handle:
                stripped = line.strip()
                if not (stripped.startswith("{") and stripped.endswith("}")):
                    continue
                try:
                    ev = json.loads(stripped)
                except ValueError:
                    continue
                if ev.get("type") == "llm_api_call":
                    yield ev


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="ISO date; only events at or after it")
    ap.add_argument("--run", help="substring of the run id / log filename")
    ap.add_argument("--by-type", action="store_true", help="break down by prompt_type")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(LOG_DIR, "*-event-log.json")))
    paths += sorted(glob.glob(os.path.join(LOG_DIR, "*", "*-event-log.json")))
    if args.run:
        paths = [p for p in paths if args.run in p]
    if not paths:
        print(f"no event logs under {LOG_DIR}")
        return 1

    rows = []
    for ev in events(paths):
        if args.since and str(ev.get("timestamp", ""))[:10] < args.since:
            continue
        d = ev.get("data") or ev
        if d.get("prompt_tokens") is None:
            continue
        rows.append(
            (
                d.get("prompt_type", "?"),
                int(d.get("prompt_tokens") or 0),
                int(d.get("cached_tokens") or 0),
                float(d.get("duration_s") or 0.0),
            )
        )

    if not rows:
        print(f"{len(paths)} log file(s), but no call carries prompt_tokens yet.")
        print("That means the run predates the Dec 21 instrumentation. Run the machine once more, then re-run this.")
        return 0

    def report(label, rs):
        n = len(rs)
        pt = sum(r[1] for r in rs)
        ct = sum(r[2] for r in rs)
        secs = sum(r[3] for r in rs)
        cold = sum(1 for r in rs if r[1] and r[2] / r[1] < 0.10)
        warm = sum(1 for r in rs if r[1] and r[2] / r[1] > 0.80)
        print(f"\n  {label}  ({n} calls)")
        print(f"    prompt tokens        {pt:,}")
        print(f"    of those, cached     {ct:,}   ({pct(ct, pt)})")
        print(f"    calls <10% cached    {cold}   ({pct(cold, n)})   <- a cold call re-reads the whole frame")
        print(f"    calls >80% cached    {warm}   ({pct(warm, n)})")
        if secs:
            print(f"    mean call            {secs / n:.2f}s")

    print(f"{len(paths)} log file(s) under {LOG_DIR}")
    report("ALL", rows)
    if args.by_type:
        for t in sorted({r[0] for r in rows}):
            report(t, [r for r in rows if r[0] == t])

    overall = sum(r[2] for r in rows) / max(1, sum(r[1] for r in rows))
    print("\n  Reading it:")
    if overall < 0.25:
        print("    COLD. The prefix is being invalidated on most calls. The system prompt is the")
        print("    first thing in the message list and the likeliest culprit — see the Dec 21 entry")
        print("    in docs/runtime-map.md for the proposed reordering (stable band first).")
    elif overall > 0.6:
        print("    WARM. The cache is already working, so prompt eval is not what squeezed the")
        print("    output budget. The 38-token cap is then a choice to revisit on its own merits,")
        print("    and the reordering idea is not worth the churn.")
    else:
        print("    MIXED. Use --by-type: if captions are cold while reflections are warm, it is the")
        print("    per-call system-prompt churn (mode, drawing state, identity dose), not the image.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
