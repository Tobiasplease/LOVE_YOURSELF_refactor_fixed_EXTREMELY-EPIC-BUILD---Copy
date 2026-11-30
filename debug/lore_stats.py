"""What the lore ledger actually holds. Read-only.

The arc fix (Nov 30, docs/arc-organs-nov30.md) is judged on this file, not on
the code: whether threads get affirmed instead of opening rivals, and whether
anything ever reaches the never-surfaced ones. The Oct baseline to beat is
536 threads / 527 faded / 496 never affirmed / 58% never surfaced once.

Run: python debug/lore_stats.py [--threads] [--path <lore_ledger.json>]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _age(ts):
    if not ts:
        return "never"
    d = (time.time() - float(ts)) / 86400.0
    if d < 1:
        return f"{d * 24:.0f}h"
    return f"{d:.0f}d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", action="store_true", help="list every thread, oldest first")
    ap.add_argument("--path", default=None)
    args = ap.parse_args()

    from config.config import MOOD_SNAPSHOT_FOLDER

    path = args.path or os.path.join(MOOD_SNAPSHOT_FOLDER, "lore_ledger.json")
    if not os.path.exists(path):
        print(f"no ledger at {path}")
        return 1

    data = json.load(open(path))
    ts = data.get("threads", [])
    if not ts:
        print(f"{path}: no threads yet")
        return 0

    by = {}
    for t in ts:
        by[t.get("status", "?")] = by.get(t.get("status", "?"), 0) + 1
    affirmed = sum(1 for t in ts if int(t.get("times_affirmed", 0)) > 0)
    surfaced = sum(1 for t in ts if int(t.get("times_surfaced", 0)) > 0)
    returned = sum(1 for t in ts if t.get("returns"))
    with_hist = sum(1 for t in ts if t.get("history"))

    print(f"{path}\n")
    print(f"  threads          {len(ts)}")
    for k in ("alive", "dormant", "faded"):
        print(f"    {k:<14} {by.get(k, 0)}")
    print(f"  affirmed         {affirmed}  ({affirmed / len(ts):.0%})   — a telling that CONTINUED one, not a rival")
    print(f"  with history     {with_hist}  ({with_hist / len(ts):.0%})   — can take the arc form")
    print(f"  returned to      {returned}  ({returned / len(ts):.0%})")
    print(f"  ever surfaced    {surfaced}  ({surfaced / len(ts):.0%})   — never: {len(ts) - surfaced}")
    print(f"\n  name             {data.get('name') or '—'}   (history: {len(data.get('name_history') or [])})")
    qs = data.get("questions", [])
    print(f"  questions        {len(qs)} ({sum(1 for q in qs if q.get('status') == 'open')} open)")
    print(f"  reveries         {len(data.get('reveries') or [])}")

    if args.threads:
        print("\n  threads, oldest first:")
        for t in sorted(ts, key=lambda x: x.get("first_ts", 0)):
            print(
                f"    [{t.get('status', '?'):<7}] aff={int(t.get('times_affirmed', 0)):<3} "
                f"srf={int(t.get('times_surfaced', 0)):<3} ret={len(t.get('returns') or []):<2} "
                f"hist={len(t.get('history') or []):<2} first={_age(t.get('first_ts')):<6} {(t.get('text') or '')[:88]}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
