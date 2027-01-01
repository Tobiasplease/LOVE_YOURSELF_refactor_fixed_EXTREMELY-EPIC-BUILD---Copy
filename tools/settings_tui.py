#!/usr/bin/env python3
"""IMPOSTOR SETUP UTILITY — a BIOS-style settings menu in the terminal.

    ./settings.sh                  (or: python tools/settings_tui.py)
    python tools/settings_tui.py --check    validate the menu against config.py
    python tools/settings_tui.py --list     print every menu setting and its value

Changes are saved to config/settings.json, which holds only what differs from
the defaults in config/config.py (see config/settings_file.py). They take
effect when the machine starts; "Save and restart machine" does that for you.
Works over SSH. Keys: arrows, Enter, Esc; the footer shows the rest.
"""

import curses
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import settings_schema as schema  # noqa: E402

REAL_ENV = dict(os.environ)
SETTINGS_PATH = REAL_ENV.get("SETTINGS_FILE") or os.path.join(ROOT, "config", "settings.json")


def _load_defaults():
    """config.py's own defaults: no settings file, no exported overrides."""
    keys = {e["key"] for _t, _d, items in schema.PAGES for e in items}
    for k in keys:
        os.environ.pop(k, None)
    os.environ["SETTINGS_FILE"] = os.path.join(ROOT, "config", ".no-settings-file")
    from config import config as cfg

    defaults = {}
    for _t, _d, items in schema.PAGES:
        for e in items:
            defaults[e["key"]] = e["env_default"] if e["env_default"] is not None else getattr(cfg, e["key"], None)
    os.environ.pop("SETTINGS_FILE", None)
    return cfg, defaults


CFG, DEFAULTS = _load_defaults()
from config import settings_file  # noqa: E402

ENTRIES = {e["key"]: e for _t, _d, items in schema.PAGES for e in items}


def fmt(v) -> str:
    if isinstance(v, bool):
        return "On" if v else "Off"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v) or "(none)"
    if isinstance(v, float):
        return f"{v:g}"
    if v is None or v == "":
        return "(empty)"
    return str(v)


def parse(entry, text: str):
    kind = entry["kind"]
    text = text.strip()
    if kind == "int":
        v = int(float(text))
    elif kind == "float":
        v = float(text)
    elif kind == "bool":
        v = text.lower() in ("on", "true", "1", "yes")
    elif kind == "choice":
        if text not in entry["choices"]:
            raise ValueError("choose one of: " + ", ".join(entry["choices"]))
        v = text
    else:
        d = DEFAULTS[entry["key"]]
        v = [s.strip() for s in text.split(",") if s.strip()] if isinstance(d, (list, tuple)) else text
    if kind in ("int", "float"):
        lo, hi = entry["lo"], entry["hi"]
        if lo is not None and v < lo or hi is not None and v > hi:
            raise ValueError(f"must be between {fmt(lo)} and {fmt(hi)}")
    return v


def same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return list(a) == list(b)
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    return a == b


class App:
    def __init__(self, scr):
        self.scr = scr
        self.saved = settings_file.load(SETTINGS_PATH)
        self.pending = {k: v for k, v in self.saved.items() if k in ENTRIES}
        self.unknown = {k: v for k, v in self.saved.items() if k not in ENTRIES}  # kept as they are
        self.message = ""
        self.after = None  # "restart" when the user asked for it
        curses.curs_set(0)
        curses.start_color()
        try:
            curses.use_default_colors()
        except curses.error:
            pass
        curses.init_pair(1, curses.COLOR_WHITE, curses.COLOR_BLUE)  # body
        curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)  # bars
        curses.init_pair(3, curses.COLOR_BLUE, curses.COLOR_WHITE)  # selection
        curses.init_pair(4, curses.COLOR_YELLOW, curses.COLOR_BLUE)  # changed
        curses.init_pair(5, curses.COLOR_CYAN, curses.COLOR_BLUE)  # quiet text
        curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_RED)  # warning
        self.scr.bkgd(" ", curses.color_pair(1))

    # --- values -------------------------------------------------------------
    def value(self, key):
        return self.pending.get(key, DEFAULTS[key])

    def changed(self, key) -> bool:
        return not same(self.value(key), DEFAULTS[key])

    def set(self, key, v):
        if same(v, DEFAULTS[key]):
            self.pending.pop(key, None)
        else:
            self.pending[key] = v

    def dirty(self) -> bool:
        a = {k: v for k, v in self.saved.items() if k in ENTRIES}
        return set(a) != set(self.pending) or any(not same(a[k], self.pending[k]) for k in a)

    def save(self):
        out = dict(self.unknown)
        out.update({k: (list(v) if isinstance(v, tuple) else v) for k, v in self.pending.items()})
        settings_file.save(out, SETTINGS_PATH)
        self.saved = settings_file.load(SETTINGS_PATH)
        self.message = f"Saved {len(self.pending)} changed setting(s) to {os.path.relpath(SETTINGS_PATH, ROOT)}."

    # --- drawing helpers ----------------------------------------------------
    def put(self, y, x, text, attr=0):
        h, w = self.scr.getmaxyx()
        if 0 <= y < h and x < w:
            try:
                self.scr.addnstr(y, x, text, max(0, w - x - (1 if y == h - 1 else 0)), attr)
            except curses.error:
                pass

    def frame(self, title, footer):
        self.scr.erase()
        h, w = self.scr.getmaxyx()
        bar = curses.color_pair(2)
        self.put(0, 0, " " * w, bar)
        t = "IMPOSTOR SETUP UTILITY"
        self.put(0, max(0, (w - len(t)) // 2), t, bar | curses.A_BOLD)
        self.put(1, 0, " " * w, bar)
        self.put(1, 1, title, bar)
        self.put(h - 1, 0, " " * w, bar)
        self.put(h - 1, 1, footer, bar)
        if self.message:
            self.put(h - 2, 1, self.message[: w - 2], curses.color_pair(4) | curses.A_BOLD)

    def wrap(self, text, width):
        return textwrap.wrap(text, max(10, width)) or [""]

    def confirm(self, question) -> bool:
        h, w = self.scr.getmaxyx()
        lines = self.wrap(question + "  (y/n)", min(60, w - 6))
        top = max(2, h // 2 - len(lines) // 2 - 1)
        width = max(len(l) for l in lines) + 4
        left = max(0, (w - width) // 2)
        for i in range(len(lines) + 2):
            self.put(top + i, left, " " * width, curses.color_pair(6))
        for i, l in enumerate(lines):
            self.put(top + 1 + i, left + 2, l, curses.color_pair(6) | curses.A_BOLD)
        self.scr.refresh()
        while True:
            k = self.scr.getch()
            if k in (ord("y"), ord("Y")):
                return True
            if k in (ord("n"), ord("N"), 27):
                return False

    def ask(self, prompt, initial=""):
        h, w = self.scr.getmaxyx()
        self.put(h - 2, 0, " " * w, curses.color_pair(3))
        self.put(h - 2, 1, prompt, curses.color_pair(3) | curses.A_BOLD)
        curses.curs_set(1)
        win = curses.newwin(1, max(10, w - len(prompt) - 3), h - 2, len(prompt) + 2)
        win.bkgd(" ", curses.color_pair(3))
        win.addstr(0, 0, initial[: max(0, w - len(prompt) - 4)])
        curses.echo()
        try:
            text = win.getstr(0, 0, 200).decode("utf-8", "replace")
        except (curses.error, KeyboardInterrupt):
            text = None
        curses.noecho()
        curses.curs_set(0)
        return text

    # --- screens --------------------------------------------------------------
    def main_menu(self):
        actions = [
            "Advanced (all settings, read only)",
            "Save and exit",
            "Save and restart machine",
            "Discard changes and exit",
            "Load defaults (clear all changes)",
        ]
        rows = [(t, d) for t, d, _ in schema.PAGES] + [(a, "") for a in actions]
        sel = 0
        while True:
            n_changed = len(self.pending)
            self.frame(
                "Main menu" + (f"   ({n_changed} setting(s) differ from defaults)" if n_changed else ""), "↑↓ select   Enter open   S save   Q quit"
            )
            h, w = self.scr.getmaxyx()
            y = 3
            for i, (t, d) in enumerate(rows):
                if i == len(schema.PAGES):
                    y += 1
                mark = ""
                if i < len(schema.PAGES):
                    c = sum(1 for e in schema.PAGES[i][2] if self.changed(e["key"]))
                    mark = f"  [{c} changed]" if c else ""
                attr = curses.color_pair(3) | curses.A_BOLD if i == sel else curses.color_pair(1) | curses.A_BOLD
                self.put(y, 3, f" {'▶' if i < len(schema.PAGES) else ' '} {t}{mark} ".ljust(min(w - 6, 44)), attr)
                y += 1
            desc = rows[sel][1]
            if desc:
                for j, line in enumerate(self.wrap(desc, w - 8)[: max(0, h - y - 4)]):
                    self.put(y + 1 + j, 4, line, curses.color_pair(5))
            self.scr.refresh()
            k = self.scr.getch()
            self.message = ""
            if k in (curses.KEY_UP, ord("k")):
                sel = (sel - 1) % len(rows)
            elif k in (curses.KEY_DOWN, ord("j")):
                sel = (sel + 1) % len(rows)
            elif k in (ord("s"), ord("S")):
                self.save()
            elif k in (ord("q"), ord("Q"), 27):
                if not self.dirty() or self.confirm("Quit without saving your changes?"):
                    return
            elif k in (10, 13, curses.KEY_ENTER, curses.KEY_RIGHT):
                if sel < len(schema.PAGES):
                    self.page(sel)
                else:
                    a = actions[sel - len(schema.PAGES)]
                    if a.startswith("Advanced"):
                        self.advanced()
                    elif a == "Save and exit":
                        self.save()
                        return
                    elif a == "Save and restart machine":
                        if self.confirm("Save, then restart the machine now? A drawing in progress would be interrupted."):
                            self.save()
                            self.after = "restart"
                            return
                    elif a.startswith("Discard"):
                        if not self.dirty() or self.confirm("Discard unsaved changes and exit?"):
                            return
                    elif a.startswith("Load defaults"):
                        if self.confirm("Set every setting back to its default? (Saved only when you save.)"):
                            self.pending.clear()
                            self.message = "All settings set to defaults. Save to keep this."

    def page(self, index):
        title, desc, items = schema.PAGES[index]
        sel, top = 0, 0
        while True:
            self.frame(title, "↑↓ move  ←→ change  Enter edit  D default  Esc back")
            h, w = self.scr.getmaxyx()
            help_h = 7
            list_h = max(3, h - 4 - help_h)
            if sel < top:
                top = sel
            if sel >= top + list_h:
                top = sel - list_h + 1
            label_w = max(16, min(40, w - 22))
            for row, e in enumerate(items[top : top + list_h]):
                i = top + row
                key = e["key"]
                val = fmt(self.value(key))
                line = f" {e['label'][: label_w - 1]:<{label_w}} [{val}]"
                attr = curses.color_pair(3) if i == sel else (curses.color_pair(4) if self.changed(key) else curses.color_pair(1))
                self.put(2 + row, 1, ("*" if self.changed(key) else " ") + line[: w - 3], attr | (curses.A_BOLD if i == sel else 0))
            e = items[sel]
            key = e["key"]
            hy = 2 + list_h
            self.put(hy, 0, "─" * w, curses.color_pair(5))
            info = [e["help"]]
            extra = f"{key}   default: {fmt(DEFAULTS[key])}"
            if key in self.saved and key in ENTRIES:
                extra += f"   saved: {fmt(self.saved[key])}"
            if e["kind"] in ("int", "float") and e["lo"] is not None:
                extra += f"   range {fmt(e['lo'])}–{fmt(e['hi'])}"
            lines = self.wrap(info[0], w - 4)
            for j, line in enumerate(lines[: help_h - 3]):
                self.put(hy + 1 + j, 2, line)
            self.put(hy + help_h - 2, 2, extra[: w - 4], curses.color_pair(5))
            if key in REAL_ENV:
                self.put(hy + help_h - 1, 2, f"Note: {key} is set in this shell's environment, which overrides the file.", curses.color_pair(4))
            self.scr.refresh()
            k = self.scr.getch()
            self.message = ""
            if k in (curses.KEY_UP, ord("k")):
                sel = (sel - 1) % len(items)
            elif k in (curses.KEY_DOWN, ord("j")):
                sel = (sel + 1) % len(items)
            elif k in (27, ord("q"), curses.KEY_BACKSPACE, 127):
                return
            elif k in (ord("d"), ord("D")):
                self.pending.pop(key, None)
            elif k in (curses.KEY_LEFT, curses.KEY_RIGHT, ord("-"), ord("+"), ord(" ")):
                self.step(e, -1 if k in (curses.KEY_LEFT, ord("-")) else 1)
            elif k in (10, 13, curses.KEY_ENTER):
                if e["kind"] in ("bool", "choice"):
                    self.step(e, 1)
                else:
                    text = self.ask(f"{e['label']}: ", fmt(self.value(key)) if self.value(key) not in (None, "") else "")
                    if text is not None:
                        try:
                            self.set(key, parse(e, text))
                        except ValueError as err:
                            self.message = f"Not changed: {err}"

    def step(self, e, direction):
        key, kind, v = e["key"], e["kind"], self.value(e["key"])
        if kind == "bool":
            self.set(key, not bool(v))
        elif kind == "choice":
            ch = e["choices"]
            i = ch.index(v) if v in ch else 0
            self.set(key, ch[(i + direction) % len(ch)])
        elif kind in ("int", "float"):
            st = e["step"] or 1
            nv = (v or 0) + direction * st
            if e["lo"] is not None:
                nv = max(e["lo"], nv)
            if e["hi"] is not None:
                nv = min(e["hi"], nv)
            self.set(key, int(round(nv)) if kind == "int" else round(nv, 6))
        else:
            self.message = "Press Enter to type a new value."

    def advanced(self):
        names = sorted(k for k in dir(CFG) if k.isupper() and not k.startswith("_"))
        rows = []
        for k in names:
            v = getattr(CFG, k)
            if callable(v) or isinstance(v, type(os)):
                continue
            tag = "menu" if k in ENTRIES else ("locked" if k in schema.LOCKED else "")
            rows.append((k, repr(v), tag))
        flt, sel, top = "", 0, 0
        while True:
            shown = [r for r in rows if flt.lower() in r[0].lower()]
            self.frame(
                f"Advanced: {len(shown)} of {len(rows)} settings (read only; defaults from config/config.py)", "↑↓ scroll   / filter   Esc back"
            )
            h, w = self.scr.getmaxyx()
            list_h = h - 4
            sel = max(0, min(sel, len(shown) - 1))
            if sel < top:
                top = sel
            if sel >= top + list_h:
                top = sel - list_h + 1
            for row, (k, v, tag) in enumerate(shown[top : top + list_h]):
                i = top + row
                t = f" {k} = {v}"
                if tag:
                    t = f" [{tag}]" + t
                attr = curses.color_pair(3) if i == sel else (curses.color_pair(5) if tag else curses.color_pair(1))
                self.put(2 + row, 1, t[: w - 2], attr)
            self.scr.refresh()
            k = self.scr.getch()
            if k in (curses.KEY_UP, ord("k")):
                sel -= 1
            elif k in (curses.KEY_DOWN, ord("j")):
                sel += 1
            elif k == curses.KEY_NPAGE:
                sel += list_h
            elif k == curses.KEY_PPAGE:
                sel -= list_h
            elif k == ord("/"):
                text = self.ask("Filter: ", flt)
                if text is not None:
                    flt, sel, top = text, 0, 0
            elif k in (27, ord("q"), curses.KEY_BACKSPACE, 127, curses.KEY_LEFT):
                return


def check() -> int:
    """The menu against config.py: every key exists, defaults fit their kind and limits."""
    bad = []
    for _t, _d, items in schema.PAGES:
        for e in items:
            k, d = e["key"], DEFAULTS[e["key"]]
            if e["env_default"] is None and not hasattr(CFG, k):
                bad.append(f"{k}: not in config.py")
                continue
            if k in schema.LOCKED:
                bad.append(f"{k}: locked (safety) but in the menu")
            kind = e["kind"]
            if kind == "bool" and not isinstance(d, bool):
                bad.append(f"{k}: default {d!r} is not on/off")
            if kind in ("int", "float") and (isinstance(d, bool) or not isinstance(d, (int, float))):
                bad.append(f"{k}: default {d!r} is not a number")
            if kind in ("int", "float") and e["lo"] is not None and not (e["lo"] <= d <= e["hi"]):
                bad.append(f"{k}: default {d} outside {e['lo']}..{e['hi']}")
            if kind == "choice" and d not in e["choices"]:
                bad.append(f"{k}: default {d!r} not among {e['choices']}")
    for line in bad:
        print("FAIL", line)
    n = sum(len(i) for _t, _d, i in schema.PAGES)
    print(f"{n} menu settings on {len(schema.PAGES)} pages: " + ("all ok" if not bad else f"{len(bad)} problem(s)"))
    return 1 if bad else 0


def listing() -> None:
    saved = settings_file.load(SETTINGS_PATH)
    for title, _d, items in schema.PAGES:
        print(f"\n{title}")
        for e in items:
            k = e["key"]
            v = saved.get(k, DEFAULTS[k])
            print(f"  {'*' if k in saved else ' '} {e['label']:<36} {fmt(v):<28} {k}")


def main():
    if "--check" in sys.argv:
        sys.exit(check())
    if "--list" in sys.argv:
        listing()
        return
    os.environ.setdefault("ESCDELAY", "25")
    app_box = {}

    def run(scr):
        app = App(scr)
        app_box["app"] = app
        app.main_menu()

    curses.wrapper(run)
    app = app_box.get("app")
    if app and app.after == "restart":
        print("Restarting the machine with the new settings…")
        subprocess.call([os.path.join(ROOT, "start_impostor.sh")], cwd=ROOT)


if __name__ == "__main__":
    main()
