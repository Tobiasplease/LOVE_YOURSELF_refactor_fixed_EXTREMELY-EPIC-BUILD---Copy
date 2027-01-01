"""The setup utility's settings file reaches the machine (config/settings_file.py).

Each check imports config in a fresh process with SETTINGS_FILE pointing at a
temporary file, so the real config/settings.json is never touched.

    python debug/test_settings.py
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def probe(settings: dict, code: str, env: dict = None) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(settings, f)
    e = {k: v for k, v in os.environ.items() if k not in settings}
    e.update(env or {})
    e["SETTINGS_FILE"] = f.name
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=e, capture_output=True, text=True)
    os.unlink(f.name)
    return (out.stdout or out.stderr).strip().splitlines()[-1]


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   got {got!r}, want {want!r}"))


C = "from config import config as c; print(repr(c.{}))"
check("an env-read setting takes the file's value", probe({"CAPTION_NUM_PREDICT": 120}, C.format("CAPTION_NUM_PREDICT")), "120")
check(
    "an exported variable wins over the file",
    probe({"CAPTION_NUM_PREDICT": 120}, C.format("CAPTION_NUM_PREDICT"), {"CAPTION_NUM_PREDICT": "90"}),
    "90",
)
check("a switch turns off", probe({"GAZE_MICRO_GLANCES": False}, C.format("GAZE_MICRO_GLANCES")), "False")
check("a choice", probe({"GAZE_MODE": "legacy"}, C.format("GAZE_MODE")), "'legacy'")
check("a list", probe({"CAPTION_MEMORY_SOURCES": ["familiarity", "lore"]}, C.format("CAPTION_MEMORY_SOURCES")), "['familiarity', 'lore']")
check("a tuple keeps its type", probe({"CAPTION_THINKING_TYPES": ["caption", "memory"]}, C.format("CAPTION_THINKING_TYPES")), "('caption', 'memory')")
check("a plain constant (not env-read) takes the file's value", probe({"REFLECTION_LOOP_INTERVAL": 900}, C.format("REFLECTION_LOOP_INTERVAL")), "900")
check("a mood dial", probe({"MOOD_WANDER_V": 0.2}, C.format("MOOD_WANDER_V")), "0.2")
check(
    "a module reading the environment directly sees it",
    probe({"DRAWING_HUNGER_S": 3600}, "import config.config, os; print(os.environ.get('DRAWING_HUNGER_S'))"),
    "3600",
)
check("no file: the defaults", probe({}, C.format("CAPTION_NUM_PREDICT")), "110")
check(
    "the menu matches config.py",
    subprocess.run([sys.executable, "tools/settings_tui.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    .stdout.strip()
    .splitlines()[-1]
    .endswith("all ok"),
    True,
)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
