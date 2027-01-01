"""config/settings.json: the settings chosen in the setup utility (tools/settings_tui.py).

config.py stays the documented defaults. This file holds only what was changed
from them, applied in two places so every kind of setting takes it:

- apply_env(), at the top of config.py: each value goes into the environment
  (unless that variable is already set), so settings config.py reads with
  os.getenv, values derived from them, and modules that read the environment
  directly (utils/llama_server.py, drawing/drawing.py) all see it.
- apply_attrs(), at the end of config.py: the same values are set on the
  module, for settings that are plain constants.

A variable exported in the shell (start_impostor.sh's VOICE_ENV, or by hand)
still wins over the file, so a one-run variant needs no edit here.
Stdlib only: config.py imports this before anything else.
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.getenv("SETTINGS_FILE", os.path.join(ROOT, "config", "settings.json"))

_applied = {}  # key -> value taken from the file (not shadowed by a real environment variable)


def load(path: str = None) -> dict:
    try:
        with open(path or PATH, encoding="utf-8") as f:
            data = json.load(f)
        return {k: v for k, v in data.items() if isinstance(k, str) and k.isupper()}
    except (OSError, ValueError):
        return {}


def save(values: dict, path: str = None) -> None:
    path = path or PATH
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(values.items())), f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def to_env(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def cast_like(value, current):
    """The file's value in the type the code default has."""
    if isinstance(current, bool):
        return value if isinstance(value, bool) else str(value).lower() in ("true", "1", "yes")
    if isinstance(current, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, tuple):
        return tuple(value) if isinstance(value, (list, tuple)) else tuple(s.strip() for s in str(value).split(",") if s.strip())
    if isinstance(current, list):
        return list(value) if isinstance(value, (list, tuple)) else [s.strip() for s in str(value).split(",") if s.strip()]
    return value


def apply_env() -> None:
    _applied.clear()
    for key, value in load().items():
        if key in os.environ:
            continue  # an exported variable wins
        os.environ[key] = to_env(value)
        _applied[key] = value


def apply_attrs(namespace: dict) -> None:
    for key, value in _applied.items():
        if key in namespace:
            try:
                namespace[key] = cast_like(value, namespace[key])
            except (TypeError, ValueError):
                pass


def applied() -> dict:
    return dict(_applied)
