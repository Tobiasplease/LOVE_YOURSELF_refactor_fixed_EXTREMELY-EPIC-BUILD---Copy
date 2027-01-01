#!/bin/bash
# The setup utility: a BIOS-style settings menu (tools/settings_tui.py).
cd "$(dirname "$0")" && source .venv/bin/activate && exec python tools/settings_tui.py "$@"
