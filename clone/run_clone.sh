#!/bin/bash
# The lean mind (clone/mind.py). The body stays dormant while it runs: the
# camera can only be opened by one process, and the GPU is the mind's alone.
#   ./stop_machine.sh && ./clone/run_clone.sh
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

if pgrep -f "python machine.py" >/dev/null; then
  echo "machine.py is running — stop it first (./stop_machine.sh). It holds the camera."
  exit 1
fi

# Same weights and server as run_38.sh, started here only if nothing answers.
if ! curl -sf -m 3 http://localhost:8080/health >/dev/null; then
  echo "[clone] starting llama-server (Qwen3.8-27B, 16k, one slot)…"
  nohup "$HOME/llama.cpp-38/build/bin/llama-server" \
    -m "$HOME/models/qwen3.8-27b/Qwen3.8-27B-Q4_K_M.gguf" \
    --mmproj "$HOME/models/qwen3.8-27b/mmproj-F16.gguf" \
    --host 0.0.0.0 --port 8080 --ctx-size 16384 -ngl 99 --jinja -fa on --parallel 1 \
    > clone/llama_server.log 2>&1 &
  until curl -sf -m 3 http://localhost:8080/health >/dev/null; do sleep 2; done
fi

exec python clone/mind.py "$@"
