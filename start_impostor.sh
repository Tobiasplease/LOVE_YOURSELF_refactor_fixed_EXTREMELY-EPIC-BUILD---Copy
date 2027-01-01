#!/bin/bash
# Canonical supervised launcher (Sep 2 2026) — the 3.8 stack under tmux with
# auto-restart and a STOP-file kill, so the machine can run unattended.
#
#   start:   ./start_impostor.sh
#   watch:   tmux attach -t impostor-system   (detach: Ctrl+B, D)
#   stop:    ./stop_machine.sh               (works over any SSH session)
#
# ComfyUI is NOT launched here — utils/comfy_launcher.py auto-starts it at
# machine boot if port 8188 is silent (detached, survives restarts; log at
# event_log/comfyui.log). One launcher, one loop, one kill.
# History: this script used to pin the parked 3.6 arm (run_27b.sh) — the
# exhibition launchers booted the wrong model (trim-plan-aug30 §4).

SESSION_NAME="impostor-system"
REPO="$(cd "$(dirname "$0")" && pwd)"
STOP_FILE="$REPO/STOP"

# The voice as of Dec 8 2026 (the artist's pick to auto-start). Each is a
# switch in config/config.py; the measurements are in the commits and
# debug/voice_scan.py reads any run against them.
#   CAPTION_NUM_PREDICT=110        reply ceiling (was 38)
#   CAPTION_THINKING=true          a short look before speaking (caption, drift, wander, memory)
#   CAPTION_THINKING_BUDGET=200    hard cap on that look, ~6-7 s
#   VIDEO_CLIP_CRF=16, _PRESET     the clip keeps its detail (was ultrafast / CRF 23)
#   QUIET_SUBTRACTION=true         quiet turns stop restating the eyes, the paper, the furniture
#   DECIDE_EVERY_N=8               the LOOK/EXPECT ask in quiet (was 3)
#   STREAM_WINDOW=8                own recent thoughts in view (was 24)
#   PHANTOM_PRESENCE_GATE=false    stopped discarding true sightings of the artist at the desk
# Dec 18 subtraction (one change, then measure against the Dec 8-18 runs):
#   CAPTION_THINKING_TYPES=drift_turn,wander_hop,memory   the caption speaks without the hidden look
#   CAPTION_FELT_WORDS=false       the felt phrase stops reaching the caption as words
#   CAPTION_IDENTITY_LINES=false   no self-thought, carried question or name on caption calls
#   CAPTION_VIEW_TIME=true         time attached to what is in view, in plain words, at most every 4 min
# Dec 21 gaze rework, stage 1 (docs/gaze-rework-dec21.md):
#   GAZE_SETTLED_CLIPS=true        the head stops before a look and holds until the words are back
#   GAZE_MODE=fixation             one owner for the head: face/body/movement reflexes, the model's choice (vision/fixation.py)
#   GAZE_FOLLOWUP=act              after each caption, a private question: where do the eyes go now
# Dec 30 emotion test:
#   AROUSAL_TEMP_SPAN=0            the (mostly "settled"/"drained") mood read stops cooling the caption temperature
# Jan 1:
#   MOOD_BODY_SOURCE=situation     the body (gaze, breathing, kinetic bus) moves by the situation mood
VOICE_ENV="export CAPTION_NUM_PREDICT=110 CAPTION_THINKING=true CAPTION_THINKING_BUDGET=200 VIDEO_CLIP_CRF=16 VIDEO_CLIP_PRESET=veryfast QUIET_SUBTRACTION=true DECIDE_EVERY_N=8 STREAM_WINDOW=8 PHANTOM_PRESENCE_GATE=false CAPTION_THINKING_TYPES=drift_turn,wander_hop,memory CAPTION_FELT_WORDS=false CAPTION_IDENTITY_LINES=false CAPTION_VIEW_TIME=true GAZE_SETTLED_CLIPS=true GAZE_MODE=fixation GAZE_FOLLOWUP=act AROUSAL_TEMP_SPAN=0 MOOD_BODY_SOURCE=situation"

rm -f "$STOP_FILE"
tmux kill-session -t "$SESSION_NAME" 2>/dev/null
# Dec 8: killing the last session takes the tmux server down with it, and a
# new-session issued in that instant attaches to the dying server ("server
# exited unexpectedly") — the restart left nothing running. Wait it out.
for _ in $(seq 1 20); do tmux has-session -t "$SESSION_NAME" 2>/dev/null || break; sleep 0.25; done
sleep 1

tmux new-session -d -s "$SESSION_NAME" -n Machine
tmux send-keys -t "$SESSION_NAME:0" "cd $REPO" C-m
tmux send-keys -t "$SESSION_NAME:0" "$VOICE_ENV" C-m
tmux send-keys -t "$SESSION_NAME:0" \
  'while [ ! -f STOP ]; do echo "=== starting machine (3.8 stack, Dec 8 voice) ==="; ./run_38.sh; echo "=== machine exited — restarting in 5s (./stop_machine.sh to end) ==="; sleep 5; done; echo "=== STOP present — supervisor loop ended ==="' C-m

echo "[start] session '$SESSION_NAME' running the 3.8 stack (Dec 8 voice, Dec 18 subtraction)"
echo "[start] attach:  tmux attach -t $SESSION_NAME"
echo "[start] stop:    $REPO/stop_machine.sh"
