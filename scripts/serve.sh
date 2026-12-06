#!/usr/bin/env bash
# Start or stop the server.
#   scripts/serve.sh start [--loop [--loop-depth N]] [extra tensorfold-native serve flags]
#   scripts/serve.sh stop
# Serves with the DFlash2 drafter, 65,536-token context, port 8055, prompt cache off (the configuration that was measured).
# --loop runs the model's middle layers N times (default 3; 2 is the other trained depth) with the Looped-Qwen4
# adapter that ./oneshot.sh --loop downloads. It is off by default and costs speed and memory; see the README.
# One engine setting is on unless the caller's environment already sets it:
#   TF_FLASHNEXT_CHUNK_SOLO=16384       a lone prompt in passes of 16,384 rows (3072 restores the engine's default)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="${MODELS:-$HERE/models}"
PORT="${PORT:-8055}"
CONTEXT="${CONTEXT:-65536}"
PIDFILE="$HERE/serve.pid"
LOG="$HERE/serve.log"
BIN="$HERE/bin/tensorfold-native"
if [ "${1:-}" = stop ]; then
  if [ -f "$PIDFILE" ]; then
    p=$(cat "$PIDFILE"); kill "$p" 2>/dev/null || true
    while kill -0 "$p" 2>/dev/null; do sleep 0.5; done
    rm -f "$PIDFILE"
  fi
  echo stopped; exit 0
fi
[ "${1:-}" = start ] || { sed -n 2,7p "$0"; exit 1; }
shift
[ -x "$BIN" ] || { echo "no $BIN: run ./oneshot.sh (prebuilt) or scripts/build.sh"; exit 1; }
[ -f "$MODELS/serve/config.json" ] || { echo "no $MODELS/serve: run ./oneshot.sh first"; exit 1; }
[ -f "$MODELS/Qwen4-35B-A3B-Dflash2/config.json" ] || { echo "no $MODELS/Qwen4-35B-A3B-Dflash2: run ./oneshot.sh first"; exit 1; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 60 ] || { echo "only $avail GB of memory available; the model needs about 30 GB plus headroom. Not loading."; exit 1; }
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is in use"; exit 1; fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "already running"; exit 1; fi
LOOP=0; DEPTH=3; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --loop) LOOP=1 ;;
  --loop-depth) DEPTH="${2:-}"; LOOP=1; shift ;;
  *) EXTRA+=("$1") ;; esac; shift; done
ARGS=(serve "$MODELS/serve" --port "$PORT" --context "$CONTEXT" --prompt-cache-gib 0 --drafter "$MODELS/Qwen4-35B-A3B-Dflash2")
MODE="DFlash2"
if [ "$LOOP" = 1 ]; then
  case "$DEPTH" in 2|3) ;; *) echo "--loop-depth is 2 or 3 (the depths the adapter was trained at)"; exit 1 ;; esac
  # each trained depth has its own bundle
  A="$MODELS/Looped-Qwen4-35B-A3B/mlx/default_t$DEPTH"
  [ -f "$A/loop_adapter_mlx.safetensors" ] || { echo "no adapter at $A: run ./oneshot.sh --loop"; exit 1; }
  ARGS+=(--loop "$A" --loop-depth "$DEPTH")
  MODE="DFlash2, looped depth $DEPTH"
  # patch 0018 turns the two-stage lm_head on by default and it was not run with the loop: off here unless the
  # caller's environment sets it (the full lm_head for every pass, so TF_FLASHNEXT_HEAD_FULL_MXFP8 has no effect)
  export TF_FLASHNEXT_HEAD_TWOSTAGE="${TF_FLASHNEXT_HEAD_TWOSTAGE-0}"
fi
export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO-16384}"
setsid "$BIN" "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
p=$(cat "$PIDFILE")
for _ in $(seq 1 300); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    echo "serving ($MODE) on http://127.0.0.1:$PORT/v1  (log: $LOG)"; exit 0
  fi
  kill -0 "$p" 2>/dev/null || { echo "server exited:"; tail -15 "$LOG"; rm -f "$PIDFILE"; exit 1; }
  sleep 1
done
echo "server did not come up in 300 s; see $LOG"; exit 1
