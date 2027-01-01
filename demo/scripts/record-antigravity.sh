#!/usr/bin/env bash
set -euo pipefail

# Records a live Antigravity (`agy`) + Satoru cross-session demo GIF using a
# completely isolated temporary SATORU_HOME so ~/.satoru/memory.db is never
# read, exposed, or modified.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DEMO_HOME="$(mktemp -d /tmp/satoru-demo-agy.XXXXXX)"
HAD_SERVER=0
DEMO_PID=""

wait_health() {
  for _ in $(seq 1 80); do
    if curl -sf http://127.0.0.1:7272/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}

cleanup() {
  if [[ -n "$DEMO_PID" ]] && kill -0 "$DEMO_PID" 2>/dev/null; then
    kill "$DEMO_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$DEMO_PID" 2>/dev/null || break
      sleep 0.2
    done
  fi
  rm -rf "$DEMO_HOME"

  if [[ "$HAD_SERVER" -eq 1 ]]; then
    mkdir -p "$HOME/.satoru"
    nohup satoru start --port 7272 >> "$HOME/.satoru/server.log" 2>&1 < /dev/null &
    wait_health || echo "warning: failed to restart original satoru server on :7272" >&2
  fi
}
trap cleanup EXIT INT TERM

OLD_PIDS="$(lsof -tiTCP:7272 -sTCP:LISTEN 2>/dev/null || true)"
if [[ -n "$OLD_PIDS" ]]; then
  HAD_SERVER=1
  echo "Temporarily pausing existing satoru server on :7272 (will restore on exit)..."
  kill $OLD_PIDS 2>/dev/null || true
  for _ in $(seq 1 25); do
    lsof -tiTCP:7272 -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.2
  done
fi

echo "Starting isolated demo satoru server (SATORU_HOME=$DEMO_HOME)..."
HF_HUB_DISABLE_PROGRESS_BARS=1 SATORU_HOME="$DEMO_HOME" \
  satoru start --port 7272 > "$DEMO_HOME/server.log" 2>&1 &
DEMO_PID=$!

if ! wait_health; then
  cat "$DEMO_HOME/server.log" >&2 || true
  echo "Isolated demo satoru server failed to start" >&2
  exit 1
fi

echo "Recording demo/satoru-antigravity.gif via VHS..."
vhs demo/tapes/satoru-antigravity.tape
ls -lh demo/satoru-antigravity.gif
