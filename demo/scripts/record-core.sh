#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

cleanup() {
  pkill -f "satoru start --port 17272" 2>/dev/null || true
}
trap cleanup EXIT

cleanup
vhs demo/tapes/satoru-core.tape
ls -lh demo/satoru-core.gif
