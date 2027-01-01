#!/usr/bin/env bash
set -euo pipefail

# Re-record all Satoru demo GIFs using VHS.
# By default records the two isolated CLI/hook demos; pass --with-antigravity
# to also record the live Antigravity (`agy`) cross-session demo.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

./demo/scripts/record-core.sh
./demo/scripts/record-claude-hook.sh

if [[ "${1:-}" == "--with-antigravity" ]]; then
  ./demo/scripts/record-antigravity.sh
fi
