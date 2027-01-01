#!/usr/bin/env bash
set -euo pipefail

URL="${SATORU_URL:-http://127.0.0.1:17273}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cmd="${1:-}"
shift || true

case "$cmd" in
  seed)
    SATORU_URL="$URL" "$DIR/mcp-helper.sh" commit-ops '[
      {"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": ["billing service"]},
      {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "8080", "source": "user"},
      {"op": "set", "entity": "billing-api", "attribute": "deploy target", "value": "fly.io", "source": "user"}
    ]'
    ;;
  make-transcript)
    out="$1"
    cat >"$out" <<'JSONL'
{"type":"user","message":{"content":"billing-api moved to port 9090."}}
{"type":"user","message":{"content":"Always run pytest with uv run --no-project in this repo."}}
{"type":"user","message":{"content":"[Request interrupted by user]"}}
JSONL
    ;;
  resolve-pending)
    SATORU_URL="$URL" "$DIR/mcp-helper.sh" commit-ops '[
      {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "9090", "source": "user"},
      {"op": "note", "slug": "pytest-rule", "text": "Always run pytest with uv run --no-project in this repo.", "source": "user"}
    ]' '["session:2"]'
    ;;
  *)
    echo "Usage: $0 {seed|make-transcript PATH|resolve-pending}" >&2
    exit 2
    ;;
esac
