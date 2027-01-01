#!/usr/bin/env bash
set -euo pipefail

# Helper CLI used by VHS demo tapes to interact cleanly with a local Satoru
# server on an isolated port/SATORU_HOME without touching ~/.satoru.

URL="${SATORU_URL:-http://127.0.0.1:17272}"

cmd="${1:-}"
shift || true

post_mcp() {
  local payload="$1"
  python3 - "$URL" "$payload" <<'PY'
import json, sys, urllib.request
url, payload = sys.argv[1].rstrip("/") + "/mcp", sys.argv[2]
req = urllib.request.Request(url, data=payload.encode(), headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=60) as resp:
    data = json.loads(resp.read().decode())
if "error" in data:
    print(data["error"]["message"], file=sys.stderr)
    sys.exit(1)
res = data["result"]
text = res["content"][0]["text"]
print(text, file=sys.stderr if res.get("isError") else sys.stdout)
sys.exit(1 if res.get("isError") else 0)
PY
}

case "$cmd" in
  commit-ops)
    ops_json="$1"
    resolve_json="${2:-[]}"
    payload="$(python3 - "$ops_json" "$resolve_json" <<'PY'
import json, sys
args = {"ops": json.loads(sys.argv[1])}
rp = json.loads(sys.argv[2])
if rp:
    args["resolve_pending"] = rp
print(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "commit", "arguments": args}}))
PY
)"
    post_mcp "$payload"
    ;;
  seed-session-1)
    ops='[
      {"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": ["the billing API"]},
      {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "8080", "source": "user"},
      {"op": "note", "slug": "pkg-rule", "text": "Always use uv instead of pip in this repo.", "source": "user"}
    ]'
    "$0" commit-ops "$ops"
    ;;
  commit-session-2)
    ops='[
      {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "9090", "source": "user"},
      {"op": "set", "entity": "billing-api", "attribute": "owner", "value": "Maya Lin", "source": "user"}
    ]'
    "$0" commit-ops "$ops"
    ;;
  wait-health)
    for _ in $(seq 1 60); do
      if curl -sf "$URL/health" >/dev/null 2>&1; then
        exit 0
      fi
      sleep 0.25
    done
    echo "satoru failed to become healthy at $URL" >&2
    exit 1
    ;;
  *)
    echo "Usage: $0 {seed-session-1|commit-session-2|commit-ops|wait-health}" >&2
    exit 2
    ;;
esac
