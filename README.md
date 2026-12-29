# satoru

Agent memory that runs on your machine. A small, **non-generative** local model (`Qwen3-0.6B` on MLX with a 3-row
sliced LM head) handles semantic retrieval, entity deduplication, and pairwise fact comparison (`same` / `changed` /
`other`) against an **append-only SQLite store**. The smarter session model (Claude Code, Codex, Cursor, Antigravity)
stays the sole authority for deciding what is true, durable, and worth committing.

Rows are never updated or deleted, and each row's SHA-256 hash chains to the row it replaced. Credentials are blocked
by a local secret gate before comparison or commit.

## How it works (v0.3)

1. **`recall(query)`** — Reads the chronological row log (hybrid BM25 + dense semantic ranking when over budget) and
   surfaces any unreviewed diffs queued from an abrupt previous session.
2. **`check_memory(claims)`** — Compares candidate claims from the current session against SQLite in one MLX prefill
   pass (~56 ms/pair, ~860 MB RAM, zero generation) and returns a compact Markdown diff packet with verbatim stored
   rows, hashes, provenance, confidence scores, and entity merge hints. High-confidence `same` matches are omitted;
   borderline matches are flagged `UNCERTAIN`.
3. **`commit(ops, resolve_pending?)`** — Validates and atomically applies ops (`entity`, `set`, `retract`, `note`,
   `retract_note`, `event`, `link`, `merge`, `expire`) to SQLite and updates the local embedding cache.
4. **`remember(transcript)`** — Abrupt-exit safety net (used by hooks): scans a raw session transcript and queues
   flagged diffs into `pending_review` without mutating main memory until the next session model approves.
5. **`history(entity)` / `notes()`** — Full hash-chained history for an entity, or the store compiled into a Markdown
   wiki (`MEMORY.md` + per-entity notes and global rules).

## Install

Requires Python 3.12+ (and Apple Silicon with `mlx-lm` for local MLX inference):

```bash
uv tool install ".[mlx]"
```

*(For zero-dependency BM25-only mode without MLX, install with `uv tool install .` and pass `--no-model`.)*

## Run

```bash
satoru start
```

This loads `mlx-community/Qwen3-0.6B-8bit` in-process (one-time ~630 MB download) and serves MCP on
`http://127.0.0.1:7272/mcp` and `/health`. Ctrl+C stops the server.
The store is `~/.satoru/memory.db`; set `SATORU_HOME` to move it.

## Connect a coding agent

### Option 1: Install as a Plugin / Marketplace bundle (zero-setup via `uvx`)

The plugin bundles the MCP config, workflow skill, and `SessionEnd` hook. On first use, `uvx` installs `satoru[mlx]`
automatically and `satoru mcp` auto-starts the local MLX server on port `7272` in the background (shared across
sessions; log at `~/.satoru/server.log`).

**Claude Code:**
```text
/plugin marketplace add mr-jones123/satoru
/plugin install satoru
```

**Antigravity (`agy`):**
```bash
agy plugin install https://github.com/mr-jones123/satoru
```

### Option 2: Add the MCP server directly

Antigravity (`agy`):

```bash
agy mcp add satoru http://127.0.0.1:7272/mcp
```

Claude Code:

```bash
claude mcp add --transport http satoru http://127.0.0.1:7272/mcp
```

To scan every Claude Code session as it ends into `pending_review`, add a hook to `~/.claude/settings.json`:

```json
"hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": "satoru remember --from-hook"}]}]}
```

Codex, in `~/.codex/config.toml` (or `codex mcp add satoru --url http://127.0.0.1:7272/mcp`):

```toml
[mcp_servers.satoru]
url = "http://127.0.0.1:7272/mcp"
```

Cursor, in `.cursor/mcp.json`:

```json
{"mcpServers": {"satoru": {"url": "http://127.0.0.1:7272/mcp"}}}
```

A client that only launches stdio servers can run `satoru mcp`, which relays to the running server.

## Commands

| Command | What it does |
|---|---|
| `satoru start` | Loads MLX `Qwen3-0.6B-8bit` and serves MCP on `http://127.0.0.1:7272/mcp` |
| `satoru mcp` | Bridges a stdio MCP client to the running server |
| `satoru check CLAIM [...]` | Compares candidate claims against stored memory and prints the diff packet |
| `satoru remember --transcript FILE` | Scans one Claude Code session file into `pending_review` |
| `satoru remember --from-hook` | Scans the session a Claude Code `SessionEnd` hook names, in the background |
| `satoru recall QUERY` | Prints the row log (hybrid BM25 + semantic) |
| `satoru history ENTITY` | Prints every row about one entity with its hash and its parent's hash |

## Develop

```bash
uv run --no-project --python 3.12 --with pytest python -m pytest -q
```

Licensed under Apache-2.0.
