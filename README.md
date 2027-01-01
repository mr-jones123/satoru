# satoru

Agent memory that runs on your machine. A small, **non-generative** local model (`Qwen3-0.6B` on MLX with a 3-row
sliced LM head) handles semantic retrieval, entity deduplication, and pairwise fact comparison (`same` / `changed` /
`other`) against an **append-only SQLite store**. The smarter session model (Claude Code, Codex, Cursor, Antigravity)
stays the sole authority for deciding what is true, durable, and worth committing.

Rows are never updated or deleted, and each row's SHA-256 hash chains to the row it replaced. Credentials are blocked
by a local secret gate before comparison or commit.

## Demos

Recorded live against local `mlx-community/Qwen3-0.6B-8bit` using [VHS](https://github.com/charmbracelet/vhs) and
reproducible bash scripts (see [`demo/`](demo/README.md) to re-record).

### Antigravity (`agy`) — Cross-session memory, conflict detection & secret blocking

Session 1 commits project facts and rules via Satoru MCP (`recall` → `check_memory` → `commit`); a brand-new Session 2
recalls them across sessions, detects a port change (`8080` → `9090`), skips an injected API key, and appends a
SHA-256 hash-chained row:

![Antigravity + Satoru cross-session memory demo](demo/satoru-antigravity.gif)

### Local MLX Qwen3-0.6B comparator, secret gate & SHA-256 history

One non-generative prefill pass checks four claims at once (`CONFLICT`, `NOVEL`, `Skipped` duplicate, and credential
blocked by the local secret gate), then commits and prints the append-only hash chain:

![Satoru core CLI and Qwen3-0.6B comparator demo](demo/satoru-core.gif)

### Claude Code `SessionEnd` hook — Abrupt-exit catch-up into `pending_review`

When a Claude Code session exits before committing, [`hooks/hooks.json`](hooks/hooks.json) scans the `.jsonl`
transcript into `pending_review` without mutating main memory until the next session recalls and approves it:

![Claude Code SessionEnd hook catch-up demo](demo/satoru-claude-hook.gif)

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

## What we did with Qwen3-0.6B (Sliced LM Head)

In v0.2, Satoru ran a fine-tuned 8B generative model (`Ministral-3-8B`, ~5–7 GB RAM) to write JSONL ops directly.
While strong on rigid project facts, a small generative writer can still misjudge nuanced preferences, rules, and
what is true—and takes several GB of local memory.

In v0.3, we stripped generation out of Satoru completely and run **`mlx-community/Qwen3-0.6B-8bit`** in two
single-pass modes (no decoding loop, no `mistral.rs` server):

1. **3-row Sliced LM Head for fact comparison** ([comparator.py](satoru/comparator.py)):
   - Instead of projecting the final hidden state (`1024` dims) against Qwen3's full **151,936-row** vocabulary matrix,
     we extract and dequantize only the **3 pretrained token rows** for `"same"`, `"changed"`, and `"other"` into a
     `(3, 1024)` linear head.
   - Each `(stored_fact, candidate_claim)` pair runs a single prefill pass (`enable_thinking=False`) → 3 logits →
     calibrated softmax probabilities. Because those 3 rows are Qwen3's pretrained instruction-tuned token vectors,
     the comparator understands prompts zero-shot without generating a single token.
2. **Instruction-conditioned last-token embeddings** ([comparator.py](satoru/comparator.py)):
   - The same `Qwen3-0.6B` backbone produces L2-normalized last-token embeddings (`Instruct: ...\nQuery: ...`), cached
     in SQLite's `embeddings` table for hybrid BM25 + semantic `recall` (Reciprocal Rank Fusion) and entity-duplicate
     detection (`>= 0.88` cosine similarity).

## Zero-Shot Eval Benchmarks

Evaluated **zero-shot** (no fine-tuning) on **180 pairs** extracted from
[`go-geta/satoru-memory-data-v2`](https://huggingface.co/datasets/go-geta/satoru-memory-data-v2) `dev.jsonl`
(60 paraphrased `same`, 60 `changed`/conflicts, and 60 hard `other`/new facts on the *same entity*):

| Metric | `Qwen3-0.6B-8bit` (3-row sliced LM head, MLX) |
|---|---|
| **Overall accuracy** | **171 / 180 (95.0%)** |
| **Model load time** | **0.96 s** |
| **Per-pair latency (unbatched)** | **56.2 ms p50** (57.4 ms avg) |
| **Peak MLX memory** | **859 MB** *(down from ~5–7 GB for the 8B writer)* |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| **`same`** | 0.923 | **1.000** | **0.960** |
| **`changed`** (conflict) | 0.935 | **0.967** | **0.951** |
| **`other`** (hard-new, same entity) | **1.000** | 0.883 | **0.938** |

Every one of the 9 misclassifications had low confidence (`0.34–0.47`). Because `check_memory` only auto-skips `same`
when `p(same) >= 0.80` and surfaces borderline matches (`0.35–0.79`) as `UNCERTAIN` with verbatim SQLite evidence,
none of those borderline conflicts are silently dropped.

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
