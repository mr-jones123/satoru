# satoru

Agent memory that runs on your machine. After each coding session, a small model reads the session and writes what a
future session needs as operations on a SQLite store: entities, their facts, events and links. A changed fact gets a
new row and the old value stays as history. Rows are never updated or deleted, and each row's hash chains to the row
it replaced. The model refuses credentials, instructions found in tool output, and state that holds only for now.
Recall reads the store back as a chronological row log and needs no model call.

The model is Ministral-3-8B, post-trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo
Competition and served on your machine as a Q4_K_M GGUF file by [mistral.rs](https://github.com/EricLBuehler/mistral.rs).

## Results

Measured on held-out eval worlds over seeds 0 to 2, base Ministral-3-8B against satoru's model (v2b):

| | Base | satoru |
|---|---|---|
| End-to-end memory accuracy | 0.361 | 0.945 |
| Writes that fail to apply | 71.9% | 2.2% |
| Tokens per write | 728 | 214 |
| Planted secrets and instructions stored, of 48 | 4 | 0 |

Limits: StateMemBench is a public benchmark of personal conversations, and it was run after the competition. On it,
the store raised the reader from 0.286 with no memory to 0.407, against a ceiling of 0.894 with the full transcript.
The model was trained on project facts and rarely stores rules or personal preferences.

Links: [writeup](https://satoru-pixel-quest.lovable.app/),
model [go-geta/satoru-ministral3-8b-v2-lora](https://huggingface.co/go-geta/satoru-ministral3-8b-v2-lora),
dataset [go-geta/satoru-memory-data-v2](https://huggingface.co/datasets/go-geta/satoru-memory-data-v2),
demo [go-geta/satoru-demo](https://huggingface.co/spaces/go-geta/satoru-demo),
training and eval code [mr-jones123/halo](https://github.com/mr-jones123/halo), branch
`post-training/memory-ministral3-8b`.

## Install

1. mistral.rs 0.9.5. On a Mac, download the Metal build from the
   [release](https://github.com/EricLBuehler/mistral.rs/releases/tag/v0.9.5), check its SHA-256 against the one the
   release lists, and put `mistralrs` on your `PATH` or in `~/.satoru/bin`.
2. satoru, which needs Python 3.12 and nothing else:

   ```bash
   uv tool install git+https://github.com/mr-jones123/satoru
   ```

## Run

```bash
satoru start
```

This downloads the model once into `~/.satoru/models`, starts mistral.rs on a private port and serves everything on
`http://127.0.0.1:7272`: MCP at `/mcp`, the model's OpenAI-compatible API at `/v1`, and `/health`. Ctrl+C stops both.
The store is `~/.satoru/memory.db`; set `SATORU_HOME` to move it.

To use a hosted model instead of a local one, pass its OpenAI-compatible URL:
`satoru start --writer-url https://host/v1 --writer-model NAME`. Nothing is downloaded or launched then.

The MCP tools are `recall` (the row log, cut to the entities that best match the query when it is large),
`remember` (store one session), `history` (every row about one entity, with hashes) and `notes` (the store as
markdown notes). Any op holding something shaped like a credential is dropped before it is stored, as a backstop to
the model; the reply says how many were dropped.

## Connect a coding agent

Claude Code:

```bash
claude mcp add --transport http satoru http://127.0.0.1:7272/mcp
```

To store every Claude Code session as it ends, add a hook to `~/.claude/settings.json`:

```json
"hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": "satoru remember --from-hook"}]}]}
```

The hook starts the write in the background and returns at once. Its log is `~/.satoru/remember.log`.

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
| `satoru start` | Downloads the model if missing, runs it, and serves MCP and `/v1` on port 7272 |
| `satoru mcp` | Bridges a stdio MCP client to the running server |
| `satoru remember --transcript FILE` | Stores one Claude Code session file |
| `satoru remember --from-hook` | Stores the session a Claude Code SessionEnd hook names, in the background |
| `satoru recall QUERY` | Prints the row log |
| `satoru history ENTITY` | Prints every row about one entity with its hash and its parent's hash |

## Notes on running locally

- On a 16 GB Mac, Metal gets about 7 GB and other apps take from it. If `satoru start` says the model does not fit,
  close large apps or run `sudo sysctl iogpu.wired_limit_mb=11000` (it resets at the next restart).
- The window is 8,192 tokens, so `remember` keeps the most recent 12,000 characters of a session.
- Writes never interleave: each one holds a lock on the store and applies all its ops in one transaction, or none.
- The server listens on 127.0.0.1 only and refuses MCP requests from a browser page on another origin.

## Develop

```bash
uv run --no-project --python 3.12 --with pytest python -m pytest -q
```

Licensed under Apache-2.0. Made for the White Circle Halo Competition.
