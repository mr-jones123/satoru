# Satoru Demo GIFs

Reproducible terminal demos recorded with [VHS](https://github.com/charmbracelet/vhs) and bash scripts against a live local `satoru` server (`mlx-community/Qwen3-0.6B-8bit` on MLX).

| Demo | What it shows | Script | Tape |
|---|---|---|---|
| [satoru-antigravity.gif](satoru-antigravity.gif) | Live **Antigravity (`agy`)** cross-session memory (`recall` -> `check_memory` -> `commit`), conflict detection, secret gate, and SHA-256 history | [record-antigravity.sh](scripts/record-antigravity.sh) | [satoru-antigravity.tape](tapes/satoru-antigravity.tape) |
| [satoru-core.gif](satoru-core.gif) | Local `Qwen3-0.6B-8bit` 3-row sliced LM head comparator (`CONFLICT`, `NOVEL`, `Skipped` duplicate, secret gate) and append-only hash chain | [record-core.sh](scripts/record-core.sh) | [satoru-core.tape](tapes/satoru-core.tape) |
| [satoru-claude-hook.gif](satoru-claude-hook.gif) | **Claude Code** `SessionEnd` hook (`hooks/hooks.json`) catching an abrupt exit into `pending_review` without mutating main memory until reviewed | [record-claude-hook.sh](scripts/record-claude-hook.sh) | [satoru-claude-hook.tape](tapes/satoru-claude-hook.tape) |

## Isolation & Privacy

- `record-core.sh` and `record-claude-hook.sh` run isolated `satoru` servers on ports `17272` and `17273` with temporary `SATORU_HOME` directories, never touching `~/.satoru/memory.db`.
- `record-antigravity.sh` spins up an isolated temporary `SATORU_HOME` on port `7272` for the duration of the recording, restores any previously running `satoru` server on exit, and wraps `agy` via [agy-demo-wrap.py](scripts/agy-demo-wrap.py) to mask personal email addresses and local paths in the CLI banner.

## Re-recording locally

Requires `vhs`, `ffmpeg`, `ttyd`, and `satoru[mlx]` installed (`uv tool install ".[mlx]"`):

```bash
# Re-record the CLI core and Claude Code hook demos
./demo/record-all.sh

# Include the live Antigravity (`agy`) cross-session demo
./demo/record-all.sh --with-antigravity
```
