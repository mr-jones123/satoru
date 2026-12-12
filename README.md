# satoru

Agent memory that runs on your machine. A coding agent's memory is a folder of markdown notes
(`~/.satoru/memory`). After each session, a small model turns the session into edits on those notes: it keeps what
lasts, updates a changed fact in place with its history, and refuses credentials, instructions found in tool output
and momentary state. Between sessions it dreams: it fixes stale, wrong and duplicated notes. Recall is a plain search
over the notes and needs no model.

The model is Ministral-3-8B post-trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo
Competition, served as a 4.8 GB Q4_K_M file by [mistral.rs](https://github.com/EricLBuehler/mistral.rs).

| | Base Ministral-3-8B | satoru's model |
|---|---|---|
| End-to-end memory accuracy, held-out worlds | 0.535 | 0.911 (0.875 as the Q4_K_M file under mistral.rs) |
| Edits that fail to apply | 32.3% | 5.6% |

How the model was trained and measured: [writeup](https://huggingface.co/spaces/go-geta/satoru). Model:
[GGUF](https://huggingface.co/the-Xy/satoru-ministral3-8b-GGUF), [LoRA](https://huggingface.co/the-Xy/satoru-ministral3-8b-lora).
Training and eval code: [mr-jones123/halo](https://github.com/mr-jones123/halo), branch
`post-training/memory-ministral3-8b`, folder `packages/agent-memory`. Demo in the browser:
[go-geta/satoru-demo](https://huggingface.co/spaces/go-geta/satoru-demo).

## Install

1. mistral.rs 0.9.5. On a Mac, download the Metal build from the
   [release](https://github.com/EricLBuehler/mistral.rs/releases/tag/v0.9.5), check its SHA-256 against the one the
   release lists, and put `mistralrs` on your `PATH` or in `~/.satoru/bin`.
2. satoru, which needs Python 3.12 and nothing else:

   ```bash
   uv tool install git+https://github.com/mr-jones123/satoru
   ```

## Use

```bash
satoru start                            # downloads the model once, then serves it on 127.0.0.1:1234
claude mcp add satoru -- satoru mcp     # recall, remember, dream and index as MCP tools
```

To store every Claude Code session as it ends, add a hook to `~/.claude/settings.json`:

```json
"hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": "satoru remember --from-hook"}]}]}
```

The hook starts the update in the background and returns at once; the update takes about a minute on an M4, and its
log is `~/.satoru/remember.log`. `satoru remember --transcript <session.jsonl>` stores one session by hand.

| Command | What it does |
|---|---|
| `satoru start` | Downloads the model if missing and serves it with mistral.rs |
| `satoru mcp` | The MCP server over stdio: `recall`, `index`, `remember`, `dream` |
| `satoru remember --from-hook` | Stores the session a Claude Code SessionEnd hook names, in the background |
| `satoru remember --transcript FILE` | Stores one Claude Code session file |

## Limits

- On a 16 GB Mac, Metal gets about 7 GB and other apps take from it. If `satoru start` says the model does not fit,
  close large apps or run `sudo sysctl iogpu.wired_limit_mb=11000` (it resets at the next restart).
- The window is 8,192 tokens, so `remember` keeps the most recent 12,000 characters of a session.
- The model was trained on generated coding sessions. Real sessions are messier, and its scores come from that eval,
  measured on CUDA; this Metal setup was checked for prompt parity and speed only.
- Two writes never interleave: the notes folder is locked for each update.

## Develop

```bash
uv run --with pytest python -m pytest tests -q
```

Licensed under Apache-2.0. Made for the White Circle Halo Competition.
