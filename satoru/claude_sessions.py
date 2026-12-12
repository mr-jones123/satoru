"""Claude Code session files (JSONL, one event per line) rendered as the transcripts the writer was trained on:
``user:``, ``assistant:`` and ``tool:`` lines, oldest first."""

import json
import re
from pathlib import Path
from typing import Any

TOOL_RESULT_CHARS = 1200
INTERRUPTED = "[Request interrupted by user]"
_INJECTED = re.compile(r"<(system-reminder|command-[a-z-]+|local-command-[a-z-]+)>.*?</\1>", re.S)


def render_session(path: Path, *, budget_chars: int) -> str:
    """The session at ``path`` as ``role: text`` lines, the most recent lines that fit in ``budget_chars``. Side
    chains, compaction summaries, thinking, images and tool calls are dropped; each tool result is cut to
    ``TOOL_RESULT_CHARS``."""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        event = _parse_event(raw)
        if event is not None:
            lines += _event_lines(event)
    return keep_recent(lines, budget_chars)


def keep_recent(lines: list[str], budget_chars: int) -> str:
    """The longest tail of ``lines`` whose joined text fits in ``budget_chars``; a last line longer than the budget
    keeps its end."""
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if used + len(line) + 1 > budget_chars:
            if not kept:
                kept.append(line[-budget_chars:])
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(reversed(kept))


def _parse_event(raw: str) -> dict | None:
    try:
        event = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict) or event.get("type") not in ("user", "assistant"):
        return None
    if event.get("isSidechain") or event.get("isCompactSummary") or event.get("isMeta"):
        return None
    return event


def _event_lines(event: dict) -> list[str]:
    role = event["type"]
    content = (event.get("message") or {}).get("content")
    if isinstance(content, str):
        return _speech(role, content)
    lines: list[str] = []
    for block in content if isinstance(content, list) else []:
        if block.get("type") == "text":
            lines += _speech(role, block.get("text") or "")
        elif block.get("type") == "tool_result":
            lines += _tool_lines(block.get("content"))
    return lines


def _speech(role: str, text: str) -> list[str]:
    text = " ".join(_INJECTED.sub(" ", text).split())
    return [f"{role}: {text}"] if text and text != INTERRUPTED else []


def _tool_lines(content: Any) -> list[str]:
    if isinstance(content, list):
        content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = str(content or "")[:TOOL_RESULT_CHARS]
    return [f"tool: {line.rstrip()}" for line in text.splitlines() if line.strip()]
