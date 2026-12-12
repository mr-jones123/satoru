"""An MCP server over stdio (JSON-RPC 2.0, one message per line) that serves a folder of markdown notes: recall
searches it with no model call; remember and dream ask a writer model for edit ops and apply them all or none."""

import argparse
import fcntl
import json
import logging
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, TextIO

from satoru.chat import ChatClient, add_endpoint_args, build_role_client
from satoru.model import INDEX_PATH, Item, Task
from satoru.prompts import resolve_relevant_notes
from satoru.roles import build_task_item, resolve_writer_step
from satoru.store import READER_PASSAGES, reader_context

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
SERVER_VERSION = "0.1.0"
WRITER_MAX_TOKENS = 4096
DREAM_TRANSCRIPTS = 3

TOOLS: list[dict[str, Any]] = [
    {
        "name": "recall",
        "description": "Search the memory notes. Returns the index (MEMORY.md) head and the passages that best match "
        "the query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what to look up"},
                "k": {"type": "integer", "description": "how many passages", "default": READER_PASSAGES, "minimum": 1},
            },
            "required": ["query"],
        },
    },
    {
        "name": "remember",
        "description": "Store what is worth keeping from a text (a session summary, a decision, a user preference) "
        "in the memory notes. Returns what changed.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "the text to remember from"}},
            "required": ["text"],
        },
    },
    {
        "name": "dream",
        "description": "Tidy the whole memory: fix stale, conflicting and duplicate notes and keep the index small, "
        "optionally checking recent transcripts from a folder. Returns what changed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "transcripts_dir": {"type": "string", "description": "folder of recent session transcripts"}
            },
        },
    },
    {
        "name": "index",
        "description": "Return the memory index, MEMORY.md.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class ToolError(Exception):
    """A tool call that failed and changed nothing; its message is returned to the client."""


def load_store(root: Path) -> dict[str, str]:
    """Every markdown file under ``root`` (outside hidden folders) by its relative POSIX path."""
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*.md"))
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(root).parts)
    }


def save_store(root: Path, store: dict[str, str]) -> None:
    """Replace the markdown store under ``root`` with ``store``. The new tree is written to a staging folder and
    swapped in by renames; a failure before the swap changes nothing, and one during it restores the old tree."""
    old_tops = {Path(path).parts[0] for path in load_store(root)}
    new_tops = {Path(path).parts[0] for path in store}
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    trash = root / f".trash-{uuid.uuid4().hex}"
    try:
        for path, text in store.items():
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        trash.mkdir()
        moved: list[str] = []
        try:
            for top in sorted(old_tops):
                (root / top).rename(trash / top)
                moved.append(top)
            for top in sorted(new_tops):
                (staging / top).rename(root / top)
        except OSError:
            for top in sorted(new_tops):
                if (root / top).exists() and not (staging / top).exists():
                    (root / top).rename(staging / top)
            for top in moved:
                (trash / top).rename(root / top)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(trash, ignore_errors=True)


def build_change_summary(before: dict[str, str], after: dict[str, str]) -> str:
    """The files ``after`` adds, changes and deletes relative to ``before``, one line each."""
    lines = [f"added {p}" for p in sorted(after.keys() - before.keys())]
    lines += [f"changed {p}" for p in sorted(after.keys() & before.keys()) if after[p] != before[p]]
    lines += [f"deleted {p}" for p in sorted(before.keys() - after.keys())]
    return "\n".join(lines) if lines else "no change"


@contextmanager
def locked(root: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``root`` for a load, a writer call and a save, so two writers never interleave."""
    with (root / ".lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def load_recent_transcripts(folder: Path) -> list[str]:
    """The texts of the ``DREAM_TRANSCRIPTS`` most recently modified files in ``folder``, oldest first; raises
    ``ToolError`` when it is not a folder."""
    if not folder.is_dir():
        raise ToolError(f"transcripts_dir {folder} is not a folder.")
    files = sorted((p for p in folder.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime)
    return [p.read_text(encoding="utf-8", errors="replace") for p in files[-DREAM_TRANSCRIPTS:]]


class MemoryServer:
    """The tools over one notes folder; ``writer`` is ``None`` when no writer endpoint is configured, and then
    remember and dream fail."""

    def __init__(self, root: Path, writer: ChatClient | None):
        self.root = root
        self.writer = writer
        self.tools: dict[str, Callable[..., str]] = {
            "recall": self.recall,
            "remember": self.remember,
            "dream": self.dream,
            "index": self.index,
        }

    def recall(self, query: str, k: int = READER_PASSAGES) -> str:
        """The index head and the top ``k`` passages for ``query``."""
        return reader_context(load_store(self.root), query, k=k)

    def remember(self, text: str) -> str:
        """Apply the writer's write ops for ``text``, shown the index and the notes that match it best."""
        with locked(self.root):
            store = load_store(self.root)
            shown = resolve_relevant_notes(store, text)
            item_id = f"mcp/remember/{uuid.uuid4().hex}"
            item = build_task_item(Task.WRITE, shown, [text], item_id=item_id, dates=(date.today().isoformat(),))
            return self._apply(store, item)

    def dream(self, transcripts_dir: str | None = None) -> str:
        """Apply the writer's dream ops over the whole store and the recent transcripts in ``transcripts_dir``."""
        transcripts = load_recent_transcripts(Path(transcripts_dir)) if transcripts_dir else []
        with locked(self.root):
            store = load_store(self.root)
            item_id = f"mcp/dream/{uuid.uuid4().hex}"
            item = build_task_item(Task.DREAM, store, transcripts, item_id=item_id, dates=(date.today().isoformat(),))
            return self._apply(store, item)

    def index(self) -> str:
        """MEMORY.md, or a note that it does not exist yet."""
        path = self.root / INDEX_PATH
        return path.read_text(encoding="utf-8") if path.exists() else f"{INDEX_PATH} does not exist yet."

    def _apply(self, store: dict[str, str], item: Item) -> str:
        if self.writer is None:
            raise ToolError("no writer model is configured: start the server with --writer-url and --writer-model.")
        shown = dict(item.store_before)
        step = resolve_writer_step(self.writer, item, max_tokens=WRITER_MAX_TOKENS)
        if step.error:
            raise ToolError(f"nothing changed: {step.error}")
        # The writer saw only ``shown``; its ops edit those files, and every other file stays as it was.
        after = {**{p: t for p, t in store.items() if p not in shown}, **step.store}
        save_store(self.root, after)
        return build_change_summary(store, after)

    def handle(self, message: dict) -> dict | None:
        """The JSON-RPC response to ``message``, or ``None`` for a notification."""
        method = message.get("method")
        msg_id = message.get("id")
        is_notification = "id" not in message
        try:
            result = self._dispatch(method, message.get("params") or {})
        except _RpcError as err:
            return None if is_notification else _error(msg_id, err.code, str(err))
        return None if is_notification else {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _dispatch(self, method: Any, params: dict) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "satoru", "version": SERVER_VERSION},
            }
        if method in ("notifications/initialized", "notifications/cancelled"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self._call_tool(params)
        raise _RpcError(-32601, f"method not found: {method}")

    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise _RpcError(-32602, f"unknown tool: {name}")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise _RpcError(-32602, "arguments must be an object")
        try:
            text = tool(**arguments)
        except TypeError as err:
            raise _RpcError(-32602, f"bad arguments for {name}: {err}") from None
        except (ToolError, OSError) as err:
            return {"content": [{"type": "text", "text": str(err)}], "isError": True}
        return {"content": [{"type": "text", "text": text}], "isError": False}


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _error(msg_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def serve(server: MemoryServer, stdin: TextIO, stdout: TextIO) -> None:
    """Answer every JSON-RPC message on ``stdin`` with one line on ``stdout`` until ``stdin`` closes."""
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as err:
            response: dict | None = _error(None, -32700, f"parse error: {err}")
        else:
            if isinstance(message, dict):
                response = server.handle(message)
            else:
                response = _error(None, -32600, "a message must be a JSON object")
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m satoru.mcp_server", description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="the notes folder: MEMORY.md and notes/")
    add_endpoint_args(parser, "writer", default_preset="plain", url_preset="plain")
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.root.mkdir(parents=True, exist_ok=True)
    writer = build_role_client(args, "writer") if args.writer_url else None
    if writer is None:
        logger.warning("no --writer-url: recall and index work, remember and dream refuse.")
    serve(MemoryServer(args.root, writer), sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
