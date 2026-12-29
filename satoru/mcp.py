"""The MCP tools (recall, check_memory, commit, remember, history, notes) and the JSON-RPC 2.0 handler both
transports share."""

import json
from typing import Any

from satoru import __version__
from satoru.memory import RECALL_CHARS, Memory, ToolError

PROTOCOL_VERSION = "2025-06-18"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "recall",
        "description": "Read the memory: every stored row (entities, facts with history, notes, events, links), "
        "oldest first. A large memory is cut to the entities that best match the query (hybrid BM25 + semantic). "
        "Includes any pending reviews queued from an abrupt previous session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what to look up"},
                "k": {"type": "integer", "description": "at most this many entities", "minimum": 1},
            },
            "required": ["query"],
        },
    },
    {
        "name": "check_memory",
        "description": "Compare candidate claims from the current session against stored SQLite memory using a local "
        "non-generative Qwen3 comparator. Writes nothing; returns a compact diff packet with verbatim SQLite rows, "
        "conflict/novelty scores, and entity merge hints so you can decide what to commit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "description": "Candidate claims as strings or {claim, evidence} objects",
                    "items": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "claim": {"type": "string"},
                                    "evidence": {"type": "string"},
                                },
                                "required": ["claim"],
                            },
                        ]
                    },
                },
            },
            "required": ["claims"],
        },
    },
    {
        "name": "commit",
        "description": "Validate and atomically commit memory operations to the append-only SQLite store (all-or-nothing; "
        "credentials are automatically blocked). Declare an entity with `entity` before its first `set`, `note`, "
        "`event`, or `link`. Exact op schemas:\n"
        "- entity: {op:'entity', id:'<slug>', name:'<str>', type:'host|service|project|person|file|decision|other', aliases:['<str>']}\n"
        "- set: {op:'set', entity:'<slug>', attribute:'<str>', value:'<str>', source:'user|assistant|tool'}\n"
        "- retract: {op:'retract', entity:'<slug>', attribute:'<str>'}\n"
        "- note: {op:'note', slug:'<slug>', text:'<str>', source:'user|assistant|tool', entity?:'<slug>'}\n"
        "- retract_note: {op:'retract_note', slug:'<slug>', entity?:'<slug>'}\n"
        "- event: {op:'event', text:'<str>', kind:'event|state|secret_shared', entity?:'<slug>'}\n"
        "- link: {op:'link', src:'<slug>', relation:'<str>', dst:'<slug>'}\n"
        "- merge: {op:'merge', from:'<slug>', into:'<slug>'}\n"
        "- expire: {op:'expire', event:'<event_id>'}\n"
        "All `id` and `slug` values must be lowercase words joined by hyphens (e.g. 'billing-api').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ops": {
                    "description": "Array of op JSON objects or newline-delimited JSON ops",
                    "oneOf": [
                        {"type": "array", "items": {"type": "object"}},
                        {"type": "string"},
                    ],
                },
                "actor": {
                    "type": "string",
                    "enum": ["user", "dream", "remember", "import"],
                    "description": "who initiated the commit (default: user)",
                },
                "resolve_pending": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "optional pending_review keys (e.g. 'session:3') to mark resolved",
                },
            },
            "required": ["ops"],
        },
    },
    {
        "name": "remember",
        "description": "Scan a raw session transcript (`user:`/`assistant:`/`tool:` lines) for candidate changes and "
        "queue flagged diffs in pending_review for the next session (or apply via legacy writer if configured).",
        "inputSchema": {
            "type": "object",
            "properties": {"transcript": {"type": "string", "description": "the session transcript"}},
            "required": ["transcript"],
        },
    },
    {
        "name": "history",
        "description": "Every row about one entity id, oldest first, with its hash and its parent's hash.",
        "inputSchema": {
            "type": "object",
            "properties": {"entity": {"type": "string", "description": "an entity id, such as billing-api"}},
            "required": ["entity"],
        },
    },
    {
        "name": "notes",
        "description": "The memory rendered as markdown notes: a MEMORY.md index and one note per entity.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def rpc_error(msg_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


class McpHandler:
    """Answers MCP JSON-RPC messages from ``memory``."""

    def __init__(self, memory: Memory) -> None:
        self.memory = memory
        self.tools = {
            "recall": lambda query, k=None: memory.recall(query, k, RECALL_CHARS),
            "check_memory": lambda claims: memory.check_memory(claims),
            "commit": lambda ops, actor="user", resolve_pending=None: memory.commit(
                ops, actor=actor, resolve_pending=resolve_pending
            ),
            "remember": lambda transcript: memory.remember(transcript),
            "history": lambda entity: memory.history(entity),
            "notes": lambda: memory.notes(),
        }

    def handle_text(self, body: str) -> dict | None:
        """The response to one JSON-RPC message in ``body``, or ``None`` for a notification."""
        try:
            message = json.loads(body)
        except json.JSONDecodeError as err:
            return rpc_error(None, -32700, f"parse error: {err}")
        if not isinstance(message, dict):
            return rpc_error(None, -32600, "a message must be a JSON object")
        return self.handle(message)

    def handle(self, message: dict) -> dict | None:
        msg_id = message.get("id")
        is_notification = "id" not in message
        try:
            result = self._dispatch(message.get("method"), message.get("params") or {})
        except RpcError as err:
            return None if is_notification else rpc_error(msg_id, err.code, str(err))
        return None if is_notification else {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _dispatch(self, method: Any, params: dict) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "satoru", "version": __version__},
            }
        if isinstance(method, str) and method.startswith("notifications/"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self._call_tool(params)
        raise RpcError(-32601, f"method not found: {method}")

    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            raise RpcError(-32602, f"unknown tool: {name}")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "arguments must be an object")
        try:
            text = tool(**arguments)
        except TypeError as err:
            raise RpcError(-32602, f"bad arguments for {name}: {err}") from None
        except (ToolError, OSError) as err:
            return {"content": [{"type": "text", "text": str(err)}], "isError": True}
        return {"content": [{"type": "text", "text": text}], "isError": False}
