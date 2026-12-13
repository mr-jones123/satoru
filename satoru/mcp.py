"""The MCP tools (recall, remember, history, notes) and the JSON-RPC 2.0 handler both transports share."""

import json
from typing import Any

from satoru import __version__
from satoru.memory import RECALL_CHARS, Memory, ToolError

PROTOCOL_VERSION = "2025-06-18"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "recall",
        "description": "Read the memory: every stored row (entities, facts with their history, events, links), oldest "
        "first. A large memory is cut to the entities that best match the query.",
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
        "name": "remember",
        "description": "Store what a future session needs from this one. Pass the session transcript as "
        "`user:`/`assistant:`/`tool:` lines. The writer model never stores credentials.",
        "inputSchema": {
            "type": "object",
            "properties": {"transcript": {"type": "string", "description": "the session to remember"}},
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
