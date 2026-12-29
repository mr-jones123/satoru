"""One local HTTP server: ``/mcp`` is MCP over streamable HTTP, ``/v1/*`` is proxied to the writer model, and
``/health`` says whether the writer answers."""

import http.client
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from satoru.mcp import McpHandler

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})
_HOP_HEADERS = frozenset(
    {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection", "host"}
)
PROXY_TIMEOUT = 900


def is_local_origin(origin: str | None) -> bool:
    """No ``Origin`` (a CLI client) or one on this machine; a browser page elsewhere must not reach the memory."""
    if not origin:
        return True
    return urllib.parse.urlsplit(origin).hostname in {h.strip("[]") for h in LOCAL_HOSTS}


def writer_ready(upstream: str) -> bool:
    try:
        with urllib.request.urlopen(f"{upstream}/v1/models", timeout=3):
            return True
    except (OSError, http.client.HTTPException):
        return False


class SatoruServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], mcp: McpHandler, upstream: str | None = None) -> None:
        """``upstream`` is an optional legacy writer base URL without ``/v1``."""
        super().__init__(address, _Handler)
        self.mcp = mcp
        self.upstream = upstream.rstrip("/") if upstream else None

    def serve_in_thread(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        return thread


class _Handler(BaseHTTPRequestHandler):
    server: SatoruServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        pass

    def _send(self, status: int, body: bytes = b"", content_type: str = "application/json") -> None:
        self.send_response(status)
        if body:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: object) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode())

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _route(self) -> str:
        path = urllib.parse.urlsplit(self.path).path
        return "/v1" if path.startswith("/v1/") else path

    def do_GET(self) -> None:
        route = self._route()
        if route == "/health":
            if self.server.upstream:
                self._json(200, {"ok": True, "writer": "ready" if writer_ready(self.server.upstream) else "starting"})
            else:
                comp = self.server.mcp.memory.comparator
                self._json(200, {"ok": True, "comparator": comp.model_id if comp else "disabled"})
        elif route == "/mcp":
            self._send(405)
        elif route == "/v1" and self.server.upstream:
            self._proxy(b"")
        else:
            self._json(404, {"error": f"no route {route}"})

    def do_POST(self) -> None:
        route = self._route()
        if route == "/mcp":
            self._mcp()
        elif route == "/v1" and self.server.upstream:
            self._proxy(self._body())
        else:
            self._json(404, {"error": f"no route {route}"})

    def do_DELETE(self) -> None:
        self._send(405)

    def _mcp(self) -> None:
        body = self._body()
        if not is_local_origin(self.headers.get("Origin")):
            self._json(403, {"error": "origin not allowed"})
            return
        response = self.server.mcp.handle_text(body.decode("utf-8", errors="replace"))
        if response is None:
            self._send(202)
        else:
            self._json(200, response)

    def _proxy(self, body: bytes) -> None:
        """Forward the request to the writer and stream its answer back chunk by chunk, so SSE arrives as sent."""
        url = self.server.upstream + self.path
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS | {"content-length"}}
        request = urllib.request.Request(url, data=body or None, headers=headers, method=self.command)
        try:
            response = urllib.request.urlopen(request, timeout=PROXY_TIMEOUT)
        except urllib.error.HTTPError as err:
            response = err
        except OSError as err:
            self._json(502, {"error": f"writer unreachable at {self.server.upstream}: {err}"})
            return
        with response:
            self.send_response(response.status)
            for key, value in response.headers.items():
                if key.lower() not in _HOP_HEADERS | {"content-length"}:
                    self.send_header(key, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
