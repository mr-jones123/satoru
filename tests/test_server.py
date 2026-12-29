import io
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import SESSION_1
from test_memory import StubWriter

from satoru import cli
from satoru.mcp import McpHandler
from satoru.memory import Memory
from satoru.server import SatoruServer, is_local_origin


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    release = threading.Event()

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b'{"data": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not request.get("stream"):
            body = json.dumps({"echo": request, "auth": self.headers.get("Authorization")}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b"data: one\n\n")
        self.wfile.flush()
        Upstream.release.wait(5)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


@pytest.fixture
def upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def satoru(tmp_path, upstream):
    memory = Memory(tmp_path, StubWriter(SESSION_1))
    server = SatoruServer(("127.0.0.1", 0), McpHandler(memory), upstream)
    server.serve_in_thread()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(url, body, headers=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def rpc(url, method, params=None, msg_id=1):
    status, body = post(f"{url}/mcp", {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}})
    assert status == 200
    return json.loads(body)["result"]


def test_mcp_over_http_end_to_end(satoru):
    assert rpc(satoru, "initialize")["protocolVersion"] == "2025-06-18"
    names = [tool["name"] for tool in rpc(satoru, "tools/list")["tools"]]
    assert names == ["recall", "check_memory", "commit", "remember", "history", "notes"]
    stored = rpc(satoru, "tools/call", {"name": "remember", "arguments": {"transcript": "user: billing is on 8080"}})
    assert stored["isError"] is False and stored["content"][0]["text"].startswith("session 1: stored")
    recalled = rpc(satoru, "tools/call", {"name": "recall", "arguments": {"query": "billing port"}})
    assert "fact billing-api . service port = 8080" in recalled["content"][0]["text"]


def test_notification_gets_202_and_get_gets_405(satoru):
    status, body = post(f"{satoru}/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert (status, body) == (202, b"")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(f"{satoru}/mcp", timeout=5)
    assert err.value.code == 405


def test_a_foreign_origin_is_refused(satoru):
    status, _ = post(f"{satoru}/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Origin": "https://evil.example"})
    assert status == 403
    status, _ = post(
        f"{satoru}/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Origin": "http://localhost:3000"}
    )
    assert status == 200
    assert is_local_origin(None) and is_local_origin("http://[::1]:1") and not is_local_origin("http://10.0.0.2")


def test_health_reports_the_writer(satoru, tmp_path):
    with urllib.request.urlopen(f"{satoru}/health", timeout=5) as response:
        assert json.loads(response.read()) == {"ok": True, "writer": "ready"}
    server = SatoruServer(("127.0.0.1", 0), McpHandler(Memory(tmp_path)), f"http://127.0.0.1:{cli.free_port()}")
    server.serve_in_thread()
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/health", timeout=5) as response:
        assert json.loads(response.read())["writer"] == "starting"
    server.shutdown()
    server.server_close()


def test_v1_is_proxied_with_headers(satoru):
    status, body = post(f"{satoru}/v1/chat/completions", {"model": "m"}, {"Authorization": "Bearer x"})
    assert status == 200
    assert json.loads(body) == {"echo": {"model": "m"}, "auth": "Bearer x"}


def test_v1_streams_chunks_as_they_arrive(satoru):
    Upstream.release.clear()
    request = urllib.request.Request(
        f"{satoru}/v1/chat/completions", data=b'{"stream": true}', headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.headers["Content-Type"] == "text/event-stream"
        assert response.read1(64) == b"data: one\n\n"
        Upstream.release.set()
        assert response.read() == b"data: [DONE]\n\n"


def test_mcp_bridge_round_trips_a_line(satoru):
    lines = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}) + "\n"
    lines += json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
    out = subprocess.run(
        [sys.executable, "-m", "satoru.cli", "mcp", "--url", satoru],
        input=lines,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stderr
    assert [json.loads(line) for line in out.stdout.splitlines()] == [{"jsonrpc": "2.0", "id": 7, "result": {}}]


def test_mcp_bridge_says_to_start_the_server(monkeypatch, capsys):
    url = f"http://127.0.0.1:{cli.free_port()}"
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}) + "\n"))
    assert cli.main(["mcp", "--no-autostart", "--url", url]) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply["id"] == 3 and "run satoru start" in reply["error"]["message"]
