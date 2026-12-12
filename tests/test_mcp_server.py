import io
import json
import threading

from satoru.chat import Reply, ServiceError
from satoru.mcp_server import MemoryServer, locked, serve


class FakeWriter:
    def __init__(self, text="", error=None):
        self.text, self.error = text, error
        self.calls = []

    def complete(self, messages, *, max_tokens, temperature, n=1, seed=None):
        self.calls.append(messages)
        if self.error:
            raise ServiceError(self.error)
        return [Reply(self.text, "stop", 10, 10, "fake")]


def _ops(*ops):
    return "\n".join(json.dumps(op) for op in ops)


def _rpc(server, method, params=None, msg_id=1):
    return server.handle({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}})


def _call(server, name, **arguments):
    return _rpc(server, "tools/call", {"name": name, "arguments": arguments})["result"]


def test_initialize_and_tools_list(tmp_path):
    server = MemoryServer(tmp_path, None)
    assert _rpc(server, "initialize")["result"]["serverInfo"]["name"] == "satoru"
    assert {tool["name"] for tool in _rpc(server, "tools/list")["result"]["tools"]} == {
        "recall",
        "remember",
        "dream",
        "index",
    }
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert _rpc(server, "nope")["error"]["code"] == -32601


def test_remember_applies_the_writers_ops_and_recall_finds_them(tmp_path):
    ops = _ops(
        {"op": "write", "path": "notes/api.md", "content": "# api\n- port: 8443 (session 1)\n"},
        {"op": "write", "path": "MEMORY.md", "content": "# Memory\n\n- [api](notes/api.md): port.\n"},
    )
    server = MemoryServer(tmp_path, FakeWriter(ops))
    result = _call(server, "remember", text="user: Move the API to port 8443.")
    assert result == {"content": [{"type": "text", "text": "added MEMORY.md\nadded notes/api.md"}], "isError": False}
    assert (tmp_path / "notes" / "api.md").read_text() == "# api\n- port: 8443 (session 1)\n"
    assert "8443" in _call(server, "recall", query="api port")["content"][0]["text"]
    assert "notes/api.md" in _call(server, "index")["content"][0]["text"]


def test_a_failed_writer_changes_nothing(tmp_path):
    (tmp_path / "MEMORY.md").write_text("# Memory\n")
    for writer in (FakeWriter("not an op"), FakeWriter(error="connection refused")):
        result = _call(MemoryServer(tmp_path, writer), "remember", text="user: hi")
        assert result["isError"] and result["content"][0]["text"].startswith("nothing changed:")
        assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == ["MEMORY.md"]
        assert (tmp_path / "MEMORY.md").read_text() == "# Memory\n"


def test_remember_without_a_writer_is_a_tool_error(tmp_path):
    result = _call(MemoryServer(tmp_path, None), "remember", text="x")
    assert result["isError"] and "no writer model" in result["content"][0]["text"]


def test_bad_arguments_are_rpc_errors(tmp_path):
    server = MemoryServer(tmp_path, None)
    assert _rpc(server, "tools/call", {"name": "recall", "arguments": {"wrong": 1}})["error"]["code"] == -32602
    assert _rpc(server, "tools/call", {"name": "missing"})["error"]["code"] == -32602


def test_lock_serializes_writers(tmp_path):
    a_holds, release_a, b_holds = threading.Event(), threading.Event(), threading.Event()

    def first():
        with locked(tmp_path):
            a_holds.set()
            release_a.wait(5)

    def second():
        with locked(tmp_path):
            b_holds.set()

    a = threading.Thread(target=first)
    a.start()
    assert a_holds.wait(5)
    b = threading.Thread(target=second)
    b.start()
    assert not b_holds.wait(0.3), "a second writer took the lock while the first held it"
    release_a.set()
    a.join(5)
    assert b_holds.wait(5)
    b.join(5)


def test_serve_answers_one_line_per_request(tmp_path):
    stdin = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        + "\n\nnot json\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
    )
    stdout = io.StringIO()
    serve(MemoryServer(tmp_path, None), stdin, stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert replies[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert replies[1]["error"]["code"] == -32700
    assert len(replies) == 2
