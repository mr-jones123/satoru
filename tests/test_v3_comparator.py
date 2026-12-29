import json
import urllib.request

import pytest

from satoru.comparator import ComparisonScore, normalize
from satoru.db import MemoryDB
from satoru.mcp import McpHandler
from satoru.memory import Memory, ToolError
from satoru.ops import parse_ops_input
from satoru.server import SatoruServer


class StubComparator:
    """Deterministic comparator for unit tests: simple keyword vectors + rule-based NLI scores."""

    model_id = "stub-qwen3-0.6b"

    def __init__(self, *, score_fn=None, embed_fn=None):
        self.score_fn = score_fn
        self.embed_fn = embed_fn
        self.compare_calls = []

    def embed(self, texts, *, instruction=""):
        if self.embed_fn:
            return [normalize(self.embed_fn(t)) for t in texts]
        vocab = ("billing", "port", "carts", "postgres", "uv", "pip", "payments")
        out = []
        for t in texts:
            low = t.casefold()
            vec = [1.0 if w in low else 0.0 for w in vocab]
            if not any(vec):
                vec = [0.1] * len(vocab)
            out.append(normalize(vec))
        return out

    def compare(self, pairs):
        self.compare_calls.append(pairs)
        if self.score_fn:
            return [self.score_fn(stored, claim) for stored, claim in pairs]
        scores = []
        for stored, claim in pairs:
            if "8080" in stored and "8080" in claim:
                scores.append(ComparisonScore(same=0.95, changed=0.03, other=0.02))
            elif "8080" in stored and "9090" in claim:
                scores.append(ComparisonScore(same=0.04, changed=0.91, other=0.05))
            elif "borderline" in claim:
                scores.append(ComparisonScore(same=0.45, changed=0.35, other=0.20))
            else:
                scores.append(ComparisonScore(same=0.05, changed=0.05, other=0.90))
        return scores


def test_note_ops_and_markdown_rendering(tmp_path):
    memory = Memory(tmp_path)
    reply = memory.commit(
        [
            {"op": "entity", "id": "garnet-vesper", "name": "garnet-vesper", "type": "project", "aliases": []},
            {"op": "note", "entity": "garnet-vesper", "slug": "pkg-rule", "text": "Always use uv instead of pip.", "source": "user"},
            {"op": "note", "slug": "style-pref", "text": "Keep diffs minimal.", "source": "user"},
        ],
        today="2026-07-05",
    )
    assert "1 new entity" in reply and "2 new notes" in reply
    notes_md = memory.notes()
    assert "# Global Rules & Notes" in notes_md
    assert "[style-pref] Keep diffs minimal." in notes_md
    assert "[pkg-rule] Always use uv instead of pip." in notes_md
    assert "note garnet-vesper [pkg-rule]" in memory.history("garnet-vesper")

    memory.commit([{"op": "retract_note", "entity": "garnet-vesper", "slug": "pkg-rule"}], today="2026-07-06")
    assert "Always use uv" not in memory.notes()


def test_check_memory_classifies_conflict_uncertain_novel_same_and_secrets(tmp_path):
    comp = StubComparator()
    memory = Memory(tmp_path, comparator=comp)
    memory.commit(
        [
            {"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": ["the billing API"]},
            {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "8080", "source": "user"},
        ],
        today="2026-07-05",
    )

    packet = memory.check_memory(
        [
            {"claim": "billing-api now runs on port 9090", "evidence": "[user]: moved to 9090"},
            "billing-api still runs on 8080",
            "billing-api borderline port check",
            "always use uv instead of pip",
            "my api key is sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz",
        ]
    )

    assert "1 conflict" in packet
    assert "1 uncertain" in packet
    assert "1 novel" in packet
    assert "1 already known omitted" in packet
    assert "1 blocked by secret gate" in packet
    assert "billing-api . service port = 8080" in packet
    assert "[user]: moved to 9090" in packet
    assert "sk-proj-" not in packet
    assert "Borderline match" in packet


def test_duplicate_entity_maintenance_hint(tmp_path):
    comp = StubComparator(
        embed_fn=lambda t: [1.0, 0.0] if ("billing" in t.casefold()) else [0.0, 1.0],
    )
    memory = Memory(tmp_path, comparator=comp)
    memory.commit(
        [
            {"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": []},
            {"op": "entity", "id": "billing-svc", "name": "billing-svc", "type": "service", "aliases": []},
        ],
        today="2026-07-05",
    )
    packet = memory.check_memory(["billing-api has a new alert channel"])
    assert "## Maintenance hints" in packet
    assert "`billing-api` and `billing-svc` look similar" in packet


def test_scan_transcript_queues_pending_review_and_commit_resolves_it(tmp_path):
    comp = StubComparator()
    memory = Memory(tmp_path, comparator=comp)
    memory.commit(
        [
            {"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": []},
            {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "8080", "source": "user"},
        ],
        today="2026-07-05",
    )

    status = memory.scan_transcript("user: billing-api was moved to port 9090 today.", today="2026-07-06")
    assert status.startswith("queued pending review session:2")
    # Main semantic table must NOT have been mutated yet!
    db = MemoryDB(tmp_path / "memory.db")
    assert db.state().value("billing-api", "service port") == "8080"
    db.close()

    # Next session's recall surfaces the pending review
    recalled = memory.recall("billing")
    assert "Pending review from previous session" in recalled
    assert "Review key: `session:2`" in recalled

    # Session model commits the verified update and resolves the pending review
    done = memory.commit(
        [{"op": "set", "entity": "billing-api", "attribute": "service port", "value": "9090", "source": "user"}],
        resolve_pending=["session:2"],
        today="2026-07-06",
    )
    assert "resolved 1 pending review" in done
    assert "Pending review" not in memory.recall("billing")


def test_hybrid_recall_finds_entity_semantically_without_keyword_overlap(tmp_path):
    # "checkout" has zero lexical overlap with "payments-svc", but shares the same semantic vector
    comp = StubComparator(
        embed_fn=lambda t: [1.0, 0.0] if any(w in t.casefold() for w in ("payments", "checkout")) else [0.0, 1.0],
    )
    memory = Memory(tmp_path, comparator=comp)
    ops = []
    for i in range(15):
        ops.append({"op": "entity", "id": f"svc-{i}", "name": f"svc-{i}", "type": "service", "aliases": []})
        ops.append({"op": "set", "entity": f"svc-{i}", "attribute": "owner", "value": f"team-{i}", "source": "user"})
    ops.append({"op": "entity", "id": "payments-svc", "name": "payments-svc", "type": "service", "aliases": []})
    ops.append({"op": "set", "entity": "payments-svc", "attribute": "provider", "value": "stripe", "source": "user"})
    memory.commit(ops, today="2026-07-05")

    cut = memory.recall("checkout", k=1, budget_chars=500)
    assert "payments-svc" in cut
    assert "provider = stripe" in cut


def test_mcp_check_memory_and_commit_without_upstream_writer(tmp_path):
    comp = StubComparator()
    memory = Memory(tmp_path, comparator=comp)
    server = SatoruServer(("127.0.0.1", 0), McpHandler(memory))
    server.serve_in_thread()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:
            assert json.loads(resp.read()) == {"ok": True, "comparator": "stub-qwen3-0.6b"}

        def call(name, arguments):
            body = json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
            ).encode()
            req = urllib.request.Request(f"{url}/mcp", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read())["result"]

        committed = call(
            "commit",
            {
                "ops": [
                    {"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": []},
                    {"op": "set", "entity": "billing-api", "attribute": "service port", "value": "8080", "source": "user"},
                ]
            },
        )
        assert committed["isError"] is False
        checked = call("check_memory", {"claims": ["billing-api now runs on port 9090"]})
        assert checked["isError"] is False
        assert "CONFLICT" in checked["content"][0]["text"]
    finally:
        server.shutdown()
        server.server_close()


def test_parse_ops_input_rejects_bad_input(tmp_path):
    with pytest.raises(Exception):
        parse_ops_input([])
    with pytest.raises(ToolError):
        Memory(tmp_path).check_memory([])
