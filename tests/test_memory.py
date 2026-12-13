import pytest
from conftest import SESSION_1, SESSION_2

from satoru.chat import Reply, ServiceError
from satoru.memory import Memory, ToolError, select_rows


class StubWriter:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []

    def complete(self, messages, *, max_tokens, temperature):
        self.calls.append(messages)
        text = self.texts.pop(0)
        if isinstance(text, Exception):
            raise text
        return [Reply(text, "stop", 0, 0, "stub")]


def test_remember_applies_ops_and_numbers_sessions(tmp_path):
    writer = StubWriter(SESSION_1, SESSION_2)
    memory = Memory(tmp_path, writer)
    first = memory.remember("user: billing listens on 8080", today="2026-03-01")
    assert first == "session 1: stored 2 new entities, 1 new fact, 1 event, 1 link"
    assert memory.remember("user: now 9090", today="2026-03-02") == "session 2: stored 1 changed fact"
    assert "Session 2 (2026-03-02)" in writer.calls[1][1]["content"]
    assert "service port = 8080" in writer.calls[1][1]["content"]
    assert (tmp_path / "memory.db").is_file()


def test_a_bad_op_writes_nothing_and_names_the_op(tmp_path):
    bad = SESSION_1 + '\n{"op": "set", "entity": "nobody", "attribute": "a", "value": "v", "source": "user"}'
    memory = Memory(tmp_path, StubWriter(bad, "not json"))
    with pytest.raises(ToolError, match="op 6: unknown entity 'nobody'"):
        memory.remember("x")
    with pytest.raises(ToolError, match="line 1: not JSON"):
        memory.remember("x")
    assert memory.rows() == []


def test_a_writer_failure_writes_nothing(tmp_path):
    memory = Memory(tmp_path, StubWriter(ServiceError("down")))
    with pytest.raises(ToolError, match="writer service: down"):
        memory.remember("x")


def test_the_gate_count_shows_in_the_reply(tmp_path):
    leak = SESSION_2.replace("9090", "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz")
    memory = Memory(tmp_path, StubWriter(SESSION_1 + "\n" + leak))
    reply = memory.remember("x")
    assert reply.endswith("; 1 op dropped by the secret gate")
    assert "hf_" not in memory.recall("anything")


def test_recall_is_the_chronological_row_log(tmp_path):
    memory = Memory(tmp_path, StubWriter(SESSION_1, SESSION_2))
    memory.remember("a", today="2026-03-01")
    memory.remember("b", today="2026-03-02")
    text = memory.recall("port")
    assert text.index("= 8080") < text.index("= 9090")
    assert "left out" not in text


def _many(n):
    lines = []
    for i in range(n):
        lines.append(f'{{"op": "entity", "id": "svc-{i}", "name": "svc-{i}", "type": "service", "aliases": []}}')
        lines.append(
            f'{{"op": "set", "entity": "svc-{i}", "attribute": "owner", "value": "team {i}", "source": "user"}}'
        )
    lines.append('{"op": "entity", "id": "ledger", "name": "ledger", "type": "service", "aliases": []}')
    lines.append(
        '{"op": "set", "entity": "ledger", "attribute": "database engine", "value": "postgres", "source": "user"}'
    )
    return "\n".join(lines)


def test_recall_over_budget_keeps_matching_entities_in_order(tmp_path):
    memory = Memory(
        tmp_path,
        StubWriter(_many(30), SESSION_2.replace("billing-api", "ledger").replace("service port", "database engine")),
    )
    memory.remember("a", today="2026-03-01")
    memory.remember("b", today="2026-03-02")
    full = memory.recall("ledger database engine", budget_chars=10**6)
    cut = memory.recall("ledger database engine", budget_chars=600)
    assert len(cut) < len(full)
    assert "svc-3" not in cut
    assert cut.index("= postgres") < cut.index("= 9090")
    assert "rows left out" in cut


def test_select_rows_ranks_by_the_query(tmp_path):
    memory = Memory(tmp_path, StubWriter(_many(3)))
    memory.remember("a")
    kept = select_rows(memory.rows(), "who owns svc-1", k=1, budget=10**6)
    assert {r.get("entity_id") for _, r in kept} == {"svc-1"}


def test_history_shows_hashes_and_parents(tmp_path):
    memory = Memory(tmp_path, StubWriter(SESSION_1, SESSION_2))
    memory.remember("a")
    memory.remember("b")
    rows = [r for _, r in memory.rows() if r.get("attribute") == "service port"]
    text = memory.history("billing-api")
    assert f"{rows[1]['hash'][:12]} <- {rows[0]['hash'][:12]} " in text
    assert f"{rows[0]['hash'][:12]} <- {'-' * 12} " in text
    assert "link billing-api -reads from-> carts-db" in text
    assert memory.history("nobody") == "no rows about 'nobody'."


def test_notes_render_markdown(tmp_path):
    memory = Memory(tmp_path, StubWriter(SESSION_1))
    memory.remember("a")
    assert "# billing-api\n- service port: 8080" in memory.notes()
