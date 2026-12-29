import sqlite3

import pytest

from satoru.db import MemoryDB
from satoru.ops import OpError, parse_ops

FIRST = parse_ops(
    "\n".join(
        [
            '{"op": "entity", "id": "billing", "name": "billing", "type": "service", "aliases": ["the billing API"]}',
            '{"op": "set", "entity": "billing", "attribute": "port", "value": "8080", "source": "user"}',
            '{"op": "event", "text": "debugging the VPN", "kind": "state", "entity": "billing"}',
        ]
    )
)
SECOND = parse_ops('{"op": "set", "entity": "billing", "attribute": "port", "value": "9090", "source": "user"}')


def _replay(path=":memory:"):
    db = MemoryDB(path)
    db.apply(FIRST, session=1, at="2026-03-01")
    db.apply(SECOND, session=2, at="2026-03-02")
    return db


def test_replay_is_deterministic_and_hashes_chain():
    a, b = _replay(), _replay()
    assert [r["hash"] for r in a.rows("semantic")] == [r["hash"] for r in b.rows("semantic")]
    first, second = a.rows("semantic")
    assert first["parent_hash"] is None and second["parent_hash"] == first["hash"]
    assert second["op"] == "set" and first["op"] == "add"


def test_current_state_is_latest_row_and_history_is_kept():
    state = _replay().state()
    assert state.value("billing", "port") == "9090"
    assert [r.value for r in state.facts[("billing", "port")]] == ["8080", "9090"]
    assert state.events["e1"].expires_session == 1
    assert state.live_events(2) == {}


def test_retract_removes_the_fact_and_appends_a_row():
    db = _replay()
    db.apply(parse_ops('{"op": "retract", "entity": "billing", "attribute": "port"}'), session=3, at="d")
    assert db.state().value("billing", "port") is None
    assert len(db.rows("semantic")) == 3


@pytest.mark.parametrize(
    "line",
    [
        '{"op": "set", "entity": "nobody", "attribute": "a", "value": "v", "source": "user"}',
        '{"op": "retract", "entity": "billing", "attribute": "missing"}',
        '{"op": "link", "src": "billing", "relation": "uses", "dst": "nobody"}',
        '{"op": "expire", "event": "e9"}',
    ],
)
def test_a_failed_answer_writes_no_row(line):
    db = _replay()
    before = {t: db.rows(t) for t in ("entities", "semantic", "episodic", "links")}
    ops = parse_ops(
        '{"op": "set", "entity": "billing", "attribute": "owner", "value": "dana", "source": "user"}\n' + line
    )
    with pytest.raises(OpError):
        db.apply(ops, session=3, at="d")
    assert {t: db.rows(t) for t in before} == before


def test_tables_are_append_only():
    db = _replay()
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("UPDATE semantic SET value = 'x'")
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("DELETE FROM entities")


def test_merge_moves_facts_and_retires_the_entity():
    db = _replay()
    db.apply(
        parse_ops(
            '{"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": []}\n'
            '{"op": "merge", "from": "billing", "into": "billing-api"}'
        ),
        session=3,
        at="d",
    )
    state = db.state()
    assert state.value("billing-api", "port") == "9090"
    assert state.value("billing", "port") is None
    assert "billing" not in state.live_entities()


def test_two_writers_on_one_file_do_not_interleave(tmp_path):
    path = tmp_path / "m.db"
    a, b = MemoryDB(path), MemoryDB(path)
    a.apply(FIRST, session=1, at="d1")
    b.apply(SECOND, session=2, at="d2")
    rows = a.rows("semantic")
    assert rows[1]["parent_hash"] == rows[0]["hash"]
    assert a.state().value("billing", "port") == "9090"


def test_migrations_apply_to_an_older_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, name TEXT)")
    conn.commit()
    conn.close()
    db = MemoryDB(path)
    assert db.versions() == [1, 2]
    db.apply(FIRST, session=1, at="d")
    assert MemoryDB(path).versions() == [1, 2]
