from conftest import SESSION_1, SESSION_2, ops

from satoru.db import MemoryDB
from satoru.render import INDEX_PATH, ROWS_HEADER, ordered_rows, render_listing, render_rows, render_store


def _db():
    db = MemoryDB()
    db.apply(ops(SESSION_1), session=1, at="2026-03-01")
    db.apply(ops(SESSION_2), session=2, at="2026-03-02")
    return db


def test_notes_show_the_current_value_with_its_history():
    store = render_store(_db().state())
    assert store["notes/billing-api.md"] == (
        "# billing-api\n- service port: 9090 (session 2, 2026-03-02) (previously 8080 until 2026-03-02)\n"
    )
    assert "[billing-api](notes/billing-api.md): also called the billing API. Holds: service port" in store[INDEX_PATH]
    assert "notes/carts-db.md" not in store
    assert "wip/retry" not in "".join(store.values())


def test_listing_shows_entities_and_current_facts():
    assert render_listing(_db().state()) == (
        "billing-api (service; also called the billing API)\n  service port = 9090\ncarts-db (service)"
    )
    assert render_listing(MemoryDB().state()) == "(empty)"


def test_row_log_is_chronological_with_every_row():
    text = render_rows(ordered_rows(_db()))
    lines = text.removeprefix(ROWS_HEADER + "\n").splitlines()
    assert lines[0] == "[session 1, 2026-03-01] add entity billing-api (service; also the billing API)"
    assert "[session 1, 2026-03-01] add link billing-api -reads from-> carts-db" in lines
    assert "add state about billing-api: current branch: wip/retry (true only until session 1)" in text
    assert lines[-1] == "[session 2, 2026-03-02] set fact billing-api . service port = 9090"
    assert render_rows([]).endswith("(empty)")
