"""The v2 memory store: append-only SQLite tables, numbered migrations applied at open, and v2 ops applied in one
transaction. A change appends a row whose hash chains to the previous row for the same key; the current state is
the latest row per key that is not a retraction."""

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from satoru.ops import (
    EntityOp,
    EventOp,
    ExpireOp,
    LinkOp,
    MergeOp,
    NoneOp,
    NoteOp,
    Op,
    OpError,
    RetractNoteOp,
    RetractOp,
    SetOp,
)

ACTORS = ("remember", "dream", "user", "import")
KEYS: dict[str, tuple[str, ...]] = {
    "entities": ("entity_id",),
    "semantic": ("entity_id", "attribute"),
    "episodic": ("event_id",),
    "links": ("src", "relation", "dst"),
    "records": ("type", "key"),
}

_CORE = """
CREATE TABLE entities (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, parent_hash TEXT,
    session INTEGER NOT NULL, at TEXT NOT NULL, actor TEXT NOT NULL, op TEXT NOT NULL,
    entity_id TEXT NOT NULL, name TEXT, type TEXT, aliases TEXT, merged_into TEXT
);
CREATE TRIGGER entities_no_update BEFORE UPDATE ON entities BEGIN SELECT RAISE(ABORT, 'entities is append-only'); END;
CREATE TRIGGER entities_no_delete BEFORE DELETE ON entities BEGIN SELECT RAISE(ABORT, 'entities is append-only'); END;
CREATE TABLE semantic (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, parent_hash TEXT,
    session INTEGER NOT NULL, at TEXT NOT NULL, actor TEXT NOT NULL, op TEXT NOT NULL,
    entity_id TEXT NOT NULL, attribute TEXT NOT NULL, value TEXT, source TEXT
);
CREATE TRIGGER semantic_no_update BEFORE UPDATE ON semantic BEGIN SELECT RAISE(ABORT, 'semantic is append-only'); END;
CREATE TRIGGER semantic_no_delete BEFORE DELETE ON semantic BEGIN SELECT RAISE(ABORT, 'semantic is append-only'); END;
CREATE TABLE episodic (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, parent_hash TEXT,
    session INTEGER NOT NULL, at TEXT NOT NULL, actor TEXT NOT NULL, op TEXT NOT NULL,
    event_id TEXT NOT NULL, entity_id TEXT, kind TEXT, text TEXT, happened_session INTEGER, expires_session INTEGER
);
CREATE TRIGGER episodic_no_update BEFORE UPDATE ON episodic BEGIN SELECT RAISE(ABORT, 'episodic is append-only'); END;
CREATE TRIGGER episodic_no_delete BEFORE DELETE ON episodic BEGIN SELECT RAISE(ABORT, 'episodic is append-only'); END;
CREATE TABLE links (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, parent_hash TEXT,
    session INTEGER NOT NULL, at TEXT NOT NULL, actor TEXT NOT NULL, op TEXT NOT NULL,
    src TEXT NOT NULL, relation TEXT NOT NULL, dst TEXT NOT NULL
);
CREATE TRIGGER links_no_update BEFORE UPDATE ON links BEGIN SELECT RAISE(ABORT, 'links is append-only'); END;
CREATE TRIGGER links_no_delete BEFORE DELETE ON links BEGIN SELECT RAISE(ABORT, 'links is append-only'); END;
CREATE TABLE records (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, parent_hash TEXT,
    session INTEGER NOT NULL, at TEXT NOT NULL, actor TEXT NOT NULL, op TEXT NOT NULL,
    type TEXT NOT NULL, key TEXT NOT NULL, data TEXT
);
CREATE TRIGGER records_no_update BEFORE UPDATE ON records BEGIN SELECT RAISE(ABORT, 'records is append-only'); END;
CREATE TRIGGER records_no_delete BEFORE DELETE ON records BEGIN SELECT RAISE(ABORT, 'records is append-only'); END;
"""

_EMBEDDINGS_CACHE = """
CREATE TABLE embeddings (
    table_name TEXT NOT NULL,
    row_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (table_name, row_id)
);
"""

MIGRATIONS: tuple[tuple[int, str, str], ...] = (
    (1, "001_core", _CORE),
    (2, "002_embeddings_cache", _EMBEDDINGS_CACHE),
)

_INSERT = {
    "entities": "INSERT INTO entities (hash, parent_hash, session, at, actor, op, entity_id, name, type, aliases, merged_into) VALUES (:hash, :parent_hash, :session, :at, :actor, :op, :entity_id, :name, :type, :aliases, :merged_into)",
    "semantic": "INSERT INTO semantic (hash, parent_hash, session, at, actor, op, entity_id, attribute, value, source) VALUES (:hash, :parent_hash, :session, :at, :actor, :op, :entity_id, :attribute, :value, :source)",
    "episodic": "INSERT INTO episodic (hash, parent_hash, session, at, actor, op, event_id, entity_id, kind, text, happened_session, expires_session) VALUES (:hash, :parent_hash, :session, :at, :actor, :op, :event_id, :entity_id, :kind, :text, :happened_session, :expires_session)",
    "links": "INSERT INTO links (hash, parent_hash, session, at, actor, op, src, relation, dst) VALUES (:hash, :parent_hash, :session, :at, :actor, :op, :src, :relation, :dst)",
    "records": "INSERT INTO records (hash, parent_hash, session, at, actor, op, type, key, data) VALUES (:hash, :parent_hash, :session, :at, :actor, :op, :type, :key, :data)",
}
_SELECT = {
    "entities": "SELECT * FROM entities ORDER BY row_id",
    "semantic": "SELECT * FROM semantic ORDER BY row_id",
    "episodic": "SELECT * FROM episodic ORDER BY row_id",
    "links": "SELECT * FROM links ORDER BY row_id",
    "records": "SELECT * FROM records ORDER BY row_id",
}


@dataclass(frozen=True)
class FactRow:
    value: str
    source: str
    session: int
    at: str


@dataclass(frozen=True)
class EntityState:
    id: str
    name: str
    type: str
    aliases: tuple[str, ...]
    merged_into: str | None = None


@dataclass(frozen=True)
class EventState:
    id: str
    entity: str | None
    kind: str
    text: str
    happened_session: int
    expires_session: int | None


@dataclass(frozen=True)
class NoteRow:
    text: str
    source: str
    session: int
    at: str


@dataclass
class State:
    """The current state, keys in the order they first appeared. ``facts`` holds each live fact's rows since its
    last retraction, oldest first; ``notes`` holds versioned prose rules/notes; ``pending_reviews`` holds unreviewed
    transcript diff packets; ``heads`` the latest hash per table and key."""

    entities: dict[str, EntityState] = field(default_factory=dict)
    facts: dict[tuple[str, str], list[FactRow]] = field(default_factory=dict)
    events: dict[str, EventState] = field(default_factory=dict)
    links: dict[tuple[str, str, str], None] = field(default_factory=dict)
    notes: dict[tuple[str | None, str], list[NoteRow]] = field(default_factory=dict)
    pending_reviews: dict[str, dict] = field(default_factory=dict)
    heads: dict[tuple, str] = field(default_factory=dict)

    def live_entities(self) -> dict[str, EntityState]:
        return {k: e for k, e in self.entities.items() if e.merged_into is None}

    def value(self, entity: str, attribute: str) -> str | None:
        rows = self.facts.get((entity, attribute))
        return rows[-1].value if rows else None

    def note_text(self, entity: str | None, slug: str) -> str | None:
        rows = self.notes.get((entity, slug))
        return rows[-1].text if rows else None

    def live_events(self, session: int) -> dict[str, EventState]:
        """Events that have not expired before ``session``."""
        return {k: e for k, e in self.events.items() if e.expires_session is None or e.expires_session >= session}

    def copy(self) -> "State":
        return State(
            dict(self.entities),
            {k: list(v) for k, v in self.facts.items()},
            dict(self.events),
            dict(self.links),
            {k: list(v) for k, v in self.notes.items()},
            dict(self.pending_reviews),
            dict(self.heads),
        )

    def absorb(self, table: str, row: dict) -> None:
        """Fold one row into the state; rows must come in ``row_id`` order."""
        self.heads[(table, *(row[k] for k in KEYS[table]))] = row["hash"]
        if table == "entities":
            self.entities[row["entity_id"]] = EntityState(
                row["entity_id"], row["name"], row["type"], tuple(json.loads(row["aliases"])), row["merged_into"]
            )
        elif table == "semantic":
            key = (row["entity_id"], row["attribute"])
            if row["op"] == "retract":
                self.facts.pop(key, None)
            else:
                self.facts.setdefault(key, []).append(FactRow(row["value"], row["source"], row["session"], row["at"]))
        elif table == "episodic":
            self.events[row["event_id"]] = EventState(
                row["event_id"],
                row["entity_id"],
                row["kind"],
                row["text"],
                row["happened_session"],
                row["expires_session"],
            )
        elif table == "links":
            self.links[(row["src"], row["relation"], row["dst"])] = None
        elif table == "records":
            rtype = row["type"]
            if rtype == "note":
                payload = json.loads(row["data"]) if row["data"] else {}
                entity, slug = payload.get("entity"), payload.get("slug")
                if slug is None:
                    prefix, _, slug = row["key"].partition(":")
                    entity = None if prefix == "global" else prefix
                nkey = (entity, slug)
                if row["op"] == "retract":
                    self.notes.pop(nkey, None)
                else:
                    self.notes.setdefault(nkey, []).append(
                        NoteRow(payload["text"], payload["source"], row["session"], row["at"])
                    )
            elif rtype == "pending_review":
                if row["op"] == "retract":
                    self.pending_reviews.pop(row["key"], None)
                else:
                    self.pending_reviews[row["key"]] = json.loads(row["data"]) if row["data"] else {}


def row_hash(table: str, row: dict) -> str:
    """SHA-256 of the row's canonical content, ``parent_hash`` included."""
    content = {"table": table, **{k: v for k, v in row.items() if k not in ("row_id", "hash")}}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class _Planner:
    """Checks ops against a working copy of the state and turns them into rows; raises ``OpError`` on the first
    op that cannot apply."""

    def __init__(self, state: State, session: int, at: str, actor: str) -> None:
        self.state = state.copy()
        self.session, self.at, self.actor = session, at, actor
        self.rows: list[tuple[str, dict]] = []

    def emit(self, table: str, op: str, **values: object) -> None:
        parent = self.state.heads.get((table, *(values[k] for k in KEYS[table])))
        row = {**values, "parent_hash": parent, "session": self.session, "at": self.at, "actor": self.actor, "op": op}
        row["hash"] = row_hash(table, row)
        self.state.absorb(table, row)
        self.rows.append((table, row))

    def entity(self, entity_id: str) -> EntityState:
        found = self.state.live_entities().get(entity_id)
        if found is None:
            raise OpError(f"unknown entity {entity_id!r}.")
        return found

    def emit_entity(self, op: str, entity: EntityState) -> None:
        self.emit(
            "entities",
            op,
            entity_id=entity.id,
            name=entity.name,
            type=entity.type,
            aliases=json.dumps(list(entity.aliases), ensure_ascii=False),
            merged_into=entity.merged_into,
        )

    def apply(self, op: Op) -> None:
        getattr(self, f"apply_{type(op).__name__.removesuffix('Op').lower()}")(op)

    def apply_entity(self, op: EntityOp) -> None:
        known = self.state.entities.get(op.id)
        if known is not None and known.merged_into is not None:
            raise OpError(f"entity {op.id!r} was merged into {known.merged_into!r}.")
        self.emit_entity("add" if known is None else "set", EntityState(op.id, op.name, op.type, op.aliases))

    def apply_set(self, op: SetOp) -> None:
        self.entity(op.entity)
        known = (op.entity, op.attribute) in self.state.facts
        self.emit(
            "semantic",
            "set" if known else "add",
            entity_id=op.entity,
            attribute=op.attribute,
            value=op.value,
            source=op.source,
        )

    def apply_retract(self, op: RetractOp) -> None:
        self.entity(op.entity)
        self.retract(op.entity, op.attribute)

    def apply_event(self, op: EventOp) -> None:
        if op.entity is not None:
            self.entity(op.entity)
        self.emit(
            "episodic",
            "add",
            event_id=f"e{len(self.state.events) + 1}",
            entity_id=op.entity,
            kind=op.kind,
            text=op.text,
            happened_session=self.session,
            # A state lasts only for the session it was seen in (decision D3).
            expires_session=self.session if op.kind == "state" else None,
        )

    def apply_link(self, op: LinkOp) -> None:
        self.entity(op.src)
        self.entity(op.dst)
        self.emit("links", "add", src=op.src, relation=op.relation, dst=op.dst)

    def apply_expire(self, op: ExpireOp) -> None:
        event = self.state.live_events(self.session + 1).get(op.event)
        if event is None:
            raise OpError(f"no live event {op.event!r}.")
        self.emit(
            "episodic",
            "expire",
            event_id=event.id,
            entity_id=event.entity,
            kind=event.kind,
            text=event.text,
            happened_session=event.happened_session,
            expires_session=self.session,
        )

    def apply_note(self, op: NoteOp) -> None:
        if op.entity is not None:
            self.entity(op.entity)
        key = f"{op.entity or 'global'}:{op.slug}"
        known = (op.entity, op.slug) in self.state.notes
        data = json.dumps(
            {"entity": op.entity, "slug": op.slug, "text": op.text, "source": op.source}, ensure_ascii=False
        )
        self.emit("records", "set" if known else "add", type="note", key=key, data=data)

    def apply_retractnote(self, op: RetractNoteOp) -> None:
        if op.entity is not None:
            self.entity(op.entity)
        if (op.entity, op.slug) not in self.state.notes:
            raise OpError(f"no note {op.slug!r} on {op.entity or 'global'!r} to retract.")
        key = f"{op.entity or 'global'}:{op.slug}"
        data = json.dumps({"entity": op.entity, "slug": op.slug}, ensure_ascii=False)
        self.emit("records", "retract", type="note", key=key, data=data)

    def apply_none(self, op: NoneOp) -> None:
        """A ``none`` op appends nothing."""

    def retract(self, entity: str, attribute: str) -> None:
        if (entity, attribute) not in self.state.facts:
            raise OpError(f"no fact {attribute!r} on {entity!r} to retract.")
        self.emit("semantic", "retract", entity_id=entity, attribute=attribute, value=None, source=None)

    def apply_merge(self, op: MergeOp) -> None:
        if op.from_ == op.into:
            raise OpError(f"merge of {op.from_!r} into itself.")
        source, target = self.entity(op.from_), self.entity(op.into)
        for entity, attribute in [key for key in self.state.facts if key[0] == source.id]:
            last = self.state.facts[(entity, attribute)][-1]
            if (target.id, attribute) not in self.state.facts:
                self.emit(
                    "semantic", "merge", entity_id=target.id, attribute=attribute, value=last.value, source=last.source
                )
            self.retract(source.id, attribute)
        self.emit_entity("merge", EntityState(source.id, source.name, source.type, source.aliases, target.id))


class MemoryDB:
    """One v2 store in a SQLite file, or in memory by default; pending migrations apply at open."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.conn = sqlite3.connect(str(path), isolation_level=None, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self._migrate()

    def close(self) -> None:
        self.conn.close()

    def _migrate(self) -> None:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, name TEXT)")
            done = {r[0] for r in self.conn.execute("SELECT version FROM schema_version")}
            for version, name, sql in MIGRATIONS:
                if version in done:
                    continue
                for statement in _split_sql(sql):
                    self.conn.execute(statement)
                self.conn.execute("INSERT INTO schema_version VALUES (?, ?)", (version, name))
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

    def versions(self) -> list[int]:
        return [r[0] for r in self.conn.execute("SELECT version FROM schema_version ORDER BY version")]

    def rows(self, table: str) -> list[dict]:
        return [dict(row) for row in self.conn.execute(_SELECT[table])]

    def state(self) -> State:
        state = State()
        for table in KEYS:
            for row in self.rows(table):
                state.absorb(table, row)
        return state

    def apply(self, ops: tuple[Op, ...], *, session: int, at: str, actor: str = "remember") -> State:
        """Apply ``ops`` in one transaction and return the state after; raises ``OpError`` and writes nothing when
        any op cannot apply."""
        if actor not in ACTORS:
            raise ValueError(f"actor {actor!r} is not one of {list(ACTORS)}.")
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            planner = _Planner(self.state(), session, at, actor)
            for number, op in enumerate(ops, 1):
                try:
                    planner.apply(op)
                except OpError as err:
                    raise OpError(f"op {number}: {err}") from err
            for table, row in planner.rows:
                self.conn.execute(_INSERT[table], row)
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        return planner.state

    def append_record(
        self, *, rtype: str, key: str, op: str, data: dict | None, session: int, at: str, actor: str = "dream"
    ) -> State:
        """Append one hash-chained row to ``records`` (used for pending_review queue)."""
        if actor not in ACTORS:
            raise ValueError(f"actor {actor!r} is not one of {list(ACTORS)}.")
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            planner = _Planner(self.state(), session, at, actor)
            payload = json.dumps(data, ensure_ascii=False) if data is not None else None
            planner.emit("records", op, type=rtype, key=key, data=payload)
            for table, row in planner.rows:
                self.conn.execute(_INSERT[table], row)
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        return planner.state

    def get_embeddings(self, model: str) -> dict[tuple[str, int], bytes]:
        rows = self.conn.execute(
            "SELECT table_name, row_id, vector FROM embeddings WHERE model = ?", (model,)
        ).fetchall()
        return {(r["table_name"], r["row_id"]): bytes(r["vector"]) for r in rows}

    def put_embeddings(self, model: str, items: list[tuple[str, int, bytes]]) -> None:
        if not items:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.executemany(
                "INSERT OR REPLACE INTO embeddings (table_name, row_id, model, vector) VALUES (?, ?, ?, ?)",
                [(table, row_id, model, vec) for table, row_id, vec in items],
            )
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise


def _split_sql(sql: str) -> list[str]:
    statements, current = [], []
    for line in sql.strip().splitlines():
        current.append(line)
        if line.rstrip().endswith(";") and sqlite3.complete_statement("\n".join(current)):
            statements.append("\n".join(current))
            current = []
    return statements
