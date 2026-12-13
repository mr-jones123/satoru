"""The memory service: ``remember`` asks the writer for ops on one session and applies them, ``recall`` reads the
row log, ``history`` shows one entity's rows with their hash chain, ``notes`` renders the store as markdown."""

import fcntl
import math
import os
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from satoru.chat import ChatClient, ServiceError
from satoru.db import MemoryDB
from satoru.gate import gate_ops
from satoru.ops import OpError, parse_ops
from satoru.prompts import writer_messages
from satoru.render import ROWS_HEADER, TABLES, ordered_rows, render_rows, render_store, row_entities, row_line

WRITER_MAX_TOKENS = 2048
RECALL_CHARS = 24000
_WORD = re.compile(r"[a-z0-9]+")


class ToolError(RuntimeError):
    """A tool call that changed nothing; the message says why."""


def default_home() -> Path:
    return Path(os.environ.get("SATORU_HOME") or Path.home() / ".satoru")


def _plural(n: int, word: str) -> str:
    if n == 1:
        return f"{n} {word}"
    return f"{n} {word[:-1]}ies" if word.endswith("y") else f"{n} {word}s"


class Memory:
    """One store at ``home/memory.db``; ``writer`` is needed only by ``remember``."""

    def __init__(self, home: Path, writer: ChatClient | None = None) -> None:
        self.home = home
        self.writer = writer
        home.mkdir(parents=True, exist_ok=True)
        self.path = home / "memory.db"

    @contextmanager
    def _locked(self) -> Iterator[MemoryDB]:
        with (self.home / "memory.db.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            db = MemoryDB(self.path)
            try:
                yield db
            finally:
                db.close()

    def _open(self) -> MemoryDB:
        return MemoryDB(self.path)

    def rows(self) -> list[tuple[str, dict]]:
        db = self._open()
        try:
            return ordered_rows(db)
        finally:
            db.close()

    def remember(self, text: str, today: str | None = None) -> str:
        """Store one session's ``text``; returns what changed. Raises ``ToolError`` and writes nothing when the
        writer fails or any op does not parse or apply."""
        if self.writer is None:
            raise ToolError("no writer model is configured.")
        if not text.strip():
            raise ToolError("nothing to remember: the session is empty.")
        today = today or date.today().isoformat()
        with self._locked() as db:
            session = last_session(db) + 1
            messages = writer_messages(db.state(), session, today, text)
            try:
                reply = self.writer.complete(messages, max_tokens=WRITER_MAX_TOKENS, temperature=0.0)[0]
            except ServiceError as err:
                raise ToolError(f"nothing changed: writer service: {err}") from None
            try:
                ops, dropped = gate_ops(parse_ops(reply.text))
                db.apply(ops, session=session, at=today)
            except OpError as err:
                raise ToolError(f"nothing changed: {err}") from None
            return f"session {session}: {summarize(db, session, dropped)}"

    def recall(self, query: str, k: int | None = None, budget_chars: int = RECALL_CHARS) -> str:
        """The row log, oldest first. Past ``budget_chars`` only the rows of the entities that best match ``query``
        stay (at most ``k`` entities when given), still in order, with a line saying how many rows were left out."""
        rows = self.rows()
        text = render_rows(rows)
        if len(text) <= budget_chars and k is None:
            return text
        kept = select_rows(rows, query, k, budget_chars - len(ROWS_HEADER) - 80)
        left = len(rows) - len(kept)
        return render_rows(kept) + (f"\n({_plural(left, 'row')} left out; ask about them by name.)" if left else "")

    def history(self, entity: str) -> str:
        """Every row about ``entity``, oldest first, each with its hash and its parent's hash."""
        rows = [(t, r) for t, r in self.rows() if entity in row_entities(t, r)]
        if not rows:
            return f"no rows about {entity!r}."
        return "\n".join(f"{r['hash'][:12]} <- {(r['parent_hash'] or '-' * 12)[:12]} {row_line(t, r)}" for t, r in rows)

    def notes(self) -> str:
        """The store rendered as markdown: ``MEMORY.md`` then one note per entity."""
        db = self._open()
        try:
            store = render_store(db.state())
        finally:
            db.close()
        return "\n\n".join(f"<!-- {path} -->\n{text.rstrip()}" for path, text in store.items())


def last_session(db: MemoryDB) -> int:
    return max((row["session"] for table in TABLES for row in db.rows(table)), default=0)


_LABELS = (
    ("entities", "add", "new entity"),
    ("semantic", "add", "new fact"),
    ("semantic", "set", "changed fact"),
    ("semantic", "retract", "retracted fact"),
    ("episodic", "add", "event"),
    ("links", "add", "link"),
)


def summarize(db: MemoryDB, session: int, dropped: int) -> str:
    """What ``session`` appended, counted by kind, and how many ops the secret gate dropped."""
    counts = Counter((t, r["op"]) for t, r in ordered_rows(db) if r["session"] == session)
    labelled = [(counts.pop((t, op), 0), label) for t, op, label in _LABELS]
    labelled.append((sum(counts.values()), "other row"))
    parts = [_plural(n, label) for n, label in labelled if n]
    text = f"stored {', '.join(parts)}" if parts else "nothing new to keep"
    return text + (f"; {_plural(dropped, 'op')} dropped by the secret gate" if dropped else "")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def select_rows(rows: list[tuple[str, dict]], query: str, k: int | None, budget: int) -> list[tuple[str, dict]]:
    """The rows of the best-matching entities by BM25 over each entity's rows, as many entities as fit in
    ``budget`` characters, in their original order."""
    docs: dict[str, list[str]] = {}
    for table, row in rows:
        for entity in row_entities(table, row) or ("",):
            docs.setdefault(entity, []).extend(_tokens(row_line(table, row)))
    terms = set(_tokens(query))
    n = len(docs)
    avg = sum(len(d) for d in docs.values()) / max(n, 1)
    df = Counter(t for d in docs.values() for t in set(d) & terms)

    def score(entity: str) -> float:
        tf = Counter(docs[entity])
        return sum(
            math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            * tf[t]
            * 2.2
            / (tf[t] + 1.2 * (0.25 + 0.75 * len(docs[entity]) / max(avg, 1)))
            for t in terms
            if tf[t]
        )

    ranked = sorted((e for e in docs if score(e) > 0), key=score, reverse=True)
    chosen: set[str] = set()
    used = 0
    sizes = Counter()
    for table, row in rows:
        for entity in row_entities(table, row) or ("",):
            sizes[entity] += len(row_line(table, row)) + 1
    for entity in ranked[:k] if k else ranked:
        if used + sizes[entity] > budget:
            continue
        chosen.add(entity)
        used += sizes[entity]
    return [(t, r) for t, r in rows if chosen & set(row_entities(t, r) or ("",))]
