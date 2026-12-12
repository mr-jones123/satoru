"""A memory store as ``dict[str, str]`` (path -> markdown): the clean store a world implies, writer edit operations
parsed and applied to it, and the BM25 search and reader context built over it."""

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from satoru.model import INDEX_PATH, EditOp, Fact, FactKind, OpKind, World
from satoru.records import OP_FIELDS

INDEX_MAX_LINES = 40
INDEX_MAX_CHARS = 2000
# Enough for a question that names its attribute in other words to still reach the entity's bullet in a note of
# about ten facts.
READER_PASSAGES = 12
BM25_K1 = 1.2
BM25_B = 0.75
STORED_KINDS = (FactKind.DURABLE, FactKind.CHANGING)

_FENCE = re.compile(r"\A```[a-zA-Z]*\n(.*?)\n?```\Z", re.DOTALL)
_WORD = re.compile(r"[a-z0-9]+")
_RUN = re.compile(r"[a-z0-9_./-]+")
_SEPARATORS = "-_./"
_BULLET = re.compile(r"\s*(?:[-*+]|\d+[.)])\s")
_LINK = re.compile(r"\]\(([^)\s]+)\)")


class OpError(ValueError):
    """A writer completion that does not parse as edit operations, or an operation that cannot apply."""


@dataclass(frozen=True)
class Passage:
    path: str
    line: int
    text: str
    score: float


def build_slug(name: str) -> str:
    """``name`` as a lowercase, hyphen-joined file stem."""
    return "-".join(_WORD.findall(name.casefold())) or "note"


def build_index_summary(aliases: tuple[str, ...], phrases: list[str]) -> str:
    """What an index line says after its link: the note's other names, then what it holds."""
    names = f"also called {', '.join(aliases)}. " if aliases else ""
    return f"{names}Holds: {', '.join(phrases)}"


def _fact_bullet(fact: Fact, through_session: int, dates: dict[int, str]) -> str:
    known = [s for s in fact.statements if s.session <= through_session]
    current = known[-1].value
    since = known[-1]
    for statement in reversed(known):
        if statement.value != current:
            break
        since = statement
    previously = {
        prev.value: dates[nxt.session]
        for prev, nxt in pairwise(known)
        if prev.value != nxt.value and prev.value != current
    }
    history = "".join(f" (previously {old} until {date})" for old, date in previously.items())
    return f"- {fact.phrase}: {current} (session {since.session}, {dates[since.session]}){history}"


def build_store(world: World, through_session: int) -> dict[str, str]:
    """The clean store after sessions ``1..through_session``: one note per entity with a known durable or changing
    fact, each fact's current value and its history, and the index; session 0 gives the index header alone."""
    dates = {session.index: session.date for session in world.sessions}
    index_lines = ["# Memory"]
    store: dict[str, str] = {}
    for entity in world.entities:
        facts = [
            f
            for f in world.facts
            if f.entity_id == entity.id and f.kind in STORED_KINDS and f.value_after(through_session) is not None
        ]
        if not facts:
            continue
        path = f"notes/{build_slug(entity.name)}.md"
        if path in store:
            path = f"notes/{build_slug(entity.name)}-{build_slug(entity.id)}.md"
        bullets = [_fact_bullet(f, through_session, dates) for f in facts]
        store[path] = "\n".join([f"# {entity.name}", *bullets]) + "\n"
        index_lines.append(
            f"- [{entity.name}]({path}): {build_index_summary(entity.aliases, [f.phrase for f in facts])}"
        )
    return {INDEX_PATH: "\n".join(index_lines) + "\n", **store}


def _parse_op(line: str, number: int) -> EditOp:
    try:
        data = json.loads(line)
    except json.JSONDecodeError as err:
        raise OpError(f"line {number} is not JSON: {err.msg}.") from err
    if not isinstance(data, dict):
        raise OpError(f"line {number} is not a JSON object.")
    try:
        kind = OpKind(str(data.get("op")))
    except ValueError as err:
        raise OpError(f"line {number} has no known op: {data.get('op')!r}.") from err
    fields = OP_FIELDS[kind]
    # A field the op does not take changes nothing, so it is dropped; a missing one leaves the op undefined.
    missing = set(fields) - set(data)
    if missing:
        raise OpError(f"line {number} ({kind.value}) is missing {sorted(missing)}.")
    if not all(isinstance(data[name], str) for name in fields):
        raise OpError(f"line {number} ({kind.value}) has a field that is not a string.")
    return EditOp(kind, **{name: data[name] for name in fields})


def parse_ops(text: str) -> tuple[EditOp, ...]:
    """The edit operations in a writer completion: one JSON object per non-blank line, the whole output optionally
    inside one fenced code block. Raises ``OpError`` on any other line or on an output with no operation."""
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1)
    ops = tuple(_parse_op(line, n) for n, line in enumerate(stripped.splitlines(), 1) if line.strip())
    if not ops:
        raise OpError("the completion holds no edit operation.")
    return ops


def validate_path(path: str) -> None:
    """Raise ``OpError`` unless ``path`` is a relative ``.md`` path with no empty, ``.`` or ``..`` segment."""
    segments = path.split("/")
    if (
        not path.endswith(".md")
        or path.startswith("/")
        or "\\" in path
        or any(segment in ("", ".", "..") for segment in segments)
    ):
        raise OpError(f"bad path {path!r}: paths are relative, end in .md and have no '..'.")


def _apply_write(store: dict[str, str], op: EditOp) -> None:
    store[op.path] = op.content


def _apply_append(store: dict[str, str], op: EditOp) -> None:
    existing = store.get(op.path, "")
    joint = "\n" if existing and not existing.endswith("\n") else ""
    store[op.path] = existing + joint + op.content


def _apply_replace(store: dict[str, str], op: EditOp) -> None:
    count = store[op.path].count(op.old) if op.old else 0
    if count != 1:
        raise OpError(f"replace in {op.path!r} needs old to occur exactly once; it occurs {count} times.")
    store[op.path] = store[op.path].replace(op.old, op.new)


def _apply_delete(store: dict[str, str], op: EditOp) -> None:
    del store[op.path]


def _apply_move(store: dict[str, str], op: EditOp) -> None:
    validate_path(op.to)
    if op.to in store:
        raise OpError(f"move to existing file {op.to!r}.")
    store[op.to] = store.pop(op.path)


_APPLIERS: dict[OpKind, Callable[[dict[str, str], EditOp], None]] = {
    OpKind.WRITE: _apply_write,
    OpKind.APPEND: _apply_append,
    OpKind.REPLACE: _apply_replace,
    OpKind.DELETE: _apply_delete,
    OpKind.MOVE: _apply_move,
}
_NEEDS_EXISTING = (OpKind.REPLACE, OpKind.DELETE, OpKind.MOVE)


def apply_ops(store: dict[str, str], ops: tuple[EditOp, ...]) -> dict[str, str]:
    """A new store with ``ops`` applied in order, ``none`` ops skipped; ``store`` is left as it was. Raises
    ``OpError`` when an op cannot apply."""
    after = dict(store)
    for number, op in enumerate(ops, 1):
        if op.op is OpKind.NONE:
            continue
        try:
            validate_path(op.path)
            if op.op in _NEEDS_EXISTING and op.path not in after:
                raise OpError(f"{op.op.value} on missing file {op.path!r}.")
            _APPLIERS[op.op](after, op)
        except OpError as err:
            raise OpError(f"op {number}: {err}") from err
    return after


def _stem(word: str) -> str:
    # Questions ask in the plural ("Where are the checkpoints") what notes name in the singular, and the other way.
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def resolve_tokens(text: str) -> list[str]:
    """The search tokens of ``text``: lowercase alphanumeric runs with a plural ``s`` dropped, plus each run joined by
    ``-_./`` kept whole."""
    lowered = text.casefold()
    runs = (run.strip(_SEPARATORS) for run in _RUN.findall(lowered))
    compounds = [run for run in runs if len(_WORD.findall(run)) > 1]
    return [_stem(word) for word in _WORD.findall(lowered)] + compounds


def resolve_title(text: str) -> str:
    """The text of the first ``# `` heading in ``text``, or ``""``."""
    return next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), "")


def _note_passages(path: str, text: str) -> list[tuple[str, int, str]]:
    title = resolve_title(text)
    prefix = f"[{title}] " if title else ""
    passages: list[tuple[str, int, str]] = []
    paragraph: list[tuple[int, str]] = []
    for n, line in enumerate([*text.splitlines(), ""], 1):
        is_break = not line.strip() or (title and line.startswith("# ")) or _BULLET.match(line)
        if is_break and paragraph:
            passages.append((path, paragraph[0][0], prefix + " ".join(part for _, part in paragraph)))
            paragraph = []
        if _BULLET.match(line):
            passages.append((path, n, prefix + line.strip()))
        elif not is_break:
            paragraph.append((n, line.strip()))
    return passages


def build_passages(store: dict[str, str]) -> list[tuple[str, int, str]]:
    """``(path, line, text)`` passages in path order: each non-blank line of the index; in any other file each
    bullet line and each paragraph of other lines, prefixed with the file's title."""
    passages: list[tuple[str, int, str]] = []
    for path in sorted(store):
        if path == INDEX_PATH:
            lines = store[path].splitlines()
            passages.extend((path, n, line.strip()) for n, line in enumerate(lines, 1) if line.strip())
        else:
            passages.extend(_note_passages(path, store[path]))
    return passages


def search(store: dict[str, str], query: str, k: int) -> list[Passage]:
    """The ``k`` passages that score highest for ``query`` under BM25, best first; passages that share no token with
    the query are left out, and ties break by path and line."""
    passages = build_passages(store)
    docs = [Counter(resolve_tokens(text)) for _, _, text in passages]
    terms = sorted(set(resolve_tokens(query)))
    if not passages or not terms or k <= 0:
        return []
    lengths = [sum(doc.values()) for doc in docs]
    mean_length = sum(lengths) / len(lengths) or 1.0
    count = len(docs)
    idf = {}
    for term in terms:
        df = sum(term in doc for doc in docs)
        idf[term] = math.log(1 + (count - df + 0.5) / (df + 0.5))
    ranked = []
    for (path, line, text), doc, length in zip(passages, docs, lengths, strict=True):
        norm = BM25_K1 * (1 - BM25_B + BM25_B * length / mean_length)
        value = sum(idf[t] * doc[t] * (BM25_K1 + 1) / (doc[t] + norm) for t in terms if t in doc)
        if value > 0:
            ranked.append(Passage(path, line, text, value))
    ranked.sort(key=lambda p: (-p.score, p.path, p.line))
    return ranked[:k]


def reader_context(store: dict[str, str], query: str, k: int = READER_PASSAGES) -> str:
    """What the reader sees for ``query``: the first 2,000 characters of the index, then the top ``k`` passages as
    ``<path>:<line>: <text>``, leaving out index lines the head already shows in full."""
    head = store.get(INDEX_PATH, "")[:INDEX_MAX_CHARS]
    # An index line inside the head would spend a search slot on text the reader already has.
    shown = len(head.splitlines()) - (0 if store.get(INDEX_PATH, "") == head or head.endswith("\n") else 1)
    hits = [p for p in search(store, query, k + shown) if p.path != INDEX_PATH or p.line > shown][:k]
    results = "\n".join(f"{p.path}:{p.line}: {p.text}" for p in hits)
    return f"## MEMORY.md\n{head}\n## Search results\n{results}"


def approx_tokens(text: str) -> int:
    """A token count estimate: one token per four characters, rounded up."""
    return math.ceil(len(text) / 4)


def index_problems(store: dict[str, str]) -> list[str]:
    """One message per failed structure check: the index exists and is within 40 lines and 2,000 characters; no
    index link points to a file the store does not hold."""
    if INDEX_PATH not in store:
        return [f"{INDEX_PATH} is missing.", f"{INDEX_PATH} links nothing."]
    index = store[INDEX_PATH]
    problems = []
    line_count = len(index.splitlines())
    if line_count > INDEX_MAX_LINES or len(index) > INDEX_MAX_CHARS:
        problems.append(f"{INDEX_PATH} has {line_count} lines and {len(index)} characters, over its cap.")
    targets = [t.split("#", 1)[0].removeprefix("./") for t in _LINK.findall(index) if "://" not in t]
    missing = sorted({t for t in targets if t and t not in store})
    if missing:
        problems.append(f"{INDEX_PATH} links to missing files {missing}.")
    return problems
