"""The operations the writer emits: one JSON object per line, parsed into typed ops. Parsing checks shape only;
whether an op's entities and facts exist is checked when the ops apply to a store."""

import json
import re
from dataclasses import dataclass, fields

ENTITY_TYPES = ("host", "service", "project", "person", "file", "decision", "other")
EVENT_KINDS = ("event", "state", "secret_shared")
SOURCES = ("user", "assistant", "tool")

_WORD = re.compile(r"[a-z0-9]+")
_FENCE = re.compile(r"\A```[a-zA-Z]*\n(.*?)\n?```\Z", re.DOTALL)


class OpError(ValueError):
    """A writer completion that does not parse as ops, or an op that cannot apply."""


def build_slug(name: str) -> str:
    """``name`` as lowercase words joined by hyphens."""
    return "-".join(_WORD.findall(name.casefold())) or "note"


@dataclass(frozen=True)
class EntityOp:
    id: str
    name: str
    type: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class SetOp:
    entity: str
    attribute: str
    value: str
    source: str


@dataclass(frozen=True)
class RetractOp:
    entity: str
    attribute: str


@dataclass(frozen=True)
class EventOp:
    text: str
    kind: str
    entity: str | None = None


@dataclass(frozen=True)
class LinkOp:
    src: str
    relation: str
    dst: str


@dataclass(frozen=True)
class MergeOp:
    from_: str
    into: str


@dataclass(frozen=True)
class ExpireOp:
    event: str


@dataclass(frozen=True)
class NoteOp:
    slug: str
    text: str
    source: str
    entity: str | None = None


@dataclass(frozen=True)
class RetractNoteOp:
    slug: str
    entity: str | None = None


@dataclass(frozen=True)
class NoneOp:
    pass


type Op = EntityOp | SetOp | RetractOp | EventOp | LinkOp | MergeOp | ExpireOp | NoteOp | RetractNoteOp | NoneOp

OP_TYPES: dict[str, type] = {
    "entity": EntityOp,
    "set": SetOp,
    "retract": RetractOp,
    "event": EventOp,
    "link": LinkOp,
    "merge": MergeOp,
    "expire": ExpireOp,
    "note": NoteOp,
    "retract_note": RetractNoteOp,
    "none": NoneOp,
}
_OP_NAMES = {cls: name for name, cls in OP_TYPES.items()}
_OPTIONAL = {(EventOp, "entity"), (NoteOp, "entity"), (RetractNoteOp, "entity")}


def _json_name(name: str) -> str:
    return name.rstrip("_")


_CHOICES = (
    (EntityOp, "type", ENTITY_TYPES),
    (SetOp, "source", SOURCES),
    (NoteOp, "source", SOURCES),
    (EventOp, "kind", EVENT_KINDS),
)


def _check(op: Op) -> None:
    if isinstance(op, EntityOp) and op.id != build_slug(op.id):
        raise OpError(f"entity id {op.id!r} is not a slug (lowercase words joined by hyphens).")
    if isinstance(op, (NoteOp, RetractNoteOp)) and op.slug != build_slug(op.slug):
        raise OpError(f"note slug {op.slug!r} is not a slug (lowercase words joined by hyphens).")
    for cls, attr, allowed in _CHOICES:
        if isinstance(op, cls) and getattr(op, attr) not in allowed:
            raise OpError(f"{attr} {getattr(op, attr)!r} is not one of {list(allowed)}.")
    empty = [_json_name(f.name) for f in fields(op) if getattr(op, f.name) == ""]
    if empty:
        raise OpError(f"{empty[0]} is empty.")


def _load_line(line: str) -> dict:
    try:
        data = json.loads(line)
    except json.JSONDecodeError as err:
        raise OpError(f"not JSON: {err.msg}.") from err
    if not isinstance(data, dict):
        raise OpError("not a JSON object.")
    return data


def _field_value(attr: str, key: str, value: object) -> object:
    if attr == "aliases":
        if not isinstance(value, list) or not all(isinstance(a, str) for a in value):
            raise OpError("aliases is not a list of strings.")
        return tuple(value)
    if not isinstance(value, str):
        raise OpError(f"{key} is not a string.")
    return value


def _resolve_class(name: object) -> type:
    cls = OP_TYPES.get(name) if isinstance(name, str) else None
    if cls is None:
        raise OpError(f"no known op: {name!r}.")
    return cls


def _declared_fields(cls: type, name: str, data: dict) -> dict[str, str]:
    """The op's JSON keys mapped to its attribute names; raises ``OpError`` on an unknown or a missing field."""
    declared = {_json_name(f.name): f.name for f in fields(cls)}
    unknown = set(data) - set(declared)
    if unknown:
        raise OpError(f"{name} has unknown fields {sorted(unknown)}.")
    missing = {k for k, attr in declared.items() if k not in data and (cls, attr) not in _OPTIONAL}
    if missing:
        raise OpError(f"{name} is missing {sorted(missing)}.")
    return declared


def _build_op(data: dict) -> Op:
    name = data.pop("op", None)
    cls = _resolve_class(name)
    declared = _declared_fields(cls, name, data)
    op = cls(**{attr: _field_value(attr, key, data[key]) for key, attr in declared.items() if key in data})
    _check(op)
    return op


def _parse_line(line: str, number: int) -> Op:
    try:
        return _build_op(_load_line(line))
    except OpError as err:
        raise OpError(f"line {number}: {err}") from err


def parse_ops(text: str) -> tuple[Op, ...]:
    """The ops in a writer completion: one JSON object per non-blank line, the whole output optionally inside one
    fenced code block. Raises ``OpError`` on any other line, a bad field, or an output with no op."""
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1)
    ops = tuple(_parse_line(line, n) for n, line in enumerate(stripped.splitlines(), 1) if line.strip())
    if not ops:
        raise OpError("the completion holds no op.")
    return ops


def parse_ops_input(raw: str | list[dict]) -> tuple[Op, ...]:
    """Parse ops from either a JSONL string or a list of op dicts (as passed to MCP ``commit``)."""
    if isinstance(raw, str):
        return parse_ops(raw)
    if not isinstance(raw, list) or not raw:
        raise OpError("ops must be a non-empty list of op objects or a JSONL string.")
    ops: list[Op] = []
    for n, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise OpError(f"op {n}: not a JSON object.")
        try:
            ops.append(_build_op(dict(item)))
        except OpError as err:
            raise OpError(f"op {n}: {err}") from err
    return tuple(ops)


def format_op(op: Op) -> str:
    """``op`` as the JSON line a writer emits; an event without an entity leaves the field out."""
    data: dict = {"op": _OP_NAMES[type(op)]}
    for f in fields(op):
        value = getattr(op, f.name)
        if value is None:
            continue
        data[_json_name(f.name)] = list(value) if isinstance(value, tuple) else value
    return json.dumps(data, ensure_ascii=False)


def format_ops(ops: tuple[Op, ...] | list[Op]) -> str:
    """``ops`` as a writer completion, one JSON line each."""
    return "\n".join(format_op(op) for op in ops)
