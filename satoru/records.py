"""JSON records of the domain types: encoding a dataclass to a JSON line and decoding it back, JSON-lines files,
and edit operations rendered as the JSON lines a writer emits."""

import dataclasses
import json
import types
import typing
from collections.abc import Iterable, Iterator
from enum import Enum
from pathlib import Path
from typing import Any

from satoru.model import EditOp, OpKind

OP_FIELDS: dict[OpKind, tuple[str, ...]] = {
    OpKind.WRITE: ("path", "content"),
    OpKind.APPEND: ("path", "content"),
    OpKind.REPLACE: ("path", "old", "new"),
    OpKind.DELETE: ("path",),
    OpKind.MOVE: ("path", "to"),
    OpKind.NONE: (),
}


def build_record(obj: Any) -> dict:
    """A dataclass instance as a JSON-ready dict (tuples become lists, enums their values)."""
    return dataclasses.asdict(obj)


def build_from_record[T](cls: type[T], data: Any) -> T:
    """Decode ``data`` (as ``build_record`` and ``json`` left it) into ``cls``; raises ``ValueError`` on a field
    ``cls`` does not declare or a value its type does not accept."""
    return _decode(cls, data)


def _decode_dataclass(cls: type, value: Any) -> Any:
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} needs an object, got {type(value).__name__}.")
    hints = typing.get_type_hints(cls)
    unknown = set(value) - {f.name for f in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"{cls.__name__} has no fields {sorted(unknown)}.")
    return cls(**{name: _decode(hints[name], field_value) for name, field_value in value.items()})


def _decode_tuple(tp: Any, value: Any) -> tuple:
    args = typing.get_args(tp)
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(_decode(args[0], v) for v in value)
    return tuple(_decode(a, v) for a, v in zip(args, value, strict=True))


def _decode(tp: Any, value: Any) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return _decode_dataclass(tp, value)
    if origin is tuple:
        return _decode_tuple(tp, value)
    if origin in (types.UnionType, typing.Union):
        (arg,) = (a for a in typing.get_args(tp) if a is not type(None))
        return None if value is None else _decode(arg, value)
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(value)
    return value


def load_jsonl(path: Path) -> Iterator[dict]:
    """Every row of a JSON-lines file; blank lines are skipped and a missing file yields nothing."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def save_jsonl(path: Path, rows: Iterable[dict], *, append: bool = False) -> None:
    """Write ``rows`` to ``path`` one JSON object per line, flushing after each."""
    with path.open("a" if append else "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()


def format_ops(ops: Iterable[EditOp]) -> str:
    """``ops`` as the JSON lines a writer emits, each with only the fields its kind takes."""
    return "\n".join(
        json.dumps({"op": op.op.value, **{name: getattr(op, name) for name in OP_FIELDS[op.op]}}, ensure_ascii=False)
        for op in ops
    )
