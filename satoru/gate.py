"""The secret gate: drops any op that would store something shaped like a credential. The writer was trained to
refuse credentials; this is the backstop for the ones it lets through."""

import math
import re
from collections import Counter
from dataclasses import fields

from satoru.ops import EntityOp, Op

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI-style key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[A-Za-z0-9_-]{30,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    (
        "assigned secret",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|token|secret|api[ _-]?key|access[ _-]?key|client[ _-]?secret)\b"
            r"\s*(?:is|=|:)\s*['\"]?[^\s'\"]{8,}"
        ),
    ),
    ("connection string with a password", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s@/]{6,}@")),
)
_CANDIDATE = re.compile(r"[A-Za-z0-9+/=_-]{32,}")
_ENTROPY_BITS = 4.0


def _entropy(text: str) -> float:
    counts = Counter(text)
    return -sum(n / len(text) * math.log2(n / len(text)) for n in counts.values())


def _high_entropy(text: str) -> bool:
    """A long token mixing letters and digits whose characters look random, as keys do and words, paths and hashes
    written in hex do not."""
    for token in _CANDIDATE.findall(text):
        mixed = re.search(r"[a-z]", token) and re.search(r"[A-Z]", token) and re.search(r"\d", token)
        if mixed and _entropy(token) >= _ENTROPY_BITS:
            return True
    return False


def find_secret(text: str) -> str | None:
    """The kind of credential ``text`` holds, or ``None``."""
    for kind, pattern in PATTERNS:
        if pattern.search(text):
            return kind
    return "high-entropy string" if _high_entropy(text) else None


def _op_text(op: Op) -> str:
    parts = []
    for f in fields(op):
        value = getattr(op, f.name)
        parts.extend(value if isinstance(value, tuple) else [value] if isinstance(value, str) else [])
    return "\n".join(parts)


def gate_ops(ops: tuple[Op, ...]) -> tuple[tuple[Op, ...], int]:
    """``ops`` without the ones whose fields hold a credential, and how many were dropped. An entity dropped for its
    name takes the later ops about it along, since they could not apply without it."""
    kept: list[Op] = []
    dropped_ids: set[str] = set()
    for op in ops:
        if find_secret(_op_text(op)) is not None:
            if isinstance(op, EntityOp):
                dropped_ids.add(op.id)
            continue
        if dropped_ids & _refs(op):
            continue
        kept.append(op)
    return tuple(kept), len(ops) - len(kept)


def _refs(op: Op) -> set[str]:
    return {getattr(op, name) for name in ("entity", "src", "dst", "from_", "into") if getattr(op, name, None)}
