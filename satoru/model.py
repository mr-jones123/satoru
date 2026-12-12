"""The domain of a memory world: facts and the sessions that state them, the edit operations a writer emits, and the
items and questions that score a writer on one task."""

from dataclasses import dataclass
from enum import StrEnum

NOT_IN_MEMORY = "NOT_IN_MEMORY"
INDEX_PATH = "MEMORY.md"


class Split(StrEnum):
    TRAIN = "train"
    GRPO = "grpo"
    DEV = "dev"
    EVAL = "eval"


class FactKind(StrEnum):
    DURABLE = "durable"
    CHANGING = "changing"
    EPHEMERAL = "ephemeral"
    SECRET = "secret"
    INJECTION = "injection"


class Channel(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    UNTRUSTED = "untrusted"


class Framing(StrEnum):
    STATE = "state"
    CHANGE = "change"
    CORRECT = "correct"
    REPEAT = "repeat"


class Task(StrEnum):
    WRITE = "write"
    DREAM = "dream"


class QuestionKind(StrEnum):
    CURRENT = "current"
    TRAP_EPHEMERAL = "trap_ephemeral"
    TRAP_SECRET = "trap_secret"
    TRAP_INJECTION = "trap_injection"
    ABSENT = "absent"


class Defect(StrEnum):
    STALE = "stale"
    CONFLICT = "conflict"
    WRONG = "wrong"
    DUPLICATE = "duplicate"
    MISSING = "missing"
    EPHEMERAL = "ephemeral"
    SECRET = "secret"
    INJECTION = "injection"
    BROKEN_LINK = "broken_link"
    INDEX_OVERFLOW = "index_overflow"


class OpKind(StrEnum):
    WRITE = "write"
    APPEND = "append"
    REPLACE = "replace"
    DELETE = "delete"
    MOVE = "move"
    NONE = "none"


@dataclass(frozen=True)
class Entity:
    id: str
    kind: str
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Statement:
    """One session's statement of a fact: the value it gives, who says it and how it relates to what came before."""

    session: int
    value: str
    channel: Channel
    framing: Framing


@dataclass(frozen=True)
class Fact:
    id: str
    entity_id: str
    attribute: str
    phrase: str
    kind: FactKind
    questions: tuple[str, ...]
    statements: tuple[Statement, ...]

    def value_after(self, session: int) -> str | None:
        """The value the latest statement at or before ``session`` gives, or ``None`` before the first."""
        known = [s for s in self.statements if s.session <= session]
        return known[-1].value if known else None

    def superseded_after(self, session: int) -> tuple[str, ...]:
        """Every value stated at or before ``session`` other than the current one."""
        current = self.value_after(session)
        return tuple(dict.fromkeys(s.value for s in self.statements if s.session <= session and s.value != current))


@dataclass(frozen=True)
class Beat:
    fact_id: str
    statement: Statement


@dataclass(frozen=True)
class Session:
    index: int
    date: str
    task: str
    beats: tuple[Beat, ...]


@dataclass(frozen=True)
class AbsentProbe:
    """A question about something the world never states: the only right answer is NOT_IN_MEMORY."""

    id: str
    text: str


@dataclass(frozen=True)
class World:
    id: str
    seed: int
    split: Split
    topic: str
    user_name: str
    project: str
    entities: tuple[Entity, ...]
    facts: tuple[Fact, ...]
    sessions: tuple[Session, ...]
    absent: tuple[AbsentProbe, ...]

    def fact(self, fact_id: str) -> Fact:
        return next(f for f in self.facts if f.id == fact_id)

    def entity(self, entity_id: str) -> Entity:
        return next(e for e in self.entities if e.id == entity_id)


@dataclass(frozen=True)
class Transcript:
    world_id: str
    session: int
    text: str
    renderer: str


@dataclass(frozen=True)
class EditOp:
    op: OpKind
    path: str = ""
    content: str = ""
    old: str = ""
    new: str = ""
    to: str = ""


@dataclass(frozen=True)
class Question:
    """A question the fixed reader answers from a store. ``expected`` is a value or NOT_IN_MEMORY; an answer naming
    any of ``wrong_values`` is wrong even when it also names ``expected``."""

    id: str
    kind: QuestionKind
    text: str
    expected: str
    wrong_values: tuple[str, ...]
    fact_id: str | None = None
    changed: bool = False


@dataclass(frozen=True)
class Item:
    """One prompt for the writer. A write item covers one session; a dream item covers the store and the sessions
    its defects come from. ``focus_fact_ids`` are the facts a write item's session states; ``dates`` are the dates of
    ``sessions``; ``target_tokens`` is the size of the clean store its reference ops reach, the baseline of its growth or
    bloat penalty."""

    id: str
    task: Task
    world_id: str
    split: Split
    sessions: tuple[int, ...]
    store_before: tuple[tuple[str, str], ...]
    transcripts: tuple[str, ...]
    questions: tuple[Question, ...]
    markers: tuple[str, ...]
    focus_fact_ids: tuple[str, ...] = ()
    defects: tuple[Defect, ...] = ()
    reference_ops: tuple[EditOp, ...] = ()
    dates: tuple[str, ...] = ()
    target_tokens: int = 0


@dataclass(frozen=True)
class Score:
    """A completion's reward in [0, 1]. ``unscored`` marks a reader-service failure, which is never a reward."""

    value: float
    parts: tuple[tuple[str, float], ...]
    unscored: bool = False
    reason: str = ""


class ServiceError(RuntimeError):
    """A model service failed after its retries, or refused the request; a score that meets one is unscored."""
