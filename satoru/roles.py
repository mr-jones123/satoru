"""The calls each model role makes: the reader's answer to a question, the writer's completion for an item, and one
writer step that applies a completion's ops to a store."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from satoru.chat import ChatClient, Reply
from satoru.model import Item, Question, ServiceError, Split, Task
from satoru.prompts import reader_messages, writer_messages
from satoru.store import OpError, apply_ops, parse_ops

READER_MAX_TOKENS = 64


@dataclass(frozen=True)
class WriterStep:
    """One writer call on a store: the store after its ops, or the store unchanged and why when the call or its
    ops failed. ``reply`` is ``None`` when the service failed."""

    store: dict[str, str]
    reply: Reply | None
    error: str = ""
    ops_failed: bool = False


def build_reader(client: ChatClient, on_reply: Callable[[Reply], None] | None = None) -> Callable[[Question, str], str]:
    """The ``ask(question, context)`` the grader takes: the reader prompt at temperature 0 and seed 0. It raises
    ``ServiceError`` when the reader service fails; ``on_reply`` sees every reply."""

    def ask(question: Question, context: str) -> str:
        reply = client.complete(
            reader_messages(question, context), max_tokens=READER_MAX_TOKENS, temperature=0.0, seed=0
        )[0]
        if on_reply is not None:
            on_reply(reply)
        return reply.text

    return ask


def resolve_writer_reply(client: ChatClient, item: Item, *, max_tokens: int, temperature: float) -> Reply:
    """The writer's one completion for ``item``; raises ``ServiceError`` when the service fails."""
    return client.complete(writer_messages(item), max_tokens=max_tokens, temperature=temperature)[0]


def apply_completion(store: dict[str, str], completion: str) -> dict[str, str]:
    """The store after a writer completion's ops; ``store`` is left as it was. Raises ``OpError`` when the
    completion does not parse or an op cannot apply."""
    return apply_ops(store, parse_ops(completion))


def build_task_item(
    task: Task,
    store: dict[str, str],
    transcripts: Sequence[str],
    *,
    item_id: str,
    world_id: str = "",
    split: Split = Split.EVAL,
    sessions: tuple[int, ...] = (),
    dates: tuple[str, ...] = (),
) -> Item:
    """An unscored item that asks the writer for ``task`` on ``store`` and ``transcripts``, dated ``dates``."""
    return Item(
        id=item_id,
        task=task,
        world_id=world_id,
        split=split,
        sessions=sessions,
        store_before=tuple(sorted(store.items())),
        transcripts=tuple(transcripts),
        questions=(),
        markers=(),
        dates=dates,
    )


def resolve_writer_step(client: ChatClient, item: Item, *, max_tokens: int, temperature: float = 0.0) -> WriterStep:
    """The writer's completion for ``item`` applied to the item's store; a failed call, parse or apply leaves
    the store unchanged and says why."""
    store = dict(item.store_before)
    try:
        reply = resolve_writer_reply(client, item, max_tokens=max_tokens, temperature=temperature)
    except ServiceError as err:
        return WriterStep(store, None, f"writer service: {err}")
    try:
        return WriterStep(apply_completion(store, reply.text), reply)
    except OpError as err:
        return WriterStep(store, reply, f"ops failed: {err}", ops_failed=True)
