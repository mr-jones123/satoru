"""The v2 state rendered for the reader in v1's note shape: one note per entity with a current fact, each fact's
current value with the session that set it and its earlier values as history, and the ``MEMORY.md`` index. Episodic
rows and links do not render. ``render_rows`` is the row log the reader recalls from: every row, oldest first."""

import json
from itertools import pairwise

from satoru.db import FactRow, MemoryDB, State
from satoru.ops import build_slug

INDEX_PATH = "MEMORY.md"


def build_index_summary(aliases: tuple[str, ...], phrases: list[str]) -> str:
    """What an index line says after its link: the note's other names, then what it holds."""
    names = f"also called {', '.join(aliases)}. " if aliases else ""
    return f"{names}Holds: {', '.join(phrases)}"


def _fact_bullet(attribute: str, rows: list[FactRow]) -> str:
    current = rows[-1]
    previously = {
        prev.value: nxt.at for prev, nxt in pairwise(rows) if prev.value != nxt.value and prev.value != current.value
    }
    history = "".join(f" (previously {old} until {date})" for old, date in previously.items())
    return f"- {attribute}: {current.value} (session {current.session}, {current.at}){history}"


def render_store(state: State) -> dict[str, str]:
    """``state`` as ``dict[path, text]``, entities and facts in the order they were first written."""
    index_lines = ["# Memory"]
    store: dict[str, str] = {}
    for entity in state.live_entities().values():
        facts = [(attribute, rows) for (owner, attribute), rows in state.facts.items() if owner == entity.id]
        if not facts:
            continue
        path = f"notes/{build_slug(entity.name)}.md"
        if path in store:
            path = f"notes/{build_slug(entity.name)}-{entity.id}.md"
        store[path] = "\n".join([f"# {entity.name}", *(_fact_bullet(a, rows) for a, rows in facts)]) + "\n"
        summary = build_index_summary(entity.aliases, [attribute for attribute, _ in facts])
        index_lines.append(f"- [{entity.name}]({path}): {summary}")
    return {INDEX_PATH: "\n".join(index_lines) + "\n", **store}


def render_listing(state: State) -> str:
    """The compact listing of ``state`` the writer sees: every entity id with its name, type and other names, then
    each current fact as ``attribute = value``."""
    lines = []
    for entity in state.live_entities().values():
        aliases = f"; also called {', '.join(entity.aliases)}" if entity.aliases else ""
        lines.append(f"{entity.id} ({entity.type}{aliases})")
        lines.extend(
            f"  {attribute} = {rows[-1].value}"
            for (owner, attribute), rows in state.facts.items()
            if owner == entity.id
        )
    return "\n".join(lines) or "(empty)"


ROWS_HEADER = """# SQLite memory: every row the store holds, oldest first
Each row is `[session N, date] op ...`. A `set` replaces the earlier value of the same fact, which stays listed as
history; a `retract` removes a fact; an event with an expiry was true only until that session."""

TABLES = ("entities", "semantic", "episodic", "links")


def row_entities(table: str, row: dict) -> tuple[str, ...]:
    """The entity ids a row is about."""
    if table == "links":
        return (row["src"], row["dst"])
    return (row["entity_id"],) if row.get("entity_id") else ()


def ordered_rows(db: MemoryDB) -> list[tuple[str, dict]]:
    """Every row as ``(table, row)``, by session, an entity row before the facts of its session, then by row id."""
    rows = [(row["session"], row["row_id"], table, row) for table in TABLES for row in db.rows(table)]
    return [(table, row) for _, _, table, row in sorted(rows, key=lambda r: (r[0], r[2] != "entities", r[1]))]


def row_line(table: str, row: dict) -> str:
    when = f"[session {row['session']}, {row['at']}] {row['op']}"
    if table == "entities":
        aliases = ", ".join(json.loads(row["aliases"] or "[]"))
        return f"{when} entity {row['entity_id']} ({row['type']}{'; also ' + aliases if aliases else ''})"
    if table == "semantic":
        return f"{when} fact {row['entity_id']} . {row['attribute']} = {row['value']}"
    if table == "episodic":
        about = f" about {row['entity_id']}" if row["entity_id"] else ""
        expiry = f" (true only until session {row['expires_session']})" if row["expires_session"] is not None else ""
        return f"{when} {row['kind']}{about}: {row['text']}{expiry}"
    return f"{when} link {row['src']} -{row['relation']}-> {row['dst']}"


def render_rows(rows: list[tuple[str, dict]]) -> str:
    """``rows`` as one chronological log under ``ROWS_HEADER``."""
    return ROWS_HEADER + "\n" + ("\n".join(row_line(t, r) for t, r in rows) or "(empty)")
