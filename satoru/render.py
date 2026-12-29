"""The v2 state rendered for the reader in v1's note shape: one note per entity with a current fact, each fact's
current value with the session that set it and its earlier values as history, and the ``MEMORY.md`` index. Episodic
rows and links do not render. ``render_rows`` is the row log the reader recalls from: every row, oldest first."""

import json
from itertools import pairwise

from satoru.db import FactRow, MemoryDB, NoteRow, State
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


def _note_bullet(slug: str, rows: list[NoteRow]) -> str:
    current = rows[-1]
    return f"- [{slug}] {current.text} (session {current.session}, {current.at})"


def render_store(state: State) -> dict[str, str]:
    """``state`` as ``dict[path, text]``, entities and facts/notes in the order they were first written."""
    index_lines = ["# Memory"]
    store: dict[str, str] = {}
    global_notes = [(slug, rows) for (owner, slug), rows in state.notes.items() if owner is None]
    if global_notes:
        store["notes/global.md"] = "\n".join(["# Global Rules & Notes", *(_note_bullet(s, r) for s, r in global_notes)]) + "\n"
        index_lines.append(
            f"- [Global Rules & Notes](notes/global.md): Holds: {', '.join(s for s, _ in global_notes)}"
        )
    for entity in state.live_entities().values():
        facts = [(attribute, rows) for (owner, attribute), rows in state.facts.items() if owner == entity.id]
        notes = [(slug, rows) for (owner, slug), rows in state.notes.items() if owner == entity.id]
        if not facts and not notes:
            continue
        path = f"notes/{build_slug(entity.name)}.md"
        if path in store:
            path = f"notes/{build_slug(entity.name)}-{entity.id}.md"
        lines = [f"# {entity.name}", *(_fact_bullet(a, rows) for a, rows in facts)]
        if notes:
            lines.append("## Notes")
            lines.extend(_note_bullet(slug, rows) for slug, rows in notes)
        store[path] = "\n".join(lines) + "\n"
        summary = build_index_summary(entity.aliases, [a for a, _ in facts] + [s for s, _ in notes])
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

TABLES = ("entities", "semantic", "episodic", "links", "records")


def row_entities(table: str, row: dict) -> tuple[str, ...]:
    """The entity ids a row is about."""
    if table == "links":
        return (row["src"], row["dst"])
    if table == "records":
        if row.get("type") != "note":
            return ()
        payload = json.loads(row["data"]) if row.get("data") else {}
        ent = payload.get("entity")
        return (ent,) if ent else ()
    return (row["entity_id"],) if row.get("entity_id") else ()


def ordered_rows(db: MemoryDB) -> list[tuple[str, dict]]:
    """Every memory row as ``(table, row)``, by session, an entity row before the facts of its session, then by row
    id. Internal ``pending_review`` records are excluded."""
    rows = []
    for table in TABLES:
        for row in db.rows(table):
            if table == "records" and row.get("type") != "note":
                continue
            rows.append((row["session"], row["row_id"], table, row))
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
    if table == "records":
        payload = json.loads(row["data"]) if row.get("data") else {}
        entity = payload.get("entity") or "global"
        slug = payload.get("slug") or row["key"]
        text = payload.get("text")
        return f"{when} note {entity} [{slug}]" + (f": {text}" if text is not None else "")
    return f"{when} link {row['src']} -{row['relation']}-> {row['dst']}"


def render_rows(rows: list[tuple[str, dict]]) -> str:
    """``rows`` as one chronological log under ``ROWS_HEADER``."""
    return ROWS_HEADER + "\n" + ("\n".join(row_line(t, r) for t, r in rows) or "(empty)")


def render_diff_packet(
    *,
    total_claims: int,
    findings: list[dict],
    hints: list[str],
    skipped_same: list[dict],
    blocked_secrets: list[dict],
) -> str:
    """Render a compact Markdown diff packet for the session model with verbatim SQLite & session evidence."""
    counts: dict[str, int] = {}
    for item in findings:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    summary_parts = [f"{counts[k]} {k}" for k in ("conflict", "uncertain", "novel") if counts.get(k)]
    if skipped_same:
        summary_parts.append(f"{len(skipped_same)} already known omitted")
    if blocked_secrets:
        summary_parts.append(f"{len(blocked_secrets)} blocked by secret gate")
    summary = ", ".join(summary_parts) or "nothing to review"
    lines = [f"# Memory check ({total_claims} checked: {summary})"]

    for idx, item in enumerate(findings, 1):
        status = item["status"].upper()
        scores = item.get("scores")
        score_str = (
            f" (changed {scores['changed']:.2f} | same {scores['same']:.2f} | other {scores['other']:.2f})"
            if scores
            else ""
        )
        lines.append(f"\n## {idx}. {status}{score_str}")
        lines.append(f"- **Claim**: {item['claim']}")
        if item.get("evidence"):
            lines.append(f"- **Session evidence**: {item['evidence']}")
        if item.get("stored"):
            lines.append(f"- **Stored memory**: `{item['stored']}`")
        if item.get("entities"):
            lines.append("- **Closest existing entities**:")
            for ent in item["entities"]:
                lines.append(f"  - {ent}")
        if item.get("suggestion"):
            lines.append(f"- **Suggested action**: {item['suggestion']}")

    if hints:
        lines.append("\n## Maintenance hints")
        for h in hints:
            lines.append(f"- {h}")

    if skipped_same or blocked_secrets:
        lines.append("\n## Skipped")
        for s in skipped_same:
            lines.append(f"- Already in memory (`{s['stored']}`, same {s['score']:.2f}).")
        for b in blocked_secrets:
            lines.append(f"- Blocked by secret gate ({b['kind']}).")

    return "\n".join(lines)
