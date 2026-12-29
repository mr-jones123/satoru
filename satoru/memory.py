"""The memory service: ``check_memory`` compares candidate claims against SQLite using the non-generative Qwen
comparator and returns verbatim evidence; ``commit`` validates and atomically writes ops from the session model;
``recall`` reads the chronological row log with hybrid BM25 + semantic ranking; ``history`` shows an entity's hash
chain; ``notes`` renders the store as markdown; ``scan_transcript`` queues unreviewed diffs on abrupt session exit."""

import fcntl
import json
import math
import os
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from satoru.chat import ChatClient, ServiceError
from satoru.comparator import (
    EMBED_DOC_INSTRUCT,
    EMBED_QUERY_INSTRUCT,
    Comparator,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from satoru.db import MemoryDB, State
from satoru.gate import find_secret, gate_ops
from satoru.ops import OpError, parse_ops, parse_ops_input
from satoru.prompts import writer_messages
from satoru.render import (
    ROWS_HEADER,
    TABLES,
    ordered_rows,
    render_diff_packet,
    render_rows,
    render_store,
    row_entities,
    row_line,
)

WRITER_MAX_TOKENS = 2048
RECALL_CHARS = 24000
SAME_SKIP_THRESHOLD = 0.80
CONFLICT_THRESHOLD = 0.50
UNCERTAIN_THRESHOLD = 0.35
DUPLICATE_ENTITY_THRESHOLD = 0.88
TOP_K_COMPARE = 4
MAX_SCAN_CLAIMS = 12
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
    """One store at ``home/memory.db``. ``comparator`` powers semantic recall and ``check_memory``; ``writer`` is
    kept only for legacy ``remember`` callers."""

    def __init__(
        self,
        home: Path,
        writer: ChatClient | None = None,
        comparator: Comparator | None = None,
    ) -> None:
        self.home = home
        self.writer = writer
        self.comparator = comparator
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

    def _sync_embeddings(self, db: MemoryDB) -> dict[tuple[str, int], list[float]]:
        """Ensure every live entity, semantic fact, and note row has a cached embedding for ``self.comparator``."""
        if self.comparator is None:
            return {}
        cached_raw = db.get_embeddings(self.comparator.model_id)
        vectors = {k: unpack_vector(v) for k, v in cached_raw.items()}
        missing_keys: list[tuple[str, int]] = []
        missing_texts: list[str] = []
        for table, row in ordered_rows(db):
            if table not in ("entities", "semantic", "records"):
                continue
            key = (table, row["row_id"])
            if key in vectors:
                continue
            missing_keys.append(key)
            missing_texts.append(_embedding_text(table, row))
        if missing_texts:
            new_vecs = self.comparator.embed(missing_texts, instruction=EMBED_DOC_INSTRUCT)
            to_store: list[tuple[str, int, bytes]] = []
            for key, vec in zip(missing_keys, new_vecs):
                vectors[key] = vec
                to_store.append((key[0], key[1], pack_vector(vec)))
            db.put_embeddings(self.comparator.model_id, to_store)
        return vectors

    def commit(
        self,
        ops: str | list[dict],
        *,
        actor: str = "user",
        today: str | None = None,
        resolve_pending: list[str] | None = None,
    ) -> str:
        """Validate and atomically apply ``ops`` decided by the session model. Raises ``ToolError`` and writes
        nothing if any op fails validation."""
        today = today or date.today().isoformat()
        with self._locked() as db:
            session = last_session(db) + 1
            try:
                parsed = parse_ops_input(ops)
                kept, dropped = gate_ops(parsed)
                db.apply(kept, session=session, at=today, actor=actor)
            except (OpError, ValueError) as err:
                raise ToolError(f"nothing changed: {err}") from None
            resolved = 0
            if resolve_pending:
                state = db.state()
                for key in resolve_pending:
                    if key in state.pending_reviews:
                        db.append_record(
                            rtype="pending_review", key=key, op="retract", data=None, session=session, at=today
                        )
                        resolved += 1
            if self.comparator is not None:
                self._sync_embeddings(db)
            summary = summarize(db, session, dropped)
            if resolved:
                summary += f"; resolved {_plural(resolved, 'pending review')}"
            return f"session {session}: {summary}"

    def check_memory(self, claims: list[str | dict], top_k: int = TOP_K_COMPARE) -> str:
        """Compare candidate ``claims`` against stored SQLite facts without writing anything. Returns a compact
        Markdown diff packet with verbatim SQLite & session evidence for the session model to decide."""
        if not claims:
            raise ToolError("claims must be a non-empty list.")
        db = self._open()
        try:
            state = db.state()
            vectors = self._sync_embeddings(db) if self.comparator is not None else {}
            live_fact_rows = _live_fact_entries(db, state)
            live_note_rows = _live_note_entries(db, state)
            all_stored = live_fact_rows + live_note_rows
            entity_rows = _live_entity_rows(db, state)

            findings: list[dict] = []
            skipped_same: list[dict] = []
            blocked_secrets: list[dict] = []
            touched_entities: set[str] = set()

            normalized_claims: list[tuple[str, str | None]] = []
            for item in claims:
                if isinstance(item, str):
                    text, evidence = item.strip(), None
                elif isinstance(item, dict) and isinstance(item.get("claim"), str):
                    text = item["claim"].strip()
                    evidence = item.get("evidence")
                else:
                    raise ToolError("each claim must be a string or an object with a 'claim' field.")
                if not text:
                    continue
                secret = find_secret(text) or (find_secret(evidence) if evidence else None)
                if secret is not None:
                    blocked_secrets.append({"kind": secret})
                    continue
                normalized_claims.append((text, evidence))

            claim_vecs = (
                self.comparator.embed([c for c, _ in normalized_claims], instruction=EMBED_QUERY_INSTRUCT)
                if (self.comparator is not None and normalized_claims)
                else [None] * len(normalized_claims)
            )

            for (claim_text, evidence), cvec in zip(normalized_claims, claim_vecs):
                closest_entities = _rank_entities(state, entity_rows, claim_text, cvec, vectors, limit=2)
                for ent_id, _ in closest_entities:
                    touched_entities.add(ent_id)

                candidates = _rank_stored_entries(all_stored, claim_text, cvec, vectors, limit=top_k)
                if not candidates or self.comparator is None:
                    findings.append(
                        {
                            "status": "novel",
                            "claim": claim_text,
                            "evidence": evidence,
                            "stored": candidates[0]["evidence"] if candidates else None,
                            "entities": [desc for _, desc in closest_entities],
                            "suggestion": "Use `set` or `note` on an existing entity, or declare a new `entity` first.",
                        }
                    )
                    continue

                scores = self.comparator.compare([(entry["compare_text"], claim_text) for entry in candidates])
                best_same_idx = max(range(len(scores)), key=lambda i: scores[i].same)
                best_changed_idx = max(range(len(scores)), key=lambda i: scores[i].changed)
                best_same = scores[best_same_idx]
                best_changed = scores[best_changed_idx]

                if best_same.same >= SAME_SKIP_THRESHOLD:
                    skipped_same.append({"stored": candidates[best_same_idx]["evidence"], "score": best_same.same})
                    continue

                if best_changed.changed >= CONFLICT_THRESHOLD and best_changed.changed >= best_changed.other:
                    match = candidates[best_changed_idx]
                    if match.get("entity"):
                        touched_entities.add(match["entity"])
                    findings.append(
                        {
                            "status": "conflict",
                            "claim": claim_text,
                            "evidence": evidence,
                            "stored": match["evidence"],
                            "scores": best_changed.as_dict(),
                            "suggestion": match["update_hint"],
                        }
                    )
                elif best_same.same >= UNCERTAIN_THRESHOLD or best_changed.changed >= UNCERTAIN_THRESHOLD:
                    pick_idx = best_changed_idx if best_changed.changed >= best_same.same else best_same_idx
                    match = candidates[pick_idx]
                    if match.get("entity"):
                        touched_entities.add(match["entity"])
                    findings.append(
                        {
                            "status": "uncertain",
                            "claim": claim_text,
                            "evidence": evidence,
                            "stored": match["evidence"],
                            "scores": scores[pick_idx].as_dict(),
                            "suggestion": f"Borderline match; verify against stored row and either ignore or {match['update_hint']}",
                        }
                    )
                else:
                    findings.append(
                        {
                            "status": "novel",
                            "claim": claim_text,
                            "evidence": evidence,
                            "entities": [desc for _, desc in closest_entities],
                            "scores": scores[0].as_dict(),
                            "suggestion": "Store with `set` or `note` on a matching entity, or declare a new `entity` first.",
                        }
                    )

            hints = (
                _duplicate_entity_hints(state, entity_rows, touched_entities, vectors)
                if self.comparator is not None
                else []
            )
            return render_diff_packet(
                total_claims=len(claims),
                findings=findings,
                hints=hints,
                skipped_same=skipped_same,
                blocked_secrets=blocked_secrets,
            )
        finally:
            db.close()

    def scan_transcript(self, transcript: str, today: str | None = None) -> str:
        """Abrupt-exit safety net: extract candidate lines from a raw transcript, compare against SQLite without
        mutating main memory, and queue any flagged diffs in ``records (type='pending_review')`` for the next session."""
        if not transcript.strip():
            return "nothing to scan: the session is empty."
        today = today or date.today().isoformat()
        candidates = _extract_transcript_candidates(transcript, limit=MAX_SCAN_CLAIMS)
        if not candidates:
            return "no candidate claims found in transcript."
        packet = self.check_memory(candidates)
        has_findings = any(tag in packet for tag in ("## 1. CONFLICT", "## 1. UNCERTAIN", "## 1. NOVEL"))
        if not has_findings:
            return "transcript scanned: nothing new or conflicting to queue."
        with self._locked() as db:
            session = last_session(db) + 1
            key = f"session:{session}"
            db.append_record(
                rtype="pending_review",
                key=key,
                op="add",
                data={"packet": packet, "at": today, "candidates": len(candidates)},
                session=session,
                at=today,
                actor="dream",
            )
        return f"queued pending review {key} ({_plural(len(candidates), 'candidate')} scanned)"

    def remember(self, text: str, today: str | None = None) -> str:
        """Legacy writer path when a generative ``writer`` is configured; otherwise falls back to ``scan_transcript``."""
        if self.writer is None:
            if self.comparator is not None:
                return self.scan_transcript(text, today=today)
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
        stay (hybrid BM25 + semantic when comparator is configured). Any unreviewed ``pending_review`` packets are
        prepended so the session model can approve or dismiss them."""
        db = self._open()
        try:
            state = db.state()
            rows = ordered_rows(db)
            pending_prefix = _render_pending_reviews(state)
            available_budget = max(budget_chars - len(pending_prefix), 1000)
            text = render_rows(rows)
            if len(text) <= available_budget and k is None:
                return pending_prefix + text
            semantic_scores: dict[str, float] | None = None
            if self.comparator is not None and query.strip():
                vectors = self._sync_embeddings(db)
                qvec = self.comparator.embed([query], instruction=EMBED_QUERY_INSTRUCT)[0]
                semantic_scores = _entity_semantic_scores(rows, qvec, vectors)
            kept = select_rows(
                rows, query, k, available_budget - len(ROWS_HEADER) - 80, semantic_scores=semantic_scores
            )
            left = len(rows) - len(kept)
            body = render_rows(kept) + (f"\n({_plural(left, 'row')} left out; ask about them by name.)" if left else "")
            return pending_prefix + body
        finally:
            db.close()

    def history(self, entity: str) -> str:
        """Every row about ``entity``, oldest first, each with its hash and its parent's hash."""
        rows = [(t, r) for t, r in self.rows() if entity in row_entities(t, r)]
        if not rows:
            return f"no rows about {entity!r}."
        return "\n".join(f"{r['hash'][:12]} <- {(r['parent_hash'] or '-' * 12)[:12]} {row_line(t, r)}" for t, r in rows)

    def notes(self) -> str:
        """The store rendered as markdown: ``MEMORY.md`` then one note per entity (plus global notes if any)."""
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
    ("records", "add", "new note"),
    ("records", "set", "changed note"),
    ("records", "retract", "retracted note"),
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


def _embedding_text(table: str, row: dict) -> str:
    if table == "entities":
        aliases = ", ".join(json.loads(row["aliases"] or "[]"))
        return f"{row['entity_id']} ({row['type']})" + (f" aliases: {aliases}" if aliases else "")
    if table == "semantic":
        return f"{row['entity_id']} . {row['attribute']} = {row['value']}"
    if table == "records":
        payload = json.loads(row["data"]) if row.get("data") else {}
        return f"{payload.get('entity') or 'global'} [{payload.get('slug', row['key'])}]: {payload.get('text', '')}"
    return row_line(table, row)


def _live_fact_entries(db: MemoryDB, state: State) -> list[dict]:
    latest_row: dict[tuple[str, str], dict] = {}
    for row in db.rows("semantic"):
        key = (row["entity_id"], row["attribute"])
        if row["op"] == "retract":
            latest_row.pop(key, None)
        else:
            latest_row[key] = row
    entries: list[dict] = []
    for (entity, attr), row in latest_row.items():
        if entity not in state.live_entities():
            continue
        compare_text = f"{entity} . {attr} = {row['value']}"
        evidence = f"{compare_text} [session {row['session']}, {row['at']}, source: {row['source']}, hash: {row['hash'][:8]}]"
        entries.append(
            {
                "table": "semantic",
                "row_id": row["row_id"],
                "entity": entity,
                "compare_text": compare_text,
                "evidence": evidence,
                "update_hint": f"`set` on `{entity} . {attr}` (or `retract`)",
            }
        )
    return entries


def _live_note_entries(db: MemoryDB, state: State) -> list[dict]:
    latest_row: dict[tuple[str | None, str], dict] = {}
    for row in db.rows("records"):
        if row.get("type") != "note":
            continue
        payload = json.loads(row["data"]) if row.get("data") else {}
        key = (payload.get("entity"), payload.get("slug") or row["key"])
        if row["op"] == "retract":
            latest_row.pop(key, None)
        else:
            latest_row[key] = row
    entries: list[dict] = []
    for (entity, slug), row in latest_row.items():
        if entity is not None and entity not in state.live_entities():
            continue
        payload = json.loads(row["data"])
        owner = entity or "global"
        compare_text = f"{owner} [{slug}]: {payload['text']}"
        evidence = f"{compare_text} [session {row['session']}, {row['at']}, source: {payload['source']}, hash: {row['hash'][:8]}]"
        entries.append(
            {
                "table": "records",
                "row_id": row["row_id"],
                "entity": entity,
                "compare_text": compare_text,
                "evidence": evidence,
                "update_hint": f"`note` on `{owner}` with slug `{slug}` (or `retract_note`)",
            }
        )
    return entries


def _live_entity_rows(db: MemoryDB, state: State) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in db.rows("entities"):
        if row["entity_id"] in state.live_entities():
            latest[row["entity_id"]] = row
    return latest


def _lexical_overlap(query: str, text: str) -> float:
    q = set(_tokens(query))
    t = set(_tokens(text))
    return len(q & t) / max(len(q), 1)


def _rank_stored_entries(
    entries: list[dict],
    claim: str,
    cvec: list[float] | None,
    vectors: dict[tuple[str, int], list[float]],
    *,
    limit: int,
) -> list[dict]:
    if not entries:
        return []
    scored: list[tuple[float, dict]] = []
    for entry in entries:
        lex = _lexical_overlap(claim, entry["compare_text"])
        sem = 0.0
        if cvec is not None:
            evec = vectors.get((entry["table"], entry["row_id"]))
            if evec is not None:
                sem = cosine_similarity(cvec, evec)
        score = 0.55 * sem + 0.45 * lex if cvec is not None else lex
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in scored[:limit]]


def _rank_entities(
    state: State,
    entity_rows: dict[str, dict],
    claim: str,
    cvec: list[float] | None,
    vectors: dict[tuple[str, int], list[float]],
    *,
    limit: int,
) -> list[tuple[str, str]]:
    scored: list[tuple[float, str]] = []
    for ent_id, ent in state.live_entities().items():
        attrs = [attr for (owner, attr) in state.facts if owner == ent_id]
        text = f"{ent.id} {ent.name} {ent.type} {' '.join(ent.aliases)} {' '.join(attrs)}"
        lex = _lexical_overlap(claim, text)
        sem = 0.0
        if cvec is not None and ent_id in entity_rows:
            evec = vectors.get(("entities", entity_rows[ent_id]["row_id"]))
            if evec is not None:
                sem = cosine_similarity(cvec, evec)
        score = 0.55 * sem + 0.45 * lex if cvec is not None else lex
        if score > 0:
            scored.append((score, ent_id))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    result: list[tuple[str, str]] = []
    for _, ent_id in scored[:limit]:
        ent = state.live_entities()[ent_id]
        aliases = f"; aliases: {', '.join(ent.aliases)}" if ent.aliases else ""
        attrs = [attr for (owner, attr) in state.facts if owner == ent_id]
        attr_str = f" — attributes: {', '.join(attrs[:6])}" if attrs else ""
        result.append((ent_id, f"`{ent.id}` ({ent.type}{aliases}){attr_str}"))
    return result


def _duplicate_entity_hints(
    state: State,
    entity_rows: dict[str, dict],
    touched: set[str],
    vectors: dict[tuple[str, int], list[float]],
) -> list[str]:
    hints: list[str] = []
    seen: set[tuple[str, str]] = set()
    live_ids = list(state.live_entities())
    for a in sorted(touched):
        if a not in entity_rows:
            continue
        va = vectors.get(("entities", entity_rows[a]["row_id"]))
        if va is None:
            continue
        for b in live_ids:
            if a == b or b not in entity_rows:
                continue
            pair = (min(a, b), max(a, b))
            if pair in seen:
                continue
            vb = vectors.get(("entities", entity_rows[b]["row_id"]))
            if vb is None:
                continue
            sim = cosine_similarity(va, vb)
            if sim >= DUPLICATE_ENTITY_THRESHOLD:
                seen.add(pair)
                hints.append(f"`{pair[0]}` and `{pair[1]}` look similar ({sim:.2f}) — consider `merge` if identical.")
    return hints


def _extract_transcript_candidates(transcript: str, *, limit: int) -> list[dict]:
    """Pull concise user/assistant statement lines from a session transcript for abrupt-exit scanning."""
    items: list[dict] = []
    for line in transcript.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("user:"):
            role, body = "user", stripped[5:].strip()
        elif stripped.startswith("assistant:"):
            role, body = "assistant", stripped[10:].strip()
        else:
            continue
        if len(body) < 12 or body.endswith("?"):
            continue
        items.append({"claim": body[:280], "evidence": f"[{role}]: {body[:280]}"})
    return items[-limit:]


def _render_pending_reviews(state: State) -> str:
    if not state.pending_reviews:
        return ""
    blocks = ["# Pending review from previous session(s) (pass keys in `commit.resolve_pending` once handled)"]
    for key, payload in state.pending_reviews.items():
        blocks.append(f"## Review key: `{key}`\n{payload.get('packet', '')}")
    return "\n\n".join(blocks) + "\n\n"


def _entity_semantic_scores(
    rows: list[tuple[str, dict]], qvec: list[float], vectors: dict[tuple[str, int], list[float]]
) -> dict[str, float]:
    best: dict[str, float] = {}
    for table, row in rows:
        vec = vectors.get((table, row["row_id"]))
        if vec is None:
            continue
        sim = cosine_similarity(qvec, vec)
        for entity in row_entities(table, row) or ("",):
            if sim > best.get(entity, -1.0):
                best[entity] = sim
    return best


def select_rows(
    rows: list[tuple[str, dict]],
    query: str,
    k: int | None,
    budget: int,
    *,
    semantic_scores: dict[str, float] | None = None,
) -> list[tuple[str, dict]]:
    """The rows of the best-matching entities by BM25 (fused with semantic similarity via RRF when provided),
    as many entities as fit in ``budget`` characters, in their original order."""
    docs: dict[str, list[str]] = {}
    for table, row in rows:
        for entity in row_entities(table, row) or ("",):
            docs.setdefault(entity, []).extend(_tokens(row_line(table, row)))
    terms = set(_tokens(query))
    n = len(docs)
    avg = sum(len(d) for d in docs.values()) / max(n, 1)
    df = Counter(t for d in docs.values() for t in set(d) & terms)

    def bm25(entity: str) -> float:
        tf = Counter(docs[entity])
        return sum(
            math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            * tf[t]
            * 2.2
            / (tf[t] + 1.2 * (0.25 + 0.75 * len(docs[entity]) / max(avg, 1)))
            for t in terms
            if tf[t]
        )

    bm25_ranked = sorted((e for e in docs if bm25(e) > 0), key=bm25, reverse=True)
    if semantic_scores:
        sem_ranked = sorted((e for e in docs if semantic_scores.get(e, 0.0) > 0), key=lambda e: semantic_scores[e], reverse=True)
        rrf: dict[str, float] = {}
        for rank, ent in enumerate(bm25_ranked, 1):
            rrf[ent] = rrf.get(ent, 0.0) + 1.0 / (60 + rank)
        for rank, ent in enumerate(sem_ranked, 1):
            rrf[ent] = rrf.get(ent, 0.0) + 1.0 / (60 + rank)
        ranked = sorted(rrf, key=lambda e: rrf[e], reverse=True)
    else:
        ranked = bm25_ranked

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
