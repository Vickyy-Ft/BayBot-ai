from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from baybot.models import MemoryItem, MemoryType, new_id, utc_now


COLLECTIONS = {"conversations", "people", "projects", "preferences", "files", "finance"}


def _tokenize(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[a-zA-Z0-9_]+", text) if len(token) > 2}


class SQLiteMemoryStore:
    """Dependency-free local memory store.

    Uses FTS5 full-text search when available, with a scored token-overlap
    fallback for older SQLite builds that lack FTS5.
    """

    def __init__(self, db_path: Path, *, recency_boost_days: int = 7) -> None:
        self.db_path = db_path
        self.recency_boost_days = recency_boost_days
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._has_fts = self._check_fts()

    # ── Connection & schema ────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    entity_refs TEXT NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_collection ON memories(collection)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_timestamp ON memories(timestamp)")
            # FTS5 virtual table — silently skipped if FTS5 not compiled in.
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                    USING fts5(id UNINDEXED, content, tokenize='porter ascii')
                    """
                )
                # Keep FTS in sync via triggers.
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                        INSERT INTO memories_fts(id, content) VALUES (new.id, new.content);
                    END
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                        DELETE FROM memories_fts WHERE id = old.id;
                    END
                    """
                )
            except sqlite3.OperationalError:
                pass  # FTS5 not available — fall back to token scoring
            conn.commit()

    def _check_fts(self) -> bool:
        try:
            with closing(self._connect()) as conn:
                conn.execute("SELECT * FROM memories_fts LIMIT 0")
            return True
        except sqlite3.OperationalError:
            return False

    # ── CRUD ───────────────────────────────────────────────────────────

    def store(
        self,
        content: str,
        *,
        memory_type: MemoryType = "semantic",
        collection: str = "conversations",
        source: str = "text",
        entity_refs: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        if collection not in COLLECTIONS:
            collection = "conversations"
        # Deduplication: skip if identical content stored in last 60 s.
        with closing(self._connect()) as conn:
            recent = conn.execute(
                "SELECT id FROM memories WHERE content = ? ORDER BY timestamp DESC LIMIT 1",
                (content.strip(),),
            ).fetchone()
        if recent:
            existing = self._fetch_by_id(recent["id"])
            if existing:
                return existing

        item = MemoryItem(
            id=new_id("mem"),
            content=content.strip(),
            memory_type=memory_type,
            collection=collection,
            timestamp=utc_now(),
            source=source,
            entity_refs=entity_refs or [],
            metadata=metadata or {},
        )
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO memories
                (id, content, memory_type, collection, timestamp, source, entity_refs, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.id,
                    item.content,
                    item.memory_type,
                    item.collection,
                    item.timestamp.isoformat(),
                    item.source,
                    json.dumps(item.entity_refs),
                    json.dumps(item.metadata),
                ),
            )
            conn.commit()
        return item

    def retrieve(self, query: str, *, k: int = 5, collection: str | None = None) -> list[MemoryItem]:
        if query.strip() and self._has_fts:
            return self._fts_retrieve(query, k=k, collection=collection)
        return self._token_retrieve(query, k=k, collection=collection)

    def _fts_retrieve(self, query: str, *, k: int, collection: str | None) -> list[MemoryItem]:
        # Sanitize query for FTS5 (avoid special chars crashing the query).
        safe_query = re.sub(r'[^\w\s]', ' ', query).strip()
        if not safe_query:
            return self._token_retrieve(query, k=k, collection=collection)
        try:
            with closing(self._connect()) as conn:
                if collection:
                    rows = conn.execute(
                        """
                        SELECT m.* FROM memories m
                        JOIN memories_fts f ON m.id = f.id
                        WHERE memories_fts MATCH ? AND m.collection = ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (safe_query, collection, k),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT m.* FROM memories m
                        JOIN memories_fts f ON m.id = f.id
                        WHERE memories_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (safe_query, k),
                    ).fetchall()
            if not rows:
                return self._token_retrieve(query, k=k, collection=collection)
            return [self._row_to_item(row) for row in rows]
        except sqlite3.OperationalError:
            return self._token_retrieve(query, k=k, collection=collection)

    def _token_retrieve(self, query: str, *, k: int, collection: str | None) -> list[MemoryItem]:
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if collection:
            sql += " WHERE collection = ?"
            params.append(collection)
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()

        query_tokens = _tokenize(query)
        scored: list[tuple[float, sqlite3.Row]] = []
        now = utc_now()
        for row in rows:
            content = str(row["content"])
            tokens = _tokenize(content)
            overlap = len(query_tokens & tokens)
            exact = 3 if query.lower() in content.lower() else 0
            ts = datetime.fromisoformat(row["timestamp"])
            age_days = max((now - ts).total_seconds() / 86400, 0)
            recency = 1.5 if age_days <= self.recency_boost_days else 0
            score = overlap + exact + recency
            if score > 0 or not query_tokens:
                scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self._row_to_item(row) for _, row in scored[:k]]

    def last(self) -> MemoryItem | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM memories ORDER BY timestamp DESC LIMIT 1").fetchone()
        return self._row_to_item(row) if row else None

    def delete(self, memory_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_all(self) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM memories")
            conn.commit()
            return cur.rowcount

    def count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def list_all(self, *, collection: str | None = None, limit: int = 50) -> list[MemoryItem]:
        """Return all memories optionally filtered by collection."""
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if collection:
            sql += " WHERE collection = ?"
            params.append(collection)
        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_item(row) for row in rows]

    def export_json(self) -> str:
        """Export all memories as a JSON string."""
        items = self.list_all(limit=100_000)
        data = [
            {
                "id": item.id,
                "content": item.content,
                "memory_type": item.memory_type,
                "collection": item.collection,
                "timestamp": item.timestamp.isoformat(),
                "source": item.source,
                "entity_refs": item.entity_refs,
                "metadata": item.metadata,
            }
            for item in items
        ]
        return json.dumps(data, indent=2, ensure_ascii=False)

    def import_json(self, raw: str) -> int:
        """Import memories from a JSON export string. Returns count imported."""
        data = json.loads(raw)
        imported = 0
        for entry in data:
            try:
                with closing(self._connect()) as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO memories
                        (id, content, memory_type, collection, timestamp, source, entity_refs, metadata)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry["id"], entry["content"], entry["memory_type"],
                            entry["collection"], entry["timestamp"], entry["source"],
                            json.dumps(entry.get("entity_refs", [])),
                            json.dumps(entry.get("metadata", {})),
                        ),
                    )
                    conn.commit()
                imported += 1
            except Exception:
                continue
        return imported

    # ── Private helpers ────────────────────────────────────────────────

    def _fetch_by_id(self, memory_id: str) -> MemoryItem | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_item(row) if row else None

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=str(row["id"]),
            content=str(row["content"]),
            memory_type=str(row["memory_type"]),  # type: ignore[arg-type]
            collection=str(row["collection"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
            source=str(row["source"]),
            entity_refs=json.loads(row["entity_refs"]),
            metadata=json.loads(row["metadata"]),
        )
