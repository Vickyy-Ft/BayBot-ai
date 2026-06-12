from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


ENTITY_CATEGORIES = {
    "file", "project", "app", "location", "website",
    "course", "organization", "folder", "document",
}


@dataclass
class Entity:
    id: str
    category: str
    name: str
    aliases: list[str] = field(default_factory=list)
    properties: dict[str, Any] = field(default_factory=dict)
    frequency: int = 0
    last_used: str | None = None
    created_at: str = ""


class EntityStore:
    """Persistent store for non-person entities (files, projects, apps, etc.)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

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
                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    name TEXT NOT NULL,
                    aliases TEXT NOT NULL,
                    properties TEXT NOT NULL,
                    frequency INTEGER DEFAULT 0,
                    last_used TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name COLLATE NOCASE)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_entities_category ON entities(category)")
            conn.commit()

    def add(
        self,
        category: str,
        name: str,
        *,
        aliases: list[str] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> Entity:
        if category not in ENTITY_CATEGORIES:
            category = "file"
        now = datetime.now(timezone.utc).isoformat()
        entity_id = f"entity_{uuid4()}"
        alias_list = list(aliases or [])
        entity = Entity(
            id=entity_id,
            category=category,
            name=name,
            aliases=alias_list,
            properties=properties or {},
            frequency=0,
            last_used=None,
            created_at=now,
        )
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO entities
                (id, category, name, aliases, properties, frequency, last_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity.id, entity.category, entity.name,
                    json.dumps(entity.aliases), json.dumps(entity.properties),
                    entity.frequency, entity.last_used, entity.created_at,
                ),
            )
            conn.commit()
        return entity

    def resolve(self, name_or_alias: str, *, category: str | None = None) -> Entity | None:
        """Find an entity by name or alias, optionally filtered by category."""
        lowered = name_or_alias.lower().strip()
        with closing(self._connect()) as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM entities WHERE category = ? ORDER BY frequency DESC", (category,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM entities ORDER BY frequency DESC").fetchall()
        for row in rows:
            if str(row["name"]).lower() == lowered:
                return self._row_to_entity(row)
            aliases = [a.lower() for a in json.loads(row["aliases"])]
            if lowered in aliases:
                return self._row_to_entity(row)
        # Partial match fallback.
        for row in rows:
            if lowered in str(row["name"]).lower():
                return self._row_to_entity(row)
            aliases = [a.lower() for a in json.loads(row["aliases"])]
            if any(lowered in a for a in aliases):
                return self._row_to_entity(row)
        return None

    def search(self, query: str, *, category: str | None = None, limit: int = 10) -> list[Entity]:
        lowered = query.lower().strip()
        with closing(self._connect()) as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM entities WHERE category = ? ORDER BY frequency DESC", (category,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM entities ORDER BY frequency DESC").fetchall()
        results: list[Entity] = []
        for row in rows:
            name = str(row["name"]).lower()
            aliases = [a.lower() for a in json.loads(row["aliases"])]
            props = json.loads(row["properties"])
            props_text = " ".join(str(v).lower() for v in props.values())
            if lowered in name or any(lowered in a for a in aliases) or lowered in props_text:
                results.append(self._row_to_entity(row))
                if len(results) >= limit:
                    break
        return results

    def bump_frequency(self, entity_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE entities SET frequency = frequency + 1, last_used = ? WHERE id = ?",
                (now, entity_id),
            )
            conn.commit()

    def list_by_category(self, category: str, *, limit: int = 20) -> list[Entity]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM entities WHERE category = ? ORDER BY frequency DESC LIMIT ?",
                (category, limit),
            ).fetchall()
        return [self._row_to_entity(row) for row in rows]

    def list_all(self, *, limit: int = 50) -> list[Entity]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM entities ORDER BY frequency DESC, last_used DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_entity(row) for row in rows]

    def delete(self, entity_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM entities WHERE id = ?", (entity_id,))
            conn.commit()
            return cur.rowcount > 0

    def count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])

    def _row_to_entity(self, row: sqlite3.Row) -> Entity:
        return Entity(
            id=str(row["id"]),
            category=str(row["category"]),
            name=str(row["name"]),
            aliases=json.loads(row["aliases"]),
            properties=json.loads(row["properties"]),
            frequency=int(row["frequency"]),
            last_used=row["last_used"],
            created_at=str(row["created_at"]),
        )
