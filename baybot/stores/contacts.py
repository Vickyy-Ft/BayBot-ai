from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass
class Contact:
    id: str
    name: str
    email: str | None = None
    phone: str | None = None
    organization: str | None = None
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    frequency: int = 0
    last_used: str | None = None
    created_at: str = ""


class ContactStore:
    """Persistent SQLite contact database with fuzzy name/alias resolution."""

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
                CREATE TABLE IF NOT EXISTS contacts (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT,
                    phone TEXT,
                    organization TEXT,
                    aliases TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    frequency INTEGER DEFAULT 0,
                    last_used TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_contacts_name ON contacts(name COLLATE NOCASE)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_contacts_email ON contacts(email)")
            conn.commit()

    # ── CRUD ───────────────────────────────────────────────────────────

    def add(
        self,
        name: str,
        *,
        email: str | None = None,
        phone: str | None = None,
        organization: str | None = None,
        aliases: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Contact:
        """Add a new contact. Auto-generates aliases from name parts."""
        now = datetime.now(timezone.utc).isoformat()
        contact_id = f"contact_{uuid4()}"
        # Build alias list: always include name parts.
        alias_list = list(aliases or [])
        for part in name.split():
            if part not in alias_list and len(part) > 1:
                alias_list.append(part)
        # Deduplicate while preserving order.
        seen: set[str] = set()
        unique_aliases: list[str] = []
        for a in alias_list:
            low = a.lower()
            if low not in seen:
                seen.add(low)
                unique_aliases.append(a)

        contact = Contact(
            id=contact_id,
            name=name,
            email=email,
            phone=phone,
            organization=organization,
            aliases=unique_aliases,
            metadata=metadata or {},
            frequency=0,
            last_used=None,
            created_at=now,
        )
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO contacts
                (id, name, email, phone, organization, aliases, metadata, frequency, last_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    contact.id, contact.name, contact.email, contact.phone,
                    contact.organization, json.dumps(contact.aliases),
                    json.dumps(contact.metadata), contact.frequency,
                    contact.last_used, contact.created_at,
                ),
            )
            conn.commit()
        return contact

    def find_by_name(self, name: str) -> list[Contact]:
        """Find contacts whose name or alias matches (case-insensitive)."""
        lowered = name.lower().strip()
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM contacts").fetchall()
        matches: list[Contact] = []
        for row in rows:
            row_name = str(row["name"]).lower()
            row_aliases = [a.lower() for a in json.loads(row["aliases"])]
            if (
                row_name == lowered
                or lowered in row_aliases
                or row_name.startswith(lowered)
                or any(a.startswith(lowered) for a in row_aliases)
            ):
                matches.append(self._row_to_contact(row))
        # Sort: exact match first, then by frequency desc.
        matches.sort(key=lambda c: (
            0 if c.name.lower() == lowered else (1 if lowered in [a.lower() for a in c.aliases] else 2),
            -c.frequency,
        ))
        return matches

    def find_by_email(self, email: str) -> Contact | None:
        """Find a contact by exact email address."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM contacts WHERE email = ? COLLATE NOCASE", (email,)
            ).fetchone()
        return self._row_to_contact(row) if row else None

    def resolve(self, identifier: str) -> list[Contact]:
        """Resolve a name, alias, email, or phone to matching contacts.
        
        Returns a list because multiple contacts may match an alias.
        """
        identifier = identifier.strip()
        # Try exact email first.
        if "@" in identifier:
            contact = self.find_by_email(identifier)
            return [contact] if contact else []
        # Try phone.
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM contacts WHERE phone = ?", (identifier,)
            ).fetchone()
        if row:
            return [self._row_to_contact(row)]
        # Try name/alias.
        return self.find_by_name(identifier)

    def update(self, contact_id: str, **fields: Any) -> Contact | None:
        """Update specific fields of a contact."""
        allowed = {"name", "email", "phone", "organization", "aliases", "metadata"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get(contact_id)
        with closing(self._connect()) as conn:
            for key, value in updates.items():
                if key in ("aliases",):
                    value = json.dumps(value)
                elif key in ("metadata",):
                    value = json.dumps(value)
                conn.execute(f"UPDATE contacts SET {key} = ? WHERE id = ?", (value, contact_id))
            conn.commit()
        return self.get(contact_id)

    def get(self, contact_id: str) -> Contact | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM contacts WHERE id = ?", (contact_id,)).fetchone()
        return self._row_to_contact(row) if row else None

    def delete(self, contact_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM contacts WHERE id = ?", (contact_id,))
            conn.commit()
            return cur.rowcount > 0

    def bump_frequency(self, contact_id: str) -> None:
        """Increment frequency and update last_used timestamp."""
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE contacts SET frequency = frequency + 1, last_used = ? WHERE id = ?",
                (now, contact_id),
            )
            conn.commit()

    def suggest(self, prefix: str, *, limit: int = 5) -> list[Contact]:
        """Auto-suggest contacts by prefix, ranked by frequency and recency."""
        lowered = prefix.lower().strip()
        if not lowered:
            return self.list_all(limit=limit)
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM contacts ORDER BY frequency DESC, last_used DESC").fetchall()
        results: list[Contact] = []
        for row in rows:
            name_lower = str(row["name"]).lower()
            aliases_lower = [a.lower() for a in json.loads(row["aliases"])]
            if name_lower.startswith(lowered) or any(a.startswith(lowered) for a in aliases_lower):
                results.append(self._row_to_contact(row))
                if len(results) >= limit:
                    break
        return results

    def list_all(self, *, limit: int = 50) -> list[Contact]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM contacts ORDER BY frequency DESC, last_used DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_contact(row) for row in rows]

    def count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0])

    def export_json(self) -> str:
        contacts = self.list_all(limit=100_000)
        data = [
            {
                "id": c.id, "name": c.name, "email": c.email, "phone": c.phone,
                "organization": c.organization, "aliases": c.aliases,
                "metadata": c.metadata, "frequency": c.frequency,
                "last_used": c.last_used, "created_at": c.created_at,
            }
            for c in contacts
        ]
        return json.dumps(data, indent=2, ensure_ascii=False)

    def import_json(self, raw: str) -> int:
        data = json.loads(raw)
        imported = 0
        for entry in data:
            try:
                with closing(self._connect()) as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO contacts
                        (id, name, email, phone, organization, aliases, metadata, frequency, last_used, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry["id"], entry["name"], entry.get("email"),
                            entry.get("phone"), entry.get("organization"),
                            json.dumps(entry.get("aliases", [])),
                            json.dumps(entry.get("metadata", {})),
                            entry.get("frequency", 0), entry.get("last_used"),
                            entry.get("created_at", ""),
                        ),
                    )
                    conn.commit()
                imported += 1
            except Exception:
                continue
        return imported

    def _row_to_contact(self, row: sqlite3.Row) -> Contact:
        return Contact(
            id=str(row["id"]),
            name=str(row["name"]),
            email=row["email"],
            phone=row["phone"],
            organization=row["organization"],
            aliases=json.loads(row["aliases"]),
            metadata=json.loads(row["metadata"]),
            frequency=int(row["frequency"]),
            last_used=row["last_used"],
            created_at=str(row["created_at"]),
        )
