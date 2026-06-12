from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PassiveIntelligenceService:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def observe(self, kind: str, detail: str, metadata: dict[str, Any] | None = None) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO observations (ts, kind, detail, metadata) VALUES (?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(),
                    kind,
                    detail,
                    json.dumps(metadata or {}),
                ),
            )
            conn.commit()

    def insights(self, *, limit: int = 5) -> list[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT kind, detail, COUNT(*) AS n
                FROM observations
                GROUP BY kind, detail
                ORDER BY n DESC, MAX(ts) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        insights = []
        for row in rows:
            if int(row["n"]) > 1:
                insights.append(f"Repeated {row['kind']}: {row['detail']} ({row['n']} times)")
            else:
                insights.append(f"Recent {row['kind']}: {row['detail']}")
        return insights
