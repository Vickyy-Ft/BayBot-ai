from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


@dataclass
class Transaction:
    id: str
    amount: float
    category: str
    description: str
    timestamp: datetime


class FinanceStore:
    CATEGORIES = {"food", "transport", "utilities", "education", "misc"}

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
                CREATE TABLE IF NOT EXISTS transactions (
                    id TEXT PRIMARY KEY,
                    amount REAL NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_transactions_timestamp ON transactions(timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category)"
            )
            conn.commit()

    def add(
        self,
        *,
        amount: float,
        category: str,
        description: str,
        timestamp: datetime | None = None,
    ) -> Transaction:
        if category not in self.CATEGORIES:
            category = "misc"
        tx = Transaction(
            id=str(uuid4()),
            amount=amount,
            category=category,
            description=description.strip() or "expense",
            timestamp=timestamp or datetime.now(timezone.utc),
        )
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO transactions (id, amount, category, description, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tx.id, tx.amount, tx.category, tx.description, tx.timestamp.isoformat()),
            )
            conn.commit()
        return tx

    def summary_by_category(self) -> dict[str, float]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT category, SUM(amount) AS total FROM transactions GROUP BY category"
            ).fetchall()
        return {str(row["category"]): float(row["total"]) for row in rows}

    def total(self) -> float:
        with closing(self._connect()) as conn:
            value = conn.execute("SELECT COALESCE(SUM(amount), 0) FROM transactions").fetchone()[0]
        return float(value)
