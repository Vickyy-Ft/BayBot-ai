from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BaybotPaths:
    home: Path
    config: Path
    credentials: Path
    db: Path
    logs: Path
    chroma: Path
    faiss: Path
    finance_db: Path
    memory_db: Path
    contacts_db: Path
    entities_db: Path
    audit_log: Path
    action_log: Path
    error_log: Path
    notification_log: Path

    def ensure(self) -> None:
        for path in [self.home, self.credentials, self.db, self.logs, self.chroma, self.faiss]:
            path.mkdir(parents=True, exist_ok=True)


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value))))


def get_paths() -> BaybotPaths:
    home = expand_path(os.environ.get("BAYBOT_HOME", "~/.baybot"))
    logs = home / "logs"
    db = home / "db"
    return BaybotPaths(
        home=home,
        config=home / "config.yaml",
        credentials=home / "credentials",
        db=db,
        logs=logs,
        chroma=db / "chroma",
        faiss=db / "faiss",
        finance_db=db / "finance.db",
        memory_db=db / "memory.sqlite",
        contacts_db=db / "contacts.sqlite",
        entities_db=db / "entities.sqlite",
        audit_log=logs / "audit.log",
        action_log=logs / "actions.log",
        error_log=logs / "errors.log",
        notification_log=logs / "notifications.log",
    )
