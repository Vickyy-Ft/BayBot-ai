from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import ActionRecord


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class ActionLedger:
    """Append-only local audit trail for every tool action Baybot plans or runs."""

    def __init__(self, audit_log: Path, action_log: Path) -> None:
        self.audit_log = audit_log
        self.action_log = action_log
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        self.action_log.parent.mkdir(parents=True, exist_ok=True)

    def record(self, record: ActionRecord) -> None:
        payload = asdict(record)
        line = json.dumps(payload, default=_json_default, ensure_ascii=True)
        for path in [self.audit_log, self.action_log]:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.action_log.exists():
            return []
        lines = self.action_log.read_text(encoding="utf-8").splitlines()
        items: list[dict[str, Any]] = []
        for line in reversed(lines[-limit:]):
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return items

    def summarize_recent(self, limit: int = 10) -> str:
        items = self.recent(limit)
        if not items:
            return "No actions have been recorded yet."
        rows = []
        for item in items:
            rows.append(
                f"- {item.get('timestamp', '')}: {item.get('agent')} "
                f"{item.get('tool')} -> {item.get('status')}"
            )
        return "\n".join(rows)
