from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from baybot.config import NotificationsConfig


class NotificationSystem:
    def __init__(self, config: NotificationsConfig, log_path: Path) -> None:
        self.config = config
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def send(self, title: str, body: str, tag: str = "general") -> bool:
        self._log(title, body, tag)
        if not self.config.enabled:
            return False
        try:
            from plyer import notification  # type: ignore

            notification.notify(title=title, message=body, timeout=8, app_name="Baybot")
            return True
        except Exception:
            return False

    def _log(self, title: str, body: str, tag: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{ts}\t{tag}\t{title}\t{body}\n")
