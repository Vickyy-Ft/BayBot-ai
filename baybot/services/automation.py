from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Workflow:
    id: int
    name: str
    trigger: str
    action: str
    payload: dict[str, Any]


class AutomationService:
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
                CREATE TABLE IF NOT EXISTS workflows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    trigger TEXT NOT NULL,
                    action TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_workflow(self, name: str, trigger: str, action: str, payload: dict[str, Any]) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO workflows (name, trigger, action, payload) VALUES (?, ?, ?, ?)",
                (name, trigger, action, json.dumps(payload)),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_workflows(self) -> list[Workflow]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM workflows ORDER BY id DESC").fetchall()
        return [
            Workflow(
                id=int(row["id"]),
                name=str(row["name"]),
                trigger=str(row["trigger"]),
                action=str(row["action"]),
                payload=json.loads(row["payload"]),
            )
            for row in rows
        ]

    def scrape_page_text(self, url: str) -> str:
        from playwright.sync_api import sync_playwright  # type: ignore

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, wait_until="networkidle", timeout=30000)
            text = page.locator("body").inner_text(timeout=10000)
            browser.close()
            return text

    def watch_folder_available(self) -> bool:
        try:
            import watchdog.observers  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False

    def clipboard_read(self) -> str:
        try:
            from plyer import clipboard  # type: ignore
            return str(clipboard.get() or "")
        except Exception:
            # Fallback for Windows
            import subprocess
            return subprocess.check_output("powershell Get-Clipboard", shell=True, text=True).strip()

    def clipboard_write(self, text: str) -> None:
        try:
            from plyer import clipboard  # type: ignore
            clipboard.copy(text)
        except Exception:
            # Fallback for Windows
            import subprocess
            subprocess.run("clip", input=text, text=True, shell=True)

    def download_file(self, url: str, destination: Path) -> Path:
        import urllib.request
        destination.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(destination))
        return destination

    def cron_available(self) -> bool:
        try:
            import apscheduler  # type: ignore  # noqa: F401
            return True
        except ImportError:
            return False
