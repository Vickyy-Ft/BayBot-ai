from __future__ import annotations

import os
import platform
import subprocess
import threading
import time
from pathlib import Path

from baybot.config import StudyModeConfig
from baybot.services.notifications import NotificationSystem


class StudyModeService:
    def __init__(self, config: StudyModeConfig, notifications: NotificationSystem) -> None:
        self.config = config
        self.notifications = notifications
        self._running = False
        self._thread: threading.Thread | None = None

    def activate(self) -> str:
        closed = []
        for app in self.config.distraction_apps:
            try:
                self._close_app(app)
                closed.append(app)
            except Exception:
                continue
        opened = []
        for material in self.config.study_materials:
            try:
                self._open(material)
                opened.append(material)
            except Exception:
                continue
        self._start_timer()
        parts = ["Study mode activated."]
        if closed:
            parts.append("Closed: " + ", ".join(closed))
        if opened:
            parts.append("Opened: " + ", ".join(opened))
        parts.append(
            f"Pomodoro: {self.config.pomodoro_work_min} min work / "
            f"{self.config.pomodoro_break_min} min break."
        )
        self.notifications.send("Baybot study mode", " ".join(parts), tag="study")
        return " ".join(parts)

    def deactivate(self) -> str:
        self._running = False
        self.notifications.send("Baybot study mode", "Study mode stopped.", tag="study")
        return "Study mode stopped."

    def _start_timer(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._timer_loop, daemon=True)
        self._thread.start()

    def _timer_loop(self) -> None:
        while self._running:
            self.notifications.send("Pomodoro", "Focus session started.", tag="study")
            if not self._sleep_minutes(self.config.pomodoro_work_min):
                return
            self.notifications.send("Pomodoro", "Break time.", tag="study")
            if not self._sleep_minutes(self.config.pomodoro_break_min):
                return

    def _sleep_minutes(self, minutes: int) -> bool:
        end = time.time() + max(minutes, 1) * 60
        while self._running and time.time() < end:
            time.sleep(1)
        return self._running

    def _close_app(self, app: str) -> None:
        if platform.system() == "Windows":
            subprocess.run(
                ["taskkill", "/IM", app if app.endswith(".exe") else f"{app}.exe", "/F"],
                capture_output=True,
                timeout=10,
            )
        else:
            subprocess.run(["pkill", "-f", app], capture_output=True, timeout=10)

    def _open(self, target: str) -> None:
        if platform.system() == "Windows":
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(Path(target).expanduser())])
