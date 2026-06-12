from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

from baybot.config import ScheduleConfig
from baybot.services.notifications import NotificationSystem
from baybot.services.system_health import SystemHealthService

logger = logging.getLogger(__name__)


class CalendarReminderPoller:
    """Polls CalendarService for upcoming events and fires desktop reminders.

    Designed to run inside the BaybotScheduler loop. It avoids duplicate
    notifications by tracking fired event IDs in an in-memory set, uses a
    last-known-good cache when the API is unreachable, and logs stale-data
    warnings to the notification log.
    """

    def __init__(
        self,
        notifications: NotificationSystem,
        lead_time_min: int = 10,
    ) -> None:
        self.notifications = notifications
        self.lead_time_min = lead_time_min

        # in-memory dedup: set of event IDs already notified this session
        self._notified: set[str] = set()

        # last successful fetch
        self._cache: list[dict] = []
        self._cache_stale: bool = False

    # ------------------------------------------------------------------
    # Public API consumed by BaybotScheduler
    # ------------------------------------------------------------------

    def poll(self, calendar_service: object | None) -> None:  # noqa: ANN001
        """Fetch events and fire any due reminders.

        ``calendar_service`` is a ``CalendarService`` instance or ``None``
        (when Google Calendar is not configured).
        """
        if calendar_service is None:
            return

        events = self._fetch_events(calendar_service)
        now = datetime.now(timezone.utc)
        window_end = now + timedelta(minutes=self.lead_time_min)

        for event in events:
            start_str = (
                event.get("start", {}).get("dateTime")
                or event.get("start", {}).get("date")
            )
            if not start_str:
                continue

            try:
                start_dt = datetime.fromisoformat(start_str)
            except ValueError:
                continue

            # Normalise to UTC-aware for comparison
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=timezone.utc)

            event_id = event.get("id") or start_str  # fallback key when no id
            summary = event.get("summary") or "(no title)"

            # Only notify if the event starts within the lead-time window
            # and we haven't already notified for it.
            if now <= start_dt <= window_end and event_id not in self._notified:
                minutes_away = int((start_dt - now).total_seconds() / 60)
                title = f"Upcoming: {summary}"
                body_prefix = "[stale data] " if self._cache_stale else ""
                body = f"{body_prefix}Starting in ~{minutes_away} min"
                self.notifications.send(title, body, tag="calendar_reminder")
                self._notified.add(event_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_events(self, calendar_service: object) -> list[dict]:
        """Fetch next 24 h of events; fall back to cache on failure."""
        try:
            events: list[dict] = calendar_service.upcoming(days=1)  # type: ignore[attr-defined]
            self._cache = events
            self._cache_stale = False
            return events
        except Exception as exc:
            logger.warning("Calendar API unavailable (%s); using cached data.", exc)
            if self._cache_stale is False and self._cache:
                # First failure after a successful fetch — notify user once
                self.notifications.send(
                    "Baybot Calendar",
                    "Google Calendar is unreachable. Showing cached events.",
                    tag="calendar_stale",
                )
            self._cache_stale = True
            return self._cache


class BaybotScheduler:
    def __init__(
        self,
        config: ScheduleConfig,
        notifications: NotificationSystem,
        health: SystemHealthService,
        calendar_service: object | None = None,
    ) -> None:
        self.config = config
        self.notifications = notifications
        self.health = health
        self.calendar_service = calendar_service
        self._running = False
        self._thread: threading.Thread | None = None
        self._callbacks: dict[str, Callable[[], str]] = {}
        self._last_run: dict[str, str] = {}

        lead_time = getattr(config, "calendar_lead_time_min", None)
        if lead_time is None:
            # fall back: try notifications config path (not directly available here,
            # so default to 10 if config doesn't carry it)
            lead_time = 10
        self._poller = CalendarReminderPoller(notifications, lead_time_min=lead_time)

    def set_callback(self, name: str, callback: Callable[[], str]) -> None:
        self._callbacks[name] = callback

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        next_health = 0.0
        next_calendar_poll = 0.0
        while self._running:
            now = datetime.now()
            minute_key = now.strftime("%Y-%m-%d %H:%M")
            current = now.strftime("%H:%M")
            self._maybe_run("morning", current == self.config.morning_briefing, minute_key)
            self._maybe_run("evening", current == self.config.evening_summary, minute_key)

            if time.time() >= next_health:
                for alert in self.health.alerts():
                    self.notifications.send("Baybot system health", alert, tag="health")
                next_health = time.time() + max(self.config.health_check_seconds, 60)

            if time.time() >= next_calendar_poll:
                try:
                    self._poller.poll(self.calendar_service)
                except Exception:
                    logger.exception("Unexpected error in calendar reminder poll")
                poll_interval_s = max(
                    self.config.calendar_poll_interval_min * 60, 60
                )
                next_calendar_poll = time.time() + poll_interval_s

            time.sleep(5)

    def _maybe_run(self, name: str, condition: bool, minute_key: str) -> None:
        if not condition or self._last_run.get(name) == minute_key:
            return
        self._last_run[name] = minute_key
        callback = self._callbacks.get(name)
        body = callback() if callback else f"{name.title()} briefing is due."
        self.notifications.send(f"Baybot {name}", body, tag=name)
