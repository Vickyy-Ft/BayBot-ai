"""Unit tests for calendar reminder polling (Req 10 AC4, AC5; Req 24 AC1, AC2)."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from baybot.config import NotificationsConfig, ScheduleConfig
from baybot.services.notifications import NotificationSystem
from baybot.services.scheduler import CalendarReminderPoller
from tests.helpers import temp_path


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _notif_system(root: Path) -> NotificationSystem:
    """Return a NotificationSystem that logs but never pops desktop windows."""
    return NotificationSystem(
        NotificationsConfig(enabled=False),
        root / "notifications.log",
    )


def _event(*, minutes_from_now: float, event_id: str = "evt-1", summary: str = "Test Meeting") -> dict:
    """Build a minimal Google Calendar event dict."""
    start = datetime.now(timezone.utc) + timedelta(minutes=minutes_from_now)
    return {
        "id": event_id,
        "summary": summary,
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": (start + timedelta(hours=1)).isoformat()},
    }


class _FakeCalendarService:
    """Minimal stand-in for CalendarService."""

    def __init__(self, events: list[dict]) -> None:
        self._events = events
        self.call_count = 0

    def upcoming(self, *, days: int = 1, limit: int = 100) -> list[dict]:
        self.call_count += 1
        return list(self._events)


class _FailingCalendarService:
    """CalendarService that always raises (simulates API outage)."""

    def upcoming(self, **kwargs: object) -> list[dict]:  # noqa: ANN003
        raise RuntimeError("API unavailable")


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCalendarReminderPollerFiresOnTime(unittest.TestCase):
    """Req 10 AC4 – reminder fires when event is within lead time."""

    def setUp(self) -> None:
        self.root = temp_path()
        self.notif = _notif_system(self.root)
        self.poller = CalendarReminderPoller(self.notif, lead_time_min=10)

    def test_fires_notification_for_imminent_event(self) -> None:
        """Event starting in 5 min (within 10-min lead time) → notification sent."""
        svc = _FakeCalendarService([_event(minutes_from_now=5)])
        self.poller.poll(svc)

        log = (self.root / "notifications.log").read_text()
        self.assertIn("Test Meeting", log)
        self.assertIn("calendar_reminder", log)

    def test_does_not_fire_for_distant_event(self) -> None:
        """Event starting in 60 min (outside lead time) → no notification."""
        svc = _FakeCalendarService([_event(minutes_from_now=60)])
        self.poller.poll(svc)

        log_path = self.root / "notifications.log"
        if log_path.exists():
            log = log_path.read_text()
            self.assertNotIn("calendar_reminder", log)

    def test_fires_for_event_exactly_at_lead_time_boundary(self) -> None:
        """Event starting in exactly lead_time_min minutes → notification sent."""
        svc = _FakeCalendarService([_event(minutes_from_now=10)])
        self.poller.poll(svc)

        log = (self.root / "notifications.log").read_text()
        self.assertIn("calendar_reminder", log)

    def test_does_not_fire_for_past_event(self) -> None:
        """Event that already started → no notification."""
        svc = _FakeCalendarService([_event(minutes_from_now=-5)])
        self.poller.poll(svc)

        log_path = self.root / "notifications.log"
        if log_path.exists():
            log = log_path.read_text()
            self.assertNotIn("calendar_reminder", log)

    def test_notification_logged_to_file(self) -> None:
        """Req 24 AC2 – notification is written to notifications.log."""
        svc = _FakeCalendarService([_event(minutes_from_now=3, summary="Important Call")])
        self.poller.poll(svc)

        log = (self.root / "notifications.log").read_text()
        self.assertIn("Important Call", log)


class TestCalendarReminderPollerNoDuplicates(unittest.TestCase):
    """No duplicate notification for the same event across multiple poll cycles."""

    def setUp(self) -> None:
        self.root = temp_path()
        self.notif = _notif_system(self.root)
        self.poller = CalendarReminderPoller(self.notif, lead_time_min=10)

    def test_second_poll_does_not_duplicate_notification(self) -> None:
        """Same event polled twice → only one notification logged."""
        evt = _event(minutes_from_now=5, event_id="unique-id-1")
        svc = _FakeCalendarService([evt])

        self.poller.poll(svc)
        self.poller.poll(svc)

        log = (self.root / "notifications.log").read_text()
        # Count calendar_reminder occurrences
        occurrences = log.count("calendar_reminder")
        self.assertEqual(occurrences, 1, "Event should only be notified once")

    def test_different_events_each_get_a_notification(self) -> None:
        """Two distinct events in lead time → two separate notifications."""
        svc = _FakeCalendarService([
            _event(minutes_from_now=5, event_id="evt-a", summary="Meeting A"),
            _event(minutes_from_now=8, event_id="evt-b", summary="Meeting B"),
        ])
        self.poller.poll(svc)

        log = (self.root / "notifications.log").read_text()
        self.assertIn("Meeting A", log)
        self.assertIn("Meeting B", log)
        self.assertEqual(log.count("calendar_reminder"), 2)

    def test_notified_set_populated_after_poll(self) -> None:
        """Internal dedup set is updated after firing."""
        svc = _FakeCalendarService([_event(minutes_from_now=5, event_id="dedup-1")])
        self.poller.poll(svc)
        self.assertIn("dedup-1", self.poller._notified)


class TestCalendarReminderPollerAPIFailure(unittest.TestCase):
    """Req 10 AC5 – graceful fallback when CalendarService raises."""

    def setUp(self) -> None:
        self.root = temp_path()
        self.notif = _notif_system(self.root)
        self.poller = CalendarReminderPoller(self.notif, lead_time_min=10)

    def test_no_exception_raised_when_api_fails(self) -> None:
        """poll() must not propagate exceptions from the calendar API."""
        svc = _FailingCalendarService()
        try:
            self.poller.poll(svc)  # should not raise
        except Exception as exc:
            self.fail(f"poll() raised unexpectedly: {exc}")

    def test_stale_cache_used_when_api_fails(self) -> None:
        """After a successful fetch, API failure uses cached events."""
        # Prime the cache with one imminent event
        good_svc = _FakeCalendarService([_event(minutes_from_now=5, event_id="cached-evt")])
        self.poller.poll(good_svc)

        # Now mark the notified set clean so we can detect a second fire
        self.poller._notified.clear()

        # API fails on next poll → should fall back to cache
        self.poller.poll(_FailingCalendarService())

        log = (self.root / "notifications.log").read_text()
        # The stale-cache notification for the event should appear
        self.assertIn("calendar_reminder", log)

    def test_stale_flag_set_on_api_failure(self) -> None:
        """Internal stale flag is set when the API fails."""
        # Prime cache first
        good_svc = _FakeCalendarService([_event(minutes_from_now=5)])
        self.poller.poll(good_svc)
        self.assertFalse(self.poller._cache_stale)

        self.poller.poll(_FailingCalendarService())
        self.assertTrue(self.poller._cache_stale)

    def test_stale_notification_logged_on_first_failure(self) -> None:
        """A 'stale data' warning notification is logged on first API failure after a good fetch."""
        good_svc = _FakeCalendarService([_event(minutes_from_now=5)])
        self.poller.poll(good_svc)

        # clear notified so stale event triggers again
        self.poller._notified.clear()
        self.poller.poll(_FailingCalendarService())

        log = (self.root / "notifications.log").read_text()
        self.assertIn("calendar_stale", log)

    def test_empty_result_when_no_cache_and_api_fails(self) -> None:
        """With no prior cache and API failure, nothing is notified (no crash)."""
        self.poller.poll(_FailingCalendarService())
        # No notification should be generated (no cache to serve)
        log_path = self.root / "notifications.log"
        if log_path.exists():
            log = log_path.read_text()
            self.assertNotIn("calendar_reminder", log)

    def test_stale_body_prefix_in_notification(self) -> None:
        """When using stale cache, the notification body contains '[stale data]'."""
        good_svc = _FakeCalendarService([_event(minutes_from_now=5, event_id="stale-body-evt")])
        self.poller.poll(good_svc)
        # clear notified so it fires again on stale path
        self.poller._notified.clear()

        self.poller.poll(_FailingCalendarService())

        log = (self.root / "notifications.log").read_text()
        self.assertIn("[stale data]", log)


class TestCalendarPollerNoService(unittest.TestCase):
    """poll() with calendar_service=None is a no-op (graceful when not configured)."""

    def test_none_service_does_not_raise(self) -> None:
        root = temp_path()
        poller = CalendarReminderPoller(_notif_system(root), lead_time_min=10)
        poller.poll(None)  # should silently return
        self.assertFalse((root / "notifications.log").exists())


class TestBaybotSchedulerIntegration(unittest.TestCase):
    """BaybotScheduler wires CalendarReminderPoller correctly."""

    def test_scheduler_accepts_calendar_service(self) -> None:
        from baybot.services.scheduler import BaybotScheduler
        from baybot.services.system_health import SystemHealthService

        root = temp_path()
        config = ScheduleConfig(calendar_poll_interval_min=5)
        notif = _notif_system(root)
        health = SystemHealthService()
        svc = _FakeCalendarService([])

        scheduler = BaybotScheduler(config, notif, health, calendar_service=svc)
        # Poller should be initialized
        self.assertIsNotNone(scheduler._poller)

    def test_calendar_poll_interval_min_in_config(self) -> None:
        """ScheduleConfig has calendar_poll_interval_min defaulting to 5."""
        cfg = ScheduleConfig()
        self.assertEqual(cfg.calendar_poll_interval_min, 5)


if __name__ == "__main__":
    unittest.main()
