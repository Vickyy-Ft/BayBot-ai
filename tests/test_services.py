from __future__ import annotations

import json
import unittest
from pathlib import Path

from baybot.config import (
    BaybotConfig,
    NotificationsConfig,
    ScheduleConfig,
    StudyModeConfig,
)
from tests.helpers import temp_path


# ─────────────────────────────────────────────────────────────────────────────
# CredentialStore
# ─────────────────────────────────────────────────────────────────────────────

class TestCredentialStore(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.services.credentials import CredentialStore

        self.root = temp_path()
        self.store = CredentialStore(self.root / "creds")

    def test_set_and_get_text(self) -> None:
        self.store.set_text("my_key", "super-secret-value")
        result = self.store.get_text("my_key")
        self.assertEqual(result, "super-secret-value")

    def test_set_and_get_json(self) -> None:
        payload = {"access_token": "abc123", "expiry": "2030-01-01"}
        self.store.set_json("token", payload)
        result = self.store.get_json("token")
        self.assertEqual(result["access_token"], "abc123")

    def test_missing_key_returns_none(self) -> None:
        self.assertIsNone(self.store.get_text("nonexistent"))
        self.assertIsNone(self.store.get_json("nonexistent"))

    def test_overwrite_secret(self) -> None:
        self.store.set_text("key", "first")
        self.store.set_text("key", "second")
        self.assertEqual(self.store.get_text("key"), "second")


# ─────────────────────────────────────────────────────────────────────────────
# NotificationSystem
# ─────────────────────────────────────────────────────────────────────────────

class TestNotificationSystem(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.services.notifications import NotificationSystem

        self.root = temp_path()
        config = NotificationsConfig(enabled=False)  # disabled so no desktop popup
        self.ns = NotificationSystem(config, self.root / "notifications.log")

    def test_logs_when_disabled(self) -> None:
        sent = self.ns.send("Test title", "Test body", tag="test")
        self.assertFalse(sent)  # disabled → no desktop send
        log_path = self.root / "notifications.log"
        self.assertTrue(log_path.exists())
        content = log_path.read_text(encoding="utf-8")
        self.assertIn("Test title", content)
        self.assertIn("Test body", content)

    def test_log_contains_tag(self) -> None:
        self.ns.send("Title", "Body", tag="my-tag")
        content = (self.root / "notifications.log").read_text(encoding="utf-8")
        self.assertIn("my-tag", content)

    def test_multiple_notifications_appended(self) -> None:
        self.ns.send("First", "Body1", tag="a")
        self.ns.send("Second", "Body2", tag="b")
        lines = (self.root / "notifications.log").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)


# ─────────────────────────────────────────────────────────────────────────────
# PassiveIntelligenceService
# ─────────────────────────────────────────────────────────────────────────────

class TestPassiveIntelligence(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.services.passive import PassiveIntelligenceService

        self.root = temp_path()
        self.service = PassiveIntelligenceService(self.root / "obs.sqlite")

    def test_observe_stores_data(self) -> None:
        self.service.observe("interaction", "user asked about weather", {"ok": True})
        insights = self.service.insights(limit=5)
        self.assertTrue(len(insights) >= 1)

    def test_repeated_observation_shows_count(self) -> None:
        for _ in range(3):
            self.service.observe("interaction", "same detail", {})
        insights = self.service.insights(limit=5)
        repeated = [i for i in insights if "3 times" in i or "Repeated" in i]
        self.assertTrue(len(repeated) >= 1)

    def test_empty_db_returns_empty_insights(self) -> None:
        insights = self.service.insights(limit=5)
        self.assertEqual(insights, [])


# ─────────────────────────────────────────────────────────────────────────────
# SystemHealthService
# ─────────────────────────────────────────────────────────────────────────────

class TestSystemHealth(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.services.system_health import SystemHealthService

        self.health = SystemHealthService()

    def test_snapshot_has_required_keys(self) -> None:
        snap = self.health.snapshot()
        self.assertIn("cpu_percent", snap)
        self.assertIn("disk_free_gb", snap)
        self.assertIn("disk_total_gb", snap)

    def test_alerts_returns_list(self) -> None:
        alerts = self.health.alerts()
        self.assertIsInstance(alerts, list)

    def test_disk_values_are_positive(self) -> None:
        snap = self.health.snapshot()
        self.assertGreater(float(snap["disk_free_gb"]), 0)
        self.assertGreater(float(snap["disk_total_gb"]), 0)


# ─────────────────────────────────────────────────────────────────────────────
# AutomationService
# ─────────────────────────────────────────────────────────────────────────────

class TestAutomationService(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.services.automation import AutomationService

        self.root = temp_path()
        self.svc = AutomationService(self.root / "workflows.sqlite")

    def test_add_and_list_workflow(self) -> None:
        wf_id = self.svc.add_workflow("test-wf", "folder", "notify", {"path": "/tmp"})
        self.assertIsInstance(wf_id, int)
        workflows = self.svc.list_workflows()
        self.assertEqual(len(workflows), 1)
        self.assertEqual(workflows[0].name, "test-wf")

    def test_list_empty_workflows(self) -> None:
        self.assertEqual(self.svc.list_workflows(), [])

    def test_multiple_workflows_stored(self) -> None:
        self.svc.add_workflow("wf1", "cron", "notify", {})
        self.svc.add_workflow("wf2", "folder", "log", {})
        self.assertEqual(len(self.svc.list_workflows()), 2)


# ─────────────────────────────────────────────────────────────────────────────
# WebResearchService
# ─────────────────────────────────────────────────────────────────────────────

class TestWebResearchService(unittest.TestCase):
    def test_fetch_text_strips_html(self) -> None:
        from baybot.services.research import WebResearchService

        svc = WebResearchService()
        # Use a known, reliable URL.
        try:
            text = svc.fetch_text("https://example.com", max_chars=2000)
            self.assertIn("Example Domain", text)
            self.assertNotIn("<html>", text)
        except Exception:
            self.skipTest("Network unavailable")

    def test_wikipedia_summary_returns_text(self) -> None:
        from baybot.services.research import WebResearchService

        svc = WebResearchService()
        try:
            text = svc.wikipedia_summary("Python (programming language)")
            self.assertIn("Python", text)
            self.assertIn("wikipedia.org", text)
        except Exception:
            self.skipTest("Network unavailable")


# ─────────────────────────────────────────────────────────────────────────────
# BaybotScheduler
# ─────────────────────────────────────────────────────────────────────────────

class TestScheduler(unittest.TestCase):
    def test_set_and_call_callback(self) -> None:
        from baybot.services.notifications import NotificationSystem
        from baybot.services.scheduler import BaybotScheduler
        from baybot.services.system_health import SystemHealthService

        root = temp_path()
        config = ScheduleConfig()
        notif = NotificationSystem(NotificationsConfig(enabled=False), root / "n.log")
        health = SystemHealthService()
        scheduler = BaybotScheduler(config, notif, health)

        called = []
        scheduler.set_callback("morning", lambda: called.append(True) or "good morning")
        self.assertIn("morning", scheduler._callbacks)


# ─────────────────────────────────────────────────────────────────────────────
# StudyModeService
# ─────────────────────────────────────────────────────────────────────────────

class TestStudyModeService(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.services.notifications import NotificationSystem
        from baybot.services.study import StudyModeService

        root = temp_path()
        notif = NotificationSystem(NotificationsConfig(enabled=False), root / "n.log")
        self.service = StudyModeService(StudyModeConfig(), notif)

    def test_activate_returns_message(self) -> None:
        result = self.service.activate()
        self.assertIn("Study mode activated", result)
        self.service.deactivate()

    def test_deactivate_returns_message(self) -> None:
        self.service.activate()
        result = self.service.deactivate()
        self.assertIn("stopped", result.lower())


# ─────────────────────────────────────────────────────────────────────────────
# FinanceStore
# ─────────────────────────────────────────────────────────────────────────────

class TestFinanceStore(unittest.TestCase):
    def setUp(self) -> None:
        self.root = temp_path()
        from baybot.stores.finance import FinanceStore

        self.store = FinanceStore(self.root / "finance.db")

    def test_add_transaction(self) -> None:
        tx = self.store.add(amount=500.0, category="food", description="lunch")
        self.assertEqual(tx.amount, 500.0)
        self.assertEqual(tx.category, "food")

    def test_unknown_category_becomes_misc(self) -> None:
        tx = self.store.add(amount=100.0, category="unknown_cat", description="test")
        self.assertEqual(tx.category, "misc")

    def test_summary_by_category(self) -> None:
        self.store.add(amount=200.0, category="food", description="breakfast")
        self.store.add(amount=300.0, category="food", description="dinner")
        self.store.add(amount=100.0, category="transport", description="bus")
        summary = self.store.summary_by_category()
        self.assertAlmostEqual(summary["food"], 500.0)
        self.assertAlmostEqual(summary["transport"], 100.0)

    def test_total(self) -> None:
        self.store.add(amount=100.0, category="food", description="a")
        self.store.add(amount=200.0, category="transport", description="b")
        self.assertAlmostEqual(self.store.total(), 300.0)


if __name__ == "__main__":
    unittest.main()
