from __future__ import annotations

import unittest
from pathlib import Path

from baybot.config import BaybotConfig, LLMConfig, MemoryConfig
from baybot.models import AgentTask
from baybot.stores.finance import FinanceStore
from baybot.stores.memory import SQLiteMemoryStore
from tests.helpers import temp_path


def _make_task(instruction: str) -> AgentTask:
    return AgentTask(instruction=instruction, context={}, session_id="test-session")


def _make_memory_agent(root: Path):
    from baybot.agents.memory import MemoryAgent

    config = BaybotConfig()
    config.memory.top_k = 5
    memory_store = SQLiteMemoryStore(root / "memory.sqlite")
    finance_store = FinanceStore(root / "finance.db")
    return MemoryAgent(memory_store, finance_store, config)


# ─────────────────────────────────────────────────────────────────────────────
# MemoryAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestMemoryAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.root = temp_path()
        self.agent = _make_memory_agent(self.root)

    def test_remember_stores_memory(self) -> None:
        result = self.agent.execute(_make_task("remember I prefer dark mode"))
        self.assertIn("Remembered", result.content)
        self.assertFalse(result.error)

    def test_recall_finds_stored_memory(self) -> None:
        self.agent.execute(_make_task("remember I prefer dark mode"))
        result = self.agent.execute(_make_task("what do you remember about dark mode"))
        self.assertIn("dark mode", result.content.lower())

    def test_expense_logging(self) -> None:
        result = self.agent.execute(_make_task("I spent 250 on lunch"))
        self.assertIn("250", result.content)
        self.assertIn("food", result.content.lower())

    def test_spending_summary(self) -> None:
        self.agent.execute(_make_task("I spent 250 on lunch"))
        self.agent.execute(_make_task("I spent 100 on bus"))
        result = self.agent.execute(_make_task("show spending summary"))
        self.assertIn("food", result.content.lower())
        self.assertIn("transport", result.content.lower())

    def test_clear_all_requires_confirmation(self) -> None:
        self.agent.execute(_make_task("remember test memory"))
        result = self.agent.execute(_make_task("clear all memories"))
        self.assertIsNotNone(result.high_risk_action)
        self.assertIn("clear", (result.content or "").lower())

    def test_forget_that_removes_last(self) -> None:
        self.agent.execute(_make_task("remember temp data"))
        before = self.agent.memory_store.count()
        self.agent.execute(_make_task("forget that"))
        after = self.agent.memory_store.count()
        self.assertEqual(before - 1, after)

    def test_list_memories(self) -> None:
        self.agent.execute(_make_task("remember first memory"))
        self.agent.execute(_make_task("remember second memory"))
        result = self.agent.execute(_make_task("list memories"))
        self.assertIn("first memory", result.content)
        self.assertIn("second memory", result.content)

    def test_export_and_import_memories(self) -> None:
        self.agent.execute(_make_task("remember export test data"))
        result = self.agent.execute(_make_task("export memories"))
        self.assertIn("Exported", result.content)

        # Clear and re-import.
        self.agent.memory_store.clear_all()
        result2 = self.agent.execute(_make_task("import memories"))
        self.assertIn("Imported", result2.content)

    def test_privacy_mode_blocks_storing(self) -> None:
        self.agent.config.privacy.mode = True
        result = self.agent.execute(_make_task("remember secret password"))
        self.assertIn("Privacy mode", result.content)
        self.assertEqual(self.agent.memory_store.count(), 0)

    def test_context_for_returns_string(self) -> None:
        self.agent.execute(_make_task("remember I use Python"))
        ctx = self.agent.context_for("Python")
        self.assertIsInstance(ctx, str)
        self.assertIn("MEMORY CONTEXT", ctx)

    def test_note_keyword_also_stores(self) -> None:
        result = self.agent.execute(_make_task("note that my API key is in .env"))
        self.assertIn("Remembered", result.content)

    def test_expense_categories(self) -> None:
        cases = [
            ("I spent 50 on coffee", "food"),
            ("I spent 30 on metro", "transport"),
            ("I spent 200 on medicine", "health"),
            ("I spent 500 on a Python course", "education"),
            ("I spent 800 on electricity bill", "utilities"),
        ]
        for instruction, expected_category in cases:
            with self.subTest(instruction=instruction):
                result = self.agent.execute(_make_task(instruction))
                # Formatter capitalises the category (Food, Transport, etc.)
                self.assertIn(expected_category, result.content.lower())


# ─────────────────────────────────────────────────────────────────────────────
# PlannerAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestPlannerAgent(unittest.TestCase):
    def test_plan_without_llm(self) -> None:
        from baybot.agents.planner import PlannerAgent

        agent = PlannerAgent(llm=None)
        result = agent.execute(_make_task("plan my Python study week"))
        self.assertIn("plan", result.content.lower())
        self.assertFalse(result.error)

    def test_capabilities_not_empty(self) -> None:
        from baybot.agents.planner import PlannerAgent

        agent = PlannerAgent(llm=None)
        self.assertTrue(len(agent.capabilities) > 0)


# ─────────────────────────────────────────────────────────────────────────────
# CodingAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestCodingAgent(unittest.TestCase):
    def test_repo_summary(self) -> None:
        from baybot.agents.coding import CodingAgent

        agent = CodingAgent(llm=None)
        result = agent.execute(_make_task("repo summary"))
        self.assertIn("files", result.content.lower())

    def test_read_existing_file(self) -> None:
        from baybot.agents.coding import CodingAgent

        agent = CodingAgent(llm=None)
        target = Path(__file__)
        result = agent.execute(_make_task(f"read file {target}"))
        self.assertFalse(result.error)
        self.assertIn("```", result.content)

    def test_read_missing_file(self) -> None:
        from baybot.agents.coding import CodingAgent

        agent = CodingAgent(llm=None)
        result = agent.execute(_make_task("read file /does/not/exist/file.py"))
        self.assertIn("not found", result.content.lower())

    def test_run_tests_finds_suite(self) -> None:
        from baybot.agents.coding import CodingAgent
        from unittest.mock import patch

        agent = CodingAgent(llm=None)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "dummy success"
            mock_run.return_value.stderr = ""
            result = agent.execute(_make_task("run tests"))
            self.assertIsNotNone(result.content)


# ─────────────────────────────────────────────────────────────────────────────
# CalendarAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestCalendarAgent(unittest.TestCase):
    def test_no_service_returns_helpful_message(self) -> None:
        from baybot.agents.calendar import CalendarAgent

        agent = CalendarAgent(calendar=None)
        result = agent.execute(_make_task("what's on my calendar today"))
        self.assertIn("not configured", result.content)

    def test_natural_language_date_parse(self) -> None:
        from baybot.agents.calendar import _parse_natural_datetime

        dt = _parse_natural_datetime("tomorrow at 3pm")
        self.assertIsNotNone(dt)
        self.assertEqual(dt.hour, 15)

    def test_create_without_service_returns_confirmation(self) -> None:
        from baybot.agents.calendar import CalendarAgent

        agent = CalendarAgent(calendar=None)
        result = agent.execute(_make_task("schedule Team standup tomorrow at 10am"))
        # Without a configured calendar service, will ask for confirmation or warn.
        self.assertIsNotNone(result)

    def test_duration_extraction(self) -> None:
        from baybot.agents.calendar import _extract_duration
        from datetime import timedelta

        self.assertEqual(_extract_duration("for 2 hours"), timedelta(hours=2))
        self.assertEqual(_extract_duration("for 30 min"), timedelta(minutes=30))
        self.assertEqual(_extract_duration("for 1 hour 30 min"), timedelta(hours=1, minutes=30))
        self.assertEqual(_extract_duration("no duration here"), timedelta(hours=1))  # default


# ─────────────────────────────────────────────────────────────────────────────
# EmailAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestEmailAgent(unittest.TestCase):
    def test_inbox_without_service(self) -> None:
        from baybot.agents.email import EmailAgent

        agent = EmailAgent(gmail=None, llm=None)
        result = agent.execute(_make_task("check my inbox"))
        self.assertIn("not configured", result.content)

    def test_send_requires_confirmation(self) -> None:
        from baybot.agents.email import EmailAgent

        agent = EmailAgent(gmail=None, llm=None)
        result = agent.execute(
            _make_task("send email to test@example.com subject Hello body Hi there")
        )
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "send_email")

    def test_send_preview_shows_recipient(self) -> None:
        from baybot.agents.email import EmailAgent

        agent = EmailAgent(gmail=None, llm=None)
        result = agent.execute(
            _make_task("send email to alice@example.com subject Meeting body Let's meet")
        )
        self.assertIn("alice@example.com", result.content)

    def test_draft_without_service(self) -> None:
        from baybot.agents.email import EmailAgent

        agent = EmailAgent(gmail=None, llm=None)
        result = agent.execute(
            _make_task("draft email to test@example.com subject Test body Hello")
        )
        self.assertIn("not configured", result.content)


# ─────────────────────────────────────────────────────────────────────────────
# ResearchAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestResearchAgent(unittest.TestCase):
    def test_privacy_mode_blocks_requests(self) -> None:
        from baybot.agents.research import ResearchAgent

        config = BaybotConfig()
        config.privacy.mode = True
        agent = ResearchAgent(config=config, llm=None)
        result = agent.execute(_make_task("search web python tutorials"))
        self.assertIn("Privacy mode", result.content)

    def test_no_ollama_returns_graceful_response(self) -> None:
        from baybot.agents.research import ResearchAgent

        config = BaybotConfig()
        agent = ResearchAgent(config=config, llm=None)
        result = agent.execute(_make_task("what is machine learning"))
        # Without LLM, returns fallback message.
        self.assertIsNotNone(result.content)
        self.assertIsInstance(result.content, str)


# ─────────────────────────────────────────────────────────────────────────────
# PCControlAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestPCControlAgent(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.action_ledger import ActionLedger
        from baybot.agents.pc_control import PCControlAgent

        root = temp_path()
        logs = root / "logs"
        logs.mkdir(parents=True)
        self.ledger = ActionLedger(logs / "audit.log", logs / "actions.log")
        self.agent = PCControlAgent(self.ledger)

    def test_shutdown_requires_confirmation(self) -> None:
        result = self.agent.execute(_make_task("shutdown my PC"))
        self.assertIsNotNone(result.high_risk_action)
        self.assertIn("system_shutdown", result.high_risk_action.type)

    def test_close_app_requires_confirmation(self) -> None:
        result = self.agent.execute(_make_task("close notepad"))
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "process_kill")

    def test_safe_command_runs(self) -> None:
        result = self.agent.execute(_make_task("run command dir"))
        # Should either run or fail gracefully.
        self.assertIsNotNone(result.content)

    def test_destructive_command_requires_confirmation(self) -> None:
        result = self.agent.execute(_make_task("run command del C:\\temp\\file.txt"))
        self.assertIsNotNone(result.high_risk_action)

    def test_unknown_request_returns_help(self) -> None:
        result = self.agent.execute(_make_task("do something vague"))
        self.assertIsInstance(result.content, str)


# ─────────────────────────────────────────────────────────────────────────────
# VisionAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestVisionAgent(unittest.TestCase):
    def test_no_service_returns_helpful_message(self) -> None:
        from baybot.agents.vision import VisionAgent

        agent = VisionAgent(vision=None)
        result = agent.execute(_make_task("take a screenshot"))
        self.assertIn("not configured", result.content)


# ─────────────────────────────────────────────────────────────────────────────
# HomeAssistantAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestHomeAssistantAgent(unittest.TestCase):
    def test_no_service_returns_helpful_message(self) -> None:
        from baybot.agents.home_assistant import HomeAssistantAgent

        agent = HomeAssistantAgent(service=None)
        result = agent.execute(_make_task("turn on the lights"))
        self.assertIn("not configured", result.content)


# ─────────────────────────────────────────────────────────────────────────────
# StudyModeAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestStudyModeAgent(unittest.TestCase):
    def test_study_mode_requires_confirmation(self) -> None:
        from baybot.agents.study import StudyModeAgent
        from baybot.config import StudyModeConfig, NotificationsConfig
        from baybot.services.notifications import NotificationSystem
        from baybot.services.study import StudyModeService

        root = temp_path()
        notif = NotificationSystem(NotificationsConfig(enabled=False), root / "notif.log")
        service = StudyModeService(StudyModeConfig(), notif)
        agent = StudyModeAgent(service)
        result = agent.execute(_make_task("study mode"))
        self.assertIsNotNone(result.high_risk_action)

    def test_deactivate_returns_message(self) -> None:
        from baybot.agents.study import StudyModeAgent
        from baybot.config import StudyModeConfig, NotificationsConfig
        from baybot.services.notifications import NotificationSystem
        from baybot.services.study import StudyModeService

        root = temp_path()
        notif = NotificationSystem(NotificationsConfig(enabled=False), root / "notif.log")
        service = StudyModeService(StudyModeConfig(), notif)
        agent = StudyModeAgent(service)
        result = agent.execute(_make_task("stop study mode"))
        self.assertIn("stopped", result.content.lower())


if __name__ == "__main__":
    unittest.main()

# ─────────────────────────────────────────────────────────────────────────────
# DriveAgent
# ─────────────────────────────────────────────────────────────────────────────

class TestDriveAgent(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.agents.drive import DriveAgent
        from unittest.mock import MagicMock
        
        self.mock_drive = MagicMock()
        self.agent = DriveAgent(drive=self.mock_drive, llm=None)

    def test_move_stub_replaced_returns_high_risk_action(self) -> None:
        # Mock Drive returning search hits for both file and folder
        self.mock_drive.search.side_effect = [
            [{"id": "file123", "name": "report.pdf"}],
            [{"id": "folder456", "name": "Projects"}],
        ]
        
        task = _make_task("move report.pdf to Projects in drive")
        result = self.agent.execute(task)
        
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "file_move")
        self.assertEqual(result.data["pending_tool"], "drive.move")
        self.assertEqual(result.data["file_id"], "file123")
        self.assertEqual(result.data["folder_id"], "folder456")

    def test_organize_drive_preview_groups_files(self) -> None:
        # Mock a mixed bag of files in Drive
        self.mock_drive.list_files.return_value = [
            {"id": "1", "name": "photo.jpg", "mimeType": "image/jpeg", "modifiedTime": "2023-01-01T00:00:00Z"},
            {"id": "2", "name": "notes.txt", "mimeType": "text/plain", "modifiedTime": "2023-01-01T00:00:00Z"},
            {"id": "3", "name": "notes(1).txt", "mimeType": "text/plain", "modifiedTime": "2023-01-01T00:00:00Z"},
            {"id": "4", "name": "UnknownDoc", "mimeType": "application/vnd.google-apps.document", "modifiedTime": "2023-01-01T00:00:00Z"},
        ]
        
        task = _make_task("organize my drive")
        result = self.agent.execute(task)
        
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "drive_organize")
        self.assertEqual(result.data["pending_tool"], "drive.organize")
        
        # Check that plan contains the regular files with categories
        plan = result.data["plan"]
        self.assertEqual(len(plan), 3)  # UnknownDoc is left in place
        cats = {p["category"] for p in plan}
        self.assertIn("Images", cats)
        self.assertIn("Documents", cats)
        
        # Check preview text for category mentions, duplicates, and Google Docs
        self.assertIn("Images", result.content)
        self.assertIn("Documents", result.content)
        self.assertIn("Possible duplicates", result.content)
        self.assertIn("notes.txt, notes(1).txt", result.content)
        self.assertIn("Google Docs/Sheets", result.content)

# ─────────────────────────────────────────────────────────────────────────────
# Local PC Organize tests
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path

class TestPCControlOrganize(unittest.TestCase):
    def setUp(self) -> None:
        from baybot.action_ledger import ActionLedger
        from baybot.agents.pc_control import PCControlAgent
        
        ledger = ActionLedger(temp_path() / "test_audit.log", temp_path() / "test_action.log")
        self.agent = PCControlAgent(ledger=ledger, llm=None, web=None)

    def test_organize_folder_preview_groups_files(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create dummy files
            (tmp / "image.png").write_text("fake")
            (tmp / "doc.pdf").write_text("fake")
            (tmp / "script.py").write_text("fake")
            (tmp / "unknown.xyz").write_text("fake")
            # Create a subfolder to ensure it's ignored during preview
            (tmp / "subfolder").mkdir()
            
            task = _make_task(f"organize {tmp}")
            result = self.agent.execute(task)
            
            self.assertIsNotNone(result.high_risk_action)
            self.assertEqual(result.high_risk_action.type, "folder_organize")
            self.assertEqual(result.data["pending_tool"], "pc.organize_folder")
            self.assertEqual(result.data["target_dir"], str(tmp))
            
            plan = result.data["plan"]
            self.assertEqual(len(plan), 4)
            cats = {p["category"] for p in plan}
            self.assertEqual(cats, {"Images", "Documents", "Code", "Other"})
            
            self.assertIn("Images", result.content)
            self.assertIn("Documents", result.content)

    def test_organize_folder_confirmed_moves_files(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src1 = tmp / "pic.jpg"
            src2 = tmp / "notes.txt"
            src1.write_text("pic")
            src2.write_text("notes")
            
            plan = [
                {"src": str(src1), "category": "Images"},
                {"src": str(src2), "category": "Documents"}
            ]
            
            task = _make_task(f"organize in {tmp}")
            summary = self.agent.organize_folder_confirmed(str(tmp), plan, task)
            self.assertIn("Organised 2 files", summary)
            
            # Check they moved
            self.assertFalse(src1.exists())
            self.assertTrue((tmp / "Images" / "pic.jpg").exists())
            self.assertTrue((tmp / "Documents" / "notes.txt").exists())

    def test_organize_detects_duplicates(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "report.pdf").write_text("fake")
            (tmp / "report(1).pdf").write_text("fake")
            (tmp / "report - Copy.pdf").write_text("fake")
            
            task = _make_task(f"organize in {tmp}")
            result = self.agent.execute(task)
            
            self.assertIn("Possible duplicates", result.content)
            self.assertIn("report.pdf", result.content)
            self.assertIn("report(1).pdf", result.content)

    def test_organize_detects_old_files(self) -> None:
        import os
        import time
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            old_file = tmp / "old_doc.txt"
            old_file.write_text("fake")
            
            # Set the modified time to 40 days ago
            forty_days = 40 * 24 * 60 * 60
            past_time = time.time() - forty_days
            os.utime(str(old_file), (past_time, past_time))
            
            task = _make_task(f"organize in {tmp}")
            result = self.agent.execute(task)
            
            # Formatter badge says "Old files  >30 days (flagged only)"
            self.assertIn("Old files", result.content)
            self.assertIn("old_doc.txt", result.content)
