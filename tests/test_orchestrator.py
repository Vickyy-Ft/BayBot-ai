from __future__ import annotations

import unittest
from pathlib import Path

from baybot.config import load_config
from baybot.models import UserRequest
from baybot.orchestrator import build_orchestrator
from baybot.paths import BaybotPaths
from tests.helpers import temp_path


def make_paths(root: Path) -> BaybotPaths:
    logs = root / "logs"
    db = root / "db"
    return BaybotPaths(
        home=root,
        config=root / "config.yaml",
        credentials=root / "credentials",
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


class OrchestratorTests(unittest.TestCase):
    def test_remember_and_recall(self) -> None:
        paths = make_paths(temp_path())
        paths.ensure()
        config = load_config(paths)
        orch = build_orchestrator(paths, config)

        first = orch.handle(UserRequest("remember I prefer concise answers", "s1"))
        second = orch.handle(UserRequest("what do you remember about concise answers", "s1"))

        self.assertIn("Remembered", first.content)
        self.assertIn("concise answers", second.content)

    def test_finance_logging(self) -> None:
        paths = make_paths(temp_path())
        paths.ensure()
        config = load_config(paths)
        orch = build_orchestrator(paths, config)

        result = orch.handle(UserRequest("I spent 120 on lunch", "s1"))
        summary = orch.handle(UserRequest("show spending summary", "s1"))

        self.assertIn("Logged expense", result.content)
        self.assertIn("food", summary.content)

    def test_clear_all_memories_requires_confirmation(self) -> None:
        paths = make_paths(temp_path())
        paths.ensure()
        config = load_config(paths)
        orch = build_orchestrator(paths, config)

        orch.handle(UserRequest("remember secret test memory", "s1"))
        prompt = orch.handle(UserRequest("clear all memories", "s1"))
        confirmed = orch.handle(UserRequest("YES", "s1"))

        self.assertIn("Confirmation required", prompt.content)
        self.assertIn("Cleared", confirmed.content)

    def test_default_config_paths_follow_baybot_home(self) -> None:
        paths = make_paths(temp_path())
        paths.ensure()
        config = load_config(paths)

        self.assertTrue(config.automation.workflows_db.startswith(str(paths.home)))
        self.assertTrue(config.passive.observations_db.startswith(str(paths.home)))

    def test_study_mode_requires_confirmation(self) -> None:
        paths = make_paths(temp_path())
        paths.ensure()
        config = load_config(paths)
        orch = build_orchestrator(paths, config)

        prompt = orch.handle(UserRequest("study mode", "s1"))

        self.assertIn("Confirmation required", prompt.content)
        self.assertEqual(prompt.agent, "STUDY_MODE_AGENT")

    def test_baybot_identity_questions_use_custom_replies(self) -> None:
        paths = make_paths(temp_path())
        paths.ensure()
        config = load_config(paths)
        orch = build_orchestrator(paths, config)

        king = orch.handle(UserRequest("who is the king of baybot?", "s1"))
        queen = orch.handle(UserRequest("Who is the Queen of BayBot?", "s1"))

        self.assertIn("King Vignesh", king.content)
        self.assertIn("Queen Vishnu", queen.content)


if __name__ == "__main__":
    unittest.main()
