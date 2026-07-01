from __future__ import annotations

import unittest

from baybot.config import load_config
from baybot.models import UserRequest
from baybot.orchestrator import build_orchestrator
from tests.helpers import fast_config, make_paths, temp_path


class OrchestratorTests(unittest.TestCase):

    def _build(self):
        """Build an orchestrator with a fast-timeout, no-LLM config."""
        paths = make_paths(temp_path())
        paths.ensure()
        return build_orchestrator(paths, fast_config())

    def test_remember_and_recall(self) -> None:
        orch = self._build()
        first = orch.handle(UserRequest("remember I prefer concise answers", "s1"))
        second = orch.handle(UserRequest("what do you remember about concise answers", "s1"))
        self.assertIn("Remembered", first.content)
        self.assertIn("concise answers", second.content)

    def test_finance_logging(self) -> None:
        orch = self._build()
        result = orch.handle(UserRequest("I spent 120 on lunch", "s1"))
        summary = orch.handle(UserRequest("show spending summary", "s1"))
        # Formatter outputs "Expense logged" (was "Logged expense")
        self.assertIn("logged", result.content.lower())
        self.assertIn("food", summary.content.lower())

    def test_clear_all_memories_requires_confirmation(self) -> None:
        orch = self._build()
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
        orch = self._build()
        prompt = orch.handle(UserRequest("study mode", "s1"))
        self.assertIn("Confirmation required", prompt.content)
        self.assertEqual(prompt.agent, "STUDY_MODE_AGENT")

    def test_baybot_identity_questions_use_custom_replies(self) -> None:
        orch = self._build()
        king = orch.handle(UserRequest("who is the king of baybot?", "s1"))
        queen = orch.handle(UserRequest("Who is the Queen of BayBot?", "s1"))
        self.assertIn("King Vignesh", king.content)
        self.assertIn("Queen Vishnu", queen.content)


if __name__ == "__main__":
    unittest.main()
