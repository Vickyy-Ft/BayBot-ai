from __future__ import annotations

import json
import unittest

from baybot.agents.base import AgentRegistry, BaseAgent
from baybot.models import AgentResult, AgentTask
from baybot.routing.hybrid_router import HybridRouter


class DummyAgent(BaseAgent):
    def __init__(self, name: str, capabilities: list[str]) -> None:
        self.name = name
        self._capabilities = capabilities

    @property
    def capabilities(self) -> list[str]:
        return self._capabilities

    def execute(self, task: AgentTask) -> AgentResult:
        return AgentResult(content="ok", agent=self.name)


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    for name, capabilities in {
        "MEMORY_AGENT": ["remember", "memory", "expense", "contact"],
        "EMAIL_AGENT": ["email", "message", "send", "inbox"],
        "CALENDAR_AGENT": ["calendar", "event", "reminder", "meeting"],
        "RESEARCH_AGENT": ["search", "research"],
        "CODING_AGENT": ["code", "debug"],
        "PC_CONTROL_AGENT": ["open", "shell"],
        "VISION_AGENT": ["screen", "screenshot"],
        "DRIVE_AGENT": ["drive", "upload"],
        "PLANNER_AGENT": ["plan", "roadmap"],
        "AUTOMATION_AGENT": ["automate", "workflow"],
        "HOME_ASSISTANT_AGENT": ["light", "thermostat"],
        "STUDY_MODE_AGENT": ["study mode", "focus"],
    }.items():
        registry.register(DummyAgent(name, capabilities))
    return registry


class HybridRouterTests(unittest.TestCase):
    def test_routes_natural_queries_without_llm(self) -> None:
        router = HybridRouter(registry=_registry(), llm=None)
        cases = {
            "say hi to jisha": "EMAIL_AGENT",
            "set a remainder at 3 o clock for idea selection": "CALENDAR_AGENT",
            "remember to call mom": "MEMORY_AGENT",
            "what did I buy last week": "MEMORY_AGENT",
            "read the text on my screen": "VISION_AGENT",
            "debug this python traceback": "CODING_AGENT",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                decision = router.route(query)
                self.assertEqual(decision.agent_name, expected)
                self.assertGreaterEqual(decision.confidence, 0.60)

    def test_sensitive_secret_recall_is_blocked(self) -> None:
        router = HybridRouter(registry=_registry(), llm=None)
        decision = router.route("I don't remember my PIN")
        self.assertIsNone(decision.agent_name)
        self.assertIn("sensitive_secret_recall", decision.safety_flags)

    def test_calendar_execution_check_redirects_untimed_reminder(self) -> None:
        router = HybridRouter(registry=_registry(), llm=None)
        decision = router.route(
            "remember to call mom",
            extracted_intent={
                "base_intent": "create_event",
                "entities": {},
                "confidence": 0.91,
            },
        )
        self.assertEqual(decision.agent_name, "MEMORY_AGENT")
        self.assertIn(decision.method, {"deterministic_guard", "intent_profile"})

    def test_llm_arbitration_used_when_examples_are_uncertain(self) -> None:
        router = HybridRouter(registry=_registry(), llm=None, direct_threshold=0.99)

        def arbitrate(intent: dict) -> dict:
            return {
                "agent": "ResearchAgent",
                "confidence": 0.91,
                "reasoning": "external factual lookup",
                "needs_clarification": False,
            }

        decision = router.route(
            "compare two current phone prices",
            extracted_intent={
                "base_intent": "unclear",
                "entities": {},
                "confidence": 0.30,
            },
            llm_arbitrator=arbitrate,
        )
        self.assertEqual(decision.agent_name, "RESEARCH_AGENT")
        self.assertTrue(decision.used_llm)

    def test_eval_set_is_large_enough(self) -> None:
        from pathlib import Path

        cases = json.loads(Path("baybot/routing/eval_set.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 100)


if __name__ == "__main__":
    unittest.main()
