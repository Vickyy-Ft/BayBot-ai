from __future__ import annotations

import unittest

from baybot.agents.base import AgentRegistry, BaseAgent
from baybot.models import AgentResult, AgentTask
from baybot.routing.run_eval import _AGENT_CAPS
from baybot.routing.semantic_router import SemanticRouter


class DummyAgent(BaseAgent):
    def __init__(self, name: str, capabilities: list[str]) -> None:
        self.name = name
        self._capabilities = capabilities

    @property
    def capabilities(self) -> list[str]:
        return self._capabilities

    def execute(self, task: AgentTask) -> AgentResult:
        return AgentResult(content="ok", agent=self.name)


class OfflineLLM:
    def __init__(self) -> None:
        self.embed_calls = 0

    def is_available(self) -> bool:
        return False

    def embed(self, text: str, *, model: str = "nomic-embed-text") -> list[float]:
        self.embed_calls += 1
        raise AssertionError("offline degraded routing must not call embed()")

    def chat(self, messages, *, model=None) -> str:  # noqa: ANN001
        raise AssertionError("offline degraded routing must not call chat()")


def _router() -> tuple[SemanticRouter, OfflineLLM]:
    registry = AgentRegistry()
    for name, caps in _AGENT_CAPS.items():
        registry.register(DummyAgent(name, caps))
    llm = OfflineLLM()
    return SemanticRouter(registry=registry, llm=llm, cache_path=None), llm


class SemanticRouterDegradedTests(unittest.TestCase):
    def test_offline_router_does_not_fail_zero_score(self) -> None:
        router, llm = _router()

        decision = router.route("tell tharan about the project deadline")

        self.assertEqual(llm.embed_calls, 0)
        self.assertEqual(decision.decision_method, "degraded_keyword")
        self.assertGreater(decision.candidates[0].similarity_score, 0.0)
        self.assertEqual(decision.primary_agent.name if decision.primary_agent else None, "EMAIL_AGENT")

    def test_message_regarding_paraphrase_routes_to_email_offline(self) -> None:
        router, _ = _router()

        decision = router.route("message harish regarding tomorrow's meeting")

        self.assertEqual(decision.decision_method, "degraded_keyword")
        self.assertEqual(decision.primary_agent.name if decision.primary_agent else None, "EMAIL_AGENT")

    def test_unclear_offline_query_returns_ranked_candidates_not_failed(self) -> None:
        router, _ = _router()

        decision = router.route("hmm okay")

        self.assertEqual(decision.decision_method, "degraded_keyword")
        self.assertIsNone(decision.primary_agent)
        self.assertTrue(decision.candidates)
        self.assertGreater(decision.candidates[0].similarity_score, 0.0)


if __name__ == "__main__":
    unittest.main()
