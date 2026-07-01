from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from baybot.agents.base import AgentRegistry, BaseAgent
from baybot.config import BaybotConfig
from baybot.errors import BaybotError
from baybot.models import AgentResult, AgentTask
from baybot.orchestrator import Orchestrator
from baybot.paths import BaybotPaths
from tests.helpers import temp_path


class DummyAgent(BaseAgent):
    def __init__(self, name: str, capabilities: list[str]) -> None:
        self.name = name
        self._capabilities = capabilities

    @property
    def capabilities(self) -> list[str]:
        return self._capabilities

    def execute(self, task: AgentTask) -> AgentResult:
        return AgentResult(content="ok", agent=self.name)


class FakeRoutingLLM:
    def __init__(self, available: bool = True, malformed: bool = False, malformed_braces: bool = False) -> None:
        self.available = available
        self.malformed = malformed
        self.malformed_braces = malformed_braces

    def is_available(self) -> bool:
        return self.available

    def chat(self, messages, *, model=None) -> str:  # noqa: ANN001
        if self.malformed:
            return "not json"
        if self.malformed_braces:
            return '{"base_intent": "compose_email", "entities": }'
        prompt = messages[-1].content
        if "intent parser" in prompt:
            query = self._extract_user_message(prompt)
            return json.dumps(self._intent_for(query))
        if "semantic router" in prompt:
            intent = json.loads(re.search(r"INTENT from Layer 1:\s*(\{.*?\})\n\nAGENT", prompt, re.S).group(1))
            return json.dumps(self._route_for(intent))
        return "GeneralAgent"

    def embed(self, text: str, *, model: str = "nomic-embed-text") -> list[float]:
        return []

    @staticmethod
    def _extract_user_message(prompt: str) -> str:
        match = re.search(r"User message:\s*(.+?)\n\nReturn JSON", prompt, re.S)
        assert match is not None
        return json.loads(match.group(1))

    @staticmethod
    def _intent_for(query: str) -> dict:
        lowered = query.lower()
        entities: dict = {}
        if re.search(r"\b(?:3\s*pm|3\s*o\s*'?clock|tomorrow)\b", lowered):
            entities["time"] = "3pm" if "3" in lowered else "tomorrow"
        if "spent" in lowered or "jotted" in lowered or "buy" in lowered:
            return {"base_intent": "log_expense", "action_type": "create", "primary_entity": "expense", "negated": False, "entities": entities, "confidence": 0.96, "reasoning": "expense"}
        if "don't remember" in lowered:
            return {"base_intent": "recall_memory", "action_type": "retrieve", "primary_entity": "PIN", "negated": True, "entities": {"item": "PIN"}, "confidence": 0.93, "reasoning": "forgotten sensitive item"}
        if lowered.startswith("message ") or lowered.startswith("email "):
            return {"base_intent": "compose_email", "action_type": "create", "primary_entity": "message", "negated": False, "entities": entities, "confidence": 0.94, "reasoning": "email"}
        if lowered.startswith("remember to") or lowered.startswith("remind me"):
            return {"base_intent": "create_event", "action_type": "create", "primary_entity": "reminder", "negated": False, "entities": entities, "confidence": 0.91, "reasoning": "reminder"}
        if "what did i buy" in lowered:
            return {"base_intent": "recall_memory", "action_type": "retrieve", "primary_entity": "expense history", "negated": False, "entities": entities, "confidence": 0.92, "reasoning": "purchase recall"}
        return {"base_intent": "chat", "action_type": "chat", "primary_entity": "", "negated": False, "entities": entities, "confidence": 0.50, "reasoning": "chat"}

    @staticmethod
    def _route_for(intent: dict) -> dict:
        base = intent["base_intent"]
        if base in {"log_expense", "store_memory", "recall_memory"}:
            agent = "MemoryAgent"
            confidence = 0.95
        elif base == "compose_email":
            agent = "EmailAgent"
            confidence = 0.94
        elif base == "create_event":
            agent = "CalendarAgent" if intent.get("entities", {}).get("time") else "MemoryAgent"
            confidence = 0.91 if agent == "CalendarAgent" else 0.75
        else:
            agent = "GeneralAgent"
            confidence = 0.50
        return {
            "agent": agent,
            "confidence": confidence,
            "reasoning": "mapped from test intent",
            "is_override": False,
            "override_reason": None,
            "needs_clarification": False,
            "clarify_question": None,
        }


class MissingRoutingModelLLM(FakeRoutingLLM):
    """Variant that raises HTTP 404 for a specific model, then falls back."""

    def __init__(self) -> None:
        super().__init__()
        self.models: list[str | None] = []

    def chat(self, messages, *, model=None) -> str:  # noqa: ANN001
        self.models.append(model)
        if model == "mistral":
            raise BaybotError("Ollama returned HTTP 404")
        return super().chat(messages, model=model)


def _paths(root: Path) -> BaybotPaths:
    return BaybotPaths(
        home=root,
        config=root / "config.yaml",
        credentials=root / "credentials",
        db=root / "db",
        logs=root / "logs",
        chroma=root / "db" / "chroma",
        faiss=root / "db" / "faiss",
        finance_db=root / "db" / "finance.db",
        memory_db=root / "db" / "memory.sqlite",
        contacts_db=root / "db" / "contacts.sqlite",
        entities_db=root / "db" / "entities.sqlite",
        audit_log=root / "logs" / "audit.log",
        action_log=root / "logs" / "actions.log",
        error_log=root / "logs" / "errors.log",
        notification_log=root / "logs" / "notifications.log",
    )


def _orchestrator(llm: FakeRoutingLLM) -> Orchestrator:
    root = temp_path()
    from collections import OrderedDict
    from tests.helpers import make_paths
    from baybot.config import RoutingConfig, SemanticRoutingConfig
    from baybot.routing import HybridRouter
    from baybot.services.metrics import MetricsCollector

    paths = make_paths(root)
    paths.ensure()
    registry = AgentRegistry()
    for name, caps in {
        "MEMORY_AGENT": ["remember", "memory", "spent", "expense", "what did i"],
        "EMAIL_AGENT": ["email", "gmail", "send", "compose", "mail"],
        "CALENDAR_AGENT": ["calendar", "meeting", "event", "reminder", "appointment"],
        "RESEARCH_AGENT": ["search", "look up", "research"],
        "CODING_AGENT": ["code", "debug", "script"],
        "PC_CONTROL_AGENT": ["open", "launch", "run command"],
        "STUDY_MODE_AGENT": ["study mode", "pomodoro"],
    }.items():
        registry.register(DummyAgent(name, caps))

    cfg = BaybotConfig()
    # Enable semantic routing so _semantic_route / _extract_intent are called.
    cfg.routing = RoutingConfig(
        semantic=SemanticRoutingConfig(
            enabled=True,
            hybrid_enabled=True,
            fallback_to_keywords=True,
            confidence_threshold=0.60,
        )
    )
    # Override the intent_extraction model to something that triggers the
    # MissingRoutingModelLLM 404-retry path in test_missing_routing_model_*.
    cfg.routing.intent_extraction.model = "mistral"

    orch = Orchestrator.__new__(Orchestrator)
    orch.config = cfg
    orch.paths = paths
    orch.registry = registry
    orch.llm = llm
    orch.semantic_router = None
    orch.metrics = MetricsCollector()
    orch._history = OrderedDict()
    orch._history_last_seen = {}
    orch._last_contact = {}
    orch._last_route_intent = None
    orch._last_route_decision = None
    orch._last_route_log = None
    orch.hybrid_router = HybridRouter(
        registry=registry,
        llm=llm,
        confidence_threshold=0.60,
        arbitration_margin=0.08,
        direct_threshold=0.78,
    )
    return orch


class SemanticRoutingTests(unittest.TestCase):
    def test_requested_semantic_routing_cases(self) -> None:
        orch = _orchestrator(FakeRoutingLLM())
        cases = [
            ("I spent 120 on coffee", "MEMORY_AGENT"),
            ("I jotted down I spent \u20b9120 on coffee", "MEMORY_AGENT"),
            ("I don't remember my PIN", None),
            ("Message Priya about Q3", "EMAIL_AGENT"),
            ("Email the team", "EMAIL_AGENT"),
            ("Remember to call Mom at 3pm", "CALENDAR_AGENT"),
            ("Remember to call Mom", "MEMORY_AGENT"),
            ("Remind me at 3pm", "CALENDAR_AGENT"),
            ("What did I buy last week?", "MEMORY_AGENT"),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                agent = orch.route(query)
                self.assertEqual(agent.name if agent else None, expected)

    def test_llm_unavailable_uses_keyword_fallback(self) -> None:
        orch = _orchestrator(FakeRoutingLLM(available=False))
        agent = orch.route("I spent 120 on coffee")
        self.assertIsNotNone(agent)
        self.assertEqual(agent.name, "MEMORY_AGENT")

    def test_malformed_json_uses_keyword_fallback(self) -> None:
        orch = _orchestrator(FakeRoutingLLM(malformed=True))
        agent = orch.route("Message Priya about Q3")
        self.assertIsNotNone(agent)
        self.assertEqual(agent.name, "EMAIL_AGENT")

    def test_malformed_json_with_braces_uses_local_fallback(self) -> None:
        orch = _orchestrator(FakeRoutingLLM(malformed_braces=True))
        agent = orch.route("set a meet at 9 o clock")
        self.assertIsNotNone(agent)
        self.assertEqual(agent.name, "CALENDAR_AGENT")

    def test_missing_routing_model_retries_default_model(self) -> None:
        llm = MissingRoutingModelLLM()
        orch = _orchestrator(llm)

        agent = orch.route("Message Priya about Q3")

        self.assertIsNotNone(agent)
        self.assertEqual(agent.name, "EMAIL_AGENT")
        self.assertIn("mistral", llm.models)
        self.assertIn(None, llm.models)


if __name__ == "__main__":
    unittest.main()
