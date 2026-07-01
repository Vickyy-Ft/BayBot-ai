"""Offline-first evaluation harness for BayBot's HybridRouter.

Usage:
    python -m baybot.routing.run_hybrid_eval

The harness uses ``baybot/routing/eval_set.json`` and does not require Ollama by
default. That makes it fast enough to run after routing changes. The eval set is
intended to grow from real routing misses observed in ``routing.log``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from baybot.agents.base import AgentRegistry, BaseAgent
from baybot.models import AgentResult, AgentTask
from baybot.routing.hybrid_router import HybridRouter


class _StubAgent(BaseAgent):
    def __init__(self, name: str, capabilities: list[str]) -> None:
        self.name = name
        self._capabilities = capabilities

    @property
    def capabilities(self) -> list[str]:
        return self._capabilities

    def execute(self, task: AgentTask) -> AgentResult:
        raise NotImplementedError


_AGENT_CAPS: dict[str, list[str]] = {
    "EMAIL_AGENT": ["email", "gmail", "inbox", "draft", "reply", "send", "compose", "mail", "unread"],
    "CALENDAR_AGENT": ["calendar", "meeting", "appointment", "schedule", "event", "availability", "reminder"],
    "MEMORY_AGENT": ["remember", "recall", "memory", "contact", "expense", "spending", "finance"],
    "VISION_AGENT": ["screenshot", "screen", "capture", "image", "visual", "ocr"],
    "PC_CONTROL_AGENT": ["open app", "file", "shell", "command", "desktop", "launch", "close app"],
    "DRIVE_AGENT": ["drive", "google drive", "upload", "download file", "share", "folder"],
    "HOME_ASSISTANT_AGENT": ["light", "smart home", "thermostat", "lock", "sensor", "home assistant"],
    "RESEARCH_AGENT": ["search", "research", "web", "look up", "find information", "news"],
    "CODING_AGENT": ["code", "python", "debug", "script", "function", "programming"],
    "STUDY_MODE_AGENT": ["study", "pomodoro", "focus", "study session"],
    "AUTOMATION_AGENT": ["automate", "workflow", "automation", "scheduled task"],
    "PLANNER_AGENT": ["plan", "task breakdown", "prioritize", "prioritise", "strategy"],
}


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    for name, caps in _AGENT_CAPS.items():
        registry.register(_StubAgent(name, caps))
    return registry


def _load_cases(path: Path) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("Eval set must be a JSON list")
    return [case for case in cases if isinstance(case, dict)]


def run_eval(eval_set: Path, *, threshold: float, fail_under: float) -> int:
    router = HybridRouter(registry=_registry(), llm=None, confidence_threshold=threshold)
    cases = _load_cases(eval_set)
    rows: list[dict[str, Any]] = []
    confusion: dict[str, Counter[str]] = defaultdict(Counter)

    for case in cases:
        query = str(case["query"])
        expected = case.get("expected_agent")
        decision = router.route(query)
        actual = decision.agent_name
        ok = actual == expected
        rows.append(
            {
                "ok": ok,
                "query": query,
                "expected": expected,
                "actual": actual,
                "confidence": round(decision.confidence, 3),
                "method": decision.method,
                "reason": decision.reasoning,
                "category": case.get("category"),
            }
        )
        confusion[str(expected)][str(actual)] += 1

    passed = sum(1 for row in rows if row["ok"])
    accuracy = passed / len(rows) if rows else 0.0
    print(f"Hybrid routing eval: {passed}/{len(rows)} passed ({accuracy:.1%})")

    misses = [row for row in rows if not row["ok"]]
    if misses:
        print("\nMisses:")
        for row in misses[:25]:
            print(
                f"- {row['query']!r}: expected {row['expected']}, got {row['actual']} "
                f"({row['confidence']}, {row['method']})"
            )

    print("\nConfusion:")
    for expected, counts in sorted(confusion.items()):
        print(f"{expected}: {dict(counts)}")

    return 0 if accuracy >= fail_under else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=Path(__file__).with_name("eval_set.json"),
    )
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--fail-under", type=float, default=0.90)
    args = parser.parse_args()
    return run_eval(args.eval_set, threshold=args.threshold, fail_under=args.fail_under)


if __name__ == "__main__":
    raise SystemExit(main())
