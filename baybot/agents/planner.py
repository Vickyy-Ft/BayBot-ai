from __future__ import annotations

from baybot.llm import ChatMessage, OllamaClient
from baybot.models import AgentResult, AgentTask

from .base import BaseAgent


class PlannerAgent(BaseAgent):
    name = "PLANNER_AGENT"

    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm

    @property
    def capabilities(self) -> list[str]:
        return ["plan", "schedule", "study", "goal", "break down", "roadmap", "deadline"]

    def execute(self, task: AgentTask) -> AgentResult:
        if self.llm and self.llm.is_available():
            prompt = (
                "Create a concise, ordered plan. Include task, estimate, dependency, "
                "and success criterion for each step.\n\nGoal: "
                + task.instruction
            )
            content = self.llm.chat([ChatMessage("user", prompt)])
            return AgentResult(content=content, agent=self.name)

        steps = [
            "Clarify the exact outcome and deadline.",
            "List the smallest useful milestone.",
            "Build or gather the required materials.",
            "Test the result against the goal.",
            "Review what changed and save the workflow as memory.",
        ]
        lines = ["Draft plan:"]
        for index, step in enumerate(steps, 1):
            lines.append(f"{index}. {step}")
        return AgentResult(content="\n".join(lines), agent=self.name)
