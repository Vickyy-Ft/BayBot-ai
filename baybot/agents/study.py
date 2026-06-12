from __future__ import annotations

from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.services.study import StudyModeService

from .base import BaseAgent


class StudyModeAgent(BaseAgent):
    name = "STUDY_MODE_AGENT"

    def __init__(self, service: StudyModeService) -> None:
        self.service = service

    @property
    def capabilities(self) -> list[str]:
        return ["study mode", "pomodoro", "focus mode", "stop study"]

    def execute(self, task: AgentTask) -> AgentResult:
        lowered = task.instruction.lower()
        if "stop" in lowered or "deactivate" in lowered:
            return AgentResult(content=self.service.deactivate(), agent=self.name)
        action = HighRiskAction(
            type="process_kill",
            description="Activate study mode",
            scope="Configured distraction apps, study materials, and Pomodoro timer",
            impact="Configured distraction apps may be closed after confirmation.",
        )
        return AgentResult(
            content="Study mode requires confirmation.",
            agent=self.name,
            high_risk_action=action,
            data={"pending_tool": "study_mode.activate"},
        )

    def activate_confirmed(self) -> str:
        return self.service.activate()
