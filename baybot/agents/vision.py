from __future__ import annotations

from baybot.models import AgentResult, AgentTask
from baybot.services.vision import VisionService

from .base import BaseAgent


class VisionAgent(BaseAgent):
    name = "VISION_AGENT"

    def __init__(self, vision: VisionService | None = None) -> None:
        self.vision = vision

    @property
    def capabilities(self) -> list[str]:
        return ["screen", "screenshot", "see", "look at", "image", "ocr", "vision"]

    def execute(self, task: AgentTask) -> AgentResult:
        if not self.vision:
            return AgentResult(content="Vision service is not configured.", agent=self.name)
        try:
            path = self.vision.capture_screen()
            lowered = task.instruction.lower()
            if "ocr" in lowered or "read" in lowered or "text" in lowered:
                text = self.vision.ocr(path)
                return AgentResult(
                    content=text or f"Captured {path}, but OCR found no text.",
                    agent=self.name,
                    data={"path": str(path)},
                )
            if "what" in lowered or "analyze" in lowered or "look" in lowered:
                answer = self.vision.analyse(path, task.instruction)
                return AgentResult(content=answer, agent=self.name, data={"path": str(path)})
            return AgentResult(
                content=f"Captured the screen at {path}.",
                agent=self.name,
                data={"path": str(path)},
            )
        except Exception as exc:
            return AgentResult(
                content=f"Vision failed: {exc}",
                agent=self.name,
                error=str(exc),
            )
