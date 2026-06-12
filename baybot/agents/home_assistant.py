from __future__ import annotations

import json
import re

from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.services.home_assistant import HomeAssistantService

from .base import BaseAgent


class HomeAssistantAgent(BaseAgent):
    name = "HOME_ASSISTANT_AGENT"

    def __init__(self, service: HomeAssistantService | None = None) -> None:
        self.service = service

    @property
    def capabilities(self) -> list[str]:
        return ["home assistant", "smart home", "light", "switch", "sensor"]

    def execute(self, task: AgentTask) -> AgentResult:
        if not self.service:
            return AgentResult(content="Home Assistant service is not configured.", agent=self.name)
        lowered = task.instruction.lower()
        if "state" in lowered or "status" in lowered or "list" in lowered:
            try:
                states = self.service.states()
            except Exception as exc:
                return AgentResult(content=f"Home Assistant read failed: {exc}", agent=self.name, error=str(exc))
            lines = ["Home Assistant states:"]
            for item in states[:20]:
                lines.append(f"- {item.get('entity_id')}: {item.get('state')}")
            return AgentResult(content="\n".join(lines), agent=self.name)

        parsed = self._parse_service_call(task.instruction)
        if parsed:
            domain, service, payload = parsed
            action = HighRiskAction(
                type="external_submit",
                description=f"Call Home Assistant service {domain}.{service}",
                scope=json.dumps(payload),
                impact="This can change a smart home device state.",
            )
            return AgentResult(
                content="Home Assistant service call requires confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={
                    "pending_tool": "home_assistant.call_service",
                    "domain": domain,
                    "service": service,
                    "payload": payload,
                },
            )

        return AgentResult(
            content="Use: home assistant call light.turn_on entity_id light.desk",
            agent=self.name,
        )

    def call_confirmed(self, domain: str, service: str, payload: dict[str, object]) -> str:
        if not self.service:
            raise RuntimeError("Home Assistant service is not configured.")
        result = self.service.call_service(domain, service, payload)
        return json.dumps(result)[:1000] if result is not None else "Home Assistant service called."

    def _parse_service_call(self, text: str) -> tuple[str, str, dict[str, str]] | None:
        match = re.search(r"call\s+([a-z_]+)\.([a-z_]+)\s+entity_id\s+(\S+)", text, re.I)
        if not match:
            return None
        return match.group(1), match.group(2), {"entity_id": match.group(3)}
