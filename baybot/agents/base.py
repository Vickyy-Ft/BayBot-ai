from __future__ import annotations

from abc import ABC, abstractmethod

from baybot.models import AgentResult, AgentTask


class BaseAgent(ABC):
    name: str

    @property
    @abstractmethod
    def capabilities(self) -> list[str]:
        """Keywords and phrases used by the local router."""

    @abstractmethod
    def execute(self, task: AgentTask) -> AgentResult:
        """Run the agent task and return a user-facing result."""


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        self._agents[agent.name] = agent

    def get(self, name: str) -> BaseAgent:
        return self._agents[name]

    def all(self) -> list[BaseAgent]:
        return list(self._agents.values())

    def names(self) -> list[str]:
        return list(self._agents.keys())
