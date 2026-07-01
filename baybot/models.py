from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4


AgentName = Literal[
    "PLANNER_AGENT",
    "MEMORY_AGENT",
    "CODING_AGENT",
    "RESEARCH_AGENT",
    "EMAIL_AGENT",
    "CALENDAR_AGENT",
    "DRIVE_AGENT",
    "PC_CONTROL_AGENT",
    "VISION_AGENT",
    "AUTOMATION_AGENT",
    "HOME_ASSISTANT_AGENT",
    "STUDY_MODE_AGENT",
]

MemoryType = Literal["episodic", "semantic", "procedural", "working"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    value = str(uuid4())
    return f"{prefix}_{value}" if prefix else value


@dataclass
class UserRequest:
    text: str
    session_id: str
    source: Literal["voice", "text", "gesture"] = "text"
    attachments: list[Path | bytes] = field(default_factory=list)


@dataclass
class AgentTask:
    instruction: str
    context: dict[str, Any]
    session_id: str
    attachments: list[Path | bytes] = field(default_factory=list)


@dataclass
class HighRiskAction:
    type: Literal[
        "send_email",
        "calendar_reschedule",
        "calendar_cancel",
        "external_submit",
        "file_delete",
        "file_rename",
        "file_move",
        "folder_organize",
        "drive_organize",
        "batch_file_op",
        "process_kill",
        "system_shutdown",
        "system_restart",
        "purchase",
    ]
    description: str
    scope: str
    impact: str


@dataclass
class AgentResult:
    content: str
    agent: str
    data: dict[str, Any] | None = None
    error: str | None = None
    high_risk_action: HighRiskAction | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class MemoryItem:
    id: str
    content: str
    memory_type: MemoryType
    collection: str
    timestamp: datetime
    source: str
    entity_refs: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionRecord:
    id: str
    timestamp: datetime
    session_id: str
    agent: str
    tool: str
    params: dict[str, Any]
    confirm: bool
    status: Literal["planned", "confirmed", "cancelled", "success", "error"]
    user_request: str
    result: str = ""
    affected: list[str] = field(default_factory=list)
    rollback: str | None = None

    @classmethod
    def create(
        cls,
        *,
        session_id: str,
        agent: str,
        tool: str,
        params: dict[str, Any],
        confirm: bool,
        user_request: str,
        status: Literal["planned", "confirmed", "cancelled", "success", "error"] = "planned",
    ) -> "ActionRecord":
        return cls(
            id=new_id("act"),
            timestamp=utc_now(),
            session_id=session_id,
            agent=agent,
            tool=tool,
            params=params,
            confirm=confirm,
            status=status,
            user_request=user_request,
        )
