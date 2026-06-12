from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .action_ledger import ActionLedger
from .agents import (
    AgentRegistry,
    AutomationAgent,
    CalendarAgent,
    CodingAgent,
    DriveAgent,
    EmailAgent,
    HomeAssistantAgent,
    MemoryAgent,
    PCControlAgent,
    PlannerAgent,
    ResearchAgent,
    StudyModeAgent,
    VisionAgent,
)
from .config import BaybotConfig
from .confirmation import ConfirmationGate
from .errors import BaybotError, log_error
from .llm import ChatMessage, OllamaClient
from .models import ActionRecord, AgentResult, AgentTask, HighRiskAction, UserRequest
from .paths import BaybotPaths
from .prompt import BAYBOT_SYSTEM_PROMPT
from .services.automation import AutomationService
from .services.credentials import CredentialStore
from .services.google import CalendarService, DriveService, GmailService, GoogleAuthService
from .services.home_assistant import HomeAssistantService
from .services.notifications import NotificationSystem
from .services.passive import PassiveIntelligenceService
from .services.scheduler import BaybotScheduler
from .services.study import StudyModeService
from .services.system_health import SystemHealthService
from .services.vision import VisionService
from .services.voice import VoiceService, WakeWordListener
from .stores.finance import FinanceStore
from .stores.memory import SQLiteMemoryStore
from .stores.contacts import ContactStore
from .stores.entities import EntityStore
from .stores.vector_memory import ChromaMemoryStore, FaissMemoryStore, Mem0Adapter


@dataclass
class PendingAction:
    action: HighRiskAction
    result: AgentResult
    record: ActionRecord


# Maximum number of conversation turns to keep per session for multi-turn context.
_MAX_HISTORY = 12


class Orchestrator:
    def __init__(
        self,
        *,
        config: BaybotConfig,
        paths: BaybotPaths,
        registry: AgentRegistry,
        memory_agent: MemoryAgent,
        llm: OllamaClient,
        ledger: ActionLedger,
        notifications: NotificationSystem,
        passive: PassiveIntelligenceService,
        scheduler: BaybotScheduler,
        voice: VoiceService,
        wake_word: WakeWordListener,
        health: SystemHealthService,
    ) -> None:
        self.config = config
        self.paths = paths
        self.registry = registry
        self.memory_agent = memory_agent
        self.llm = llm
        self.ledger = ledger
        self.notifications = notifications
        self.passive = passive
        self.scheduler = scheduler
        self.voice = voice
        self.wake_word = wake_word
        self.health = health
        self.confirmation_gate = ConfirmationGate(ledger)
        self.pending_path = paths.db / "pending_actions.json"
        self._pending: dict[str, PendingAction] = self._load_pending()
        # Sliding-window conversation history keyed by session_id.
        self._history: dict[str, list[ChatMessage]] = defaultdict(list)
        # Track last-mentioned contact per session for pronoun resolution.
        self._last_contact: dict[str, str] = {}

    def handle(self, request: UserRequest) -> AgentResult:
        text = request.text.strip()
        if not text:
            return AgentResult(content="Say what you want Baybot to do.", agent="ORCHESTRATOR")

        custom_reply = self._custom_identity_reply(text)
        if custom_reply is not None:
            return custom_reply

        pending = self._pending.get(request.session_id)
        if pending and text.upper() == "YES":
            return self._confirm_pending(request.session_id, pending)
        if pending and text.lower() in {"no", "cancel", "stop"}:
            pending.record.status = "cancelled"
            pending.record.result = "user_cancelled"
            self.ledger.record(pending.record)
            self._pending.pop(request.session_id, None)
            self._save_pending()
            return AgentResult(content="Cancelled.", agent="ORCHESTRATOR")

        if text.lower() == "turn on privacy mode":
            self.config.privacy.mode = True
            return AgentResult(content="Privacy mode enabled. Research and passive tracking are disabled.", agent="ORCHESTRATOR")
        if text.lower() == "turn off privacy mode":
            self.config.privacy.mode = False
            return AgentResult(content="Privacy mode disabled.", agent="ORCHESTRATOR")

        if text.lower() in {"what did you do today?", "show ledger", "action ledger"}:
            return AgentResult(content=self.ledger.summarize_recent(), agent="ORCHESTRATOR")
        if text.lower() in {"morning briefing", "evening summary", "briefing"}:
            result = AgentResult(
                content=self._briefing("evening" if "evening" in text.lower() else "morning"),
                agent="ORCHESTRATOR",
            )
            self._observe(text, result)
            return result

        memory_context = self.memory_agent.context_for(text)
        agent = self.route(text)
        if agent is None:
            content = self.general_chat(text, memory_context, session_id=request.session_id)
            self._store_interaction(text, content)
            result = AgentResult(content=content, agent="ORCHESTRATOR")
            self._observe(text, result)
            return result

        task = AgentTask(
            instruction=text,
            context={"memory": memory_context, "source": request.source},
            session_id=request.session_id,
            attachments=request.attachments,
        )
        result = self._execute_with_retry(agent.name, task)
        if result.high_risk_action:
            record = ActionRecord.create(
                session_id=request.session_id,
                agent=result.agent,
                tool=(result.data or {}).get("pending_tool", result.high_risk_action.type),
                params=result.data or {},
                confirm=True,
                user_request=text,
            )
            self.ledger.record(record)
            self._pending[request.session_id] = PendingAction(
                action=result.high_risk_action,
                result=result,
                record=record,
            )
            self._save_pending()
            result.content = self.confirmation_gate.explain(result.high_risk_action)
            return result

        self._store_interaction(text, result.content)
        self._observe(text, result)
        return result

    def _custom_identity_reply(self, text: str) -> AgentResult | None:
        lowered = text.lower().strip()
        normalized = lowered.rstrip("?.! ")

        if "king of baybot" in normalized or normalized in {"who is the king of baybot", "who's the king of baybot"}:
            return AgentResult(
                content=(
                    "👑 **King Vignesh** — the creator, dreamer, and architect behind BayBot's vision.\n\n"
                    "A mind that builds beyond the screen,\n"
                    "Turning ideas into machines.\n"
                    "Curious, creative, bold, and bright,\n"
                    "Chasing new dreams day and night.\n\n"
                    "With code, cloud, and purpose in sight,\n"
                    "You shape the future, one step at a time."
                ),
                agent="ORCHESTRATOR",
            )

        if "queen of baybot" in normalized or normalized in {"who is the queen of baybot", "who's the queen of baybot"}:
            return AgentResult(
                content=(
                    "👑 **Queen Vishnu** — the graceful inspiration behind the kingdom.\n\n"
                    "Her smile blooms like the first light of dawn,\n"
                    "Gentle and bright, effortlessly warm.\n"
                    "With eyes that sparkle like stars above,\n"
                    "She carries beauty wrapped in grace and love.\n\n"
                    "A heart so kind and a spirit so true,\n"
                    "The world feels brighter around Vishnu. ✨💖"
                ),
                agent="ORCHESTRATOR",
            )

        return None

    def route(self, text: str):
        lowered = text.lower()
        # Hard-coded priority routes for unambiguous intents.
        if any(word in lowered for word in ["meeting", "calendar event", "appointment"]):
            return self.registry.get("CALENDAR_AGENT")
        if any(word in lowered for word in ["screenshot", "look at my screen", "what's on screen"]):
            return self.registry.get("VISION_AGENT")

        # Keyword scoring across all registered agents.
        best_agent = None
        best_score = 0
        for agent in self.registry.all():
            score = 0
            for capability in agent.capabilities:
                if capability in lowered:
                    score += len(capability.split()) + 1
            if score > best_score:
                best_agent = agent
                best_score = score
        if best_agent is not None and best_score > 0:
            return best_agent

        # LLM-assisted routing fallback when keyword matching fails.
        return self._llm_route(text)

    def _execute_with_retry(self, agent_name: str, task: AgentTask) -> AgentResult:
        agent = self.registry.get(agent_name)
        last_error: BaseException | None = None
        for attempt in range(2):
            try:
                return agent.execute(task)
            except Exception as exc:  # pragma: no cover - defensive boundary
                last_error = exc
                log_error(
                    self.paths.error_log,
                    f"{agent_name} failed on attempt {attempt + 1}: {task.instruction}",
                    exc,
                )
        return AgentResult(
            content=f"{agent_name} failed: {last_error}",
            agent=agent_name,
            error=str(last_error),
        )

    def _confirm_pending(self, session_id: str, pending: PendingAction) -> AgentResult:
        pending.record.status = "confirmed"
        pending.record.result = "user_confirmed"
        self.ledger.record(pending.record)
        self._pending.pop(session_id, None)
        self._save_pending()
        tool = (pending.result.data or {}).get("pending_tool")
        data = pending.result.data or {}
        task = AgentTask(
            instruction=pending.record.user_request,
            context={},
            session_id=session_id,
        )

        if tool == "memory.clear_all":
            count = self.memory_agent.clear_all()
            pending.record.status = "success"
            pending.record.result = f"cleared {count} memories"
            self.ledger.record(pending.record)
            return AgentResult(content=f"Cleared {count} memories.", agent="MEMORY_AGENT")

        try:
            if tool == "email.send_email":
                agent = self.registry.get("EMAIL_AGENT")
                message_id = agent.send_confirmed(data["to"], data["subject"], data["body"])  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = message_id
                self.ledger.record(pending.record)
                return AgentResult(content="Sent email successfully.", agent="EMAIL_AGENT")

            if tool == "email.send_with_attachment":
                agent = self.registry.get("EMAIL_AGENT")
                message_id = agent.send_with_attachment_confirmed(  # type: ignore[attr-defined]
                    data["to"], data["subject"], data["body"], data["attachment"],
                )
                pending.record.status = "success"
                pending.record.result = message_id
                self.ledger.record(pending.record)
                return AgentResult(content="Sent email with attachment successfully.", agent="EMAIL_AGENT")

            if tool == "calendar.create_event":
                agent = self.registry.get("CALENDAR_AGENT")
                event_id = agent.create_confirmed(  # type: ignore[attr-defined]
                    data["summary"],
                    data["start_iso"],
                    data["end_iso"],
                    data.get("description", ""),
                )
                pending.record.status = "success"
                pending.record.result = event_id
                self.ledger.record(pending.record)
                return AgentResult(content="Created calendar event successfully.", agent="CALENDAR_AGENT")

            if tool == "pc.run_command":
                agent = self.registry.get("PC_CONTROL_AGENT")
                output = agent.run_command_confirmed(data["command"], task)  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="PC_CONTROL_AGENT")

            if tool == "pc.close_application":
                agent = self.registry.get("PC_CONTROL_AGENT")
                output = agent.close_application_confirmed(data["app"], task)  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="PC_CONTROL_AGENT")

            if tool == "pc.system_operation":
                agent = self.registry.get("PC_CONTROL_AGENT")
                output = agent.system_operation_confirmed(data["instruction"], task)  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="PC_CONTROL_AGENT")

            if tool == "home_assistant.call_service":
                agent = self.registry.get("HOME_ASSISTANT_AGENT")
                output = agent.call_confirmed(  # type: ignore[attr-defined]
                    data["domain"],
                    data["service"],
                    data["payload"],
                )
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="HOME_ASSISTANT_AGENT")

            if tool == "study_mode.activate":
                agent = self.registry.get("STUDY_MODE_AGENT")
                output = agent.activate_confirmed()  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="STUDY_MODE_AGENT")

            if tool == "drive.upload":
                agent = self.registry.get("DRIVE_AGENT")
                output = agent.upload_confirmed(data["path"])  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="DRIVE_AGENT")

            if tool == "drive.download":
                agent = self.registry.get("DRIVE_AGENT")
                output = agent.download_confirmed(data["file_id"], data["dest_path"])  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="DRIVE_AGENT")

            if tool == "drive.create_folder":
                agent = self.registry.get("DRIVE_AGENT")
                output = agent.create_folder_confirmed(data["name"])  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="DRIVE_AGENT")

            if tool == "drive.delete":
                agent = self.registry.get("DRIVE_AGENT")
                output = agent.delete_confirmed(data["file_id"])  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="DRIVE_AGENT")

            if tool == "drive.rename":
                agent = self.registry.get("DRIVE_AGENT")
                output = agent.rename_confirmed(data["file_id"], data["new_name"])  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = output[:1000]
                self.ledger.record(pending.record)
                return AgentResult(content=output, agent="DRIVE_AGENT")
        except Exception as exc:
            pending.record.status = "error"
            pending.record.result = str(exc)
            self.ledger.record(pending.record)
            log_error(self.paths.error_log, f"Confirmed action failed: {tool}", exc)
            return AgentResult(content=f"Confirmed action failed: {exc}", agent="ORCHESTRATOR", error=str(exc))

        return AgentResult(
            content=(
                "Confirmed. That tool is not enabled in this MVP, so I did not perform the action."
            ),
            agent="ORCHESTRATOR",
        )

    def _store_interaction(self, text: str, response: str) -> None:
        try:
            self.memory_agent.store_interaction(text, response)
        except Exception as exc:  # pragma: no cover - logging fallback only
            log_error(self.paths.error_log, "Failed to store conversation memory", exc)

    def _load_pending(self) -> dict[str, PendingAction]:
        if not self.pending_path.exists():
            return {}
        try:
            raw = json.loads(self.pending_path.read_text(encoding="utf-8"))
            pending: dict[str, PendingAction] = {}
            for session_id, item in raw.items():
                action = HighRiskAction(**item["action"])
                record_data = item["record"]
                record_data["timestamp"] = datetime.fromisoformat(record_data["timestamp"])
                record = ActionRecord(**record_data)
                result_data = item["result"]
                result = AgentResult(
                    content=result_data["content"],
                    agent=result_data["agent"],
                    data=result_data.get("data"),
                    error=result_data.get("error"),
                    high_risk_action=action,
                )
                pending[str(session_id)] = PendingAction(action=action, result=result, record=record)
            return pending
        except Exception as exc:
            log_error(self.paths.error_log, "Failed to load pending actions", exc)
            return {}

    def _save_pending(self) -> None:
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, dict[str, Any]] = {}
        for session_id, pending in self._pending.items():
            record = asdict(pending.record)
            record["timestamp"] = pending.record.timestamp.isoformat()
            payload[session_id] = {
                "action": asdict(pending.action),
                "result": {
                    "content": pending.result.content,
                    "agent": pending.result.agent,
                    "data": pending.result.data,
                    "error": pending.result.error,
                },
                "record": record,
            }
        self.pending_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

    def _observe(self, text: str, result: AgentResult) -> None:
        if not self.config.passive.enabled or self.config.privacy.mode:
            return
        try:
            self.passive.observe(
                "interaction",
                f"{result.agent}: {text[:120]}",
                {"ok": result.ok},
            )
        except Exception as exc:
            log_error(self.paths.error_log, "Passive observation failed", exc)

    def _briefing(self, kind: str) -> str:
        health = self.health.snapshot()
        insights = self.passive.insights(limit=3)
        lines = [f"{kind.title()} briefing:"]
        lines.append(
            f"System: CPU {health['cpu_percent']}%, battery {health['battery_percent']}%, "
            f"disk free {health['disk_free_gb']} GB."
        )
        if insights:
            lines.append("Recent patterns:")
            lines.extend(f"- {insight}" for insight in insights)
        else:
            lines.append("No passive insights yet.")
        alerts = self.health.alerts()
        if alerts:
            lines.append("Alerts:")
            lines.extend(f"- {alert}" for alert in alerts)
        if kind == "evening":
            lines.append("Action ledger:")
            lines.append(self.ledger.summarize_recent(limit=5))
        return "\n".join(lines)

    def status(self) -> dict[str, Any]:
        return {
            "ollama": self.llm.is_available(),
            "agents": self.registry.names(),
            "privacy_mode": self.config.privacy.mode,
            "notifications": self.config.notifications.enabled,
            "wake_word_enabled": self.config.wake_word.enabled,
            "memory_backend": self.config.memory.backend,
            "passive_insights": self.passive.insights(limit=3),
        }

    def general_chat(self, text: str, memory_context: str, session_id: str = "") -> str:
        if not self.llm.is_available():
            return "Ollama is not reachable. Start Ollama, then run this again."
        system = BAYBOT_SYSTEM_PROMPT.format(owner_name=self.config.owner_name)
        if memory_context:
            system = system + "\n\nBackground context (use silently, do not repeat or quote):\n" + memory_context
        messages: list[ChatMessage] = [ChatMessage("system", system)]
        # Inject recent conversation history for multi-turn coherence.
        if session_id:
            messages.extend(self._history[session_id][-_MAX_HISTORY:])
        messages.append(ChatMessage("user", text))
        try:
            reply = self.llm.chat(messages)
            # Strip any memory context block the model may have echoed.
            import re as _re
            reply = _re.sub(r"---MEMORY CONTEXT---.*?---END CONTEXT---", "", reply, flags=_re.S).strip()
            # Record this exchange in the session history.
            if session_id:
                self._history[session_id].append(ChatMessage("user", text))
                self._history[session_id].append(ChatMessage("assistant", reply))
                # Trim to sliding window.
                self._history[session_id] = self._history[session_id][-_MAX_HISTORY:]
            return reply
        except BaybotError as exc:
            log_error(self.paths.error_log, "Ollama chat failed", exc)
            return (
                f"Local model request failed: {exc}. "
                f"Check that Ollama has model '{self.config.llm.model}' pulled."
            )

    def _llm_route(self, text: str):
        """Use a short LLM classification prompt to pick an agent when keywords fail."""
        if not self.llm.is_available():
            return None
        agent_names = self.registry.names()
        prompt = (
            "You are a request router. Given the user request below, respond with ONLY the "
            "agent name that should handle it, or NONE if it's general conversation.\n"
            f"Available agents: {', '.join(agent_names)}\n"
            f"User request: {text}\n"
            "Agent name:"
        )
        try:
            answer = self.llm.chat([ChatMessage("user", prompt)]).strip().upper()
            # Clean up the LLM answer to extract a valid agent name.
            for name in agent_names:
                if name in answer:
                    return self.registry.get(name)
        except Exception as exc:
            log_error(self.paths.error_log, "LLM routing failed", exc)
        return None


def build_orchestrator(paths: BaybotPaths, config: BaybotConfig) -> Orchestrator:
    paths.ensure()
    ledger = ActionLedger(paths.audit_log, paths.action_log)
    llm = OllamaClient(config.llm)
    sqlite_memory = SQLiteMemoryStore(
        paths.memory_db,
        recency_boost_days=config.memory.recency_boost_days,
    )
    memory_store = sqlite_memory
    if config.memory.backend.lower() == "chroma":
        try:
            memory_store = ChromaMemoryStore(Path(config.memory.chroma_path), llm, fallback=sqlite_memory)
        except Exception as exc:
            log_error(paths.error_log, "Chroma memory backend unavailable; using SQLite", exc)
    elif config.memory.backend.lower() == "faiss":
        try:
            memory_store = FaissMemoryStore(Path(config.memory.faiss_path), llm, fallback=sqlite_memory)
        except Exception as exc:
            log_error(paths.error_log, "FAISS memory backend unavailable; using SQLite", exc)
    finance_store = FinanceStore(paths.finance_db)
    contact_store = ContactStore(paths.contacts_db)
    entity_store = EntityStore(paths.entities_db)

    notifications = NotificationSystem(config.notifications, paths.notification_log)
    credentials = CredentialStore(paths.credentials)
    google_auth = GoogleAuthService(config.google, credentials)
    gmail = GmailService(google_auth)
    calendar = CalendarService(google_auth)
    drive = DriveService(google_auth)
    vision = VisionService(config.vision, llm)
    automation = AutomationService(Path(config.automation.workflows_db))
    home_assistant = HomeAssistantService(config.home_assistant, credentials)
    passive = PassiveIntelligenceService(Path(config.passive.observations_db))
    health = SystemHealthService()
    scheduler = BaybotScheduler(config.schedule, notifications, health)
    voice = VoiceService(config.voice)
    wake_word = WakeWordListener(config.wake_word)
    study = StudyModeService(config.study_mode, notifications)

    registry = AgentRegistry()

    memory_agent = MemoryAgent(memory_store, finance_store, config, contact_store, entity_store)
    if config.memory.use_mem0:
        try:
            memory_agent.mem0 = Mem0Adapter()  # type: ignore[attr-defined]
        except Exception as exc:
            log_error(paths.error_log, "Mem0 unavailable", exc)

    for agent in [
        PlannerAgent(llm),
        memory_agent,
        CodingAgent(llm),
        ResearchAgent(config, llm),
        EmailAgent(gmail, llm, contact_store),
        CalendarAgent(calendar, contact_store),
        DriveAgent(drive),
        PCControlAgent(ledger),
        VisionAgent(vision),
        AutomationAgent(automation),
        HomeAssistantAgent(home_assistant),
        StudyModeAgent(study),
    ]:
        registry.register(agent)

    return Orchestrator(
        config=config,
        paths=paths,
        registry=registry,
        memory_agent=memory_agent,
        llm=llm,
        ledger=ledger,
        notifications=notifications,
        passive=passive,
        scheduler=scheduler,
        voice=voice,
        wake_word=wake_word,
        health=health,
    )
