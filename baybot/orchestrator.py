from __future__ import annotations

import json
import logging
import re
import time
from collections import OrderedDict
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
from .prompts.semantic import (
    build_intent_prompt,
    build_parameter_prompt,
    build_routing_prompt,
)
from .routing import HybridRouter
from .services.automation import AutomationService
from .services.credentials import CredentialStore
from .services.google import CalendarService, DriveService, GmailService, GoogleAuthService
from .services.home_assistant import HomeAssistantService
from .services.metrics import MetricsCollector, get_metrics
from .services.notifications import NotificationSystem
from .services.passive import PassiveIntelligenceService
from .services.scheduler import BaybotScheduler
from .services.study import StudyModeService
from .services.system_health import SystemHealthService
from .services.vision import VisionService
from .services.voice import VoiceService, WakeWordListener
from .services.research import WebResearchService
from .stores.finance import FinanceStore
from .stores.memory import SQLiteMemoryStore
from .stores.contacts import ContactStore
from .stores.entities import EntityStore
from .stores.vector_memory import ChromaMemoryStore, FaissMemoryStore, Mem0Adapter


logger = logging.getLogger(__name__)


@dataclass
class PendingAction:
    action: HighRiskAction
    result: AgentResult
    record: ActionRecord


# Maximum number of conversation turns to keep per session for multi-turn context.
_MAX_HISTORY = 12
# Sessions inactive longer than this (seconds) are evicted from the in-memory history dict.
_SESSION_TTL_S = 3600  # 1 hour
# Hard cap on how many distinct session_ids may sit in the history dict at once.
# Oldest-seen sessions are evicted when the cap is reached (LRU-style).
_MAX_SESSIONS = 256

# ─── Routing tier labels (used in structured routing log entries) ─────────────
#
# The routing pipeline has exactly THREE tiers, tried in order:
#
#   Tier 1 – HybridRouter (embedding + example + deterministic guard)
#             This is the canonical, primary router.  It runs for every request
#             when semantic routing is enabled (default).
#
#   Tier 2 – Keyword fallback (_route_keywords)
#             Fast, dependency-free heuristics.  Runs only when Tier 1 produces
#             no confident result and ``fallback_to_keywords`` is True.
#
#   Tier 3 – LLM fallback (_llm_route)
#             A short single-turn prompt to the local model.  Last resort when
#             both earlier tiers fail.  Called exclusively from _route_keywords.
#
# SemanticRouter (embedding-only) is INTENTIONALLY NOT called from route().
# It exists as a standalone tool for the eval harness and integration tests;
# all production routing flows through HybridRouter.
#
_ROUTE_TIER_HYBRID   = "hybrid"
_ROUTE_TIER_KEYWORD  = "keyword_fallback"
_ROUTE_TIER_LLM      = "llm_fallback"
_ROUTE_TIER_DISABLED = "keyword"  # semantic disabled — keyword only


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
        # Stored as an OrderedDict so we can evict the least-recently-used
        # entry when the hard cap _MAX_SESSIONS is reached.
        self._history: OrderedDict[str, list[ChatMessage]] = OrderedDict()
        # Track last-seen timestamp per session for TTL eviction.
        self._history_last_seen: dict[str, float] = {}
        # Track last-mentioned contact per session for pronoun resolution.
        self._last_contact: dict[str, str] = {}
        # Session-level routing debug state (overwritten each request).
        self._last_route_intent: dict | None = None
        self._last_route_decision: object | None = None

        # Observability — process-wide singleton so metrics survive across
        # multiple Orchestrator instances in tests.
        self.metrics: MetricsCollector = get_metrics()

        # Single routing engine: HybridRouter handles embeddings + fallback.
        semantic_cfg = getattr(config.routing, "semantic", None)
        self.hybrid_router = HybridRouter(
            registry=registry,
            llm=llm,
            cache_path=paths.db,
            confidence_threshold=float(getattr(semantic_cfg, "confidence_threshold", 0.60)),
            arbitration_margin=float(getattr(semantic_cfg, "arbitration_margin", 0.08)),
            direct_threshold=float(getattr(semantic_cfg, "direct_threshold", 0.78)),
        )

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
        self._log_routing_outcome(text, result)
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
        """Route a user query to the best-matching agent.

        Pipeline (three tiers, tried in order):

        1. **HybridRouter** — embedding + example + deterministic guard.
           Primary router when semantic routing is enabled.
        2. **Keyword fallback** — fast heuristics when Tier 1 is uncertain.
           Only used when ``fallback_to_keywords`` is True.
        3. **LLM fallback** — single-turn LLM prompt as last resort.
           Called from within the keyword fallback path.

        Returns the matched agent, or None (general chat handles None).
        """
        self._last_route_intent = None
        self._last_route_decision = None

        semantic_cfg = getattr(self.config.routing, "semantic", None)
        semantic_enabled    = bool(getattr(semantic_cfg, "enabled", True))
        hybrid_enabled      = bool(getattr(semantic_cfg, "hybrid_enabled", True))
        fallback_to_keywords = bool(getattr(semantic_cfg, "fallback_to_keywords", True))
        threshold = float(getattr(semantic_cfg, "confidence_threshold", 0.60))

        # ── Tier 1: HybridRouter ──────────────────────────────────────────────
        if semantic_enabled and hybrid_enabled:
            intent = self._extract_intent(text)
            self._last_route_intent = intent

            decision = self.hybrid_router.route(
                text,
                extracted_intent=intent,
                llm_arbitrator=self._semantic_route,
            )
            self._last_route_decision = decision
            self._last_route_intent = decision.intent

            # Safety guard blocks even keyword fallback.
            if decision.safety_flags:
                self._log_routing_decision(
                    text, None, decision.confidence,
                    _ROUTE_TIER_HYBRID, f"safety_flags={decision.safety_flags}",
                )
                return None

            if decision.needs_clarification:
                self._log_routing_decision(
                    text, decision.agent_name, decision.confidence,
                    _ROUTE_TIER_HYBRID,
                    decision.clarify_question or decision.reasoning,
                )
                return None

            if decision.agent_name and not self._is_general_agent(decision.agent_name):
                if decision.confidence >= threshold:
                    agent = self._agent_from_semantic_name(decision.agent_name)
                    if agent is not None:
                        self._log_routing_decision(
                            text, agent.name, decision.confidence,
                            _ROUTE_TIER_HYBRID, decision.reasoning,
                        )
                        return agent
                    logger.warning("HybridRouter chose unknown agent: %s", decision.agent_name)
                else:
                    self._log_routing_decision(
                        text, decision.agent_name, decision.confidence,
                        f"{_ROUTE_TIER_HYBRID}_low_confidence", decision.reasoning,
                    )

            # Tier 1 produced no confident winner → try Tier 2.
            if not fallback_to_keywords:
                self._log_routing_decision(
                    text, None, decision.confidence,
                    _ROUTE_TIER_HYBRID, decision.reasoning,
                )
                return None

            agent = self._route_keywords(text)
            if agent is not None:
                self._log_routing_decision(
                    text, agent.name, 0.50,
                    _ROUTE_TIER_KEYWORD, "hybrid router below threshold",
                )
            return agent

        # ── Semantic-only (hybrid disabled) path ──────────────────────────────
        if semantic_enabled:
            intent = self._extract_intent(text)
            if intent is not None:
                self._last_route_intent = intent
                decision = self._semantic_route(intent)
                if decision is not None:
                    agent_name, confidence, reason = self._apply_semantic_routing_rules(
                        text, intent, decision,
                    )
                    self._last_route_decision = decision

                    if bool(decision.get("needs_clarification")):
                        self._log_routing_decision(
                            text, agent_name, confidence,
                            "semantic_clarification",
                            decision.get("clarify_question") or "clarification requested",
                        )
                        return None

                    if agent_name and not self._is_general_agent(agent_name):
                        if confidence >= threshold:
                            agent = self._agent_from_semantic_name(agent_name)
                            if agent is not None:
                                self._log_routing_decision(
                                    text, agent.name, confidence, "semantic", reason,
                                )
                                return agent
                            logger.warning("Semantic router chose unknown agent: %s", agent_name)
                        else:
                            self._log_routing_decision(
                                text, agent_name, confidence,
                                "semantic_low_confidence", reason,
                            )

            if fallback_to_keywords:
                agent = self._route_keywords(text)
                if agent is not None:
                    self._log_routing_decision(
                        text, agent.name, 0.50,
                        _ROUTE_TIER_KEYWORD, "semantic route failed",
                    )
                    return agent
            self._log_routing_decision(text, None, 0.0, _ROUTE_TIER_KEYWORD, "no keyword match")
            return None

        # ── Tier 2 only (semantic fully disabled) ─────────────────────────────
        agent = self._route_keywords(text)
        if agent is not None:
            self._log_routing_decision(
                text, agent.name, 0.50, _ROUTE_TIER_DISABLED, "semantic disabled",
            )
            return agent
        self._log_routing_decision(text, None, 0.0, _ROUTE_TIER_DISABLED, "no route")
        return None

    def _extract_intent(self, text: str) -> dict[str, Any] | None:
        """Layer 1: parse free-form text into BayBot's intent taxonomy."""
        intent_cfg = getattr(self.config.routing, "intent_extraction", None)
        if not bool(getattr(intent_cfg, "enabled", True)):
            return None
        try:
            if not self.llm.is_available():
                return None
            prompt = build_intent_prompt(text)
            response = self._routing_chat(prompt)
            data = self._parse_json_response(response)
            if not isinstance(data, dict):
                return None
            entities = data.get("entities")
            if not isinstance(entities, dict):
                data["entities"] = {}
            data["confidence"] = self._coerce_confidence(data.get("confidence"))
            data["base_intent"] = str(data.get("base_intent") or "unclear")
            data["action_type"] = str(data.get("action_type") or "")
            data["primary_entity"] = data.get("primary_entity") or ""
            data["negated"] = bool(data.get("negated", False))
            data["reasoning"] = str(data.get("reasoning") or "")
            return data
        except BaybotError as exc:
            logger.warning("Intent extraction unavailable: %s", exc)
            return None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            log_error(self.paths.error_log, f"Intent extraction parse error: {text}", exc)
            logger.warning("Intent extraction failed to parse response", exc_info=True)
            return None
        except OSError as exc:
            log_error(self.paths.error_log, f"Intent extraction I/O error: {text}", exc)
            logger.warning("Intent extraction I/O error", exc_info=True)
            return None

    def _semantic_route(self, intent: dict[str, Any]) -> dict[str, Any] | None:
        """Layer 2: map a structured intent to a BayBot agent."""
        try:
            if not self.llm.is_available():
                return None
            prompt = build_routing_prompt(intent)
            response = self._routing_chat(prompt)
            data = self._parse_json_response(response)
            if not isinstance(data, dict):
                return None
            data["agent"] = str(data.get("agent") or "GeneralAgent")
            data["confidence"] = self._coerce_confidence(data.get("confidence"))
            data["reasoning"] = str(data.get("reasoning") or "")
            data["needs_clarification"] = bool(data.get("needs_clarification", False))
            data["clarify_question"] = data.get("clarify_question")
            return data
        except BaybotError as exc:
            logger.warning("Semantic routing unavailable: %s", exc)
            return None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            log_error(self.paths.error_log, f"Semantic routing parse error: {intent}", exc)
            logger.warning("Semantic routing failed to parse response", exc_info=True)
            return None
        except OSError as exc:
            log_error(self.paths.error_log, f"Semantic routing I/O error: {intent}", exc)
            logger.warning("Semantic routing I/O error", exc_info=True)
            return None

    def _extract_parameters(
        self,
        agent_name: str,
        intent: dict[str, Any],
        user_message: str,
    ) -> dict[str, Any] | None:
        """Layer 3: extract agent parameters for future structured execution hooks."""
        try:
            if not self.llm.is_available():
                return None
            prompt = build_parameter_prompt(intent, agent_name, user_message)
            response = self._routing_chat(prompt)
            data = self._parse_json_response(response)
            return data if isinstance(data, dict) else None
        except BaybotError as exc:
            logger.warning("Parameter extraction unavailable: %s", exc)
            return None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            log_error(self.paths.error_log, f"Parameter extraction parse error: {user_message}", exc)
            return None
        except OSError as exc:
            log_error(self.paths.error_log, f"Parameter extraction I/O error: {user_message}", exc)
            return None

    def _routing_chat(self, prompt: str) -> str:
        """Call the configured routing model, falling back to the default LLM model if missing."""
        intent_cfg = getattr(self.config.routing, "intent_extraction", None)
        model = getattr(intent_cfg, "model", None) or None
        try:
            return self.llm.chat([ChatMessage("user", prompt)], model=model)
        except BaybotError as exc:
            if model and "HTTP 404" in str(exc):
                logger.warning(
                    "Routing model %s is unavailable in Ollama; retrying with default model %s",
                    model,
                    self.config.llm.model,
                )
                return self.llm.chat([ChatMessage("user", prompt)], model=None)
            raise

    def _route_keywords(self, text: str):
        """Safe keyword fallback preserving the pre-semantic router behavior."""
        lowered = text.lower()

        if self._is_sensitive_negated_recall(lowered):
            return None

        if any(word in lowered for word in ["screenshot", "look at my screen", "what's on screen"]):
            return self._safe_get_agent("VISION_AGENT")

        if self._looks_like_email_request(lowered):
            return self._safe_get_agent("EMAIL_AGENT")

        if self._looks_like_time_bound_reminder(lowered):
            return self._safe_get_agent("CALENDAR_AGENT")

        if self._looks_like_calendar_request(lowered):
            return self._safe_get_agent("CALENDAR_AGENT")

        if self._looks_like_memory_request(lowered):
            return self._safe_get_agent("MEMORY_AGENT")

        if "study mode" in lowered or "focus mode" in lowered or "pomodoro" in lowered:
            return self._safe_get_agent("STUDY_MODE_AGENT")

        if self._looks_like_pc_request(lowered):
            return self._safe_get_agent("PC_CONTROL_AGENT")

        if self._looks_like_coding_request(lowered):
            return self._safe_get_agent("CODING_AGENT")

        if self._looks_like_research_request(lowered):
            return self._safe_get_agent("RESEARCH_AGENT")

        best_agent = None
        best_score = 0
        for agent in self.registry.all():
            score = 0
            for capability in agent.capabilities:
                if capability.lower() in lowered:
                    score += len(capability.split()) + 1
            if score > best_score:
                best_agent = agent
                best_score = score
        if best_agent is not None and best_score > 0:
            return best_agent

        embedding_agent = self._embedding_route(text)
        if embedding_agent is not None:
            return embedding_agent

        return self._llm_route(text)

    def _apply_semantic_routing_rules(
        self,
        text: str,
        intent: dict[str, Any],
        decision: dict[str, Any],
    ) -> tuple[str | None, float, str]:
        base_intent = str(intent.get("base_intent") or "unclear")
        entities = intent.get("entities") if isinstance(intent.get("entities"), dict) else {}
        agent_name = decision.get("agent")
        confidence = self._coerce_confidence(decision.get("confidence"))
        reason = str(decision.get("reasoning") or "")

        if base_intent == "recall_memory" and bool(intent.get("negated")):
            item = str(entities.get("item") or intent.get("primary_entity") or "")
            if self._is_sensitive_entity(item):
                return "GeneralAgent", max(confidence, 0.65), "Sensitive forgotten secret should not be auto-retrieved."
            return "MemoryAgent", max(confidence, 0.90), "Negated recall still asks BayBot to recover stored information."

        if base_intent == "create_event":
            if self._intent_has_time(intent) or self._text_has_time(text):
                return "CalendarAgent", max(confidence, 0.90), "Time-bound reminder belongs on the calendar."
            return "MemoryAgent", max(confidence, 0.70), "Untimed reminder is a note to remember."

        return str(agent_name) if agent_name is not None else None, confidence, reason

    def _embedding_route(self, text: str):
        try:
            decision = self.hybrid_router.route(text)
            return self._agent_from_semantic_name(decision.agent_name) if decision.agent_name else None
        except (BaybotError, OSError, RuntimeError) as exc:
            log_error(self.paths.error_log, f"Embedding routing failed: {text}", exc)
            return None

    def _parse_json_response(self, response: str) -> dict[str, Any] | None:
        cleaned = re.sub(r"```(?:json)?\s*", "", response, flags=re.I).replace("```", "").strip()
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.S)
            if not match:
                return None
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _coerce_confidence(value: Any) -> float:
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, confidence))

    def _agent_from_semantic_name(self, agent_name: str | None):
        normalized = self._normalize_agent_name(agent_name)
        if normalized is None:
            return None
        return self._safe_get_agent(normalized)

    def _normalize_agent_name(self, agent_name: str | None) -> str | None:
        if not agent_name:
            return None
        compact = re.sub(r"[^A-Za-z]", "", str(agent_name)).upper()
        mapping = {
            "MEMORYAGENT": "MEMORY_AGENT",
            "EMAILAGENT": "EMAIL_AGENT",
            "CALENDARAGENT": "CALENDAR_AGENT",
            "RESEARCHAGENT": "RESEARCH_AGENT",
            "CODINGAGENT": "CODING_AGENT",
            "PCCONTROLAGENT": "PC_CONTROL_AGENT",
            "PLANNERAGENT": "PLANNER_AGENT",
            "PLANNINGAGENT": "PLANNER_AGENT",
            "VISIONAGENT": "VISION_AGENT",
            "GENERALAGENT": None,
            "NONE": None,
        }
        if compact in mapping:
            return mapping[compact]
        upper = str(agent_name).strip().upper()
        return upper if upper in self.registry.names() else None

    @staticmethod
    def _is_general_agent(agent_name: str | None) -> bool:
        if not agent_name:
            return True
        compact = re.sub(r"[^A-Za-z]", "", str(agent_name)).upper()
        return compact in {"GENERAL", "GENERALAGENT", "NONE"}

    def _safe_get_agent(self, name: str):
        try:
            return self.registry.get(name)
        except KeyError:
            return None

    @staticmethod
    def _intent_has_time(intent: dict[str, Any]) -> bool:
        entities = intent.get("entities") if isinstance(intent.get("entities"), dict) else {}
        for key in ["time", "date", "datetime", "start_time", "deadline"]:
            if entities.get(key):
                return True
        return False

    @staticmethod
    def _text_has_time(text: str) -> bool:
        lowered = text.lower()
        if re.search(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b", lowered):
            return True
        if re.search(r"\b\d{1,2}\s*o\s*'?clock\b", lowered):
            return True
        return any(
            word in lowered
            for word in [
                "today",
                "tomorrow",
                "tonight",
                "next monday",
                "next tuesday",
                "next wednesday",
                "next thursday",
                "next friday",
                "next saturday",
                "next sunday",
            ]
        )

    @staticmethod
    def _is_sensitive_entity(text: str) -> bool:
        lowered = text.lower()
        return any(secret in lowered for secret in ["pin", "password", "otp", "cvv", "passcode"])

    def _is_sensitive_negated_recall(self, lowered: str) -> bool:
        if not re.search(r"\b(?:do not|don't|dont|cannot|can't|cant)\s+remember\b", lowered):
            return False
        return self._is_sensitive_entity(lowered)

    def _looks_like_email_request(self, lowered: str) -> bool:
        if any(word in lowered for word in ["email", "gmail", "inbox", "draft", "reply", "mail"]):
            return True
        return bool(
            re.match(r"^(?:message|tell|ping|inform|notify)\s+\w+", lowered)
            or re.match(r"^(?:say|greet|wish)\s+.+\s+to\s+\w+", lowered)
        )

    def _looks_like_time_bound_reminder(self, lowered: str) -> bool:
        if not re.search(r"\b(?:remind|reminder|remainder|remember)\b", lowered):
            return False
        return self._text_has_time(lowered)

    def _looks_like_calendar_request(self, lowered: str) -> bool:
        if any(word in lowered for word in ["meeting", "calendar event", "appointment"]):
            return True
        if re.search(r"\b(?:schedule|book|create|add|set)\b", lowered) and any(
            word in lowered for word in ["event", "meeting", "call", "appointment"]
        ):
            return True
        return "calendar" in lowered and any(word in lowered for word in ["show", "list", "upcoming", "today"])

    def _looks_like_memory_request(self, lowered: str) -> bool:
        if re.search(r"\b(?:jot|jotted|note|remember|save|store)\b", lowered):
            return True
        if re.search(r"\b(?:spent|paid|bought|purchased)\b", lowered):
            return True
        if re.search(r"\bwhat\s+did\s+i\s+(?:buy|spend|purchase)", lowered):
            return True
        return any(word in lowered for word in ["memory", "memories", "expense", "spending", "budget"])

    @staticmethod
    def _looks_like_pc_request(lowered: str) -> bool:
        return bool(
            re.match(r"^(?:open|launch|run command|shell|close)\b", lowered)
            or "run command" in lowered
        )

    @staticmethod
    def _looks_like_coding_request(lowered: str) -> bool:
        return any(word in lowered for word in ["code", "debug", "program", "script", "function", "repo"])

    @staticmethod
    def _looks_like_research_request(lowered: str) -> bool:
        return any(word in lowered for word in ["search", "look up", "research", "find out", "web search"])

    def _log_routing_decision(
        self,
        text: str,
        agent: str | None,
        confidence: float,
        method: str,
        reason: str,
    ) -> None:
        if not bool(getattr(self.config.logging, "log_routing_decisions", True)):
            return
        log_entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "query": text[:120],
            "agent": agent,
            "confidence": round(confidence, 4),
            "method": method,
            "reason": reason[:160],
            "intent": getattr(self, "_last_route_intent", None),
        }
        try:
            self.paths.logs.mkdir(parents=True, exist_ok=True)
            routing_log = self.paths.logs / "routing.log"
            with open(routing_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=True) + "\n")
        except Exception:
            pass
        self._last_route_log = log_entry
        logger.info("routing: %s", log_entry)

    def _log_routing_outcome(self, text: str, result: AgentResult) -> None:
        """Record the outcome of a routing decision (success/failure) into metrics."""
        route_decision = getattr(self, "_last_route_decision", None)
        method = getattr(route_decision, "method", "unknown") or "unknown"
        confidence = float(getattr(route_decision, "confidence", 0.0) or 0.0)
        self.metrics.record_routing(
            agent=result.agent,
            method=method,
            confidence=confidence,
            success=result.ok,
        )
        if not bool(getattr(self.config.logging, "track_accuracy", True)):
            return
        payload = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": "routing_outcome",
            "query": text[:120],
            "chosen_agent": result.agent,
            "ok": result.ok,
            "error": result.error,
            "method": method,
            "confidence": round(confidence, 4),
            "intent": getattr(route_decision, "intent", getattr(self, "_last_route_intent", None)),
        }
        try:
            self.paths.logs.mkdir(parents=True, exist_ok=True)
            with open(self.paths.logs / "routing.log", "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=True) + "\n")
        except Exception:
            pass
        if not bool(getattr(self.config.logging, "track_accuracy", True)):
            return
        route_decision = getattr(self, "_last_route_decision", None)
        payload = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": "routing_outcome",
            "query": text[:120],
            "chosen_agent": result.agent,
            "ok": result.ok,
            "error": result.error,
            "method": getattr(route_decision, "method", None),
            "confidence": round(float(getattr(route_decision, "confidence", 0.0) or 0.0), 4),
            "intent": getattr(route_decision, "intent", getattr(self, "_last_route_intent", None)),
        }
        try:
            self.paths.logs.mkdir(parents=True, exist_ok=True)
            with open(self.paths.logs / "routing.log", "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=True) + "\n")
        except Exception:
            pass
    
    def get_routing_debug_info(self, text: str) -> dict:
        """Get detailed routing information for debugging and tuning."""
        return self.hybrid_router.metrics(text)

    def refresh_agent_capabilities(self) -> None:
        """Force refresh agent capability embeddings when agents are modified."""
        cache = getattr(self.hybrid_router, "_embedding_cache", None)
        if cache is not None:
            cache.clear()
        logger.info("Hybrid router embedding cache cleared — will regenerate on next request.")

    def _execute_with_retry(self, agent_name: str, task: AgentTask) -> AgentResult:
        agent = self.registry.get(agent_name)
        last_error: BaseException | None = None
        for attempt in range(2):
            try:
                start = time.perf_counter()
                result = agent.execute(task)
                elapsed = time.perf_counter() - start
                self.metrics._agent_stats[agent_name].record(elapsed, error=bool(result.error))
                with self.metrics._lock:
                    self.metrics._total_requests += 1
                    if result.error:
                        self.metrics._total_errors += 1
                return result
            except Exception as exc:  # pragma: no cover - defensive boundary
                last_error = exc
                log_error(
                    self.paths.error_log,
                    f"{agent_name} failed on attempt {attempt + 1}: {task.instruction}",
                    exc,
                )
        self.metrics.record_request(agent=agent_name, error=True)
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

        # ── Special case: memory clear (no agent method, handled inline) ──
        if tool == "memory.clear_all":
            count = self.memory_agent.clear_all()
            pending.record.status = "success"
            pending.record.result = f"cleared {count} memories"
            self.ledger.record(pending.record)
            return AgentResult(content=f"Cleared {count} memories.", agent="MEMORY_AGENT")

        # ── Dispatch table: tool → (agent_name, callable, result_msg_fn) ──
        #   Each entry: (agent_name, lambda agent, data, task: str)
        def _call(agent_name: str, fn_name: str, *arg_keys: str, **kw_keys: str):
            """Build a dispatcher for a simple method call."""
            def _dispatch(agent: Any, d: dict, t: AgentTask) -> str:
                args = [d[k] for k in arg_keys]
                kwargs = {kw: d[k] for kw, k in kw_keys.items()}
                return getattr(agent, fn_name)(*args, **kwargs)
            return agent_name, _dispatch

        dispatch: dict[str, tuple[str, Any]] = {
            "email.send_email": _call(
                "EMAIL_AGENT", "send_confirmed", "to", "subject", "body"
            ),
            "email.send_with_attachment": _call(
                "EMAIL_AGENT", "send_with_attachment_confirmed",
                "to", "subject", "body", "attachment"
            ),
            "calendar.create_event": _call(
                "CALENDAR_AGENT", "create_confirmed",
                "summary", "start_iso", "end_iso"
            ),
            "calendar.reschedule": _call(
                "CALENDAR_AGENT", "reschedule_confirmed",
                "event_id", "new_start_iso", "new_end_iso", "summary"
            ),
            "calendar.cancel": _call(
                "CALENDAR_AGENT", "cancel_confirmed",
                "event_id", "summary"
            ),
            "drive.upload": _call("DRIVE_AGENT", "upload_confirmed", "path"),
            "drive.download": _call("DRIVE_AGENT", "download_confirmed", "file_id", "dest_path"),
            "drive.create_folder": _call("DRIVE_AGENT", "create_folder_confirmed", "name"),
            "drive.delete": _call("DRIVE_AGENT", "delete_confirmed", "file_id"),
            "drive.rename": _call("DRIVE_AGENT", "rename_confirmed", "file_id", "new_name"),
            "drive.move": _call("DRIVE_AGENT", "move_confirmed", "file_id", "folder_id"),
            "drive.organize": _call("DRIVE_AGENT", "organize_drive_confirmed", "plan", "folder_id"),
            "pc.run_command": _call("PC_CONTROL_AGENT", "run_command_confirmed", "command"),
            "pc.close_application": _call("PC_CONTROL_AGENT", "close_application_confirmed", "app"),
            "pc.system_operation": _call("PC_CONTROL_AGENT", "system_operation_confirmed", "instruction"),
            "pc.rename_file": _call("PC_CONTROL_AGENT", "rename_file_confirmed", "src", "dst"),
            "pc.delete_file": _call("PC_CONTROL_AGENT", "delete_file_confirmed", "path"),
            "pc.move_file": _call("PC_CONTROL_AGENT", "move_file_confirmed", "src", "dst"),
            "pc.organize_folder": _call("PC_CONTROL_AGENT", "organize_folder_confirmed", "target_dir", "plan"),
            "home_assistant.call_service": _call(
                "HOME_ASSISTANT_AGENT", "call_confirmed",
                "domain", "service", "payload"
            ),
            "study_mode.activate": (
                "STUDY_MODE_AGENT",
                lambda agent, d, t: agent.activate_confirmed(),
            ),
        }

        # email.draft_reply needs special handling (derived args)
        if tool == "email.draft_reply":
            to = data.get("to") or data.get("recipient", "")
            subject = data.get("subject", "(no subject)")
            body = data.get("body") or data.get("body_hint", "")
            if not to:
                return AgentResult(
                    content="Could not determine recipient for this reply.",
                    agent="EMAIL_AGENT",
                )
            try:
                agent = self.registry.get("EMAIL_AGENT")
                message_id = agent.send_confirmed(to, subject, body)  # type: ignore[attr-defined]
                pending.record.status = "success"
                pending.record.result = message_id
                self.ledger.record(pending.record)
                return AgentResult(content="Sent email successfully.", agent="EMAIL_AGENT")
            except (BaybotError, OSError, RuntimeError) as exc:
                return self._pending_error(pending, tool, exc)

        entry = dispatch.get(tool) if tool else None
        if entry is None:
            return AgentResult(
                content="Confirmed. That tool is not yet enabled.",
                agent="ORCHESTRATOR",
            )

        agent_name, dispatcher = entry
        try:
            agent = self.registry.get(agent_name)
            # pc methods that take `task` as last arg
            if tool in {"pc.run_command", "pc.close_application", "pc.system_operation",
                        "pc.rename_file", "pc.delete_file", "pc.move_file", "pc.organize_folder"}:
                output = dispatcher(agent, data, task)
            else:
                output = dispatcher(agent, data, task)
            pending.record.status = "success"
            pending.record.result = str(output)[:1000]
            self.ledger.record(pending.record)
            return AgentResult(content=output, agent=agent_name)
        except (BaybotError, KeyError, OSError, RuntimeError, ValueError) as exc:
            return self._pending_error(pending, tool, exc)

    def _pending_error(self, pending: PendingAction, tool: str | None, exc: Exception) -> AgentResult:
        pending.record.status = "error"
        pending.record.result = str(exc)
        self.ledger.record(pending.record)
        log_error(self.paths.error_log, f"Confirmed action failed: {tool}", exc)
        return AgentResult(
            content=f"Confirmed action failed: {exc}",
            agent="ORCHESTRATOR",
            error=str(exc),
        )

    def _store_interaction(self, text: str, response: str) -> None:
        try:
            self.memory_agent.store_interaction(text, response)
        except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - logging fallback only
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
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as exc:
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
        except (OSError, RuntimeError, ValueError) as exc:
            log_error(self.paths.error_log, "Passive observation failed", exc)

    def _briefing(self, kind: str) -> str:
        from .formatter import badge, bullet_list, divider, header, key_value
        health = self.health.snapshot()
        insights = self.passive.insights(limit=3)

        sys_pairs = [
            ("CPU",     f"{health['cpu_percent']}%"),
            ("Battery", f"{health['battery_percent']}%"),
            ("Disk",    f"{health['disk_free_gb']} GB free"),
        ]
        alerts = self.health.alerts()

        lines = [
            f"{'🌅' if kind == 'morning' else '🌆'}  **{kind.title()} Briefing**",
            "",
            header("System Health", "💻"),
            key_value(sys_pairs),
        ]

        if alerts:
            lines += ["", header("Alerts", "⚠️")]
            lines.append(bullet_list(alerts, icon="⚠️"))

        if insights:
            lines += ["", header("Recent Patterns", "📊")]
            lines.append(bullet_list(insights))
        else:
            lines += ["", "  No passive insights yet."]

        if kind == "evening":
            lines += ["", header("Today's Actions", "📜")]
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
            "metrics": self.metrics.snapshot(),
        }

    def metrics_summary(self) -> str:
        """Human-readable metrics summary for the action ledger / morning briefing."""
        lines = [
            self.metrics.agent_summary(),
            "",
            self.metrics.routing_summary(),
        ]
        snap = self.metrics.snapshot()
        req = snap["requests"]
        lines.append(
            f"\nRequests: total={req['total']}  errors={req['errors']}  "
            f"error_rate={req['error_rate']:.1%}"
        )
        llm = snap["llm"]
        if llm["calls"]:
            lines.append(
                f"LLM: calls={llm['calls']}  "
                f"tokens={llm['total_tokens']} "
                f"(prompt={llm['prompt_tokens']} + completion={llm['completion_tokens']})"
            )
        return "\n".join(lines)

    def _touch_session(self, session_id: str) -> None:
        """Update last-seen time, enforce TTL expiry, and cap sessions at _MAX_SESSIONS.

        Eviction policy (applied in order):
        1. TTL  — remove every session not seen in the last _SESSION_TTL_S seconds.
        2. LRU  — if the dict still exceeds _MAX_SESSIONS after TTL eviction,
                  pop the oldest entry (OrderedDict preserves insertion order).
        """
        import time
        now = time.monotonic()
        self._history_last_seen[session_id] = now

        # Ensure the session has an entry so defaultdict logic still works.
        if session_id not in self._history:
            self._history[session_id] = []
        # Move to end (most-recently-used position).
        self._history.move_to_end(session_id)

        # 1. TTL eviction — remove stale sessions.
        stale = [
            sid for sid, ts in self._history_last_seen.items()
            if now - ts > _SESSION_TTL_S
        ]
        for sid in stale:
            self._history.pop(sid, None)
            self._history_last_seen.pop(sid, None)
            self._last_contact.pop(sid, None)

        # 2. LRU cap — evict oldest sessions until we are within the limit.
        while len(self._history) > _MAX_SESSIONS:
            oldest_sid, _ = self._history.popitem(last=False)
            self._history_last_seen.pop(oldest_sid, None)
            self._last_contact.pop(oldest_sid, None)
            logger.debug("LRU evicted session %s (cap=%d)", oldest_sid, _MAX_SESSIONS)

    def general_chat(self, text: str, memory_context: str, session_id: str = "") -> str:
        if not self.llm.is_available():
            return "Ollama is not reachable. Start Ollama, then run this again."
        system = BAYBOT_SYSTEM_PROMPT.format(owner_name=self.config.owner_name)
        if memory_context:
            system = system + "\n\nBackground context (use silently, do not repeat or quote):\n" + memory_context
        messages: list[ChatMessage] = [ChatMessage("system", system)]
        # Inject recent conversation history for multi-turn coherence.
        if session_id:
            self._touch_session(session_id)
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
        try:
            descriptions = [
                f"- {agent.name}: {agent.__doc__ or 'Handles ' + agent.name.lower().replace('_', ' ')}"
                for agent in self.registry.all()
            ]
            desc_text = "\n".join(descriptions)
            prompt = (
                "You are a request router. Given the user request below, respond with ONLY the "
                "agent name that should handle it, or NONE if it's general conversation or a conversational follow-up.\n"
                f"Available agents:\n{desc_text}\n\n"
                f"User request: {text}\n"
                "Agent name:"
            )
            answer = self.llm.chat([ChatMessage("user", prompt)]).strip().upper()
            # Clean up the LLM answer to extract a valid agent name.
            for name in agent_names:
                if name in answer:
                    return self.registry.get(name)
        except (BaybotError, json.JSONDecodeError, KeyError, ValueError, OSError) as exc:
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
        except (ImportError, OSError, RuntimeError) as exc:
            log_error(paths.error_log, "Chroma memory backend unavailable; using SQLite", exc)
    elif config.memory.backend.lower() == "faiss":
        try:
            memory_store = FaissMemoryStore(Path(config.memory.faiss_path), llm, fallback=sqlite_memory)
        except (ImportError, OSError, RuntimeError) as exc:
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
    web = WebResearchService()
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
        except (ImportError, RuntimeError) as exc:
            log_error(paths.error_log, "Mem0 unavailable", exc)

    for agent in [
        PlannerAgent(llm),
        memory_agent,
        CodingAgent(llm),
        ResearchAgent(config, llm),
        EmailAgent(gmail, llm, contact_store, web),
        CalendarAgent(calendar, contact_store),
        DriveAgent(drive, llm),
        PCControlAgent(ledger, llm, web),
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
