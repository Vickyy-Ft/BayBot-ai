from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from baybot.agents.base import AgentRegistry
from baybot.llm import OllamaClient
from baybot.nlp.command_parser import CommandParser, CreateEvent

from .capabilities import AGENT_CAPABILITY_PROFILES, AgentCapabilityProfile


logger = logging.getLogger(__name__)


IntentExtractor = Callable[[str], dict[str, Any] | None]
LLMArbitrator = Callable[[dict[str, Any]], dict[str, Any] | None]


@dataclass
class HybridCandidate:
    agent: str
    score: float
    matched_example: str
    method: str


@dataclass
class HybridDecision:
    agent_name: str | None
    confidence: float
    method: str
    reasoning: str
    intent: dict[str, Any]
    candidates: list[HybridCandidate] = field(default_factory=list)
    needs_clarification: bool = False
    clarify_question: str | None = None
    used_llm: bool = False
    safety_flags: list[str] = field(default_factory=list)

    def to_log(self, query: str) -> dict[str, Any]:
        payload = asdict(self)
        payload["query"] = query[:200]
        payload["ts"] = datetime.now().isoformat(timespec="seconds")
        return payload


class HybridRouter:
    """Hybrid deterministic, example-based, execution-aware router.

    The router is intentionally useful without embeddings. If Ollama embeddings are
    available it will compare against natural examples; otherwise it falls back to
    lexical similarity plus deterministic intent/profile rules.
    """

    def __init__(
        self,
        *,
        registry: AgentRegistry,
        llm: OllamaClient | None = None,
        cache_path: Path | None = None,
        confidence_threshold: float = 0.60,
        arbitration_margin: float = 0.08,
        direct_threshold: float = 0.78,
        profiles: Iterable[AgentCapabilityProfile] = AGENT_CAPABILITY_PROFILES,
    ) -> None:
        self.registry = registry
        self.llm = llm
        self.confidence_threshold = confidence_threshold
        self.arbitration_margin = arbitration_margin
        self.direct_threshold = direct_threshold
        self.profiles = tuple(profiles)
        self._profile_by_agent = {profile.agent: profile for profile in self.profiles}
        self._cache_file = cache_path / "hybrid_example_embeddings.json" if cache_path else None
        self._embedding_cache: dict[str, list[float]] = {}
        self._load_cache()

    def route(
        self,
        text: str,
        *,
        extracted_intent: dict[str, Any] | None = None,
        intent_extractor: IntentExtractor | None = None,
        llm_arbitrator: LLMArbitrator | None = None,
    ) -> HybridDecision:
        lowered = text.lower().strip()

        guard = self._deterministic_guard(text, lowered)
        if guard is not None:
            return guard

        intent = self._normalize_intent(extracted_intent)
        if intent is None and intent_extractor is not None:
            intent = self._normalize_intent(intent_extractor(text))
        if intent is None:
            intent = self._local_intent(text)

        profile_decision = self._route_from_intent(text, intent)
        if profile_decision is not None and profile_decision.confidence >= self.direct_threshold:
            return profile_decision

        candidates = self._score_examples(text, intent)
        top = candidates[0] if candidates else None
        second = candidates[1] if len(candidates) > 1 else None

        if top is not None:
            checked = self._execution_check(text, intent, top.agent, top.score)
            if checked is not None:
                return checked

            margin = top.score - (second.score if second else 0.0)
            if top.score >= self.direct_threshold and margin >= self.arbitration_margin:
                return HybridDecision(
                    agent_name=top.agent,
                    confidence=top.score,
                    method=top.method,
                    reasoning=f"Matched example: {top.matched_example}",
                    intent=intent,
                    candidates=candidates[:5],
                )

        if llm_arbitrator is not None:
            llm_decision = self._arbitrate_with_llm(intent, candidates, llm_arbitrator)
            if llm_decision is not None:
                return llm_decision

        if intent.get("intent") in {"chat", "unclear"} and top is not None and top.score < self.direct_threshold:
            return HybridDecision(
                agent_name=None,
                confidence=top.score,
                method="general_chat_guard",
                reasoning="General chat should not route on a weak example match.",
                intent=intent,
                candidates=candidates[:5],
            )

        if top is not None and top.score >= self.confidence_threshold:
            return HybridDecision(
                agent_name=top.agent,
                confidence=top.score,
                method=f"{top.method}_low_margin",
                reasoning=f"Best available example match: {top.matched_example}",
                intent=intent,
                candidates=candidates[:5],
            )

        fallback = profile_decision or HybridDecision(
            agent_name=None,
            confidence=0.0,
            method="no_route",
            reasoning="No guard, intent, example, or LLM route was confident.",
            intent=intent,
            candidates=candidates[:5],
        )
        if fallback.confidence < self.confidence_threshold:
            fallback.agent_name = None
        return fallback

    def metrics(self, text: str, intent: dict[str, Any] | None = None) -> dict[str, Any]:
        normalized = self._normalize_intent(intent) or self._local_intent(text)
        candidates = self._score_examples(text, normalized)
        return {
            "query": text,
            "intent": normalized,
            "top_candidates": [asdict(candidate) for candidate in candidates[:5]],
            "confidence_threshold": self.confidence_threshold,
            "arbitration_margin": self.arbitration_margin,
            "direct_threshold": self.direct_threshold,
        }

    def _deterministic_guard(self, text: str, lowered: str) -> HybridDecision | None:
        if self._is_sensitive_negated_recall(lowered):
            return HybridDecision(
                agent_name=None,
                confidence=0.90,
                method="safety_guard",
                reasoning="Sensitive forgotten secret should not be auto-retrieved.",
                intent=self._local_intent(text),
                safety_flags=["sensitive_secret_recall"],
            )

        if self._looks_like_vision(lowered):
            return self._guard_decision("VISION_AGENT", "screen/screenshot request", text, 0.94)

        if self._looks_like_time_bound_reminder(lowered):
            parser_intent = CommandParser(llm=None).parse(text)
            if isinstance(parser_intent, CreateEvent) and parser_intent.start_time:
                return self._guard_decision("CALENDAR_AGENT", "time-bound reminder parsed as calendar event", text, 0.96)
            return HybridDecision(
                agent_name=None,
                confidence=0.65,
                method="execution_guard",
                reasoning="Reminder looks time-bound, but no executable time was parsed.",
                intent=self._local_intent(text),
                needs_clarification=True,
                clarify_question="When should I remind you?",
            )

        if self._looks_like_untimed_reminder(lowered):
            return self._guard_decision("MEMORY_AGENT", "untimed reminder should be saved as memory", text, 0.82)

        if self._looks_like_email(lowered):
            return self._guard_decision("EMAIL_AGENT", "natural message/email request", text, 0.90)

        return None

    def _guard_decision(self, agent: str, reason: str, text: str, confidence: float) -> HybridDecision:
        if not self._agent_exists(agent):
            return HybridDecision(
                agent_name=None,
                confidence=0.0,
                method="guard_missing_agent",
                reasoning=f"{agent} is not registered.",
                intent=self._local_intent(text),
            )
        return HybridDecision(
            agent_name=agent,
            confidence=confidence,
            method="deterministic_guard",
            reasoning=reason,
            intent=self._local_intent(text),
        )

    def _route_from_intent(self, text: str, intent: dict[str, Any]) -> HybridDecision | None:
        name = str(intent.get("intent") or intent.get("base_intent") or "unclear")
        entities = intent.get("entities") if isinstance(intent.get("entities"), dict) else {}
        confidence = float(intent.get("confidence") or 0.0)

        if name == "create_event":
            if entities.get("time") or entities.get("date") or self._text_has_time(text):
                checked = self._execution_check(text, intent, "CALENDAR_AGENT", max(confidence, 0.90))
                if checked is not None:
                    return checked
                return self._intent_decision("CALENDAR_AGENT", max(confidence, 0.90), "time-bound event intent", intent)
            if re.search(r"\b(?:meeting|call|appointment|calendar)\b", text.lower()):
                return self._intent_decision("CALENDAR_AGENT", max(confidence, 0.80), "calendar event without time", intent)
            return self._intent_decision("MEMORY_AGENT", max(confidence, 0.72), "untimed reminder becomes memory", intent)

        intent_to_agent = {
            "log_expense": "MEMORY_AGENT",
            "store_memory": "MEMORY_AGENT",
            "recall_memory": "MEMORY_AGENT",
            "update_memory": "MEMORY_AGENT",
            "forget_memory": "MEMORY_AGENT",
            "compose_email": "EMAIL_AGENT",
            "read_email": "EMAIL_AGENT",
            "reply_email": "EMAIL_AGENT",
            "query_events": "CALENDAR_AGENT",
            "update_event": "CALENDAR_AGENT",
            "web_search": "RESEARCH_AGENT",
            "answer_question": "RESEARCH_AGENT",
            "open_app": "PC_CONTROL_AGENT",
            "run_command": "PC_CONTROL_AGENT",
            "check_screen": "VISION_AGENT" if self._looks_like_vision(text.lower()) else "PC_CONTROL_AGENT",
            "write_code": "CODING_AGENT",
            "debug_code": "CODING_AGENT",
            "explain_code": "CODING_AGENT",
            "create_plan": "PLANNER_AGENT",
            "query_plan": "PLANNER_AGENT",
            "drive_upload": "DRIVE_AGENT",
            "drive_search": "DRIVE_AGENT",
            "drive_download": "DRIVE_AGENT",
            "drive_manage": "DRIVE_AGENT",
            "smart_home_control": "HOME_ASSISTANT_AGENT",
            "smart_home_query": "HOME_ASSISTANT_AGENT",
            "start_focus": "STUDY_MODE_AGENT",
            "stop_focus": "STUDY_MODE_AGENT",
            "create_automation": "AUTOMATION_AGENT",
            "query_automation": "AUTOMATION_AGENT",
        }
        agent = intent_to_agent.get(name)
        if not agent:
            return None
        return self._intent_decision(agent, max(confidence, 0.68), f"intent {name}", intent)

    def _intent_decision(self, agent: str, confidence: float, reason: str, intent: dict[str, Any]) -> HybridDecision | None:
        if not self._agent_exists(agent):
            return None
        return HybridDecision(
            agent_name=agent,
            confidence=min(0.98, confidence),
            method="intent_profile",
            reasoning=reason,
            intent=intent,
        )

    def _execution_check(
        self,
        text: str,
        intent: dict[str, Any],
        agent: str,
        confidence: float,
    ) -> HybridDecision | None:
        if agent != "CALENDAR_AGENT":
            return None
        name = str(intent.get("intent") or intent.get("base_intent") or "")
        if name != "create_event" and not self._looks_like_time_bound_reminder(text.lower()):
            return None
        parser_intent = CommandParser(llm=None).parse(text)
        if isinstance(parser_intent, CreateEvent) and parser_intent.start_time:
            return None
        if self._text_has_time(text):
            return HybridDecision(
                agent_name=None,
                confidence=max(confidence, 0.65),
                method="execution_check_failed",
                reasoning="Calendar route requires a parsed start time.",
                intent=intent,
                needs_clarification=True,
                clarify_question="I saw a reminder, but not a clear time. What time should I use?",
            )
        return HybridDecision(
            agent_name="MEMORY_AGENT" if self._agent_exists("MEMORY_AGENT") else None,
            confidence=0.72,
            method="execution_aware_redirect",
            reasoning="Untimed reminder is better saved as memory.",
            intent=intent,
        )

    def _arbitrate_with_llm(
        self,
        intent: dict[str, Any],
        candidates: list[HybridCandidate],
        llm_arbitrator: LLMArbitrator,
    ) -> HybridDecision | None:
        decision = llm_arbitrator(intent)
        if not isinstance(decision, dict):
            return None
        agent = self._normalize_agent_name(decision.get("agent"))
        confidence = self._coerce_confidence(decision.get("confidence"))
        if agent is None or agent == "GENERAL_AGENT":
            return HybridDecision(
                agent_name=None,
                confidence=confidence,
                method="llm_arbitration",
                reasoning=str(decision.get("reasoning") or "LLM chose general chat."),
                intent=intent,
                candidates=candidates[:5],
                used_llm=True,
            )
        if not self._agent_exists(agent):
            return None
        return HybridDecision(
            agent_name=agent,
            confidence=confidence,
            method="llm_arbitration",
            reasoning=str(decision.get("reasoning") or "LLM arbitration selected agent."),
            intent=intent,
            candidates=candidates[:5],
            needs_clarification=bool(decision.get("needs_clarification", False)),
            clarify_question=decision.get("clarify_question"),
            used_llm=True,
        )

    def _score_examples(self, text: str, intent: dict[str, Any]) -> list[HybridCandidate]:
        query_embedding = self._embed(text)
        candidates: list[HybridCandidate] = []
        for profile in self.profiles:
            if not self._agent_exists(profile.agent):
                continue
            best_score = 0.0
            best_example = ""
            best_method = "lexical_example"
            for example in profile.examples:
                lexical = self._lexical_similarity(text, example)
                score = lexical
                if query_embedding:
                    example_embedding = self._embed(example)
                    if example_embedding:
                        semantic = self._cosine(query_embedding, example_embedding)
                        score = max(score, semantic)
                        best_method = "embedding_example" if semantic >= lexical else "lexical_example"
                if str(intent.get("intent")) in profile.intents or str(intent.get("base_intent")) in profile.intents:
                    score = min(1.0, score + 0.16)
                keyword_hits = sum(1 for keyword in profile.keywords if keyword in text.lower())
                score = min(1.0, score + min(0.12, keyword_hits * 0.03))
                if score > best_score:
                    best_score = score
                    best_example = example
            candidates.append(HybridCandidate(profile.agent, round(best_score, 4), best_example, best_method))
        candidates.sort(key=lambda candidate: candidate.score, reverse=True)
        return candidates

    def _local_intent(self, text: str) -> dict[str, Any]:
        lowered = text.lower().strip()
        entities = self._extract_entities(text)
        safety_flags: list[str] = []
        if self._is_sensitive_negated_recall(lowered):
            safety_flags.append("sensitive_secret_recall")

        intent = "chat"
        needs_action = False
        confidence = 0.50
        reasoning = "general chat"

        if re.search(r"\b(?:what did i buy|how much did i spend|monthly expenses|what do you remember)\b", lowered):
            intent, needs_action, confidence, reasoning = "recall_memory", True, 0.84, "memory recall"
        elif re.search(r"\b(?:add|save|new|update|delete|remove)\s+(?:a\s+)?contact\b", lowered):
            intent, needs_action, confidence, reasoning = "store_memory", True, 0.86, "contact memory"
        elif re.search(r"\b(?:spent|paid|bought|purchased|log an expense|log expense)\b", lowered):
            intent, needs_action, confidence, reasoning = "log_expense", True, 0.88, "expense language"
        elif re.search(r"\b(?:remember|note|jot|save|store)\b", lowered):
            intent, needs_action, confidence, reasoning = "create_event" if self._text_has_time(text) and ("to " in lowered or "remind" in lowered) else "store_memory", True, 0.76, "memory/reminder language"
        elif re.search(r"\b(?:remind|reminder|remainder)\b", lowered):
            intent, needs_action, confidence, reasoning = "create_event" if self._text_has_time(text) else "store_memory", True, 0.80, "reminder language"
        elif self._looks_like_email(lowered):
            intent, needs_action, confidence, reasoning = "compose_email", True, 0.86, "email/message language"
        elif self._looks_like_vision(lowered):
            intent, needs_action, confidence, reasoning = "check_screen", True, 0.90, "screen request"
        elif self._looks_like_drive(lowered):
            if "upload" in lowered:
                intent = "drive_upload"
            elif "download" in lowered:
                intent = "drive_download"
            else:
                intent = "drive_search"
            needs_action, confidence, reasoning = True, 0.82, "drive language"
        elif self._looks_like_home(lowered):
            intent, needs_action, confidence, reasoning = "smart_home_control", True, 0.82, "smart home language"
        elif self._looks_like_study(lowered):
            intent, needs_action, confidence, reasoning = "start_focus", True, 0.82, "focus/study language"
        elif self._looks_like_automation(lowered):
            intent, needs_action, confidence, reasoning = "create_automation", True, 0.82, "automation language"
        elif self._looks_like_plan(lowered):
            intent, needs_action, confidence, reasoning = "create_plan", True, 0.80, "planning language"
        elif self._looks_like_pc(lowered):
            intent, needs_action, confidence, reasoning = "open_app" if lowered.startswith(("open ", "launch ")) else "run_command", True, 0.78, "pc control language"
        elif self._looks_like_code(lowered):
            intent, needs_action, confidence, reasoning = "debug_code" if "debug" in lowered or "error" in lowered else "write_code", True, 0.78, "coding language"
        elif self._looks_like_research(lowered):
            intent, needs_action, confidence, reasoning = "web_search", True, 0.78, "research language"
        elif self._looks_like_calendar(lowered):
            intent, needs_action, confidence, reasoning = "query_events" if re.search(r"\b(?:what|when|free|available)\b", lowered) else "create_event", True, 0.80, "calendar language"

        return {
            "intent": intent,
            "base_intent": intent,
            "entities": entities,
            "needs_action": needs_action,
            "confidence": confidence,
            "safety_flags": safety_flags,
            "reasoning": reasoning,
        }

    def _normalize_intent(self, intent: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(intent, dict):
            return None
        normalized = dict(intent)
        name = normalized.get("intent") or normalized.get("base_intent") or "unclear"
        normalized["intent"] = str(name)
        normalized["base_intent"] = str(normalized.get("base_intent") or name)
        normalized["entities"] = normalized.get("entities") if isinstance(normalized.get("entities"), dict) else {}
        normalized["confidence"] = self._coerce_confidence(normalized.get("confidence"))
        normalized["needs_action"] = bool(normalized.get("needs_action", normalized["intent"] not in {"chat", "unclear"}))
        flags = normalized.get("safety_flags")
        normalized["safety_flags"] = flags if isinstance(flags, list) else []
        return normalized

    def _extract_entities(self, text: str) -> dict[str, Any]:
        entities: dict[str, Any] = {}
        amount = re.search(r"(?:rs\.?|rupees?|\u20b9|\$)?\s*([0-9]+(?:\.[0-9]+)?)", text, re.I)
        if amount and re.search(r"\b(?:spent|paid|bought|purchased|expense)\b", text, re.I):
            entities["amount"] = float(amount.group(1))
        if self._text_has_time(text):
            entities["time"] = self._extract_time_text(text)
        person = re.search(r"\b(?:to|tell|message|email|with|wish)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", text)
        if person:
            entities["person"] = person.group(1)
        return entities

    @staticmethod
    def _extract_time_text(text: str) -> str:
        match = re.search(
            r"\b(?:today|tomorrow|tonight|next\s+\w+|\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}\s*o\s*'?clock)\b",
            text,
            re.I,
        )
        return match.group(0) if match else ""

    @staticmethod
    def _lexical_similarity(a: str, b: str) -> float:
        a_tokens = HybridRouter._tokens(a)
        b_tokens = HybridRouter._tokens(b)
        if not a_tokens or not b_tokens:
            return 0.0
        overlap = len(a_tokens & b_tokens)
        jaccard = overlap / len(a_tokens | b_tokens)
        containment = overlap / min(len(a_tokens), len(b_tokens))
        bigram_overlap = len(HybridRouter._bigrams(a_tokens) & HybridRouter._bigrams(b_tokens))
        bigram_bonus = min(0.18, bigram_overlap * 0.06)
        return min(1.0, (0.45 * jaccard) + (0.55 * containment) + bigram_bonus)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        synonyms = {
            "mail": "email",
            "gmail": "email",
            "message": "email",
            "tell": "email",
            "ping": "email",
            "remainder": "reminder",
            "remind": "reminder",
            "jotted": "jot",
            "bought": "spent",
            "purchased": "spent",
            "buy": "spent",
            "appointment": "meeting",
            "call": "meeting",
            "launch": "open",
            "lookup": "search",
        }
        raw = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        stops = {"a", "an", "the", "to", "for", "of", "my", "me", "i", "is", "at", "on", "in", "with"}
        return {synonyms.get(token, token) for token in raw if token not in stops and len(token) > 1}

    @staticmethod
    def _bigrams(tokens: set[str]) -> set[tuple[str, str]]:
        ordered = sorted(tokens)
        return set(zip(ordered, ordered[1:]))

    def _embed(self, text: str) -> list[float]:
        if not self.llm or not self.llm.is_available():
            return []
        if text in self._embedding_cache:
            return self._embedding_cache[text]
        try:
            embedding = self.llm.embed(text, model="nomic-embed-text")
        except Exception:
            return []
        if embedding:
            self._embedding_cache[text] = embedding
            self._save_cache()
        return embedding

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if not norm_a or not norm_b:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))

    def _load_cache(self) -> None:
        if not self._cache_file or not self._cache_file.exists():
            return
        try:
            data = json.loads(self._cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._embedding_cache = {
                    str(key): [float(value) for value in values]
                    for key, values in data.items()
                    if isinstance(values, list)
                }
        except (json.JSONDecodeError, KeyError, OSError, ValueError) as exc:
            logger.warning("Could not load hybrid routing embedding cache: %s", exc)

    def _save_cache(self) -> None:
        if not self._cache_file:
            return
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            self._cache_file.write_text(json.dumps(self._embedding_cache), encoding="utf-8")
        except Exception:
            pass

    def _agent_exists(self, agent: str) -> bool:
        try:
            self.registry.get(agent)
            return True
        except KeyError:
            return False

    @staticmethod
    def _normalize_agent_name(agent: Any) -> str | None:
        if agent is None:
            return None
        compact = re.sub(r"[^A-Za-z]", "", str(agent)).upper()
        mapping = {
            "MEMORYAGENT": "MEMORY_AGENT",
            "EMAILAGENT": "EMAIL_AGENT",
            "CALENDARAGENT": "CALENDAR_AGENT",
            "RESEARCHAGENT": "RESEARCH_AGENT",
            "CODINGAGENT": "CODING_AGENT",
            "PCCONTROLAGENT": "PC_CONTROL_AGENT",
            "VISIONAGENT": "VISION_AGENT",
            "DRIVEAGENT": "DRIVE_AGENT",
            "PLANNERAGENT": "PLANNER_AGENT",
            "AUTOMATIONAGENT": "AUTOMATION_AGENT",
            "HOMEASSISTANTAGENT": "HOME_ASSISTANT_AGENT",
            "STUDYMODEAGENT": "STUDY_MODE_AGENT",
            "GENERALAGENT": "GENERAL_AGENT",
        }
        return mapping.get(compact, str(agent).strip().upper())

    @staticmethod
    def _coerce_confidence(value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _is_sensitive_negated_recall(lowered: str) -> bool:
        return bool(
            re.search(r"\b(?:do not|don't|dont|cannot|can't|cant)\s+remember\b", lowered)
            and any(secret in lowered for secret in ["pin", "password", "otp", "cvv", "passcode"])
        )

    @staticmethod
    def _text_has_time(text: str) -> bool:
        lowered = text.lower()
        return bool(
            re.search(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b", lowered)
            or re.search(r"\b\d{1,2}\s*o\s*'?clock\b", lowered)
            or re.search(r"\b(?:today|tomorrow|tonight|next\s+\w+)\b", lowered)
        )

    @staticmethod
    def _looks_like_vision(lowered: str) -> bool:
        return any(phrase in lowered for phrase in ["screenshot", "my screen", "on screen", "screen show", "text on my screen"])

    def _looks_like_time_bound_reminder(self, lowered: str) -> bool:
        return bool(re.search(r"\b(?:remind|reminder|remainder|remember)\b", lowered) and self._text_has_time(lowered))

    @staticmethod
    def _looks_like_untimed_reminder(lowered: str) -> bool:
        return bool(re.search(r"\b(?:remind|reminder|remainder|remember)\b", lowered))

    @staticmethod
    def _looks_like_email(lowered: str) -> bool:
        return bool(
            any(word in lowered for word in ["email", "gmail", "inbox", "draft", "reply", "mail"])
            or re.match(r"^(?:message|tell|ping|inform|notify)\s+\w+", lowered)
            or re.match(r"^(?:say|greet|wish)\s+.+\s+to\s+\w+", lowered)
            or re.match(r"^wish\s+\w+", lowered)
        )

    @staticmethod
    def _looks_like_pc(lowered: str) -> bool:
        return bool(
            re.match(r"^(?:open|launch|close|run command|shell)\b", lowered)
            or " local file" in lowered
            or re.search(r"\b(?:make|create)\s+(?:a\s+)?file\b", lowered)
            or re.search(r"\b(?:make|create)\s+(?:a\s+)?folder\b", lowered)
            or re.search(r"\b(?:delete|remove)\s+the\s+file\b", lowered)
            or " on my desktop" in lowered
            or " from downloads" in lowered
        )

    @staticmethod
    def _looks_like_code(lowered: str) -> bool:
        return any(word in lowered for word in ["code", "debug", "program", "script", "function", "repo", "stack trace", "traceback", "sql", "regex", "read the file"]) or bool(re.search(r"\.\w{1,6}\b", lowered))

    @staticmethod
    def _looks_like_research(lowered: str) -> bool:
        return any(word in lowered for word in ["search", "look up", "lookup", "research", "find information", "latest news"])

    @staticmethod
    def _looks_like_calendar(lowered: str) -> bool:
        return any(
            word in lowered
            for word in [
                "calendar",
                "meeting",
                "set a meet",
                "set meet",
                "appointment",
                "schedule",
                "book a call",
                "free on",
                "set up a meeting",
            ]
        )

    @staticmethod
    def _looks_like_plan(lowered: str) -> bool:
        return any(word in lowered for word in ["plan", "roadmap", "prioritize", "prioritise", "break this goal", "break down", "milestone", "tasks"])

    @staticmethod
    def _looks_like_drive(lowered: str) -> bool:
        return "drive" in lowered or "google drive" in lowered

    @staticmethod
    def _looks_like_home(lowered: str) -> bool:
        return any(word in lowered for word in [" light", "lamp", "thermostat", "front door", "garage door", "bedroom light", "living room"])

    @staticmethod
    def _looks_like_study(lowered: str) -> bool:
        return any(word in lowered for word in ["study mode", "study session", "pomodoro", "focus session", "focus mode", "help me focus"])

    @staticmethod
    def _looks_like_automation(lowered: str) -> bool:
        return any(word in lowered for word in ["automate", "automation", "workflow", "every night", "every day", "runs daily", "weekly report"])
