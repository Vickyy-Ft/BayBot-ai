"""
Embedding-Based Semantic Routing for Agent Selection

This module replaces static keyword matching with embedding-based similarity scoring,
using the existing nomic-embed-text model integration for improved routing accuracy.
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

# Handle optional sklearn dependency
try:
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    
    # Fallback cosine similarity implementation
    def cosine_similarity(a, b):
        """Fallback cosine similarity if sklearn not available."""
        a = np.array(a)
        b = np.array(b)
        
        # Handle batch computation
        if len(a.shape) == 2 and len(b.shape) == 2:
            # Compute dot product
            dot_product = np.dot(a, b.T)
            # Compute norms
            norm_a = np.linalg.norm(a, axis=1, keepdims=True)
            norm_b = np.linalg.norm(b, axis=1, keepdims=True)
            # Compute cosine similarity
            return dot_product / (norm_a @ norm_b.T)
        else:
            # Simple case
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

from baybot.agents.base import BaseAgent, AgentRegistry
from baybot.llm import OllamaClient, ChatMessage
from baybot.routing.capabilities import AGENT_CAPABILITY_PROFILES

logger = logging.getLogger(__name__)

# --- Constants for performance ---
SYNONYMS = {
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
    "prioritise": "prioritize",
}
STOP_WORDS = {"a", "an", "the", "to", "for", "of", "my", "me", "i", "is", "at", "on", "in", "with"}

# Pre-compiled regex patterns
RE_TOKEN = re.compile(r"[a-zA-Z0-9_]+")
RE_WHITESPACE = re.compile(r"\s+")
RE_REMIND_REMEMBER = re.compile(r"\b(?:remind|remember)\b")
RE_CALENDAR_KEYWORDS = re.compile(r"\b(?:calendar|meeting|appointment|schedule|event)\b")
RE_EMAIL_INTENT = re.compile(r"^(?:message|tell|ping|inform|notify)\s+\w+")
RE_GREET_TO_INTENT = re.compile(r"^(?:say|greet|wish)\s+.+\s+to\s+\w+")
RE_WISH_GREET_INTENT = re.compile(r"^(?:wish|greet)\s+\w+")
RE_CALENDAR_REMIND = re.compile(r"\b(?:remind|reminder|remainder|remember)\b")
RE_MEMORY_KEYWORDS = re.compile(r"\b(?:remember|note|jot|save|store|spent|paid|bought|purchased|expense|contact)\b")
RE_MEMORY_PHRASES = re.compile(r"\b(?:what did i buy|how much did i spend|monthly expenses|what do you remember)\b")
RE_PC_OPEN_INTENT = re.compile(r"^(?:open|launch|close|run command|shell)\b")
RE_PC_FILE_INTENT = re.compile(r"\b(?:make|create)\s+(?:a\s+)?(?:file|folder)\b")
RE_CODING_FILE_EXT = re.compile(r"\.\w{1,6}\b")
RE_AUTOMATION_KEYWORDS = re.compile(r"\b(?:automate|automation|workflow)\b")
RE_TIME_HHMM = re.compile(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b")
RE_TIME_OCLOCK = re.compile(r"\b\d{1,2}\s*o\s*'?clock\b")
RE_TIME_RELATIVE = re.compile(r"\b(?:today|tomorrow|tonight|next\s+\w+)\b")
RE_SENSITIVE_VERBS = re.compile(r"\b(?:don'?t|can't|cannot|forgot|forget|forgotten|lost)\b")
RE_SENSITIVE_NOUNS = re.compile(r"\b(?:pin|password|passcode|otp|secret|security code)\b")

@dataclass
class RoutingCandidate:
    """A candidate agent with its similarity score and metadata."""
    agent: BaseAgent
    similarity_score: float
    capability_description: str
    matched_via: str  # 'embedding' or 'keyword' or 'priority'


@dataclass
class RoutingDecision:
    """The final routing decision with confidence and reasoning."""
    primary_agent: Optional[BaseAgent]
    confidence: float
    routing_reason: str
    candidates: List[RoutingCandidate]
    decision_method: str  # 'embedding', 'llm_fallback', 'priority'
    needs_clarification: bool = False
    clarification_question: Optional[str] = None


class AgentCapabilityEmbedder:
    """Manages embedding generation and caching for agent capabilities."""
    
    def __init__(self, llm: OllamaClient, cache_path: Optional[Path] = None):
        self.llm = llm
        self.cache_path = cache_path
        self._embeddings_cache: Dict[str, List[float]] = {}
        self._load_cache()
    
    def _load_cache(self) -> None:
        """Load embeddings cache from disk if it exists."""
        if self.cache_path and self.cache_path.exists():
            try:
                with open(self.cache_path, 'r') as f:
                    cache_data = json.load(f)
                    self._embeddings_cache = cache_data.get('embeddings', {})
                logger.info(f"Loaded {len(self._embeddings_cache)} cached embeddings")
            except Exception as exc:
                logger.warning(f"Failed to load embeddings cache: {exc}")
    
    def _save_cache(self) -> None:
        """Save embeddings cache to disk."""
        if not self.cache_path:
            return
        
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_data = {
                'embeddings': self._embeddings_cache,
                'model': 'nomic-embed-text',
                'version': '1.0'
            }
            with open(self.cache_path, 'w') as f:
                json.dump(cache_data, f, indent=2)
        except Exception as exc:
            logger.warning(f"Failed to save embeddings cache: {exc}")
    
    def get_capability_description(self, agent: BaseAgent) -> str:
        """Convert agent capabilities from keywords to natural language description."""
        capability_descriptions = {
            'MEMORY_AGENT': (
                "Saves and retrieves personal memories, preferences, and notes. "
                "Manages the user's contact book: add, update, delete, or list contacts and their emails. "
                "Tracks spending, expenses, budgets, and finance history. "
                "Answers questions about past behaviour, preferences, and stored information. "
                "NOT for scheduling, sending emails, or file storage."
            ),
            'EMAIL_AGENT': (
                "Composes and sends emails to contacts through Gmail. "
                "Reads, searches, and manages the Gmail inbox and drafts. "
                "Handles greetings like 'say hi to X', messages like 'tell X about Y', "
                "birthday wishes, and any request to communicate with a person via email. "
                "NOT for scheduling appointments or managing files."
            ),
            'CALENDAR_AGENT': (
                "Creates, reads, and updates calendar events, meetings, appointments, and reminders. "
                "Checks availability, free slots, and upcoming schedule. "
                "Handles requests like 'remind me at 3pm', 'block out time', 'am I free Friday'. "
                "NOT for sending emails or storing personal preferences."
            ),
            'DRIVE_AGENT': (
                "Manages files and documents in Google Drive: upload, download, search, share, "
                "create folders, rename, delete, and summarise documents or PDFs. "
                "Browses Drive contents and performs operations on cloud-stored files. "
                "NOT for local files on the desktop — those belong to PC_CONTROL_AGENT."
            ),
            'VISION_AGENT': (
                "Captures screenshots of the user's screen and analyses visual content. "
                "Reads text on screen via OCR, describes what is visible, and answers "
                "questions about the current display. Handles any visual or image analysis task."
            ),
            'PC_CONTROL_AGENT': (
                "Controls the local Windows PC: opens and closes applications, creates and deletes "
                "local files and folders, runs shell or terminal commands, browses the local file system "
                "(Desktop, Downloads, Documents), and performs system-level operations. "
                "NOT for Google Drive — use DRIVE_AGENT for cloud files."
            ),
            'RESEARCH_AGENT': (
                "Searches the internet and retrieves up-to-date information, news, facts, prices, "
                "documentation, and external data. Answers questions that require a web lookup, "
                "such as current events, latest software versions, or factual research. "
                "NOT for managing files or local data."
            ),
            'CODING_AGENT': (
                "Writes, explains, reviews, and debugs code in any programming language. "
                "Generates functions, scripts, SQL queries, regex patterns, and algorithms. "
                "Reads and analyses local code files. "
                "NOT for running scripts on the system — that is PC_CONTROL_AGENT."
            ),
            'PLANNER_AGENT': (
                "Helps plan projects, strategies, and goals. Breaks large tasks into steps, "
                "creates roadmaps, suggests priorities, and structures approaches to complex work. "
                "NOT for scheduling calendar events or remembering facts."
            ),
            'AUTOMATION_AGENT': (
                "Creates and manages automated workflows, scheduled tasks, and recurring processes. "
                "Handles requests to run something periodically, trigger actions based on conditions, "
                "or chain multiple steps together automatically."
            ),
            'HOME_ASSISTANT_AGENT': (
                "Controls smart home devices via Home Assistant: lights, switches, thermostats, "
                "locks, sensors, and other IoT devices. Handles requests about home device status, "
                "turning things on or off, and adjusting home settings. "
                "NOT for computer applications or personal data."
            ),
            'STUDY_MODE_AGENT': (
                "Manages focused study or work sessions using the Pomodoro technique. "
                "Starts study timers, blocks distractions, and guides learning sessions. "
                "For requests about learning a topic or finding courses, prefer RESEARCH_AGENT. "
                "Use this only when the user explicitly wants a structured focus or study session."
            ),
        }
        
        # Use predefined description or generate from capabilities
        description = capability_descriptions.get(agent.name)
        if description:
            return description
        
        # Fallback: construct from capabilities list
        raw_caps = getattr(agent, 'capabilities', [])
        capabilities = raw_caps() if callable(raw_caps) else raw_caps
        if capabilities:
            return f"Handles tasks related to: {', '.join(capabilities[:10])}."
        
        return f"General purpose agent for {agent.name.lower().replace('_', ' ')} tasks."
    
    def get_embedding(self, agent: BaseAgent, force_refresh: bool = False) -> List[float]:
        """Get or compute embedding for an agent's capabilities."""
        cache_key = f"{agent.name}_v1"
        
        if not force_refresh and cache_key in self._embeddings_cache:
            if not self.llm.is_available():
                logger.warning("Using stale cached embedding for %s because LLM is unavailable", agent.name)
            return self._embeddings_cache[cache_key]
        
        description = self.get_capability_description(agent)

        if not self.llm.is_available():
            logger.warning(
                "No cached embedding for %s and LLM is unavailable; using degraded routing only",
                agent.name,
            )
            return []
        
        try:
            embedding = self.llm.embed(description, model="nomic-embed-text")
            self._embeddings_cache[cache_key] = embedding
            self._save_cache()
            logger.debug(f"Generated embedding for {agent.name}: {description[:100]}...")
            return embedding
        except Exception as exc:
            logger.error(f"Failed to generate embedding for {agent.name}: {exc}")
            cached = self._embeddings_cache.get(cache_key)
            if cached:
                logger.warning("Using stale cached embedding for %s after embedding failure", agent.name)
                return cached
            return []


class SemanticRouter:
    """Main semantic routing engine that replaces keyword-based routing."""
    
    def __init__(
        self, 
        registry: AgentRegistry, 
        llm: OllamaClient,
        cache_path: Optional[Path] = None,
        similarity_threshold: float = 0.42,
        margin_threshold: float = 0.05,
        top_k_candidates: int = 3
    ):
        self.registry = registry
        self.llm = llm
        self.similarity_threshold = similarity_threshold
        self.margin_threshold = margin_threshold
        self.top_k_candidates = top_k_candidates
        self._profile_examples = {
            profile.agent: list(profile.examples)
            for profile in AGENT_CAPABILITY_PROFILES
        }
        self._profile_keywords = {
            profile.agent: list(profile.keywords)
            for profile in AGENT_CAPABILITY_PROFILES
        }
        
        # Initialize embedder
        embeddings_cache_path = cache_path / "agent_embeddings.json" if cache_path else None
        self.embedder = AgentCapabilityEmbedder(llm, embeddings_cache_path)
        
        # Pre-compute all agent embeddings
        self._precompute_embeddings()

        # Optimization: Pre-compute tokens for all agents
        self._precomputed_tokens: Dict[str, Dict[str, Any]] = {}
        self._precompute_agent_tokens()
        
        logger.info(f"Initialized semantic router with {len(self.registry.all())} agents")
    
    def _precompute_agent_tokens(self) -> None:
        """Pre-tokenize agent descriptions and examples for lexical matching."""
        for agent in self.registry.all():
            description = self.embedder.get_capability_description(agent)
            examples = self._profile_examples.get(agent.name, [])

            self._precomputed_tokens[agent.name] = {
                "description_tokens": self._tokens(description),
                "example_tokens": [self._tokens(ex) for ex in examples]
            }

    def _precompute_embeddings(self) -> None:
        """Pre-compute embeddings for all registered agents."""
        logger.info("Pre-computing agent capability embeddings...")
        for agent in self.registry.all():
            self.embedder.get_embedding(agent)
        logger.info("Agent embedding precomputation complete")
    
    def _priority_route_check(self, query_lower: str) -> Optional[BaseAgent]:
        """Hard-coded priority routes for unambiguous, high-confidence patterns."""
        # ── CALENDAR: explicit scheduling verbs ───────────────────────────
        if any(k in query_lower for k in [
            "calendar event", "add an appointment", "book a meeting",
            "book a call", "set a meeting", "schedule a meeting",
        ]):
            agent = self.registry.get("CALENDAR_AGENT")
            if agent:
                return agent

        # ── VISION: screen capture — must contain "screen" or "screenshot" ─
        if any(k in query_lower for k in [
            "screenshot", "capture my screen", "capture the screen",
            "look at my screen", "what's on screen",
        ]):
            agent = self.registry.get("VISION_AGENT")
            if agent:
                return agent

        # ── MEMORY: contact CRUD — "contact" + action verb ────────────────
        if any(k in query_lower for k in [
            "add contact", "save contact", "new contact", "set contact",
            "update contact", "delete contact", "remove contact",
            "list contacts", "show contacts", "show all contacts",
        ]):
            agent = self.registry.get("MEMORY_AGENT")
            if agent:
                return agent

        # "who is X" contact lookup
        if query_lower.startswith("who is ") or query_lower.startswith("who's "):
            agent = self.registry.get("MEMORY_AGENT")
            if agent:
                return agent

        # ── EMAIL: inbox access — explicit inbox/unread keywords ──────────
        if any(k in query_lower for k in [
            "check my inbox", "check inbox", "open inbox",
            "unread emails", "unread messages", "show inbox",
            "my inbox",
        ]):
            agent = self.registry.get("EMAIL_AGENT")
            if agent:
                return agent

        # ── EMAIL: natural messaging verbs + "to <name>" pattern ─────────
        if any(k in query_lower for k in [
            "say hi to ", "say hello to ", "say bye to ",
            "say thanks to ", "say sorry to ",
        ]):
            agent = self.registry.get("EMAIL_AGENT")
            if agent:
                return agent

        # "wish X", "greet X", "message X" as standalone verbs
        if RE_WISH_GREET_INTENT.match(query_lower):
            agent = self.registry.get("EMAIL_AGENT")
            if agent:
                return agent

        return None
    
    def _compute_similarity_scores(self, query: str) -> List[RoutingCandidate]:
        """Compute embedding similarity scores for all agents."""
        if not self.llm.is_available():
            logger.warning("LLM not available for embedding generation; using degraded keyword/example scores")
            return self._compute_degraded_scores(query)
        
        try:
            query_embedding = self.llm.embed(query, model="nomic-embed-text")
        except Exception as exc:
            logger.error(f"Failed to generate query embedding: {exc}; using degraded keyword/example scores")
            return self._compute_degraded_scores(query)
        
        candidates = []
        
        for agent in self.registry.all():
            agent_embedding = self.embedder.get_embedding(agent)
            
            if not agent_embedding:
                degraded = self._degraded_candidate(query, agent)
                if degraded is not None:
                    candidates.append(degraded)
                continue
            
            # Compute cosine similarity
            similarity = cosine_similarity(
                [query_embedding], 
                [agent_embedding]
            )[0][0]
            
            candidate = RoutingCandidate(
                agent=agent,
                similarity_score=float(similarity),
                capability_description=self.embedder.get_capability_description(agent),
                matched_via="embedding"
            )
            candidates.append(candidate)
        
        # Sort by similarity score (descending)
        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        return candidates

    def _compute_degraded_scores(self, query: str) -> List[RoutingCandidate]:
        """Route without live embeddings using agent profiles, examples, and capabilities."""
        # Optimization: pre-tokenize query once
        query_tokens = self._tokens(query)
        query_lower = query.lower()

        candidates: list[RoutingCandidate] = []
        for agent in self.registry.all():
            candidate = self._degraded_candidate(query, agent, query_tokens, query_lower)
            if candidate is not None:
                candidates.append(candidate)
        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        return candidates

    def _degraded_candidate(
        self, query: str, agent: BaseAgent, query_tokens: Set[str] = None, query_lower: str = None
    ) -> RoutingCandidate | None:
        if query_tokens is None:
            query_tokens = self._tokens(query)
        if query_lower is None:
            query_lower = query.lower()

        description = self.embedder.get_capability_description(agent)
        profile_keywords = self._profile_keywords.get(agent.name, [])
        raw_caps = getattr(agent, "capabilities", [])
        capabilities = raw_caps() if callable(raw_caps) else raw_caps

        # Optimization: use precomputed tokens
        precomputed = self._precomputed_tokens.get(agent.name, {})
        desc_tokens = precomputed.get("description_tokens", set())
        example_tokens_list = precomputed.get("example_tokens", [])

        score = self._lexical_similarity_pretokenized(query_tokens, desc_tokens)
        matched = "description"

        examples = self._profile_examples.get(agent.name, [])
        for i, ex_tokens in enumerate(example_tokens_list):
            example_score = self._lexical_similarity_pretokenized(query_tokens, ex_tokens)
            if example_score > score:
                score = example_score
                matched = examples[i]

        keyword_hits = 0
        for keyword in list(profile_keywords) + [str(cap) for cap in capabilities]:
            if keyword and str(keyword).lower() in query_lower:
                keyword_hits += 1
        if keyword_hits:
            score = min(1.0, score + min(0.20, keyword_hits * 0.04))

        # Intent-style lexical signals
        score = max(score, self._intent_signal_score(query_lower, agent.name))
        if (
            agent.name == "CALENDAR_AGENT"
            and RE_REMIND_REMEMBER.search(query_lower)
            and not self._text_has_time(query_lower)
            and not RE_CALENDAR_KEYWORDS.search(query_lower)
        ):
            score = min(score, 0.35)

        score = max(score, 0.001)
        return RoutingCandidate(
            agent=agent,
            similarity_score=float(round(score, 4)),
            capability_description=f"{description} Best degraded match: {matched}",
            matched_via="degraded_keyword",
        )

    @staticmethod
    def _tokens(text: str) -> set[str]:
        raw = RE_TOKEN.findall(text.lower())
        return {SYNONYMS.get(token, token) for token in raw if token not in STOP_WORDS and len(token) > 1}

    @classmethod
    def _lexical_similarity(cls, a: str, b: str) -> float:
        a_tokens = cls._tokens(a)
        b_tokens = cls._tokens(b)
        return cls._lexical_similarity_pretokenized(a_tokens, b_tokens)

    @staticmethod
    def _lexical_similarity_pretokenized(a_tokens: set[str], b_tokens: set[str]) -> float:
        if not a_tokens or not b_tokens:
            return 0.0
        overlap = len(a_tokens & b_tokens)
        jaccard = overlap / len(a_tokens | b_tokens)
        containment = overlap / min(len(a_tokens), len(b_tokens))
        return min(1.0, (0.45 * jaccard) + (0.55 * containment))

    @staticmethod
    def _intent_signal_score(query_lower: str, agent_name: str) -> float:
        if agent_name == "EMAIL_AGENT" and (
            any(word in query_lower for word in ["email", "gmail", "inbox", "draft", "reply", "mail"])
            or RE_EMAIL_INTENT.match(query_lower)
            or RE_GREET_TO_INTENT.match(query_lower)
            or RE_WISH_GREET_INTENT.match(query_lower)
        ):
            return 0.88
        if agent_name == "CALENDAR_AGENT" and (
            any(word in query_lower for word in ["calendar", "meeting", "appointment", "schedule", "book a call", "free on"])
            or (RE_CALENDAR_REMIND.search(query_lower) and SemanticRouter._text_has_time(query_lower))
        ):
            return 0.92 if RE_CALENDAR_REMIND.search(query_lower) else 0.86
        if agent_name == "MEMORY_AGENT" and (
            RE_MEMORY_KEYWORDS.search(query_lower)
            or RE_MEMORY_PHRASES.search(query_lower)
        ):
            if (
                RE_REMIND_REMEMBER.search(query_lower)
                and not SemanticRouter._text_has_time(query_lower)
            ):
                return 0.90
            return 0.86
        if agent_name == "VISION_AGENT" and any(word in query_lower for word in ["screenshot", "my screen", "on screen", "screen show", "text on my screen"]):
            return 0.88
        if agent_name == "PC_CONTROL_AGENT" and (
            RE_PC_OPEN_INTENT.match(query_lower)
            or RE_PC_FILE_INTENT.search(query_lower)
            or " on my desktop" in query_lower
            or " from downloads" in query_lower
        ):
            return 0.82
        if agent_name == "DRIVE_AGENT" and "drive" in query_lower:
            return 0.84
        if agent_name == "HOME_ASSISTANT_AGENT" and any(word in query_lower for word in [" light", "lamp", "thermostat", "front door", "garage door", "bedroom light", "living room"]):
            return 0.84
        if agent_name == "RESEARCH_AGENT" and any(word in query_lower for word in ["search", "look up", "lookup", "research", "find information", "latest news", "weather"]):
            return 0.82
        if agent_name == "CODING_AGENT" and (
            any(word in query_lower for word in ["code", "debug", "program", "script", "function", "repo", "stack trace", "traceback", "sql", "regex"])
            or RE_CODING_FILE_EXT.search(query_lower)
        ):
            return 0.82
        if agent_name == "STUDY_MODE_AGENT" and any(word in query_lower for word in ["study mode", "study session", "pomodoro", "focus session", "focus mode", "help me focus"]):
            return 0.82
        if agent_name == "AUTOMATION_AGENT" and any(word in query_lower for word in ["automate", "automation", "workflow", "every night", "every day", "runs daily", "weekly report"]):
            return 0.90 if RE_AUTOMATION_KEYWORDS.search(query_lower) else 0.82
        if agent_name == "PLANNER_AGENT" and any(word in query_lower for word in ["plan", "roadmap", "prioritize", "prioritise", "break down", "milestone", "tasks"]):
            return 0.80
        return 0.0

    @staticmethod
    def _text_has_time(text: str) -> bool:
        return bool(
            RE_TIME_HHMM.search(text)
            or RE_TIME_OCLOCK.search(text)
            or RE_TIME_RELATIVE.search(text)
        )

    @staticmethod
    def _is_general_chat(query_lower: str) -> bool:
        normalized = RE_WHITESPACE.sub(" ", query_lower.strip(" ?!."))
        return normalized in {
            "hi",
            "hello",
            "hey",
            "thanks",
            "thank you",
            "help",
            "help me",
            "what can you do",
            "who are you",
            "how are you",
            "hmm okay",
            "okay",
            "ok",
        }

    @staticmethod
    def _is_sensitive_secret_recall(query_lower: str) -> bool:
        return bool(
            RE_SENSITIVE_VERBS.search(query_lower)
            and RE_SENSITIVE_NOUNS.search(query_lower)
        )
    
    def _keyword_boost(self, candidates: List[RoutingCandidate], query_lower: str) -> None:
        """Apply small boost for exact keyword matches."""
        for candidate in candidates:
            raw_caps = getattr(candidate.agent, 'capabilities', [])
            agent_capabilities = raw_caps() if callable(raw_caps) else raw_caps
            
            # Count exact keyword matches
            keyword_matches = sum(1 for cap in agent_capabilities if cap.lower() in query_lower)
            
            if keyword_matches > 0:
                boost = min(0.05, keyword_matches * 0.015)
                candidate.similarity_score += boost
                if keyword_matches >= 2:
                    candidate.matched_via = "embedding+keyword"
        
        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
    
    def _should_use_llm_fallback(self, candidates: List[RoutingCandidate]) -> bool:
        """Determine if LLM fallback is needed based on similarity scores."""
        if not candidates:
            return True
        if candidates[0].matched_via == "degraded_keyword":
            return False
        
        top_candidate = candidates[0]
        
        # Below threshold - needs LLM
        if top_candidate.similarity_score < self.similarity_threshold:
            return True
        
        # Check margin between top two candidates
        if len(candidates) > 1:
            second_candidate = candidates[1]
            margin = top_candidate.similarity_score - second_candidate.similarity_score
            
            # Too close - ambiguous, needs LLM
            if margin < self.margin_threshold:
                return True
        
        return False
    
    def _llm_fallback_route(self, query: str, candidates: List[RoutingCandidate]) -> RoutingDecision:
        """Use LLM classification when embedding routing is uncertain."""
        if not self.llm.is_available():
            logger.warning("LLM not available for fallback routing")
            if candidates:
                return self._decision_from_degraded_candidates(query, candidates)
            return RoutingDecision(
                primary_agent=None,
                confidence=0.0,
                routing_reason="LLM unavailable, routing failed",
                candidates=candidates,
                decision_method="failed"
            )
        
        shortlist_candidates = candidates[:self.top_k_candidates] if candidates else []
        
        if shortlist_candidates:
            agent_descriptions = []
            for candidate in shortlist_candidates:
                agent_descriptions.append(
                    f"- {candidate.agent.name}: {candidate.capability_description} "
                    f"(similarity: {candidate.similarity_score:.3f})"
                )
            desc_text = "\n".join(agent_descriptions)
        else:
            # Full agent list fallback
            agent_descriptions = []
            for agent in self.registry.all():
                desc = self.embedder.get_capability_description(agent)
                agent_descriptions.append(f"- {agent.name}: {desc}")
            desc_text = "\n".join(agent_descriptions)
        
        prompt = (
            "You are a request router. Given the user request below, respond with ONLY the "
            "agent name that should handle it, or NONE if it's general conversation.\n\n"
            f"Available agents (ranked by relevance):\n{desc_text}\n\n"
            f"User request: {query}\n\n"
            "Respond with just the agent name (e.g., MEMORY_AGENT) or NONE:"
        )
        
        try:
            answer = self.llm.chat([ChatMessage("user", prompt)]).strip().upper()
            
            # Extract valid agent name from LLM response
            for candidate in shortlist_candidates:
                if candidate.agent.name in answer:
                    return RoutingDecision(
                        primary_agent=candidate.agent,
                        confidence=0.6,
                        routing_reason=f"LLM selected from top candidates (score: {candidate.similarity_score:.3f})",
                        candidates=candidates,
                        decision_method="llm_fallback"
                    )
            
            for agent in self.registry.all():
                if agent.name in answer:
                    return RoutingDecision(
                        primary_agent=agent,
                        confidence=0.5,
                        routing_reason="LLM selected from full agent list",
                        candidates=candidates,
                        decision_method="llm_fallback"
                    )
        
        except Exception as exc:
            logger.error(f"LLM fallback routing failed: {exc}")

        if candidates:
            top_candidate = candidates[0]
            if top_candidate.similarity_score >= self.similarity_threshold:
                return RoutingDecision(
                    primary_agent=top_candidate.agent,
                    confidence=min(0.75, top_candidate.similarity_score),
                    routing_reason="LLM fallback failed; using top candidate above threshold",
                    candidates=candidates,
                    decision_method="candidate_fallback",
                )
            return RoutingDecision(
                primary_agent=None,
                confidence=top_candidate.similarity_score,
                routing_reason="LLM fallback failed; top candidate below threshold",
                candidates=candidates,
                decision_method="candidate_fallback",
            )

        degraded_candidates = self._compute_degraded_scores(query)
        if degraded_candidates:
            return self._decision_from_degraded_candidates(query, degraded_candidates)

        return RoutingDecision(
            primary_agent=None,
            confidence=0.0,
            routing_reason="LLM fallback failed, no clear match",
            candidates=[],
            decision_method="failed"
        )

    def _decision_from_degraded_candidates(self, query: str, candidates: list[RoutingCandidate]) -> RoutingDecision:
        top_candidate = candidates[0]
        if top_candidate.similarity_score < self.similarity_threshold:
            return RoutingDecision(
                primary_agent=None,
                confidence=top_candidate.similarity_score,
                routing_reason="Degraded keyword/example score below threshold",
                candidates=candidates,
                decision_method="degraded_keyword",
            )
        return RoutingDecision(
            primary_agent=top_candidate.agent,
            confidence=min(0.90, top_candidate.similarity_score),
            routing_reason=f"Degraded keyword/example route ({top_candidate.similarity_score:.3f})",
            candidates=candidates,
            decision_method="degraded_keyword",
        )
    
    def route(self, query: str) -> RoutingDecision:
        """Main routing method that replaces the original keyword-based routing."""
        query_lower = query.lower()
        llm_available = self.llm.is_available()
        if not llm_available:
            logger.warning("SemanticRouter running in degraded_keyword mode because LLM is unavailable")

        if self._is_general_chat(query_lower):
            candidates = self._compute_degraded_scores(query)
            return RoutingDecision(
                primary_agent=None,
                confidence=candidates[0].similarity_score if candidates else 0.0,
                routing_reason="General chat guard",
                candidates=candidates,
                decision_method="degraded_keyword",
            )

        if self._is_sensitive_secret_recall(query_lower):
            candidates = self._compute_degraded_scores(query)
            return RoutingDecision(
                primary_agent=None,
                confidence=candidates[0].similarity_score if candidates else 0.0,
                routing_reason="Sensitive secret recall guard",
                candidates=candidates,
                decision_method="degraded_keyword",
            )
        
        # 1. Check priority routes first
        priority_agent = self._priority_route_check(query_lower)
        if priority_agent:
            priority_candidate = RoutingCandidate(
                agent=priority_agent,
                similarity_score=0.95,
                capability_description=self.embedder.get_capability_description(priority_agent),
                matched_via="priority",
            )
            return RoutingDecision(
                primary_agent=priority_agent,
                confidence=0.95,
                routing_reason="Hard-coded priority route match",
                candidates=[priority_candidate],
                decision_method="priority"
            )
        
        # 2. Compute embedding similarity scores
        candidates = self._compute_similarity_scores(query)
        
        if not candidates:
            candidates = self._compute_degraded_scores(query)

        if candidates and candidates[0].matched_via == "degraded_keyword":
            return self._decision_from_degraded_candidates(query, candidates)

        if not candidates:
            return RoutingDecision(
                primary_agent=None,
                confidence=0.0,
                routing_reason="No embeddings available",
                candidates=[],
                decision_method="failed"
            )
        
        # 3. Apply optional keyword boost
        self._keyword_boost(candidates, query_lower)
        
        # 4. Check if we need LLM fallback
        if self._should_use_llm_fallback(candidates):
            return self._llm_fallback_route(query, candidates)
        
        # 5. Direct embedding routing - high confidence match
        top_candidate = candidates[0]
        
        return RoutingDecision(
            primary_agent=top_candidate.agent,
            confidence=min(0.9, top_candidate.similarity_score * 1.1),
            routing_reason=f"High similarity match ({top_candidate.similarity_score:.3f})",
            candidates=candidates,
            decision_method="embedding"
        )
    
    def get_routing_metrics(self, query: str) -> Dict[str, Any]:
        """Get detailed routing metrics for debugging and tuning."""
        candidates = self._compute_similarity_scores(query)
        
        metrics = {
            "query": query,
            "top_candidates": [
                {
                    "agent": candidate.agent.name,
                    "similarity": candidate.similarity_score,
                    "description": candidate.capability_description[:100] + "...",
                    "matched_via": candidate.matched_via
                }
                for candidate in candidates[:5]
            ],
            "would_use_llm_fallback": self._should_use_llm_fallback(candidates),
            "similarity_threshold": self.similarity_threshold,
            "margin_threshold": self.margin_threshold
        }
        
        if candidates:
            top_score = candidates[0].similarity_score
            second_score = candidates[1].similarity_score if len(candidates) > 1 else 0.0
            metrics["top_score"] = top_score
            metrics["margin"] = top_score - second_score
        
        return metrics
    
    def refresh_agent_embeddings(self) -> None:
        """Force refresh of all agent embeddings (call when agents are updated)."""
        logger.info("Refreshing all agent embeddings...")
        for agent in self.registry.all():
            self.embedder.get_embedding(agent, force_refresh=True)
        # Also refresh precomputed tokens
        self._precompute_agent_tokens()
        logger.info("Agent embedding refresh complete")
