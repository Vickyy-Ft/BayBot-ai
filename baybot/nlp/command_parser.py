"""Richer natural-language command parser for Calendar and Email intents.

Uses the local Ollama LLM to extract structured intent from free-form text,
falling back to regex/dateparser heuristics when the LLM is unavailable or
returns malformed JSON.

Intent hierarchy
────────────────
Calendar:
  CreateEvent   – title, start_time, end_time, attendees, location, description
  ListEvents    – time_range_start, time_range_end, filter_keyword
  CheckConflicts – start_time, end_time

Email:
  ReadInbox     – (no extra fields)
  SearchEmail   – filter_from, filter_subject, time_range, keywords
  DraftReply    – recipient, subject, body_hint, thread_hint
  SendEmail     – recipient, subject, body_hint
  LabelEmail    – label, filter_from, filter_subject
  Unknown       – raw_instruction (pass-through)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

# ── Optional dateparser import ────────────────────────────────────────────────
try:
    import dateparser  # type: ignore

    _HAS_DATEPARSER = True
except ImportError:  # pragma: no cover
    _HAS_DATEPARSER = False


# ─────────────────────────────────────────────────────────────────────────────
# Typed intent dataclasses
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class CreateEvent:
    intent: str = "CreateEvent"
    title: str = ""
    start_time: str = ""  # ISO 8601 or human string
    end_time: str = ""    # ISO 8601 or human string
    attendees: list[str] = field(default_factory=list)
    location: str = ""
    description: str = ""
    raw_instruction: str = ""


@dataclass
class ListEvents:
    intent: str = "ListEvents"
    time_range_start: str = ""
    time_range_end: str = ""
    filter_keyword: str = ""
    raw_instruction: str = ""


@dataclass
class CheckConflicts:
    intent: str = "CheckConflicts"
    start_time: str = ""
    end_time: str = ""
    raw_instruction: str = ""


@dataclass
class ReadInbox:
    intent: str = "ReadInbox"
    raw_instruction: str = ""


@dataclass
class SearchEmail:
    intent: str = "SearchEmail"
    filter_from: str = ""
    filter_subject: str = ""
    time_range: str = ""
    keywords: str = ""
    raw_instruction: str = ""


@dataclass
class DraftReply:
    intent: str = "DraftReply"
    recipient: str = ""
    subject: str = ""
    body_hint: str = ""
    thread_hint: str = ""  # e.g. "last email from Bob"
    raw_instruction: str = ""


@dataclass
class SendEmail:
    intent: str = "SendEmail"
    recipient: str = ""
    subject: str = ""
    body_hint: str = ""
    raw_instruction: str = ""


@dataclass
class LabelEmail:
    intent: str = "LabelEmail"
    label: str = ""
    filter_from: str = ""
    filter_subject: str = ""
    raw_instruction: str = ""


@dataclass
class UnknownIntent:
    intent: str = "Unknown"
    raw_instruction: str = ""


# Union type alias
ParsedIntent = (
    CreateEvent
    | ListEvents
    | CheckConflicts
    | ReadInbox
    | SearchEmail
    | DraftReply
    | SendEmail
    | LabelEmail
    | UnknownIntent
)


# ─────────────────────────────────────────────────────────────────────────────
# Date/time helpers
# ─────────────────────────────────────────────────────────────────────────────

_WEEKDAYS: dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
    "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6,
}


def _resolve_date_string(text: str, reference: datetime | None = None) -> str:
    """Return an ISO 8601 string for a date/time expression, or '' on failure.

    Tries ``dateparser`` first, then falls back to stdlib + regex heuristics.
    """
    if not text:
        return ""

    # 1. Try dateparser if available.
    if _HAS_DATEPARSER:
        parsed = dateparser.parse(text, settings={"PREFER_DATES_FROM": "future"})
        if parsed:
            return parsed.isoformat()

    # 2. Stdlib heuristic fallback.
    return _stdlib_parse(text, reference)


def _stdlib_parse(text: str, reference: datetime | None = None) -> str:
    """Best-effort datetime parser using stdlib only."""
    now = reference or datetime.now().astimezone()
    lowered = text.lower()

    # Extract time component.
    hour, minute = now.hour, 0
    time24 = re.search(r"(\d{1,2}):(\d{2})", lowered)
    ampm = re.search(r"(\d{1,2})\s*(am|pm)", lowered)
    if time24:
        hour, minute = int(time24.group(1)), int(time24.group(2))
    elif ampm:
        hour = int(ampm.group(1))
        if ampm.group(2) == "pm" and hour < 12:
            hour += 12
        elif ampm.group(2) == "am" and hour == 12:
            hour = 0
        minute = 0

    # Extract date component.
    target: datetime | None = None
    if "today" in lowered:
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "day after tomorrow" in lowered:
        target = (now + timedelta(days=2)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "tomorrow" in lowered:
        target = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif re.search(r"in\s+(\d+)\s+days?", lowered):
        m = re.search(r"in\s+(\d+)\s+days?", lowered)
        assert m
        target = (now + timedelta(days=int(m.group(1)))).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
    else:
        # Weekday names ("next tuesday", "tuesday").
        for name, dow in _WEEKDAYS.items():
            if re.search(r"\b" + name + r"\b", lowered):
                days_ahead = (dow - now.weekday()) % 7
                if days_ahead == 0 or "next" in lowered:
                    days_ahead = days_ahead or 7
                target = (now + timedelta(days=days_ahead)).replace(
                    hour=hour, minute=minute, second=0, microsecond=0
                )
                break
        # ISO date.
        if target is None:
            iso = re.search(r"(\d{4}-\d{2}-\d{2})", lowered)
            if iso:
                try:
                    base = datetime.fromisoformat(iso.group(1))
                    target = base.replace(hour=hour, minute=minute, second=0, tzinfo=now.tzinfo)
                except ValueError:
                    pass
        # Time-only — assume today.
        if target is None and (time24 or ampm):
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)

    if target is None:
        return ""
    return target.isoformat()


def _extract_duration(text: str) -> timedelta:
    """Parse duration like '2 hours', '30 min', '90 minutes'; default 1 hour."""
    hours_match = re.search(r"(\d+)\s*h(?:ours?)?(?!\s*\d)", text, re.I)
    mins_match = re.search(r"(\d+)\s*m(?:in(?:utes?)?)?(?!\s*\d)", text, re.I)
    total = timedelta()
    if hours_match:
        total += timedelta(hours=int(hours_match.group(1)))
    if mins_match:
        total += timedelta(minutes=int(mins_match.group(1)))
    return total or timedelta(hours=1)


def _time_range_from_text(text: str) -> str:
    """Extract phrases like 'last week', 'yesterday', 'past 3 days'."""
    lowered = text.lower()
    if "last week" in lowered:
        return "last_week"
    if "this week" in lowered:
        return "this_week"
    if "yesterday" in lowered:
        return "yesterday"
    if "today" in lowered:
        return "today"
    m = re.search(r"(?:last|past)\s+(\d+)\s+days?", lowered)
    if m:
        return f"last_{m.group(1)}_days"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# LLM prompt template
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a natural-language command parser for a personal AI assistant.

Your ONLY task is to extract structured intent from the user's message and return
a single valid JSON object — no explanation, no markdown, just raw JSON.

Supported intents and their JSON schemas:

CALENDAR:
  CreateEvent:
    {"intent":"CreateEvent","title":"...","start_time":"...","end_time":"...","attendees":[],"location":"","description":""}
  ListEvents:
    {"intent":"ListEvents","time_range_start":"...","time_range_end":"...","filter_keyword":""}
  CheckConflicts:
    {"intent":"CheckConflicts","start_time":"...","end_time":"..."}

EMAIL:
  ReadInbox:
    {"intent":"ReadInbox"}
  SearchEmail:
    {"intent":"SearchEmail","filter_from":"","filter_subject":"","time_range":"","keywords":""}
  DraftReply:
    {"intent":"DraftReply","recipient":"","subject":"","body_hint":"","thread_hint":""}
  SendEmail:
    {"intent":"SendEmail","recipient":"","subject":"","body_hint":""}
  LabelEmail:
    {"intent":"LabelEmail","label":"","filter_from":"","filter_subject":""}

If the message does not match any intent, return:
  {"intent":"Unknown"}

Rules:
- Return ONLY the JSON object, nothing else.
- Dates/times: use ISO 8601 (e.g. 2025-06-10T15:00:00) or descriptive phrases; never leave required fields null.
- attendees: list of names or email addresses mentioned.
- thread_hint: any reference to a prior email thread (e.g. "last email from Bob").
- keywords: space-separated search terms.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Regex-based fallback parser
# ─────────────────────────────────────────────────────────────────────────────

def _regex_fallback(instruction: str) -> ParsedIntent:
    """Heuristic keyword/regex parser — used when LLM is unavailable."""
    lowered = instruction.lower()

    # ── Calendar intents ──────────────────────────────────────────────────────

    if any(kw in lowered for kw in ["schedule", "create event", "add event", "book meeting", "set meeting", "book a meeting", "book a call"]) or re.search(r"\bbook\s+(?:a\s+)?(?:meeting|call|session|appointment)\b", lowered):
        # Attendees: names after "with"
        attendees: list[str] = []
        with_match = re.search(r"\bwith\s+([A-Za-z][\w\s,]+?)(?:\s+(?:at|on|next|tomorrow|today|for|from)|\Z)", instruction, re.I)
        if with_match:
            raw = with_match.group(1)
            attendees = [a.strip() for a in re.split(r"\s*,\s*|\s+and\s+", raw) if a.strip()]

        # Title: everything after verb before first time/attendee keyword
        title = re.sub(
            r"^(?:schedule|create\s+event|add\s+event|book\s+(?:a\s+)?meeting|set\s+(?:a\s+)?meeting)"
            r"\s+(?:(?:a|an|the)\s+)?(?:meeting\s+)?",
            "", instruction, flags=re.I,
        ).strip()
        title = re.split(
            r"\b(?:with|at\s+\d|tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday|next|for\s+\d+|from)",
            title, maxsplit=1, flags=re.I,
        )[0].strip().rstrip(" -,")
        if not title:
            title = "Meeting"

        # Start time
        # Find time expressions like "next Tuesday at 3pm", "tomorrow at 14:00"
        dt_expr = re.sub(
            r"^(?:schedule|create\s+event|add\s+event|book\s+(?:a\s+)?meeting|set\s+(?:a\s+)?meeting)"
            r"\s+(?:(?:a|an|the)\s+)?(?:meeting\s+)?",
            "", instruction, flags=re.I,
        ).strip()
        start_iso = _resolve_date_string(dt_expr)
        duration = _extract_duration(instruction)
        end_iso = ""
        if start_iso:
            try:
                start_dt = datetime.fromisoformat(start_iso)
                end_iso = (start_dt + duration).isoformat()
            except ValueError:
                end_iso = ""

        return CreateEvent(
            title=title,
            start_time=start_iso,
            end_time=end_iso,
            attendees=attendees,
            raw_instruction=instruction,
        )

    if any(kw in lowered for kw in ["upcoming", "show calendar", "list events", "what's on my calendar", "events today", "events tomorrow"]):
        time_range_start = ""
        time_range_end = ""
        if "today" in lowered:
            time_range_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
            time_range_end = datetime.now().replace(hour=23, minute=59, second=59, microsecond=0).isoformat()
        elif "tomorrow" in lowered:
            tomorrow = datetime.now() + timedelta(days=1)
            time_range_start = tomorrow.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
            time_range_end = tomorrow.replace(hour=23, minute=59, second=59, microsecond=0).isoformat()
        return ListEvents(
            time_range_start=time_range_start,
            time_range_end=time_range_end,
            raw_instruction=instruction,
        )

    if "conflict" in lowered or "free time" in lowered or "available" in lowered:
        start_iso = _resolve_date_string(instruction)
        return CheckConflicts(start_time=start_iso, raw_instruction=instruction)

    # ── Email intents ─────────────────────────────────────────────────────────

    if any(kw in lowered for kw in ["inbox", "unread", "check email", "check mail", "summarize email"]):
        return ReadInbox(raw_instruction=instruction)

    if "reply" in lowered or "respond to" in lowered:
        # thread_hint: "last email from X"
        thread_hint = ""
        from_match = re.search(r"(?:last\s+email\s+from|reply\s+to\s+(?:the\s+)?last\s+email\s+from)\s+([A-Za-z]+)", instruction, re.I)
        if from_match:
            thread_hint = f"last email from {from_match.group(1)}"

        # body_hint: text after "saying" or "with"
        body_hint = ""
        saying_match = re.search(r"(?:saying|with\s+body)\s+(.+)$", instruction, re.I | re.S)
        if saying_match:
            body_hint = saying_match.group(1).strip()

        recipient_match = re.search(r"(?:to|reply\s+to)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\s", instruction, re.I)
        recipient = recipient_match.group(1).strip() if recipient_match else ""

        return DraftReply(
            recipient=recipient,
            body_hint=body_hint,
            thread_hint=thread_hint,
            raw_instruction=instruction,
        )

    if any(kw in lowered for kw in ["find email", "search email", "look for email", "emails about", "emails from"]):
        filter_from = ""
        from_match = re.search(r"(?:from|emails\s+from)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)", instruction, re.I)
        if from_match:
            filter_from = from_match.group(1).strip()

        about_match = re.search(r"about\s+(.+?)(?:\s+from\s+|\Z)", instruction, re.I)
        keywords = about_match.group(1).strip() if about_match else ""

        time_range = _time_range_from_text(instruction)

        return SearchEmail(
            filter_from=filter_from,
            keywords=keywords,
            time_range=time_range,
            raw_instruction=instruction,
        )

    if "draft" in lowered or "compose" in lowered or "write email" in lowered:
        to_match = re.search(r"to\s+(\S+@\S+|\w+(?:\s+\w+)?)", instruction, re.I)
        recipient = to_match.group(1).strip() if to_match else ""
        subject_match = re.search(r"subject\s+(.+?)(?:\s+body|\Z)", instruction, re.I | re.S)
        subject = subject_match.group(1).strip() if subject_match else ""
        body_match = re.search(r"body\s+(.+)$", instruction, re.I | re.S)
        body_hint = body_match.group(1).strip() if body_match else ""
        return SendEmail(recipient=recipient, subject=subject, body_hint=body_hint, raw_instruction=instruction)

    if "send" in lowered and ("email" in lowered or "mail" in lowered):
        to_match = re.search(r"to\s+(\S+@\S+|\w+(?:\s+\w+)?)", instruction, re.I)
        recipient = to_match.group(1).strip() if to_match else ""
        return SendEmail(recipient=recipient, raw_instruction=instruction)

    if "label" in lowered:
        label_match = re.search(r"label\s+(?:as\s+)?['\"]?(\w+)['\"]?", instruction, re.I)
        label = label_match.group(1).strip() if label_match else ""
        from_match = re.search(r"from\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)", instruction, re.I)
        filter_from = from_match.group(1).strip() if from_match else ""
        return LabelEmail(label=label, filter_from=filter_from, raw_instruction=instruction)

    return UnknownIntent(raw_instruction=instruction)


# ─────────────────────────────────────────────────────────────────────────────
# Intent dataclass builder from dict
# ─────────────────────────────────────────────────────────────────────────────

_INTENT_MAP: dict[str, type] = {
    "CreateEvent": CreateEvent,
    "ListEvents": ListEvents,
    "CheckConflicts": CheckConflicts,
    "ReadInbox": ReadInbox,
    "SearchEmail": SearchEmail,
    "DraftReply": DraftReply,
    "SendEmail": SendEmail,
    "LabelEmail": LabelEmail,
    "Unknown": UnknownIntent,
}


def _build_intent(data: dict[str, Any], raw: str) -> ParsedIntent:
    intent_name = str(data.get("intent", "Unknown"))
    cls = _INTENT_MAP.get(intent_name, UnknownIntent)
    kwargs: dict[str, Any] = {"raw_instruction": raw}
    allowed = cls.__dataclass_fields__.keys()  # type: ignore[attr-defined]
    for key, value in data.items():
        if key != "intent" and key in allowed:
            kwargs[key] = value
    return cls(**kwargs)  # type: ignore[call-arg]


# ─────────────────────────────────────────────────────────────────────────────
# CommandParser
# ─────────────────────────────────────────────────────────────────────────────

class CommandParser:
    """Stateless natural-language command parser.

    Uses the local Ollama LLM to extract structured intent from free-form text.
    Falls back to regex heuristics when the LLM is unavailable or returns
    malformed JSON.  Never raises — always returns a valid intent object.

    Parameters
    ----------
    llm:
        An ``OllamaClient`` instance.  If ``None`` or unavailable, the parser
        uses the regex fallback exclusively.
    """

    def __init__(self, llm: Any | None = None) -> None:
        self._llm = llm

    # ── Public API ────────────────────────────────────────────────────────────

    def parse(self, instruction: str) -> ParsedIntent:
        """Parse *instruction* into a typed intent.

        Never raises; returns ``UnknownIntent`` as the last resort.
        """
        if not instruction or not instruction.strip():
            return UnknownIntent(raw_instruction=instruction)

        # 1. Try LLM-based parsing.
        if self._llm is not None:
            llm_result = self._try_llm(instruction)
            if llm_result is not None:
                return llm_result

        # 2. Regex/heuristic fallback.
        return _regex_fallback(instruction)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _try_llm(self, instruction: str) -> ParsedIntent | None:
        """Call the LLM and parse its JSON response.  Returns None on any failure."""
        try:
            # Import lazily to avoid circular dependency issues at startup.
            from baybot.llm import ChatMessage

            if not self._llm.is_available():
                return None

            messages = [
                ChatMessage(role="system", content=_SYSTEM_PROMPT),
                ChatMessage(role="user", content=instruction),
            ]
            raw_response = self._llm.chat(messages)

            # Extract JSON from the response — handle fences or leading text.
            json_str = self._extract_json(raw_response)
            data = json.loads(json_str)
            if not isinstance(data, dict):
                return None
            return _build_intent(data, instruction)

        except Exception:  # noqa: BLE001 — never propagate
            return None

    @staticmethod
    def _extract_json(text: str) -> str:
        """Strip markdown fences and extract the first JSON object."""
        # Remove ```json ... ``` fences.
        text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "")
        # Find the first `{...}` block.
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return match.group(0)
        return text.strip()
