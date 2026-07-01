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
    recurrence: str = ""  # RRULE string, e.g. "RRULE:FREQ=WEEKLY;BYDAY=MO"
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
class RescheduleEvent:
    intent: str = "RescheduleEvent"
    event_keyword: str = ""  # search term to find the event (e.g. "standup", "3pm")
    new_start_time: str = ""  # new start expressed as ISO or natural language
    new_end_time: str = ""    # optional; inferred from duration or original length if absent
    raw_instruction: str = ""


@dataclass
class CancelEvent:
    intent: str = "CancelEvent"
    event_keyword: str = ""  # search term to identify the event to cancel
    event_time: str = ""     # optional time hint to disambiguate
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
    | RescheduleEvent
    | CancelEvent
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
    oclock = re.search(r"(\d{1,2})\s*o\s*'?clock", lowered)
    if time24:
        hour, minute = int(time24.group(1)), int(time24.group(2))
    elif ampm:
        hour = int(ampm.group(1))
        if ampm.group(2) == "pm" and hour < 12:
            hour += 12
        elif ampm.group(2) == "am" and hour == 12:
            hour = 0
        minute = 0
    elif oclock:
        hour = int(oclock.group(1))
        if 1 <= hour <= 7:
            hour += 12
        minute = 0

    # Extract date component.
    target: datetime | None = None
    time_only = False
    if "today" in lowered:
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "day after tomorrow" in lowered:
        target = (now + timedelta(days=2)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "tomorrow" in lowered:
        target = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "next week" in lowered:
        target = (now + timedelta(days=7)).replace(hour=hour, minute=minute, second=0, microsecond=0)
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
        if target is None and (time24 or ampm or oclock):
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            time_only = True

    if target is None:
        return ""
    if time_only and target <= now:
        if oclock and not ampm and hour < 12:
            evening = target + timedelta(hours=12)
            target = evening if evening > now else target + timedelta(days=1)
        else:
            target = target + timedelta(days=1)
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
  RescheduleEvent:
    {"intent":"RescheduleEvent","event_keyword":"...","new_start_time":"...","new_end_time":""}
  CancelEvent:
    {"intent":"CancelEvent","event_keyword":"...","event_time":""}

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
- event_keyword for RescheduleEvent/CancelEvent: the most distinctive word in the event title or a time like "3pm standup".
- Expressions like "wish <name> ...", "greet <name>", "say <text> to <name>", "tell <name> ..." MUST map to SendEmail with recipient set to the name.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Regex-based fallback parser
# ─────────────────────────────────────────────────────────────────────────────

def _regex_fallback(instruction: str) -> ParsedIntent:
    """Heuristic keyword/regex parser — used when LLM is unavailable."""
    lowered = instruction.lower()

    # ── Calendar intents ──────────────────────────────────────────────────────

    if (
        any(kw in lowered for kw in ["schedule", "create event", "add event", "add a calendar event", "book meeting", "set meeting", "set up meeting", "set up a meeting", "book a meeting", "book a call"])
        or re.search(r"\bbook\s+(?:a\s+)?(?:meeting|call|session|appointment)\b", lowered)
        or re.search(r"\b(?:set|create|add)\s+(?:a\s+)?(?:meet|meeting|call|appointment)\b", lowered)
        or (
            (
                re.search(r"\b(?:remind|reminder|remainder)\s+me\b", lowered)
                or re.search(r"\b(?:set|create|add)\s+(?:a\s+)?(?:reminder|remainder)\b", lowered)
                or re.search(r"\bremember\s+to\b", lowered)
            )
            and re.search(r"\b(?:today|tomorrow|tonight|at\s+\d|\d{1,2}\s*(?:am|pm)|\d{1,2}\s*o\s*'?clock|next\s+\w+)", lowered)
        )
    ):
        # Attendees: names after "with"
        attendees: list[str] = []
        with_match = re.search(r"\bwith\s+([A-Za-z][\w\s,]+?)(?:\s+(?:at|on|next|tomorrow|today|for|from)|\Z)", instruction, re.I)
        if with_match:
            raw = with_match.group(1)
            attendees = [a.strip() for a in re.split(r"\s*,\s*|\s+and\s+", raw) if a.strip()]

        # Title: everything after verb before first time/attendee keyword
        title = re.sub(
            r"^(?:schedule|create\s+event|add\s+(?:a\s+)?(?:calendar\s+)?event|book\s+(?:a\s+)?(?:meeting|meet|call)|set(?:\s+up)?\s+(?:a\s+)?(?:meeting|meet|call|appointment))"
            r"\s+(?:(?:a|an|the)\s+)?(?:(?:meeting|meet|call)\s+)?",
            "", instruction, flags=re.I,
        ).strip()
        title = re.sub(r"^(?:remind|reminder|remainder)\s+me\s+", "", title, flags=re.I).strip()
        title = re.sub(r"^remember\s+to\s+", "", title, flags=re.I).strip()
        title = re.sub(r"^(?:set|create|add)\s+(?:a\s+)?(?:reminder|remainder)\s*", "", title, flags=re.I).strip()
        reminder_topic = re.search(r"\b(?:for|about|to)\s+(.+?)(?:\s+(?:today|tomorrow|tonight|at\s+\d|next\s+\w+)|$)", instruction, re.I)
        if reminder_topic:
            title = reminder_topic.group(1).strip().rstrip(" -,")
        title = re.split(
            r"\b(?:with|at\s+\d|tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday|next|for\s+\d+|from)",
            title, maxsplit=1, flags=re.I,
        )[0].strip().rstrip(" -,")
        if not title:
            title = "Reminder"

        # Start time
        # Find time expressions like "next Tuesday at 3pm", "tomorrow at 14:00"
        dt_expr = re.sub(
            r"^(?:schedule|create\s+event|add\s+(?:a\s+)?(?:calendar\s+)?event|book\s+(?:a\s+)?(?:meeting|meet|call)|set(?:\s+up)?\s+(?:a\s+)?(?:meeting|meet|call|appointment))"
            r"\s+(?:(?:a|an|the)\s+)?(?:(?:meeting|meet|call)\s+)?",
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

        # Recurrence
        recurrence = ""
        recur_match = re.search(r"\bevery\s+(day|week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend|weekday)s?\b", lowered)
        if recur_match:
            period = recur_match.group(1)
            if period == "day": recurrence = "RRULE:FREQ=DAILY"
            elif period == "week": recurrence = "RRULE:FREQ=WEEKLY"
            elif period == "month": recurrence = "RRULE:FREQ=MONTHLY"
            elif period == "monday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=MO"
            elif period == "tuesday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=TU"
            elif period == "wednesday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=WE"
            elif period == "thursday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=TH"
            elif period == "friday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=FR"
            elif period == "saturday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=SA"
            elif period == "sunday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=SU"
            elif period == "weekday": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"
            elif period == "weekend": recurrence = "RRULE:FREQ=WEEKLY;BYDAY=SA,SU"

        return CreateEvent(
            title=title,
            start_time=start_iso,
            end_time=end_iso,
            attendees=attendees,
            recurrence=recurrence,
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

    # ── RescheduleEvent ───────────────────────────────────────────────────────
    # Patterns: "reschedule my 3pm to 5pm", "move my standup to tomorrow at 2pm",
    #           "push the 10am meeting to 11am", "change team sync to Friday 3pm"
    if any(kw in lowered for kw in [
        "reschedule", "move my", "push the", "push my",
        "change my meeting", "change the meeting", "shift the", "shift my",
    ]):
        # Extract new time: look for "to <time>" at the end
        new_time_match = re.search(
            r"\bto\s+(.+?)\s*$", instruction, re.I
        )
        new_start_iso = ""
        if new_time_match:
            new_start_iso = _resolve_date_string(new_time_match.group(1).strip())

        # Extract event keyword: everything between the verb and "to <new_time>"
        event_keyword = re.sub(
            r"^(?:reschedule|move|push|change|shift)\s+(?:my|the)?\s*",
            "", instruction, flags=re.I,
        ).strip()
        if new_time_match:
            event_keyword = instruction[: new_time_match.start()].strip()
            event_keyword = re.sub(
                r"^(?:reschedule|move|push|change|shift)\s+(?:my|the)?\s*",
                "", event_keyword, flags=re.I,
            ).strip().rstrip(" ,")

        return RescheduleEvent(
            event_keyword=event_keyword,
            new_start_time=new_start_iso,
            raw_instruction=instruction,
        )

    # ── CancelEvent ───────────────────────────────────────────────────────────
    # Patterns: "cancel tomorrow's meeting", "delete my 3pm call",
    #           "remove the team sync", "cancel standup"
    if any(kw in lowered for kw in [
        "cancel", "delete my meeting", "delete my call",
        "remove the meeting", "remove my meeting",
        "drop the meeting", "drop my meeting",
    ]) and any(kw in lowered for kw in [
        "meeting", "call", "event", "standup", "sync",
        "appointment", "session", "reminder", "interview",
    ]):
        # Extract time hint
        event_time = ""
        time_m = re.search(r"(\d{1,2}\s*(?:am|pm)|\d{1,2}:\d{2}|tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday)", lowered)
        if time_m:
            event_time = _resolve_date_string(time_m.group(1))

        # Event keyword: strip the cancel verb + time words to get the distinctive noun
        event_keyword = re.sub(
            r"^(?:cancel|delete|remove|drop)\s+(?:my|the)?\s*", "", instruction, flags=re.I,
        ).strip()
        # Strip trailing time/date phrases
        event_keyword = re.sub(
            r"\s*(?:at|on|for)\s+.+$", "", event_keyword, flags=re.I,
        ).strip().rstrip("'s ")

        return CancelEvent(
            event_keyword=event_keyword,
            event_time=event_time,
            raw_instruction=instruction,
        )

    # ── Email intents ─────────────────────────────────────────────────────────

    if any(kw in lowered for kw in ["inbox", "unread", "check email", "check mail", "summarize email"]):
        return ReadInbox(raw_instruction=instruction)

    # Direct send to a raw email address — must be checked BEFORE "reply"
    # so "send bob@example.com ..." is never misclassified as DraftReply.
    direct_email_match = re.search(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", instruction)
    if direct_email_match and any(kw in lowered for kw in ["send", "mail", "email", "write"]):
        recipient = direct_email_match.group(0)
        # Body hint: everything after the email address
        after_email = instruction[direct_email_match.end():].strip()
        return SendEmail(recipient=recipient, body_hint=after_email, raw_instruction=instruction)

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

    # Natural-language send: "say hi to X", "tell X that ...", "message X about ..."
    # Must come after the reply/draft blocks so it doesn't shadow them.
    
    # Pattern 1: "tell/message/inform <name> that/about/regarding <body>"
    tell_pattern = re.search(
        r"^(?:tell|message|ping|inform|notify)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+(?:that|about|regarding)\s+(.+)$",
        instruction, re.I | re.S,
    )
    if tell_pattern:
        recipient_raw = tell_pattern.group(1).strip()
        body_hint = tell_pattern.group(2).strip()
        return SendEmail(recipient=recipient_raw, body_hint=body_hint, raw_instruction=instruction)
    
    # Pattern 2: "say <text> to <name>"
    say_pattern = re.search(
        r"^say\s+(.+?)(?:\s+to\s+([A-Za-z]+(?:\s+[A-Za-z]+)*))\s*$",
        instruction, re.I,
    )
    if say_pattern:
        body_hint = say_pattern.group(1).strip()
        recipient_raw = say_pattern.group(2).strip()
        return SendEmail(recipient=recipient_raw, body_hint=body_hint, raw_instruction=instruction)

    # Pattern 2b: "wish <name> <greeting>" / "greet <name>"
    wish_pattern = re.search(
        r"^(?:wish|greet)\s+([A-Za-z]+(?:\s+(?!a\b|an\b|the\b)[A-Za-z]+)?)(?:\s+(.+))?$",
        instruction, re.I | re.S,
    )
    if wish_pattern:
        recipient_raw = wish_pattern.group(1).strip()
        body_hint = wish_pattern.group(2).strip() if wish_pattern.group(2) else ""
        return SendEmail(recipient=recipient_raw, body_hint=body_hint, raw_instruction=instruction)

    # Pattern 3: "send a message as <body> to <name>"
    send_message_pattern = re.search(
        r"^(?:send\s+)?(?:a\s+)?message\s+(?:as|saying|with\s+message)\s+(.+?)\s+to\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)\s*$",
        instruction,
        re.I | re.S,
    )
    if send_message_pattern:
        body_hint = send_message_pattern.group(1).strip()
        recipient_raw = send_message_pattern.group(2).strip()
        return SendEmail(recipient=recipient_raw, body_hint=body_hint, raw_instruction=instruction)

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
    "RescheduleEvent": RescheduleEvent,
    "CancelEvent": CancelEvent,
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
            if llm_result is not None and not isinstance(llm_result, UnknownIntent):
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
