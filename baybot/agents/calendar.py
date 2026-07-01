from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.nlp.command_parser import (
    CancelEvent,
    CheckConflicts,
    CommandParser,
    CreateEvent,
    ListEvents,
    RescheduleEvent,
)
from baybot.services.google import CalendarService
from baybot.stores.contacts import ContactStore

from .base import BaseAgent


# ── Natural-language date parsing (no extra dependencies) ────────────────────

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
    "mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6,
}


def _parse_natural_datetime(text: str) -> datetime | None:
    """Best-effort parser for phrases like 'tomorrow at 3pm', 'next friday 14:00'."""
    now = datetime.now().astimezone()
    lowered = text.lower()

    # Extract time component.
    time_match = re.search(r"(\d{1,2}):(\d{2})", lowered)
    ampm_match = re.search(r"(\d{1,2})\s*(am|pm)", lowered)
    oclock_match = re.search(r"(\d{1,2})\s*o\s*'?clock", lowered)
    hour, minute = now.hour, 0
    if time_match:
        hour, minute = int(time_match.group(1)), int(time_match.group(2))
    elif ampm_match:
        hour = int(ampm_match.group(1))
        if ampm_match.group(2) == "pm" and hour < 12:
            hour += 12
        if ampm_match.group(2) == "am" and hour == 12:
            hour = 0
        minute = 0
    elif oclock_match:
        hour = int(oclock_match.group(1))
        if 1 <= hour <= 7:
            hour += 12
        minute = 0

    # Extract date component.
    time_only = False
    if "today" in lowered:
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "tomorrow" in lowered:
        target = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    elif "day after tomorrow" in lowered:
        target = (now + timedelta(days=2)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    else:
        # Try weekday names.
        for name, dow in _WEEKDAYS.items():
            if name in lowered:
                days_ahead = (dow - now.weekday()) % 7
                if days_ahead == 0 and "next" in lowered:
                    days_ahead = 7
                elif days_ahead == 0:
                    days_ahead = 7  # default to next occurrence
                target = (now + timedelta(days=days_ahead)).replace(
                    hour=hour, minute=minute, second=0, microsecond=0
                )
                return target
        # Try ISO date.
        iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", lowered)
        if iso_match:
            try:
                base = datetime.fromisoformat(iso_match.group(1))
                target = base.replace(
                    hour=hour, minute=minute, second=0,
                    tzinfo=now.tzinfo,
                )
                return target
            except ValueError:
                pass
        # No date component found — assume today.
        if time_match or ampm_match or oclock_match:
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            time_only = True
        else:
            return None
    if time_only and target <= now:
        if oclock_match and not ampm_match and hour < 12:
            evening = target + timedelta(hours=12)
            target = evening if evening > now else target + timedelta(days=1)
        else:
            target = target + timedelta(days=1)
    return target


def _extract_duration(text: str) -> timedelta:
    """Parse duration like '2 hours', '30 min', default 1 hour."""
    hours_match = re.search(r"(\d+)\s*h(?:ours?)?", text, re.I)
    mins_match = re.search(r"(\d+)\s*m(?:in(?:utes?)?)?", text, re.I)
    total = timedelta()
    if hours_match:
        total += timedelta(hours=int(hours_match.group(1)))
    if mins_match:
        total += timedelta(minutes=int(mins_match.group(1)))
    return total or timedelta(hours=1)


class CalendarAgent(BaseAgent):
    name = "CALENDAR_AGENT"

    def __init__(self, calendar: CalendarService | None = None, contact_store: ContactStore | None = None) -> None:
        self.calendar = calendar
        self.contact_store = contact_store
        self._parser = CommandParser(llm=None)  # no LLM dep for calendar by default

    @property
    def capabilities(self) -> list[str]:
        return [
            "calendar", "meeting", "event", "reminder", "tomorrow",
            "schedule call", "what's on my calendar", "free time",
            "appointment", "upcoming events",
            "reschedule", "reschedule meeting", "move my meeting",
            "cancel meeting", "cancel event", "delete meeting",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        # ── Parse the instruction into a structured intent first ───────
        intent = self._parser.parse(task.instruction)
        lowered = task.instruction.lower()

        # ── Dispatch on structured intent ──────────────────────────────

        if isinstance(intent, ListEvents):
            return self._handle_list_events(intent, lowered)

        if isinstance(intent, CheckConflicts):
            return self._handle_check_conflicts(intent)

        if isinstance(intent, CreateEvent):
            return self._handle_create_event_from_intent(intent)

        if isinstance(intent, RescheduleEvent):
            return self._handle_reschedule(intent)

        if isinstance(intent, CancelEvent):
            return self._handle_cancel(intent)

        # ── Legacy keyword fallback ────────────────────────────────────
        return self._keyword_dispatch(task)

    # ── Intent handlers ────────────────────────────────────────────────────

    def _handle_list_events(self, intent: ListEvents, lowered: str) -> AgentResult:
        if not self.calendar:
            return AgentResult(content="Google Calendar service is not configured.", agent=self.name)
        try:
            days = 1 if "today" in lowered else 7
            events = self.calendar.upcoming(days=days)
        except Exception as exc:
            return AgentResult(content=f"Calendar read failed: {exc}", agent=self.name, error=str(exc))
        if not events:
            scope = "today" if days == 1 else "this week"
            return AgentResult(content=f"No upcoming calendar events {scope}.", agent=self.name)
        from baybot.formatter import fmt_calendar_events
        scope = "Today's" if days == 1 else "This Week's"
        return AgentResult(content=fmt_calendar_events(events, scope), agent=self.name)

    def _handle_check_conflicts(self, intent: CheckConflicts) -> AgentResult:
        if not self.calendar:
            return AgentResult(content="Google Calendar service is not configured.", agent=self.name)
        try:
            events = self.calendar.upcoming(days=1)
        except Exception as exc:
            return AgentResult(content=f"Calendar read failed: {exc}", agent=self.name, error=str(exc))
        if not events:
            return AgentResult(content="Your calendar is clear — no conflicts found.", agent=self.name)
        from baybot.formatter import fmt_calendar_busy
        return AgentResult(content=fmt_calendar_busy(events), agent=self.name)

    def _handle_create_event_from_intent(self, intent: CreateEvent) -> AgentResult:
        """Create an event from a structured CreateEvent intent."""
        summary = intent.title or "Baybot event"
        start_iso = intent.start_time
        end_iso = intent.end_time

        # Re-parse if start_time isn't ISO yet.
        if start_iso and not self._looks_like_iso(start_iso):
            from baybot.nlp.command_parser import _resolve_date_string
            start_iso = _resolve_date_string(start_iso)
        if end_iso and not self._looks_like_iso(end_iso):
            from baybot.nlp.command_parser import _resolve_date_string
            end_iso = _resolve_date_string(end_iso)

        # If we still don't have a start time, try the raw instruction with existing parsers.
        if not start_iso:
            parsed = self._parse_event_natural(intent.raw_instruction)
            if parsed:
                summary = parsed["summary"]
                start_iso = parsed["start_iso"]
                end_iso = parsed["end_iso"]
            else:
                parsed = self._parse_event_structured(intent.raw_instruction)
                if parsed:
                    summary = parsed["summary"]
                    start_iso = parsed["start_iso"]
                    end_iso = parsed["end_iso"]

        if not start_iso:
            return AgentResult(
                content=(
                    "I can create events. Try:\n"
                    "  schedule Team standup tomorrow at 10am\n"
                    "  create event Review from 2026-06-09T14:00:00+05:30 to 2026-06-09T15:00:00+05:30"
                ),
                agent=self.name,
            )

        # Fill end time if missing (default 1 hour).
        if not end_iso and start_iso:
            try:
                start_dt = datetime.fromisoformat(start_iso)
                end_iso = (start_dt + timedelta(hours=1)).isoformat()
            except ValueError:
                end_iso = start_iso

        # Build description including attendees.
        description = intent.description or "Created by Baybot"
        resolved_attendees: list[str] = []
        if intent.attendees:
            for attendee in intent.attendees:
                if "@" in attendee:
                    resolved_attendees.append(attendee)
                elif self.contact_store:
                    contacts = self.contact_store.resolve(attendee)
                    if contacts and contacts[0].email:
                        resolved_attendees.append(contacts[0].email)
                        self.contact_store.bump_frequency(contacts[0].id)
                    else:
                        resolved_attendees.append(attendee)  # keep as-is
                else:
                    resolved_attendees.append(attendee)
            description += f"\nAttendees: {', '.join(resolved_attendees)}"

        # Also try to extract attendees from natural language ("meeting with X")
        if not resolved_attendees:
            with_match = re.search(r"\bwith\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", intent.raw_instruction or "")
            if with_match and self.contact_store:
                name = with_match.group(1).strip()
                contacts = self.contact_store.resolve(name)
                if contacts and contacts[0].email:
                    resolved_attendees.append(contacts[0].email)
                    self.contact_store.bump_frequency(contacts[0].id)
                    description += f"\nAttendees: {', '.join(resolved_attendees)}"

        action = HighRiskAction(
            type="external_submit",
            description=f"Create calendar event: {summary}",
            scope=f"{start_iso} to {end_iso}",
            impact="The calendar will be changed and attendees may be notified.",
        )
        data_payload = {
            "pending_tool": "calendar.create_event",
            "summary": summary,
            "start_iso": start_iso,
            "end_iso": end_iso,
            "description": description,
        }
        if intent.recurrence:
            data_payload["recurrence"] = intent.recurrence
            
        return AgentResult(
            content="Calendar write requires confirmation.",
            agent=self.name,
            high_risk_action=action,
            data=data_payload,
        )

    @staticmethod
    def _looks_like_iso(text: str) -> bool:
        return bool(re.match(r"\d{4}-\d{2}-\d{2}", text))

    # ── Legacy keyword fallback ────────────────────────────────────────────

    def _keyword_dispatch(self, task: AgentTask) -> AgentResult:
        """Original keyword-based dispatch for when structured intent is ambiguous."""
        lowered = task.instruction.lower()

        # Read upcoming events.
        if any(word in lowered for word in [
            "upcoming", "today", "tomorrow", "events",
            "what's on my calendar", "what is on my calendar",
            "show calendar", "list events",
        ]):
            if not self.calendar:
                return AgentResult(content="Google Calendar service is not configured.", agent=self.name)
            try:
                days = 1 if "today" in lowered else 7
                events = self.calendar.upcoming(days=days)
            except Exception as exc:
                return AgentResult(content=f"Calendar read failed: {exc}", agent=self.name, error=str(exc))
            if not events:
                scope = "today" if days == 1 else "this week"
                return AgentResult(content=f"No upcoming calendar events {scope}.", agent=self.name)
            from baybot.formatter import fmt_calendar_events
            scope_label = "Today's" if days == 1 else "This Week's"
            return AgentResult(content=fmt_calendar_events(events, scope_label), agent=self.name)

        # Free time / availability.
        if "free" in lowered or "available" in lowered or "open slot" in lowered:
            if not self.calendar:
                return AgentResult(content="Google Calendar service is not configured.", agent=self.name)
            try:
                events = self.calendar.upcoming(days=1)
            except Exception as exc:
                return AgentResult(content=f"Calendar read failed: {exc}", agent=self.name, error=str(exc))
            if not events:
                return AgentResult(content="Your calendar is clear today — all slots are free.", agent=self.name)
            from baybot.formatter import fmt_calendar_busy
            return AgentResult(content=fmt_calendar_busy(events), agent=self.name)

        # Create event.
        if any(word in lowered for word in ["create", "add", "schedule", "book", "set"]):
            parsed = self._parse_event_natural(task.instruction)
            if not parsed:
                parsed = self._parse_event_structured(task.instruction)
            if not parsed:
                return AgentResult(
                    content=(
                        "I can create events. Try:\n"
                        "  schedule Team standup tomorrow at 10am\n"
                        "  create event Review from 2026-06-09T14:00:00+05:30 to 2026-06-09T15:00:00+05:30"
                    ),
                    agent=self.name,
                )
            action = HighRiskAction(
                type="external_submit",
                description=f"Create calendar event: {parsed['summary']}",
                scope=f"{parsed['start_iso']} to {parsed['end_iso']}",
                impact="The calendar will be changed and attendees may be notified.",
            )
            return AgentResult(
                content="Calendar write requires confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "calendar.create_event", **parsed},
            )

        return AgentResult(
            content="Calendar agent supports: upcoming events, free time queries, event creation, rescheduling, and cancellation.",
            agent=self.name,
        )

    # ── Reschedule / Cancel handlers ────────────────────────────────────

    def _handle_reschedule(self, intent: RescheduleEvent) -> AgentResult:
        """Find the target event and stage a reschedule for confirmation."""
        if not self.calendar:
            return AgentResult(content="Google Calendar service is not configured.", agent=self.name)

        keyword = intent.event_keyword.strip()
        if not keyword:
            return AgentResult(
                content="Please specify which event to reschedule, e.g. 'reschedule standup to 5pm'.",
                agent=self.name,
            )
        if not intent.new_start_time:
            return AgentResult(
                content=f"Please specify the new time, e.g. 'reschedule {keyword} to 3pm tomorrow'.",
                agent=self.name,
            )

        try:
            events = self.calendar.find_events(keyword)
        except Exception as exc:
            return AgentResult(content=f"Calendar search failed: {exc}", agent=self.name, error=str(exc))

        if not events:
            return AgentResult(
                content=f"No upcoming event found matching '{keyword}'. Check your calendar and try again.",
                agent=self.name,
            )
        if len(events) > 1:
            lines = [f"Found {len(events)} events matching '{keyword}'. Please be more specific:"]
            for e in events:
                start = e.get("start", {}).get("dateTime", "?")
                lines.append(f"  - {start}: {e.get('summary', '?')}")
            return AgentResult(content="\n".join(lines), agent=self.name)

        target = events[0]
        event_id = target["id"]
        summary = target.get("summary", "(no title)")
        old_start = target.get("start", {}).get("dateTime", "?")

        new_start_iso = intent.new_start_time
        if not self._looks_like_iso(new_start_iso):
            from baybot.nlp.command_parser import _resolve_date_string
            new_start_iso = _resolve_date_string(new_start_iso)

        # Calculate new end: preserve original duration if possible.
        new_end_iso = intent.new_end_time
        if not new_end_iso:
            old_end = target.get("end", {}).get("dateTime", "")
            try:
                orig_dur = datetime.fromisoformat(old_end) - datetime.fromisoformat(old_start)
                new_end_iso = (datetime.fromisoformat(new_start_iso) + orig_dur).isoformat()
            except Exception:
                new_end_iso = (datetime.fromisoformat(new_start_iso) + timedelta(hours=1)).isoformat()

        # Conflict check for the new time slot
        conflict_msg = ""
        try:
            upcoming = self.calendar.upcoming(days=30)
            new_start_dt = datetime.fromisoformat(new_start_iso)
            new_end_dt = datetime.fromisoformat(new_end_iso)
            conflicts = []
            for e in upcoming:
                if e["id"] == event_id:
                    continue
                e_start_str = e.get("start", {}).get("dateTime")
                e_end_str = e.get("end", {}).get("dateTime")
                if e_start_str and e_end_str:
                    try:
                        e_s = datetime.fromisoformat(e_start_str)
                        e_e = datetime.fromisoformat(e_end_str)
                        if new_start_dt < e_e and new_end_dt > e_s:
                            conflicts.append(e.get("summary", "?"))
                    except ValueError:
                        pass
            if conflicts:
                conflict_msg = f"  ⚠️ Warning: This overlaps with {', '.join(conflicts)}!\n"
        except Exception:
            pass

        action = HighRiskAction(
            type="calendar_reschedule",
            description=f"Reschedule '{summary}' from {old_start} to {new_start_iso}",
            scope=event_id,
            impact="The event will be moved; attendees may be notified by Google Calendar.",
        )
        from baybot.formatter import fmt_calendar_action
        return AgentResult(
            content=fmt_calendar_action(
                "reschedule",
                summary,
                old_time=old_start,
                new_time=new_start_iso,
                conflict_msg=conflict_msg,
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "calendar.reschedule",
                "event_id": event_id,
                "new_start_iso": new_start_iso,
                "new_end_iso": new_end_iso,
                "summary": summary,
            },
        )

    def _handle_cancel(self, intent: CancelEvent) -> AgentResult:
        """Find the target event and stage a cancellation for confirmation."""
        if not self.calendar:
            return AgentResult(content="Google Calendar service is not configured.", agent=self.name)

        keyword = intent.event_keyword.strip()
        if not keyword:
            return AgentResult(
                content="Please specify which event to cancel, e.g. 'cancel the standup meeting'.",
                agent=self.name,
            )

        try:
            events = self.calendar.find_events(keyword)
        except Exception as exc:
            return AgentResult(content=f"Calendar search failed: {exc}", agent=self.name, error=str(exc))

        if not events:
            return AgentResult(
                content=f"No upcoming event found matching '{keyword}'. Check your calendar and try again.",
                agent=self.name,
            )
        if len(events) > 1:
            lines = [f"Found {len(events)} events matching '{keyword}'. Please be more specific:"]
            for e in events:
                start = e.get("start", {}).get("dateTime", "?")
                lines.append(f"  - {start}: {e.get('summary', '?')}")
            return AgentResult(content="\n".join(lines), agent=self.name)

        target = events[0]
        event_id = target["id"]
        summary = target.get("summary", "(no title)")
        start = target.get("start", {}).get("dateTime", "?")

        action = HighRiskAction(
            type="calendar_cancel",
            description=f"Cancel calendar event: '{summary}' at {start}",
            scope=event_id,
            impact="The event will be permanently deleted from your Google Calendar.",
        )
        from baybot.formatter import fmt_calendar_action
        return AgentResult(
            content=fmt_calendar_action("cancel", summary, old_time=start),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "calendar.cancel",
                "event_id": event_id,
                "summary": summary,
            },
        )

    def create_confirmed(self, summary: str, start_iso: str, end_iso: str, description: str = "", recurrence: str = "") -> str:
        if not self.calendar:
            raise RuntimeError("Google Calendar service is not configured.")
        return self.calendar.create_event(
            summary=summary,
            start_iso=start_iso,
            end_iso=end_iso,
            description=description,
            recurrence=recurrence,
        )

    def reschedule_confirmed(self, event_id: str, new_start_iso: str, new_end_iso: str, summary: str = "") -> str:
        """Execute a confirmed reschedule via the Calendar API."""
        if not self.calendar:
            raise RuntimeError("Google Calendar service is not configured.")
        self.calendar.patch_event(event_id, start_iso=new_start_iso, end_iso=new_end_iso)
        label = summary or event_id
        return f"Rescheduled '{label}' to {new_start_iso}."

    def cancel_confirmed(self, event_id: str, summary: str = "") -> str:
        """Execute a confirmed cancellation via the Calendar API."""
        if not self.calendar:
            raise RuntimeError("Google Calendar service is not configured.")
        self.calendar.delete_event(event_id)
        label = summary or event_id
        return f"Cancelled '{label}' and removed it from your Google Calendar."

    def _parse_event_natural(self, text: str) -> dict[str, str] | None:
        """Parse 'schedule Team standup tomorrow at 3pm for 30 min'."""
        # Strip the command verb.
        cleaned = re.sub(
            r"^(create|add|schedule|book|set)\s+(?:(?:a|an|the)\s+)?(?:event|meeting|meet|call|appointment)?\s*",
            "", text, flags=re.I,
        ).strip()
        if not cleaned:
            return None
        dt = _parse_natural_datetime(cleaned)
        if dt is None:
            return None
        duration = _extract_duration(cleaned)
        # Extract the summary — everything before the time/date keywords.
        summary = re.split(
            r"\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
            r"next|at\s+\d|from\s+\d|\d{4}-\d{2}|for\s+\d)",
            cleaned, maxsplit=1, flags=re.I,
        )[0].strip().rstrip(" -,")
        if not summary:
            summary = "Baybot event"
        return {
            "summary": summary,
            "start_iso": dt.isoformat(),
            "end_iso": (dt + duration).isoformat(),
            "description": "Created by Baybot",
        }

    def _parse_event_structured(self, text: str) -> dict[str, str] | None:
        """Parse 'create event Title from ISO to ISO'."""
        match = re.search(
            r"(?:create|add|schedule|book)\s+(?:event\s+)?(.+?)\s+from\s+(\S+)\s+to\s+(\S+)",
            text, re.I,
        )
        if not match:
            return None
        summary = match.group(1).strip()
        start_iso = match.group(2).strip()
        end_iso = match.group(3).strip()
        try:
            datetime.fromisoformat(start_iso)
            datetime.fromisoformat(end_iso)
        except ValueError:
            return None
        return {
            "summary": summary,
            "start_iso": start_iso,
            "end_iso": end_iso,
            "description": "Created by Baybot",
        }
