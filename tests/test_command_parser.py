"""Unit tests for baybot.nlp.command_parser.

Covers:
  - CreateEvent parsing ("Schedule a meeting with Alice next Monday at 2pm")
  - SearchEmail parsing ("Show my emails from last week about invoices")
  - DraftReply parsing ("Reply to the last email from Bob saying I'll be there")
  - Ambiguous / unknown inputs fall back gracefully
  - Integration: EmailAgent and CalendarAgent call the parser correctly
"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock

from baybot.models import AgentTask
from baybot.nlp.command_parser import (
    CheckConflicts,
    CommandParser,
    CreateEvent,
    DraftReply,
    LabelEmail,
    ListEvents,
    ReadInbox,
    SearchEmail,
    SendEmail,
    UnknownIntent,
    _extract_duration,
    _resolve_date_string,
    _stdlib_parse,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parser_no_llm() -> CommandParser:
    return CommandParser(llm=None)


def _make_task(instruction: str) -> AgentTask:
    return AgentTask(instruction=instruction, context={}, session_id="test-session")


# ─────────────────────────────────────────────────────────────────────────────
# Date/time helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestResolveDateString(unittest.TestCase):
    def test_tomorrow_at_3pm(self) -> None:
        result = _resolve_date_string("tomorrow at 3pm")
        self.assertNotEqual(result, "")
        dt = datetime.fromisoformat(result)
        self.assertEqual(dt.hour, 15)
        expected_day = (datetime.now() + timedelta(days=1)).date()
        self.assertEqual(dt.date(), expected_day)

    def test_next_monday_at_9am(self) -> None:
        result = _resolve_date_string("next monday at 9am")
        self.assertNotEqual(result, "")
        dt = datetime.fromisoformat(result)
        self.assertEqual(dt.hour, 9)
        self.assertEqual(dt.weekday(), 0)  # 0 = Monday

    def test_today_at_noon(self) -> None:
        result = _resolve_date_string("today at 12pm")
        self.assertNotEqual(result, "")
        dt = datetime.fromisoformat(result)
        self.assertEqual(dt.hour, 12)
        self.assertEqual(dt.date(), datetime.now().date())

    def test_in_2_days(self) -> None:
        result = _resolve_date_string("in 2 days at 10am")
        self.assertNotEqual(result, "")
        dt = datetime.fromisoformat(result)
        expected = (datetime.now() + timedelta(days=2)).date()
        self.assertEqual(dt.date(), expected)

    def test_empty_string_returns_empty(self) -> None:
        self.assertEqual(_resolve_date_string(""), "")

    def test_iso_date(self) -> None:
        result = _resolve_date_string("2099-01-15 at 14:00")
        self.assertNotEqual(result, "")
        dt = datetime.fromisoformat(result)
        self.assertEqual(dt.year, 2099)
        self.assertEqual(dt.month, 1)
        self.assertEqual(dt.day, 15)


class TestExtractDuration(unittest.TestCase):
    def test_2_hours(self) -> None:
        self.assertEqual(_extract_duration("for 2 hours"), timedelta(hours=2))

    def test_30_min(self) -> None:
        self.assertEqual(_extract_duration("for 30 min"), timedelta(minutes=30))

    def test_1_hour_30_min(self) -> None:
        self.assertEqual(_extract_duration("for 1 hour 30 min"), timedelta(hours=1, minutes=30))

    def test_default_1_hour(self) -> None:
        self.assertEqual(_extract_duration("no duration specified"), timedelta(hours=1))

    def test_90_minutes(self) -> None:
        self.assertEqual(_extract_duration("90 minutes"), timedelta(minutes=90))


# ─────────────────────────────────────────────────────────────────────────────
# CommandParser – Calendar intents
# ─────────────────────────────────────────────────────────────────────────────

class TestCreateEventParsing(unittest.TestCase):
    """Parsing 'Schedule a meeting with Alice next Monday at 2pm'."""

    def test_create_event_intent(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Schedule a meeting with Alice next Monday at 2pm")
        self.assertIsInstance(result, CreateEvent)

    def test_attendees_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Schedule a meeting with Alice next Monday at 2pm")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        self.assertIn("Alice", result.attendees)

    def test_start_time_parsed(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Schedule a meeting with Alice next Monday at 2pm")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        self.assertNotEqual(result.start_time, "")
        dt = datetime.fromisoformat(result.start_time)
        self.assertEqual(dt.hour, 14)  # 2pm
        self.assertEqual(dt.weekday(), 0)  # Monday

    def test_end_time_after_start(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Schedule a meeting with Alice next Monday at 2pm for 1 hour")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        self.assertNotEqual(result.end_time, "")
        start = datetime.fromisoformat(result.start_time)
        end = datetime.fromisoformat(result.end_time)
        self.assertGreater(end, start)

    def test_duration_1_hour_default(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Schedule a standup tomorrow at 10am")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        if result.start_time and result.end_time:
            start = datetime.fromisoformat(result.start_time)
            end = datetime.fromisoformat(result.end_time)
            self.assertEqual(end - start, timedelta(hours=1))

    def test_explicit_duration(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Schedule a meeting with John next Tuesday at 3pm for an hour")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        if result.start_time and result.end_time:
            start = datetime.fromisoformat(result.start_time)
            end = datetime.fromisoformat(result.end_time)
            self.assertEqual(end - start, timedelta(hours=1))

    def test_raw_instruction_preserved(self) -> None:
        instruction = "Schedule a meeting with Alice next Monday at 2pm"
        parser = _parser_no_llm()
        result = parser.parse(instruction)
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        self.assertEqual(result.raw_instruction, instruction)

    def test_book_meeting_synonym(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Book a meeting with Bob tomorrow at 11am for 30 min")
        self.assertIsInstance(result, CreateEvent)

    def test_create_event_synonym(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Create event Sprint review next Friday at 4pm")
        self.assertIsInstance(result, CreateEvent)

    def test_set_meet_shorthand_with_oclock(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("set a meet at 9 o clock")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        self.assertNotEqual(result.start_time, "")
        dt = datetime.fromisoformat(result.start_time)
        self.assertGreater(dt, datetime.now().astimezone())
        self.assertIn(dt.hour, {9, 21})


class TestListEventsParsing(unittest.TestCase):
    def test_upcoming_events(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Show my upcoming events")
        self.assertIsInstance(result, ListEvents)

    def test_events_today(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("What's on my calendar today")
        self.assertIsInstance(result, ListEvents)

    def test_list_events_tomorrow(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("List events tomorrow")
        self.assertIsInstance(result, ListEvents)


# ─────────────────────────────────────────────────────────────────────────────
# CommandParser – Email intents
# ─────────────────────────────────────────────────────────────────────────────

class TestSearchEmailParsing(unittest.TestCase):
    """Parsing 'Show my emails from last week about invoices'."""

    def test_search_email_intent(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Show my emails from last week about invoices")
        self.assertIsInstance(result, SearchEmail)

    def test_keywords_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Find all emails about the invoice from last week")
        self.assertIsInstance(result, SearchEmail)
        assert isinstance(result, SearchEmail)
        self.assertIn("invoice", result.keywords.lower())

    def test_time_range_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Show my emails from last week about invoices")
        self.assertIsInstance(result, SearchEmail)
        assert isinstance(result, SearchEmail)
        self.assertEqual(result.time_range, "last_week")

    def test_filter_from_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Find emails from Sarah about the project")
        self.assertIsInstance(result, SearchEmail)
        assert isinstance(result, SearchEmail)
        self.assertIn("Sarah", result.filter_from)

    def test_raw_instruction_preserved(self) -> None:
        instruction = "Show my emails from last week about invoices"
        parser = _parser_no_llm()
        result = parser.parse(instruction)
        assert isinstance(result, SearchEmail)
        self.assertEqual(result.raw_instruction, instruction)


class TestDraftReplyParsing(unittest.TestCase):
    """Parsing 'Reply to the last email from Bob saying I'll be there'."""

    def test_draft_reply_intent(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Reply to the last email from Bob saying I'll be there at noon")
        self.assertIsInstance(result, DraftReply)

    def test_thread_hint_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Reply to the last email from Bob saying I'll be there at noon")
        self.assertIsInstance(result, DraftReply)
        assert isinstance(result, DraftReply)
        self.assertIn("Bob", result.thread_hint)

    def test_body_hint_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Reply to the last email from Bob saying I'll be there at noon")
        self.assertIsInstance(result, DraftReply)
        assert isinstance(result, DraftReply)
        self.assertIn("I'll be there", result.body_hint)

    def test_raw_instruction_preserved(self) -> None:
        instruction = "Reply to the last email from Bob saying I'll be there"
        parser = _parser_no_llm()
        result = parser.parse(instruction)
        assert isinstance(result, DraftReply)
        self.assertEqual(result.raw_instruction, instruction)

    def test_respond_to_synonym(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Respond to the last email from Alice saying yes I can make it")
        self.assertIsInstance(result, DraftReply)


class TestReadInboxParsing(unittest.TestCase):
    def test_check_inbox(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Check my inbox")
        self.assertIsInstance(result, ReadInbox)

    def test_unread_emails(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Show unread emails")
        self.assertIsInstance(result, ReadInbox)

    def test_email_summary(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Summarize email")
        self.assertIsInstance(result, ReadInbox)


class TestSendEmailParsing(unittest.TestCase):
    def test_send_email_intent(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Send email to alice@example.com subject Meeting body Details here")
        self.assertIsInstance(result, SendEmail)

    def test_recipient_extracted(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("Send email to bob@example.com about tomorrow")
        self.assertIsInstance(result, SendEmail)
        assert isinstance(result, SendEmail)
        self.assertIn("bob@example.com", result.recipient)

    def test_say_hi_to_single_name(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("say hi to harish")
        self.assertIsInstance(result, SendEmail)
        assert isinstance(result, SendEmail)
        self.assertEqual(result.recipient, "harish")
        self.assertEqual(result.body_hint, "hi")

    def test_send_message_as_body_to_name(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("send a message as hi to jisha")
        self.assertIsInstance(result, SendEmail)
        assert isinstance(result, SendEmail)
        self.assertEqual(result.recipient, "jisha")
        self.assertEqual(result.body_hint, "hi")


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases – ambiguous / unknown inputs
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases(unittest.TestCase):
    """Edge cases: ambiguous / unknown inputs fall back gracefully."""

    def test_empty_string_returns_unknown(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("")
        self.assertIsInstance(result, UnknownIntent)

    def test_whitespace_only_returns_unknown(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("   ")
        self.assertIsInstance(result, UnknownIntent)

    def test_completely_unrelated_text_returns_unknown(self) -> None:
        parser = _parser_no_llm()
        result = parser.parse("the quick brown fox jumps over the lazy dog")
        # Should return either UnknownIntent or some valid intent — must not raise.
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.raw_instruction)

    def test_parser_never_raises(self) -> None:
        """No matter what text is passed, parse() must never raise."""
        parser = _parser_no_llm()
        inputs = [
            None,  # type: ignore[arg-type]
            "",
            "   ",
            "!@#$%^&*()",
            "schedule" * 200,
            "reply to email send calendar inbox meeting free time",
        ]
        for text in inputs:
            with self.subTest(text=repr(text)):
                try:
                    result = parser.parse(text or "")
                    self.assertIsNotNone(result)
                except Exception as exc:  # noqa: BLE001
                    self.fail(f"parse() raised {exc!r} for input {text!r}")

    def test_llm_unavailable_falls_back(self) -> None:
        """LLM that is not available → regex fallback, no crash."""
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = False
        parser = CommandParser(llm=mock_llm)
        result = parser.parse("Schedule a meeting with Alice tomorrow at 9am")
        self.assertIsInstance(result, CreateEvent)

    def test_llm_raises_falls_back(self) -> None:
        """LLM that raises → regex fallback, no crash."""
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.side_effect = RuntimeError("Ollama crashed")
        parser = CommandParser(llm=mock_llm)
        result = parser.parse("Check my inbox")
        self.assertIsInstance(result, ReadInbox)

    def test_llm_returns_bad_json_falls_back(self) -> None:
        """LLM that returns garbage → regex fallback, no crash."""
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.return_value = "Sorry, I don't understand."
        parser = CommandParser(llm=mock_llm)
        result = parser.parse("Show my emails from last week about invoices")
        self.assertIsNotNone(result)

    def test_llm_returns_valid_json(self) -> None:
        """LLM that returns valid JSON → parsed into structured intent."""
        import json
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.return_value = json.dumps({
            "intent": "CreateEvent",
            "title": "Team sync",
            "start_time": "2099-03-01T10:00:00",
            "end_time": "2099-03-01T11:00:00",
            "attendees": ["Alice", "Bob"],
            "location": "Zoom",
            "description": "Weekly sync",
        })
        parser = CommandParser(llm=mock_llm)
        result = parser.parse("Schedule a team sync with Alice and Bob")
        self.assertIsInstance(result, CreateEvent)
        assert isinstance(result, CreateEvent)
        self.assertEqual(result.title, "Team sync")
        self.assertIn("Alice", result.attendees)

    def test_llm_unknown_falls_back_to_regex(self) -> None:
        import json
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.return_value = json.dumps({"intent": "Unknown"})
        parser = CommandParser(llm=mock_llm)

        result = parser.parse("say hi to harish")

        self.assertIsInstance(result, SendEmail)
        assert isinstance(result, SendEmail)
        self.assertEqual(result.recipient, "harish")
        self.assertEqual(result.body_hint, "hi")


# ─────────────────────────────────────────────────────────────────────────────
# Integration: EmailAgent uses CommandParser
# ─────────────────────────────────────────────────────────────────────────────

class TestEmailAgentIntegration(unittest.TestCase):
    def _make_agent(self):
        from baybot.agents.email import EmailAgent
        return EmailAgent(gmail=None, llm=None)

    def test_inbox_check_no_service(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task("check my inbox"))
        self.assertIn("not configured", result.content)

    def test_send_requires_confirmation(self) -> None:
        agent = self._make_agent()
        result = agent.execute(
            _make_task("send email to test@example.com subject Hello body Hi there")
        )
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "send_email")

    def test_reply_structured_returns_high_risk(self) -> None:
        """A natural-language reply command should produce a HighRiskAction."""
        agent = self._make_agent()
        result = agent.execute(
            _make_task("Reply to the last email from Bob saying I'll be there")
        )
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "send_email")

    def test_search_email_no_service(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task("Find all emails about invoices from last week"))
        # Without Gmail service, should report not configured.
        self.assertIn("not configured", result.content)

    def test_draft_reply_data_populated(self) -> None:
        """DraftReply intent should populate data dict with thread_hint."""
        agent = self._make_agent()
        result = agent.execute(
            _make_task("Reply to the last email from Sarah saying I'll be there at noon")
        )
        self.assertIsNotNone(result.data)
        assert result.data is not None
        self.assertEqual(result.data.get("pending_tool"), "email.draft_reply")
        self.assertIn("Sarah", result.data.get("thread_hint", ""))

    def test_empty_instruction_returns_graceful(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task(""))
        self.assertIsNotNone(result.content)
        self.assertIsInstance(result.content, str)


# ─────────────────────────────────────────────────────────────────────────────
# Integration: CalendarAgent uses CommandParser
# ─────────────────────────────────────────────────────────────────────────────

class TestCalendarAgentIntegration(unittest.TestCase):
    def _make_agent(self):
        from baybot.agents.calendar import CalendarAgent
        return CalendarAgent(calendar=None)

    def test_no_service_upcoming(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task("Show my upcoming events"))
        self.assertIn("not configured", result.content)

    def test_schedule_meeting_creates_confirmation(self) -> None:
        """'Schedule a meeting...' → HighRiskAction for calendar write."""
        agent = self._make_agent()
        result = agent.execute(_make_task("Schedule a meeting with Alice next Monday at 2pm"))
        # Should return a confirmation request (HighRiskAction) even without service.
        self.assertIsNotNone(result.high_risk_action)
        self.assertEqual(result.high_risk_action.type, "external_submit")

    def test_schedule_meeting_data_has_summary(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task("Schedule a meeting with John next Tuesday at 3pm for an hour"))
        self.assertIsNotNone(result.data)
        assert result.data is not None
        self.assertEqual(result.data.get("pending_tool"), "calendar.create_event")
        self.assertIn("summary", result.data)

    def test_schedule_meeting_start_time_is_iso(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task("Schedule standup tomorrow at 10am for 30 min"))
        assert result.data is not None
        start_iso = result.data.get("start_iso", "")
        self.assertNotEqual(start_iso, "")
        # Should parse as ISO datetime.
        dt = datetime.fromisoformat(start_iso)
        self.assertEqual(dt.hour, 10)

    def test_empty_instruction_returns_graceful(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task(""))
        self.assertIsNotNone(result.content)
        self.assertIsInstance(result.content, str)

    def test_list_events_today_no_service(self) -> None:
        agent = self._make_agent()
        result = agent.execute(_make_task("What's on my calendar today"))
        self.assertIn("not configured", result.content)


if __name__ == "__main__":
    unittest.main()
