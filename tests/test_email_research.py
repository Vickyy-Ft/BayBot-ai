"""Test email agent's research integration for topical emails."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from baybot.agents.email import EmailAgent
from baybot.llm import ChatMessage
from baybot.models import AgentTask
from baybot.services.research import SearchResult


def _make_task(instruction: str) -> AgentTask:
    """Helper to create test tasks."""
    return AgentTask(instruction=instruction, context={}, session_id="test-session")


class TestEmailResearch(unittest.TestCase):
    """Verify email agent performs web research when composing topical emails."""

    def test_research_with_direct_email_includes_facts(self) -> None:
        """When web research succeeds with a direct email address, body should use facts."""
        mock_gmail = MagicMock()
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.return_value = (
            "Tamil Nadu is a state in southern India known for its rich culture and history. "
            "The capital is Chennai, a major hub for technology and industry."
        )
        mock_contact = MagicMock()
        mock_web = MagicMock()
        mock_web.search.return_value = [
            SearchResult(
                title="Tamil Nadu - Wikipedia",
                url="https://en.wikipedia.org/wiki/Tamil_Nadu",
                snippet="Tamil Nadu is a state in southern India. Chennai is the capital.",
            ),
            SearchResult(
                title="Tamil Nadu Tourism",
                url="https://www.tamilnadutourism.org",
                snippet="Known for temples, culture, and natural beauty.",
            ),
        ]

        agent = EmailAgent(
            gmail=mock_gmail,
            llm=mock_llm,
            contact_store=mock_contact,
            web=mock_web,
        )

        # Use natural language format that real users use
        task = _make_task("send an email to test@example.com about tamilnadu")
        result = agent.execute(task)

        # Should trigger web research for the topic (now just "tamilnadu" after fix)
        mock_web.search.assert_called_once_with("tamilnadu")
        
        # LLM prompt should include research context
        llm_call_args = mock_llm.chat.call_args[0][0][0]
        self.assertIsInstance(llm_call_args, ChatMessage)
        self.assertIn("Tamil Nadu - Wikipedia", llm_call_args.content)
        self.assertIn("Tamil Nadu Tourism", llm_call_args.content)
        self.assertIn("do NOT make things up", llm_call_args.content)

        # Result should show confirmation
        self.assertIn("Ready to send", result.content)
        self.assertIn("test@example.com", result.content)

    def test_research_fails_uses_fallback_prompt(self) -> None:
        """When web research fails, should use fallback prompt without asking user for info."""
        mock_gmail = MagicMock()
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.return_value = (
            "I wanted to reach out regarding Tamil Nadu. "
            "I'll follow up with detailed information shortly."
        )
        mock_contact = MagicMock()
        mock_web = MagicMock()
        mock_web.search.side_effect = RuntimeError("Network error")
        mock_web.wikipedia_summary.side_effect = RuntimeError("Wikipedia unavailable")

        agent = EmailAgent(
            gmail=mock_gmail,
            llm=mock_llm,
            contact_store=mock_contact,
            web=mock_web,
        )

        task = _make_task("send an email to test@example.com about tamilnadu")
        result = agent.execute(task)

        # Should attempt web research
        mock_web.search.assert_called_once_with("tamilnadu")
        # Should fall back to Wikipedia
        mock_web.wikipedia_summary.assert_called_once_with("tamilnadu", sentences=4)

        # LLM prompt should acknowledge research failure but NOT ask sender for details
        llm_call_args = mock_llm.chat.call_args[0][0][0]
        self.assertIn("research is unavailable", llm_call_args.content)
        self.assertIn("Do NOT ask the sender for more details", llm_call_args.content)

        # Result should show confirmation
        self.assertIn("Ready to send", result.content)

    def test_wikipedia_fallback_when_search_empty(self) -> None:
        """When web search returns no results, should try Wikipedia."""
        mock_gmail = MagicMock()
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat.return_value = "Tamil Nadu is located in southern India."
        mock_contact = MagicMock()
        mock_web = MagicMock()
        mock_web.search.return_value = []  # Empty results
        mock_web.wikipedia_summary.return_value = (
            "**Tamil Nadu** — A state in southern India known for its temples. "
            "https://en.wikipedia.org/wiki/Tamil_Nadu"
        )

        agent = EmailAgent(
            gmail=mock_gmail,
            llm=mock_llm,
            contact_store=mock_contact,
            web=mock_web,
        )

        task = _make_task("send an email to test@example.com about tamilnadu")
        result = agent.execute(task)

        # Should try both search and Wikipedia
        mock_web.search.assert_called_once()
        mock_web.wikipedia_summary.assert_called_once_with("tamilnadu", sentences=4)

        # LLM should receive Wikipedia content
        llm_call_args = mock_llm.chat.call_args[0][0][0]
        self.assertIn("Tamil Nadu", llm_call_args.content)
        self.assertIn("Wikipedia summary", llm_call_args.content)


if __name__ == "__main__":
    unittest.main()
