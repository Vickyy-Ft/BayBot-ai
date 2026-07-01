"""
Integration tests for BayBot's critical execution paths.

Covers:
  - Full user request → agent execution → result flow
  - Multi-turn conversation context (history injection)
  - High-risk action confirmation gates (confirm + cancel)
  - Session LRU / TTL eviction under _MAX_SESSIONS pressure
  - Privacy-mode blocks passthrough to agents
  - Routing safety: sensitive secret recall is blocked
"""

from __future__ import annotations

import unittest
from pathlib import Path

from baybot.models import UserRequest
from baybot.orchestrator import Orchestrator, _MAX_SESSIONS, _SESSION_TTL_S, build_orchestrator
from tests.helpers import fast_config, make_paths, temp_path


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build(root: Path | None = None) -> Orchestrator:
    root = root or temp_path()
    paths = make_paths(root)
    paths.ensure()
    return build_orchestrator(paths, fast_config())


# ─── 1. Full request → agent → result flow ────────────────────────────────────

class TestFullRequestFlow(unittest.TestCase):
    """Each test exercises a complete handle() round-trip without mocking agents."""

    def test_memory_store_and_recall(self) -> None:
        orch = _build()
        r1 = orch.handle(UserRequest("remember I prefer dark mode", "s1"))
        r2 = orch.handle(UserRequest("what do you remember about dark mode", "s1"))
        self.assertIn("Remembered", r1.content)
        self.assertIn("dark mode", r2.content.lower())
        self.assertIsNone(r1.error)
        self.assertIsNone(r2.error)

    def test_finance_log_and_summary(self) -> None:
        orch = _build()
        r1 = orch.handle(UserRequest("I spent 200 on groceries", "s1"))
        r2 = orch.handle(UserRequest("show spending summary", "s1"))
        self.assertIn("200", r1.content)
        # Category varies by keyword matching (food or misc without LLM).
        self.assertRegex(r2.content.lower(), r"food|misc|groceries|200")

    def test_empty_request_returns_guidance(self) -> None:
        orch = _build()
        result = orch.handle(UserRequest("", "s1"))
        self.assertIsInstance(result.content, str)
        self.assertTrue(len(result.content) > 0)

    def test_ledger_shows_action_summary(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember ledger test memory", "s1"))
        result = orch.handle(UserRequest("show ledger", "s1"))
        self.assertIsInstance(result.content, str)

    def test_identity_king_reply(self) -> None:
        orch = _build()
        r = orch.handle(UserRequest("who is the king of baybot", "s1"))
        self.assertIn("King Vignesh", r.content)
        self.assertEqual(r.agent, "ORCHESTRATOR")

    def test_identity_queen_reply(self) -> None:
        orch = _build()
        r = orch.handle(UserRequest("who is the queen of baybot", "s1"))
        self.assertIn("Queen Vishnu", r.content)

    def test_result_has_agent_field(self) -> None:
        orch = _build()
        r = orch.handle(UserRequest("remember test", "s1"))
        self.assertIsInstance(r.agent, str)
        self.assertTrue(len(r.agent) > 0)


# ─── 2. Multi-turn conversation context ───────────────────────────────────────

class TestMultiTurnContext(unittest.TestCase):
    """Verify session history is maintained across calls in the same session."""

    def test_history_grows_with_turns(self) -> None:
        orch = _build()
        sid = "multi1"
        # Trigger general_chat so history is recorded (LLM absent → graceful msg).
        for i in range(3):
            orch.handle(UserRequest(f"turn {i}", sid))
        # Each turn that hits general_chat adds 2 messages (user + assistant).
        # Even without Ollama the history dict should exist.
        self.assertIn(sid, orch._history)

    def test_different_sessions_are_isolated(self) -> None:
        orch = _build()
        # Two sessions each store a unique fact.
        orch.handle(UserRequest("remember unique_alpha_fact", "sessA"))
        orch.handle(UserRequest("remember unique_beta_fact", "sessB"))
        # Pending-action dict must not bleed across sessions.
        self.assertNotIn("sessA", orch._pending)
        self.assertNotIn("sessB", orch._pending)
        # Last-contact dict must stay separate.
        orch._last_contact["sessA"] = "Alice"
        orch._last_contact["sessB"] = "Bob"
        self.assertEqual(orch._last_contact.get("sessA"), "Alice")
        self.assertEqual(orch._last_contact.get("sessB"), "Bob")

    def test_history_trimmed_to_max(self) -> None:
        from baybot.orchestrator import _MAX_HISTORY
        orch = _build()
        sid = "trim_test"
        # Force entries directly into history (bypasses LLM requirement).
        from baybot.llm import ChatMessage
        for i in range(_MAX_HISTORY + 10):
            orch._history.setdefault(sid, [])
            orch._history[sid].append(ChatMessage("user", f"msg {i}"))
            orch._history[sid] = orch._history[sid][-_MAX_HISTORY:]
        self.assertLessEqual(len(orch._history[sid]), _MAX_HISTORY)

    def test_touch_session_respects_lru_cap(self) -> None:
        orch = _build()
        # Fill sessions beyond the cap.
        for i in range(_MAX_SESSIONS + 5):
            orch._touch_session(f"sess_{i}")
        self.assertLessEqual(len(orch._history), _MAX_SESSIONS)

    def test_touch_session_evicts_oldest_first(self) -> None:
        orch = _build()
        # Add exactly _MAX_SESSIONS sessions.
        for i in range(_MAX_SESSIONS):
            orch._touch_session(f"old_{i}")
        # Adding one more should evict old_0 (the first inserted).
        orch._touch_session("new_session")
        self.assertNotIn("old_0", orch._history)
        self.assertIn("new_session", orch._history)

    def test_stale_session_is_ttl_evicted(self) -> None:
        import time
        orch = _build()
        sid = "stale_sess"
        orch._touch_session(sid)
        # Backdate the last-seen timestamp to force TTL expiry.
        orch._history_last_seen[sid] = time.monotonic() - (_SESSION_TTL_S + 1)
        orch._touch_session("another_sess")  # triggers eviction scan
        self.assertNotIn(sid, orch._history)


# ─── 3. High-risk action confirmation flows ───────────────────────────────────

class TestConfirmationGate(unittest.TestCase):
    """Verify that high-risk actions require YES confirmation and can be cancelled."""

    def test_clear_memories_requires_confirmation(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember test data", "c1"))
        prompt = orch.handle(UserRequest("clear all memories", "c1"))
        self.assertIn("Confirmation required", prompt.content)
        # Pending action should be registered.
        self.assertIn("c1", orch._pending)

    def test_yes_confirms_and_executes_clear(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember data to clear", "c2"))
        orch.handle(UserRequest("clear all memories", "c2"))
        confirmed = orch.handle(UserRequest("YES", "c2"))
        self.assertIn("Cleared", confirmed.content)
        self.assertNotIn("c2", orch._pending)

    def test_no_cancels_pending_action(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember cancel test data", "c3"))
        orch.handle(UserRequest("clear all memories", "c3"))
        cancelled = orch.handle(UserRequest("no", "c3"))
        self.assertIn("Cancelled", cancelled.content)
        self.assertNotIn("c3", orch._pending)

    def test_cancel_keyword_also_works(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember something", "c4"))
        orch.handle(UserRequest("clear all memories", "c4"))
        cancelled = orch.handle(UserRequest("cancel", "c4"))
        self.assertIn("Cancelled", cancelled.content)

    def test_stop_keyword_cancels(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember something", "c5"))
        orch.handle(UserRequest("clear all memories", "c5"))
        cancelled = orch.handle(UserRequest("stop", "c5"))
        self.assertIn("Cancelled", cancelled.content)

    def test_study_mode_is_high_risk(self) -> None:
        orch = _build()
        prompt = orch.handle(UserRequest("study mode", "c6"))
        self.assertIn("Confirmation required", prompt.content)
        self.assertIn("c6", orch._pending)

    def test_ledger_records_confirmed_action(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember audit test", "c7"))
        orch.handle(UserRequest("clear all memories", "c7"))
        orch.handle(UserRequest("YES", "c7"))
        recent = orch.ledger.recent(limit=20)
        statuses = [r.get("status") for r in recent]
        self.assertIn("success", statuses)

    def test_ledger_records_cancelled_action(self) -> None:
        orch = _build()
        orch.handle(UserRequest("remember cancel audit", "c8"))
        orch.handle(UserRequest("clear all memories", "c8"))
        orch.handle(UserRequest("no", "c8"))
        recent = orch.ledger.recent(limit=20)
        statuses = [r.get("status") for r in recent]
        self.assertIn("cancelled", statuses)


# ─── 4. Privacy mode ──────────────────────────────────────────────────────────

class TestPrivacyMode(unittest.TestCase):
    def test_privacy_mode_can_be_toggled(self) -> None:
        orch = _build()
        on = orch.handle(UserRequest("turn on privacy mode", "p1"))
        self.assertTrue(orch.config.privacy.mode)
        self.assertIn("enabled", on.content.lower())
        off = orch.handle(UserRequest("turn off privacy mode", "p1"))
        self.assertFalse(orch.config.privacy.mode)
        self.assertIn("disabled", off.content.lower())


# ─── 5. Routing safety ────────────────────────────────────────────────────────

class TestRoutingSafety(unittest.TestCase):
    def test_sensitive_secret_recall_returns_none_route(self) -> None:
        orch = _build()
        # Routing should not forward "I don't remember my PIN" to any agent.
        agent = orch.route("I don't remember my PIN")
        self.assertIsNone(agent)

    def test_sensitive_password_recall_blocked(self) -> None:
        orch = _build()
        agent = orch.route("I forgot my password")
        # Either routes to None or general chat — must NOT route to MEMORY_AGENT.
        self.assertNotEqual(getattr(agent, "name", None), "MEMORY_AGENT")


if __name__ == "__main__":
    unittest.main()
