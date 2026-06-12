"""Tests for the Contact Memory & Entity Resolution system."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from baybot.stores.contacts import ContactStore
from baybot.stores.entities import EntityStore


class TestContactStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.store = ContactStore(Path(self.tmpdir) / "contacts.sqlite")

    # ── CRUD ───────────────────────────────────────────────────────────

    def test_add_and_retrieve_by_name(self) -> None:
        self.store.add("Vishnu Priya", email="24ita60@karpagamtech.ac.in")
        results = self.store.find_by_name("Vishnu Priya")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Vishnu Priya")
        self.assertEqual(results[0].email, "24ita60@karpagamtech.ac.in")

    def test_find_by_email(self) -> None:
        self.store.add("Hari", email="hari@college.edu")
        contact = self.store.find_by_email("hari@college.edu")
        self.assertIsNotNone(contact)
        self.assertEqual(contact.name, "Hari")

    def test_find_by_email_case_insensitive(self) -> None:
        self.store.add("Hari", email="Hari@College.EDU")
        contact = self.store.find_by_email("hari@college.edu")
        self.assertIsNotNone(contact)

    def test_resolve_by_alias(self) -> None:
        self.store.add("Vishnu Priya", email="vp@example.com", aliases=["VP"])
        results = self.store.resolve("VP")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Vishnu Priya")

    def test_resolve_auto_generated_aliases(self) -> None:
        """Name parts should be auto-added as aliases."""
        self.store.add("Vishnu Priya", email="vp@example.com")
        results = self.store.resolve("Vishnu")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Vishnu Priya")

    def test_resolve_by_email(self) -> None:
        self.store.add("Hari", email="hari@x.com")
        results = self.store.resolve("hari@x.com")
        self.assertEqual(len(results), 1)

    def test_update_contact(self) -> None:
        contact = self.store.add("Mom", email="mom@old.com")
        self.store.update(contact.id, email="mom@new.com")
        updated = self.store.get(contact.id)
        self.assertEqual(updated.email, "mom@new.com")

    def test_delete_contact(self) -> None:
        contact = self.store.add("Temp", email="t@x.com")
        self.assertTrue(self.store.delete(contact.id))
        self.assertIsNone(self.store.get(contact.id))

    # ── Disambiguation ────────────────────────────────────────────────

    def test_multiple_matches_disambiguation(self) -> None:
        self.store.add("Vishnu Priya", email="priya@x.com")
        self.store.add("Vishnu Kumar", email="kumar@x.com")
        results = self.store.resolve("Vishnu")
        self.assertEqual(len(results), 2)

    # ── Frequency & Ranking ───────────────────────────────────────────

    def test_frequency_bumping(self) -> None:
        c1 = self.store.add("Alpha", email="a@x.com")
        c2 = self.store.add("Beta", email="b@x.com")
        for _ in range(5):
            self.store.bump_frequency(c2.id)
        all_contacts = self.store.list_all()
        self.assertEqual(all_contacts[0].name, "Beta")  # Higher frequency first

    def test_suggest_by_prefix(self) -> None:
        self.store.add("Vishnu Priya", email="vp@x.com")
        self.store.add("Vimal", email="vim@x.com")
        self.store.add("Hari", email="h@x.com")
        results = self.store.suggest("Vi")
        self.assertEqual(len(results), 2)
        names = {c.name for c in results}
        self.assertIn("Vishnu Priya", names)
        self.assertIn("Vimal", names)

    # ── Export / Import ───────────────────────────────────────────────

    def test_export_import_roundtrip(self) -> None:
        self.store.add("A", email="a@x.com")
        self.store.add("B", email="b@x.com")
        exported = self.store.export_json()
        store2 = ContactStore(Path(self.tmpdir) / "contacts2.sqlite")
        imported = store2.import_json(exported)
        self.assertEqual(imported, 2)
        self.assertEqual(store2.count(), 2)

    # ── Count ─────────────────────────────────────────────────────────

    def test_count(self) -> None:
        self.assertEqual(self.store.count(), 0)
        self.store.add("A", email="a@x.com")
        self.assertEqual(self.store.count(), 1)


class TestEntityStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.store = EntityStore(Path(self.tmpdir) / "entities.sqlite")

    def test_add_and_resolve(self) -> None:
        self.store.add("project", "BayBot", properties={"github": "https://github.com/..."})
        entity = self.store.resolve("BayBot")
        self.assertIsNotNone(entity)
        self.assertEqual(entity.category, "project")

    def test_resolve_by_alias(self) -> None:
        self.store.add("file", "AWS Certificate", aliases=["aws cert"])
        entity = self.store.resolve("aws cert")
        self.assertIsNotNone(entity)
        self.assertEqual(entity.name, "AWS Certificate")

    def test_search_by_property(self) -> None:
        self.store.add("file", "Resume", properties={"path": "C:/docs/resume.pdf"})
        results = self.store.search("resume")
        self.assertEqual(len(results), 1)

    def test_list_by_category(self) -> None:
        self.store.add("project", "BayBot")
        self.store.add("file", "Notes")
        self.store.add("project", "WebApp")
        projects = self.store.list_by_category("project")
        self.assertEqual(len(projects), 2)

    def test_frequency_bumping(self) -> None:
        entity = self.store.add("app", "VS Code")
        self.store.bump_frequency(entity.id)
        updated = self.store.resolve("VS Code")
        self.assertEqual(updated.frequency, 1)

    def test_delete(self) -> None:
        entity = self.store.add("file", "temp")
        self.assertTrue(self.store.delete(entity.id))
        self.assertIsNone(self.store.resolve("temp"))


class TestContactResolutionInEmailAgent(unittest.TestCase):
    """Test that EmailAgent resolves names to emails via ContactStore."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.contact_store = ContactStore(Path(self.tmpdir) / "contacts.sqlite")
        self.contact_store.add("Vishnu Priya", email="24ita60@karpagamtech.ac.in")
        self.contact_store.add("Hari Kumar", email="hari@college.edu")

    def test_resolve_known_contact(self) -> None:
        from baybot.agents.email import EmailAgent
        agent = EmailAgent(gmail=None, llm=None, contact_store=self.contact_store)
        result = agent._resolve_recipient("Vishnu Priya")
        self.assertIsNotNone(result)
        email, name = result
        self.assertEqual(email, "24ita60@karpagamtech.ac.in")
        self.assertEqual(name, "Vishnu Priya")

    def test_resolve_by_alias(self) -> None:
        from baybot.agents.email import EmailAgent
        agent = EmailAgent(gmail=None, llm=None, contact_store=self.contact_store)
        result = agent._resolve_recipient("Vishnu")
        self.assertIsNotNone(result)
        email, name = result
        self.assertEqual(email, "24ita60@karpagamtech.ac.in")

    def test_resolve_unknown_contact(self) -> None:
        from baybot.agents.email import EmailAgent
        from baybot.models import AgentTask
        agent = EmailAgent(gmail=None, llm=None, contact_store=self.contact_store)
        result = agent._resolve_recipient("Unknown Person")
        self.assertIsNone(result)
        self.assertIsNotNone(agent._last_resolve_error)
        self.assertIn("don't know", agent._last_resolve_error.content)

    def test_resolve_no_email_on_contact(self) -> None:
        from baybot.agents.email import EmailAgent
        self.contact_store.add("NoEmail Person")
        agent = EmailAgent(gmail=None, llm=None, contact_store=self.contact_store)
        result = agent._resolve_recipient("NoEmail Person")
        self.assertIsNone(result)
        self.assertIn("don't have an email", agent._last_resolve_error.content)

    def test_disambiguation_multiple_contacts(self) -> None:
        from baybot.agents.email import EmailAgent
        self.contact_store.add("Vishnu Kumar", email="vk@x.com")
        # Now "Vishnu" matches both Vishnu Priya and Vishnu Kumar
        agent = EmailAgent(gmail=None, llm=None, contact_store=self.contact_store)
        result = agent._resolve_recipient("Vishnu")
        self.assertIsNone(result)
        self.assertIn("Which", agent._last_resolve_error.content)

    def test_send_email_with_contact_name(self) -> None:
        """Test the full send flow using a contact name instead of email."""
        from baybot.agents.email import EmailAgent
        from baybot.models import AgentTask
        agent = EmailAgent(gmail=None, llm=None, contact_store=self.contact_store)
        task = AgentTask(
            instruction="send mail about Tamil Nadu to Vishnu Priya",
            context={},
            session_id="test",
        )
        result = agent.execute(task)
        # Should produce a confirmation prompt with the resolved email.
        self.assertIn("24ita60@karpagamtech.ac.in", result.content)
        self.assertIn("Vishnu Priya", result.content)


class TestContactCRUDViaMemoryAgent(unittest.TestCase):
    """Test contact CRUD commands through the MemoryAgent."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        from baybot.config import BaybotConfig
        from baybot.stores.memory import SQLiteMemoryStore
        from baybot.stores.finance import FinanceStore
        self.contact_store = ContactStore(Path(self.tmpdir) / "contacts.sqlite")
        self.memory_store = SQLiteMemoryStore(Path(self.tmpdir) / "memory.sqlite")
        self.finance_store = FinanceStore(Path(self.tmpdir) / "finance.db")
        self.config = BaybotConfig()

    def _make_agent(self):
        from baybot.agents.memory import MemoryAgent
        return MemoryAgent(
            self.memory_store, self.finance_store, self.config,
            contact_store=self.contact_store,
        )

    def _task(self, text: str):
        from baybot.models import AgentTask
        return AgentTask(instruction=text, context={}, session_id="test")

    def test_add_contact_arrow_syntax(self) -> None:
        agent = self._make_agent()
        result = agent.execute(self._task("add contact Hari Kumar -> hari@college.edu"))
        self.assertIn("Contact saved", result.content)
        self.assertIn("Hari Kumar", result.content)
        self.assertEqual(self.contact_store.count(), 1)

    def test_add_contact_remember_syntax(self) -> None:
        agent = self._make_agent()
        result = agent.execute(self._task("remember that Mom's email is mom@family.com"))
        self.assertIn("Contact saved", result.content)
        self.assertEqual(self.contact_store.count(), 1)

    def test_duplicate_email_rejected(self) -> None:
        self.contact_store.add("Existing", email="dup@x.com")
        agent = self._make_agent()
        result = agent.execute(self._task("add contact New -> dup@x.com"))
        self.assertIn("already saved", result.content)

    def test_list_contacts(self) -> None:
        self.contact_store.add("A", email="a@x.com")
        self.contact_store.add("B", email="b@x.com")
        agent = self._make_agent()
        result = agent.execute(self._task("list contacts"))
        self.assertIn("A", result.content)
        self.assertIn("B", result.content)

    def test_who_is_known(self) -> None:
        self.contact_store.add("Hari", email="hari@x.com")
        agent = self._make_agent()
        result = agent.execute(self._task("who is Hari"))
        self.assertIn("hari@x.com", result.content)

    def test_who_is_unknown(self) -> None:
        agent = self._make_agent()
        result = agent.execute(self._task("who is Nobody"))
        self.assertIn("don't know", result.content)

    def test_delete_contact(self) -> None:
        self.contact_store.add("Temp", email="t@x.com")
        agent = self._make_agent()
        result = agent.execute(self._task("delete contact Temp"))
        self.assertIn("Deleted", result.content)
        self.assertEqual(self.contact_store.count(), 0)

    def test_update_contact_email(self) -> None:
        self.contact_store.add("Hari", email="old@x.com")
        agent = self._make_agent()
        result = agent.execute(self._task("update Hari's email to new@x.com"))
        self.assertIn("Updated", result.content)
        contact = self.contact_store.find_by_email("new@x.com")
        self.assertIsNotNone(contact)


if __name__ == "__main__":
    unittest.main()
