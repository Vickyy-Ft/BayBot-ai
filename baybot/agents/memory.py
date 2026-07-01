from __future__ import annotations

import json
import re
from pathlib import Path

from baybot.config import BaybotConfig
from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.stores.contacts import ContactStore
from baybot.stores.entities import EntityStore
from baybot.stores.finance import FinanceStore
from baybot.stores.memory import SQLiteMemoryStore

from .base import BaseAgent


class MemoryAgent(BaseAgent):
    name = "MEMORY_AGENT"

    def __init__(
        self,
        memory_store: SQLiteMemoryStore,
        finance_store: FinanceStore,
        config: BaybotConfig,
        contact_store: ContactStore | None = None,
        entity_store: EntityStore | None = None,
    ) -> None:
        self.memory_store = memory_store
        self.finance_store = finance_store
        self.config = config
        self.contact_store = contact_store
        self.entity_store = entity_store
        self.mem0 = None

    @property
    def capabilities(self) -> list[str]:
        return [
            "remember", "recall", "memory", "memories", "clear all memories",
            "what did i", "forget", "forget that", "preference", "prefer",
            "spent", "spending", "expense", "finance", "budget",
            "list memories", "export memories", "import memories",
            "how much", "total spent",
            "add contact", "save contact", "list contacts", "show contacts",
            "who is", "update contact", "delete contact", "remove contact",
            "contact",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        text = task.instruction.strip()
        lowered = text.lower()

        # ── Destructive: clear all ─────────────────────────────────────
        if "clear all memories" in lowered:
            action = HighRiskAction(
                type="batch_file_op",
                description="Clear every stored Baybot memory",
                scope="All rows in the local memory database",
                impact="This cannot be undone unless you have a backup of ~/.baybot.",
            )
            return AgentResult(
                content="I can clear all memories after confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "memory.clear_all"},
            )

        # ── Forget last memory ─────────────────────────────────────────
        if "forget that" in lowered:
            item = self.memory_store.last()
            if item is None:
                return AgentResult(content="There is no stored memory to forget.", agent=self.name)
            self.memory_store.delete(item.id)
            return AgentResult(content=f"Forgot the last memory: {item.content}", agent=self.name)

        # ── Finance: expense logging ───────────────────────────────────
        expense = self._parse_expense(text)
        if expense:
            amount, description, category = expense
            tx = self.finance_store.add(
                amount=amount, category=category, description=description
            )
            self.memory_store.store(
                f"Expense: {amount:.2f} {category} - {description}",
                memory_type="episodic",
                collection="finance",
                source="finance",
                metadata={"transaction_id": tx.id},
            )
            from baybot.formatter import badge, key_value
            return AgentResult(
                content=(
                    badge("Expense logged", "success") + "\n\n"
                    + key_value([
                        ("Amount",   f"₹{amount:,.2f}"),
                        ("Category", category.title()),
                        ("Note",     description),
                    ])
                ),
                agent=self.name,
                data={"transaction_id": tx.id},
            )

        # ── Finance: spending summary ──────────────────────────────────
        if "summary" in lowered and ("spending" in lowered or "finance" in lowered):
            return self._spending_summary()

        if any(kw in lowered for kw in ["how much", "total spent", "total expense"]):
            return self._spending_summary()

        # ── Contact management ─────────────────────────────────────────
        contact_result = self._handle_contact_command(text, lowered)
        if contact_result is not None:
            return contact_result

        # ── Store memory ───────────────────────────────────────────────
        if (
            lowered.startswith("remember ")
            or lowered.startswith("remember:")
            or lowered.startswith("remember that ")
            or "please remember" in lowered
            or lowered.startswith("note that ")
            or lowered.startswith("note: ")
        ):
            if self.config.privacy.mode:
                return AgentResult(
                    content="Privacy mode is on, so I did not write that to memory.",
                    agent=self.name,
                )
            content = re.sub(r"^(remember( that| this)?|note( that)?)", "", text, flags=re.I).strip(" :.-")
            if not content:
                return AgentResult(content="Tell me what to remember.", agent=self.name)
            collection = self._collection_for(content)
            memory_type = "procedural" if "when i" in lowered or "workflow" in lowered else "semantic"
            item = self.memory_store.store(
                content,
                memory_type=memory_type,  # type: ignore[arg-type]
                collection=collection,
                source=task.context.get("source", "text"),
                entity_refs=self._extract_entities(content),
            )
            if self.mem0:
                try:
                    self.mem0.add(content)
                except Exception:
                    pass
            return AgentResult(content=f"✅  Remembered: {item.content}", agent=self.name)

        # ── List memories ──────────────────────────────────────────────
        if "list memories" in lowered or "show memories" in lowered or "show all memories" in lowered:
            coll_match = re.search(r"(?:in|from)\s+(\w+)", lowered)
            collection = coll_match.group(1) if coll_match else None
            items = self.memory_store.list_all(collection=collection, limit=20)
            if not items:
                return AgentResult(content="No memories stored yet.", agent=self.name)
            from baybot.formatter import fmt_memory_list
            return AgentResult(content=fmt_memory_list(items), agent=self.name)

        # ── Export memories ────────────────────────────────────────────
        if "export memories" in lowered or "backup memories" in lowered:
            export_path = Path.home() / ".baybot" / "memories_export.json"
            raw = self.memory_store.export_json()
            export_path.write_text(raw, encoding="utf-8")
            count = len(json.loads(raw))
            return AgentResult(
                content=f"Exported {count} memories to {export_path}",
                agent=self.name,
                data={"path": str(export_path)},
            )

        # ── Import memories ────────────────────────────────────────────
        if "import memories" in lowered:
            import_path = Path.home() / ".baybot" / "memories_export.json"
            if not import_path.exists():
                return AgentResult(
                    content=f"No export file found at {import_path}. Export first.",
                    agent=self.name,
                )
            raw = import_path.read_text(encoding="utf-8")
            count = self.memory_store.import_json(raw)
            return AgentResult(content=f"Imported {count} memories from {import_path}.", agent=self.name)

        # ── Recall / search ────────────────────────────────────────────
        results = self.memory_store.retrieve(text, k=self.config.memory.top_k)
        mem0_results: list[str] = []
        if self.mem0:
            try:
                mem0_results = self.mem0.search(text)
            except Exception:
                mem0_results = []
        if not results and not mem0_results:
            return AgentResult(content="💭  I don't have a matching memory yet.", agent=self.name)
        from baybot.formatter import header, bullet_list
        items_text = [
            f"{item.content}  ·  {item.collection}, {item.timestamp.date()}"
            for item in results
        ] + [f"{item}  ·  mem0" for item in mem0_results[:2]]
        content = header("Relevant Memories", "🧠") + "\n\n" + bullet_list(items_text, icon="💡")
        return AgentResult(content=content, agent=self.name)

    # ── Public helpers used by the orchestrator ────────────────────────

    def context_for(self, query: str) -> str:
        results = self.memory_store.retrieve(query, k=5)
        recent = [item.content for item in results if item.collection == "conversations"]
        prefs = [item.content for item in results if item.collection == "preferences"]
        projects = [item.content for item in results if item.collection == "projects"]
        people = [item.content for item in results if item.collection == "people"]
        parts = [
            "---MEMORY CONTEXT---",
            f"Recent: {recent[:3]}",
            f"People: {people[:2]}",
            f"Project: {projects[:1]}",
            f"Prefs: {prefs[:3]}",
            "---END CONTEXT---",
        ]
        return "\n".join(parts)

    def store_interaction(self, user_text: str, response: str) -> None:
        if self.config.privacy.mode:
            return
        self.memory_store.store(
            f"User: {user_text}\nBaybot: {response}",
            memory_type="episodic",
            collection="conversations",
            source="conversation",
        )

    def clear_all(self) -> int:
        return self.memory_store.clear_all()

    # ── Contact helpers (public, used by orchestrator + email agent) ──

    def resolve_contact(self, name: str) -> list:
        """Resolve a name/alias to contacts. Returns list of Contact objects."""
        if not self.contact_store:
            return []
        return self.contact_store.resolve(name)

    def _handle_contact_command(self, text: str, lowered: str) -> AgentResult | None:
        """Handle contact CRUD commands. Returns None if not a contact command."""
        if not self.contact_store:
            if any(kw in lowered for kw in ["contact", "who is"]):
                return AgentResult(content="Contact store is not configured.", agent=self.name)
            return None

        # ── "remember that X's email is Y" / "add contact X -> Y" ──────
        add_patterns = [
            # "remember that Vishnu Priya's email is 24ita60@karpagamtech.ac.in"
            re.compile(
                r"(?:remember|save|store|note)\s+(?:that\s+)?(.+?)(?:'s|'s)\s+email\s+(?:is|address is|=)\s+(\S+@\S+)",
                re.I,
            ),
            # "add contact Vishnu Priya -> 24ita60@karpagamtech.ac.in"
            re.compile(
                r"(?:add|save|create|new|set)\s+contact\s+(.+?)\s*(?:->|→|=|:)\s*(\S+@\S+)",
                re.I,
            ),
            # "add contact Vishnu Priya email 24ita60@karpagamtech.ac.in"
            re.compile(
                r"(?:add|save|create|new|set)\s+contact\s+(.+?)\s+(?:email|mail)\s+(\S+@\S+)",
                re.I,
            ),
            # "add a new contact Tharan 24eca33@karpagamtech.ac.in"  (bare space / connector word)
            re.compile(
                r"(?:add|save|create|set|new)\s+(?:a\s+)?(?:new\s+)?contact\s+(.+?)\s+(?:as\s+|is\s+|at\s+)?(\S+@\S+)",
                re.I,
            ),
        ]
        for pattern in add_patterns:
            match = pattern.search(text)
            if match:
                name = match.group(1).strip().rstrip(" ->,.:=")
                # Strip trailing connector words that leak in ("as", "is", "at", "with")
                name = re.sub(r"\s+(?:as|is|at|with|to|aka)\s*$", "", name, flags=re.I).strip()
                email = match.group(2).strip().rstrip(".,;")
                # Check for duplicates.
                existing = self.contact_store.find_by_email(email)
                if existing:
                    return AgentResult(
                        content=f"This email is already saved under '{existing.name}'.",
                        agent=self.name,
                    )
                contact = self.contact_store.add(name, email=email)
                return AgentResult(
                    content=f"Contact saved: {contact.name} → {contact.email}",
                    agent=self.name,
                    data={"contact_id": contact.id},
                )

        # ── "add contact X" (name only, no email) ─────────────────────
        add_name_only = re.match(
            r"(?:add|save|create|new|set)\s+(?:a\s+)?(?:new\s+)?contact\s+(.+)", text, re.I
        )
        if add_name_only:
            name = add_name_only.group(1).strip().rstrip(" ->,.:=")
            # Check if they also included a phone number.
            phone_match = re.search(r"(\+?\d[\d\s\-]{8,})", name)
            phone = None
            if phone_match:
                phone = phone_match.group(1).strip()
                name = name.replace(phone_match.group(0), "").strip().rstrip(" ->,.:=")
            contact = self.contact_store.add(name, phone=phone)
            msg = f"Contact saved: {contact.name}"
            if phone:
                msg += f" (phone: {phone})"
            msg += ". You can add their email later with: update contact {name}'s email to ..."
            return AgentResult(content=msg, agent=self.name, data={"contact_id": contact.id})

        # ── "update X's email to Y" / "change X's email" ──────────────
        update_match = re.search(
            r"(?:update|change|set)\s+(.+?)(?:'s|'s)\s+(email|phone)\s+(?:to|=|:)\s+(\S+)",
            text, re.I,
        )
        if update_match:
            name = update_match.group(1).strip()
            field = update_match.group(2).lower()
            value = update_match.group(3).strip().rstrip(".,;")
            contacts = self.contact_store.resolve(name)
            if not contacts:
                return AgentResult(content=f"No contact found matching '{name}'.", agent=self.name)
            if len(contacts) > 1:
                return self._disambiguate(contacts, f"update {field}")
            contact = contacts[0]
            self.contact_store.update(contact.id, **{field: value})
            return AgentResult(
                content=f"Updated {contact.name}'s {field} to {value}.",
                agent=self.name,
            )

        # ── "delete contact X" / "remove contact X" ───────────────────
        delete_match = re.match(
            r"(?:delete|remove)\s+contact\s+(.+)", text, re.I
        )
        if delete_match:
            name = delete_match.group(1).strip()
            contacts = self.contact_store.resolve(name)
            if not contacts:
                return AgentResult(content=f"No contact found matching '{name}'.", agent=self.name)
            if len(contacts) > 1:
                return self._disambiguate(contacts, "delete")
            contact = contacts[0]
            self.contact_store.delete(contact.id)
            return AgentResult(
                content=f"Deleted contact: {contact.name}.",
                agent=self.name,
            )

        # ── "list contacts" / "show contacts" ─────────────────────────
        if any(kw in lowered for kw in ["list contacts", "show contacts", "my contacts", "all contacts"]):
            contacts = self.contact_store.list_all(limit=30)
            if not contacts:
                return AgentResult(content="No contacts saved yet.", agent=self.name)
            from baybot.formatter import fmt_contacts_list
            return AgentResult(content=fmt_contacts_list(contacts), agent=self.name)

        # ── "who is X" ────────────────────────────────────────────────
        who_match = re.match(r"who\s+is\s+(.+)", text, re.I)
        if who_match:
            name = who_match.group(1).strip().rstrip("?.")
            contacts = self.contact_store.resolve(name)
            if not contacts:
                return AgentResult(content=f"👤  I don't know anyone named '{name}'.", agent=self.name)
            from baybot.formatter import key_value, header, divider
            blocks = []
            for c in contacts:
                pairs = [("Name", c.name)]
                if c.email:
                    pairs.append(("Email", c.email))
                if c.phone:
                    pairs.append(("Phone", c.phone))
                if c.organization:
                    pairs.append(("Org", c.organization))
                if c.aliases:
                    pairs.append(("Aliases", ", ".join(c.aliases)))
                pairs.append(("Used", f"{c.frequency} time{'s' if c.frequency != 1 else ''}"))
                blocks.append(key_value(pairs))
            content = header(f"Contact: {contacts[0].name}", "👤") + "\n\n" + f"\n{divider(30)}\n".join(blocks)
            return AgentResult(content=content, agent=self.name)

        # ── "export contacts" / "import contacts" ─────────────────────
        if "export contacts" in lowered:
            export_path = Path.home() / ".baybot" / "contacts_export.json"
            raw = self.contact_store.export_json()
            export_path.write_text(raw, encoding="utf-8")
            count = self.contact_store.count()
            return AgentResult(
                content=f"Exported {count} contacts to {export_path}",
                agent=self.name,
            )
        if "import contacts" in lowered:
            import_path = Path.home() / ".baybot" / "contacts_export.json"
            if not import_path.exists():
                return AgentResult(content=f"No export file at {import_path}.", agent=self.name)
            raw = import_path.read_text(encoding="utf-8")
            count = self.contact_store.import_json(raw)
            return AgentResult(content=f"Imported {count} contacts.", agent=self.name)

        # Not a contact command.
        return None

    def _disambiguate(self, contacts: list, action: str) -> AgentResult:
        """Ask the user to pick from multiple matching contacts."""
        lines = [f"Multiple contacts match. Which one do you mean? ({action})"]
        for i, c in enumerate(contacts, 1):
            desc = c.name
            if c.email:
                desc += f" ({c.email})"
            lines.append(f"  {i}. {desc}")
        return AgentResult(content="\n".join(lines), agent=self.name)

    # ── Private helpers ────────────────────────────────────────────────

    def _spending_summary(self) -> AgentResult:
        summary = self.finance_store.summary_by_category()
        total = self.finance_store.total()
        if not summary:
            return AgentResult(content="No finance entries yet.", agent=self.name)
        from baybot.formatter import fmt_spending_summary
        return AgentResult(content=fmt_spending_summary(summary, total), agent=self.name)

    def _collection_for(self, content: str) -> str:
        lowered = content.lower()
        if "prefer" in lowered or "preference" in lowered or "always" in lowered:
            return "preferences"
        if "project" in lowered or "repo" in lowered or "workspace" in lowered:
            return "projects"
        if re.search(r"[A-Z][a-z]+ [A-Z][a-z]+", content):  # Proper names
            return "people"
        if "\\" in content or "/" in content:
            return "files"
        return "conversations"

    def _extract_entities(self, text: str) -> list[str]:
        """Simple entity extraction — proper nouns and email addresses."""
        entities: list[str] = []
        # Email addresses.
        entities.extend(re.findall(r"\b[\w.+-]+@[\w.-]+\.\w+\b", text))
        # Capitalized proper nouns (2+ consecutive).
        entities.extend(re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", text))
        return list(set(entities))[:10]

    def _expense_category(self, description: str) -> str:
        lowered = description.lower()
        if any(w in lowered for w in ["food", "lunch", "dinner", "coffee", "snack", "restaurant", "breakfast"]):
            return "food"
        if any(w in lowered for w in ["bus", "train", "cab", "taxi", "fuel", "uber", "ola", "metro"]):
            return "transport"
        if any(w in lowered for w in ["bill", "electric", "wifi", "water", "rent", "internet"]):
            return "utilities"
        if any(w in lowered for w in ["course", "book", "exam", "tuition", "class", "study"]):
            return "education"
        if any(w in lowered for w in ["medicine", "doctor", "hospital", "pharmacy", "health"]):
            return "health"
        return "misc"

    def _parse_expense(self, text: str) -> tuple[float, str, str] | None:
        currency = r"(?:inr|rs\.?|rupees?|" + "\u20b9" + r"|\$|usd)"
        bought_match = re.search(
            rf"(?:bought|purchased)\s+(.+?)\s+(?:for|at)\s+(?:{currency}\s*)?([0-9]+(?:\.[0-9]+)?)\s*(?:{currency})?",
            text,
            flags=re.I,
        )
        if bought_match:
            description = bought_match.group(1).strip().rstrip(".")
            amount = float(bought_match.group(2))
            return amount, description, self._expense_category(description)

        pattern = r"(?:spent|paid)\s+(?:inr|rs\.?|\$|usd|₹)?\s*([0-9]+(?:\.[0-9]+)?)\s+(?:on|for)\s+(.+)"
        match = re.search(pattern, text, flags=re.I)
        if not match:
            return None
        amount = float(match.group(1))
        description = match.group(2).strip().rstrip(".")
        return amount, description, self._expense_category(description)
