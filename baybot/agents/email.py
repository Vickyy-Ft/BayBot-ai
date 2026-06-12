from __future__ import annotations

import re

from baybot.llm import ChatMessage, OllamaClient
from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.nlp.command_parser import (
    CommandParser,
    DraftReply,
    LabelEmail,
    ReadInbox,
    SearchEmail,
    SendEmail,
)
from baybot.services.google import GmailService
from baybot.stores.contacts import ContactStore

from .base import BaseAgent


# ── Natural-language helpers ────────────────────────────────────────────────

def _extract_natural_topic(text: str, recipient: str = "") -> tuple[str, str]:
    """Extract subject and body from natural phrasing like 'about tamilnadu'.

    Returns (subject, body).  Falls back to ('(no subject)', '') when nothing
    can be inferred.
    """
    import re as _re
    cleaned = text
    # Remove the recipient so it doesn't pollute the topic.
    if recipient:
        cleaned = cleaned.replace(recipient, "")
    # Remove command verbs.
    cleaned = _re.sub(
        r"^\s*(?:send|compose|write|draft|mail|email|a mail|an email|a email)"
        r"\s*(?:to)?\s*",
        "", cleaned, flags=_re.I,
    ).strip()

    # Pattern: "about X"
    about = _re.search(r"\babout\s+(.+?)(?:\s+(?:with|attach|file)\s|$)", cleaned, _re.I | _re.S)
    if about:
        topic = about.group(1).strip().rstrip(".,;")
        return (topic.title(), f"This email is regarding: {topic}.")

    # Pattern: "saying X" / "that says X"
    saying = _re.search(r"\b(?:saying|that\s+says|with\s+message)\s+(.+)$", cleaned, _re.I | _re.S)
    if saying:
        body_text = saying.group(1).strip()
        words = body_text.split()
        subject = " ".join(words[:6]).title() if len(words) > 6 else body_text.title()
        return (subject, body_text)

    # Pattern: "regarding X"
    regarding = _re.search(r"\b(?:regarding|re|on\s+the\s+topic\s+of)\s+(.+)$", cleaned, _re.I | _re.S)
    if regarding:
        topic = regarding.group(1).strip().rstrip(".,;")
        return (topic.title(), f"This email is regarding: {topic}.")

    # If there's leftover text after removing recipient and verbs, use it.
    leftover = _re.sub(r"\s+", " ", cleaned).strip().rstrip(".,;")
    if leftover and len(leftover) > 2:
        return (leftover.title(), leftover)

    return ("(no subject)", "")


def _extract_attachment_path(text: str) -> str | None:
    """Try to extract a file path from the instruction for email attachment."""
    import re as _re
    # Windows absolute paths
    match = _re.search(r"([A-Za-z]:[\\/]\S+)", text)
    if match:
        return match.group(1).strip().rstrip(".,;")
    # "attach <filename>" or "file <filename>"
    match = _re.search(r"(?:attach|file|send\s+file)\s+([\w\-\.]+\.\w{1,6})", text, _re.I)
    if match:
        return match.group(1).strip()
    return None


class EmailAgent(BaseAgent):
    name = "EMAIL_AGENT"

    def __init__(
        self,
        gmail: GmailService | None = None,
        llm: OllamaClient | None = None,
        contact_store: ContactStore | None = None,
    ) -> None:
        self.gmail = gmail
        self.llm = llm
        self.contact_store = contact_store
        self._parser = CommandParser(llm=llm)

    @property
    def capabilities(self) -> list[str]:
        return [
            "email", "gmail", "inbox", "draft", "reply", "send",
            "compose", "mail", "unread", "write email",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        # ── Parse the instruction into a structured intent first ───────
        intent = self._parser.parse(task.instruction)

        # ── Dispatch on structured intent ──────────────────────────────

        if isinstance(intent, ReadInbox):
            return self._handle_read_inbox()

        if isinstance(intent, SearchEmail):
            return self._handle_search_email(intent)

        if isinstance(intent, DraftReply):
            return self._handle_draft_reply(intent)

        if isinstance(intent, SendEmail):
            # Only treat as "draft/compose" when no recipient email is present
            # and the original instruction contains "draft" or "compose".
            lowered = task.instruction.lower()
            if any(kw in lowered for kw in ["draft", "compose", "write email", "write mail"]):
                return self._handle_compose(intent)
            # Check for file attachment request.
            if any(kw in lowered for kw in ["attach", "send file", "send this file", "with file"]):
                return self._handle_send_with_attachment(intent)
            return self._handle_send_email(intent)

        if isinstance(intent, LabelEmail):
            return self._handle_label_email(intent)

        # ── Legacy keyword fallback (handles ambiguous / unknown intents)
        return self._keyword_dispatch(task)

    # ── Intent handlers ────────────────────────────────────────────────────

    def _handle_read_inbox(self) -> AgentResult:
        if not self.gmail:
            return AgentResult(content="Gmail service is not configured. See docs/SETUP.md for OAuth setup.", agent=self.name)
        try:
            messages = self.gmail.unread_summary()
        except Exception as exc:
            return AgentResult(content=f"Gmail inbox failed: {exc}", agent=self.name, error=str(exc))
        if not messages:
            return AgentResult(content="No unread Gmail messages found.", agent=self.name)
        lines = [f"Unread Gmail ({len(messages)} messages):"]
        for msg in messages:
            lines.append(f"- {msg['from']} | {msg['subject']} | {msg['snippet']}")
        return AgentResult(content="\n".join(lines), agent=self.name)

    def _handle_search_email(self, intent: SearchEmail) -> AgentResult:
        if not self.gmail:
            return AgentResult(content="Gmail service is not configured.", agent=self.name)
        # Build Gmail query from structured fields.
        parts: list[str] = []
        if intent.filter_from:
            parts.append(f"from:{intent.filter_from}")
        if intent.filter_subject:
            parts.append(f"subject:{intent.filter_subject}")
        if intent.keywords:
            parts.append(intent.keywords)
        if intent.time_range:
            # Map our internal time_range labels to Gmail-compatible date ranges.
            now = __import__("datetime").datetime.now()
            if intent.time_range == "last_week":
                parts.append(f"after:{(now - __import__('datetime').timedelta(days=7)).strftime('%Y/%m/%d')}")
            elif intent.time_range == "yesterday":
                parts.append(f"after:{(now - __import__('datetime').timedelta(days=1)).strftime('%Y/%m/%d')}")
        query = " ".join(parts).strip() or intent.raw_instruction
        if not query:
            return AgentResult(content="What should I search for? E.g., search email invoices", agent=self.name)
        try:
            results = self.gmail.search(query)
        except Exception as exc:
            return AgentResult(content=f"Gmail search failed: {exc}", agent=self.name, error=str(exc))
        if not results:
            return AgentResult(content=f"No emails found matching '{query}'.", agent=self.name)
        lines = [f"Search results for '{query}':"]
        for msg in results:
            lines.append(f"- {msg['from']} | {msg['subject']} | {msg['snippet']}")
        return AgentResult(content="\n".join(lines), agent=self.name)

    def _handle_draft_reply(self, intent: DraftReply) -> AgentResult:
        # Build a human-readable preview.
        thread_desc = f" (thread: {intent.thread_hint})" if intent.thread_hint else ""
        recipient_desc = f"To: {intent.recipient}\n" if intent.recipient else ""
        subject_desc = f"Subject: {intent.subject}\n" if intent.subject else ""
        body_desc = intent.body_hint or "(no body specified)"
        preview = (
            f"Ready to draft reply{thread_desc}:\n"
            f"  {recipient_desc}"
            f"  {subject_desc}"
            f"  Body hint: {body_desc}\n\n"
            "Type YES to confirm sending, or ask me to refine the draft."
        )
        action = HighRiskAction(
            type="send_email",
            description="Reply to an email",
            scope=intent.recipient or intent.thread_hint,
            impact="The recipient will receive the reply immediately.",
        )
        return AgentResult(
            content=preview,
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "email.draft_reply",
                "recipient": intent.recipient,
                "subject": intent.subject,
                "body_hint": intent.body_hint,
                "thread_hint": intent.thread_hint,
            },
        )

    def _handle_compose(self, intent: SendEmail) -> AgentResult:
        """Handle draft/compose intents (no immediate send)."""
        if not self.gmail:
            return AgentResult(content="Gmail service is not configured.", agent=self.name)
        to = intent.recipient or ""
        subject = intent.subject or ""
        body = intent.body_hint or ""
        if not (to and subject):
            # Try structured parse from raw instruction.
            parsed = self._parse_email(intent.raw_instruction)
            if parsed:
                to, subject, body = parsed
            else:
                return AgentResult(
                    content="Use: draft email to name@example.com subject Hello body Message text",
                    agent=self.name,
                )
        if self.llm and self.llm.is_available() and len(body.split()) < 8:
            body = self.llm.chat(
                [ChatMessage("user", f"Draft a concise email body for: {body}")]
            )
        try:
            draft_id = self.gmail.create_draft(to, subject, body)
        except Exception as exc:
            return AgentResult(content=f"Could not create Gmail draft: {exc}", agent=self.name, error=str(exc))
        return AgentResult(content=f"Created Gmail draft {draft_id}.", agent=self.name)

    def _handle_send_email(self, intent: SendEmail) -> AgentResult:
        to = intent.recipient or ""
        subject = intent.subject or ""
        body = intent.body_hint or ""
        resolved_name = None

        if not to:
            parsed = self._parse_email(intent.raw_instruction)
            if parsed:
                to, subject, body = parsed
            else:
                # Try natural language: "send mail about X to PersonName"
                to, resolved_name = self._extract_recipient_name(intent.raw_instruction)

        # If 'to' is not an email address, try contact resolution.
        if to and "@" not in to:
            resolved = self._resolve_recipient(to)
            if resolved is None:
                return self._last_resolve_error or AgentResult(
                    content=f"Could not resolve '{to}' to an email address.",
                    agent=self.name,
                )
            to, resolved_name = resolved

        if not to:
            return AgentResult(
                content="Who should I send this to? Give me a name or email address.",
                agent=self.name,
            )

        # If we have a recipient but no subject/body, try natural language extraction.
        if to and not subject and not body:
            subject, body = _extract_natural_topic(intent.raw_instruction, resolved_name or to)
        return self._handle_send_flow(to, subject, body, resolved_name=resolved_name)

    def _handle_send_with_attachment(self, intent: SendEmail) -> AgentResult:
        """Handle sending an email with a file attachment."""
        to = intent.recipient or ""
        subject = intent.subject or ""
        body = intent.body_hint or ""
        if not to:
            parsed = self._parse_email(intent.raw_instruction)
            if parsed:
                to, subject, body = parsed
            else:
                return AgentResult(
                    content="Use: send email to name@example.com attach C:\\path\\file.pdf subject Hello",
                    agent=self.name,
                )
        if not subject and not body:
            subject, body = _extract_natural_topic(intent.raw_instruction, to)
        attachment = _extract_attachment_path(intent.raw_instruction)
        if not attachment:
            return AgentResult(
                content="Please specify the file to attach. E.g., send file E:\\docs\\report.pdf to name@example.com",
                agent=self.name,
            )
        from pathlib import Path
        if not Path(attachment).exists():
            return AgentResult(
                content=f"File not found: {attachment}",
                agent=self.name,
                error="file_not_found",
            )
        action = HighRiskAction(
            type="send_email",
            description="Send an email with attachment",
            scope=to,
            impact=f"The recipient will receive the message with '{Path(attachment).name}' attached.",
        )
        return AgentResult(
            content=(
                f"Ready to send email with attachment:\n"
                f"  To: {to}\n"
                f"  Subject: {subject}\n"
                f"  Body: {body[:100]}{'...' if len(body) > 100 else ''}\n"
                f"  Attachment: {attachment}\n\n"
                f"Type YES to confirm."
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "email.send_with_attachment",
                "to": to,
                "subject": subject,
                "body": body,
                "attachment": attachment,
            },
        )

    def _handle_label_email(self, intent: LabelEmail) -> AgentResult:
        if not self.gmail:
            return AgentResult(content="Gmail service is not configured.", agent=self.name)
        if not intent.label:
            return AgentResult(content="Please specify a label. E.g., label emails from boss as Work", agent=self.name)
        # Build search query for the target emails.
        parts: list[str] = []
        if intent.filter_from:
            parts.append(f"from:{intent.filter_from}")
        if intent.filter_subject:
            parts.append(f"subject:{intent.filter_subject}")
        query = " ".join(parts)
        return AgentResult(
            content=f"Labeling emails matching '{query or 'all'}' as '{intent.label}'. (Label operations require Gmail service.)",
            agent=self.name,
            data={"label": intent.label, "query": query},
        )

    # ── Legacy keyword fallback ────────────────────────────────────────────

    def _keyword_dispatch(self, task: AgentTask) -> AgentResult:
        """Original keyword-based dispatch — used for ambiguous / Unknown intents."""
        lowered = task.instruction.lower()

        # Inbox / unread summary.
        if any(kw in lowered for kw in ["inbox", "unread", "summarize email", "check email", "check mail"]):
            return self._handle_read_inbox()

        # Search inbox.
        if "search" in lowered and ("email" in lowered or "mail" in lowered or "gmail" in lowered):
            if not self.gmail:
                return AgentResult(content="Gmail service is not configured.", agent=self.name)
            query = re.sub(r"^.*?search\s+(email|mail|gmail)\s*", "", task.instruction, flags=re.I).strip()
            if not query:
                return AgentResult(content="What should I search for? E.g., search email invoices", agent=self.name)
            try:
                results = self.gmail.search(query)
            except Exception as exc:
                return AgentResult(content=f"Gmail search failed: {exc}", agent=self.name, error=str(exc))
            if not results:
                return AgentResult(content=f"No emails found matching '{query}'.", agent=self.name)
            lines = [f"Search results for '{query}':"]
            for msg in results:
                lines.append(f"- {msg['from']} | {msg['subject']} | {msg['snippet']}")
            return AgentResult(content="\n".join(lines), agent=self.name)

        # Compose via natural language.
        if any(kw in lowered for kw in ["compose", "write email", "write mail", "write a mail", "write an email"]):
            parsed = self._parse_email(task.instruction)
            if parsed:
                to, subject, body = parsed
                return self._handle_send_flow(to, subject, body)
            if self.llm and self.llm.is_available():
                prompt = (
                    "The user wants to compose an email. Extract the recipient, subject, and body.\n"
                    "If anything is missing, provide a reasonable draft.\n"
                    f"User request: {task.instruction}\n\n"
                    "Respond ONLY in this format:\n"
                    "TO: email@example.com\n"
                    "SUBJECT: ...\n"
                    "BODY: ..."
                )
                reply = self.llm.chat([ChatMessage("user", prompt)])
                to_match = re.search(r"TO:\s*(\S+@\S+)", reply)
                subj_match = re.search(r"SUBJECT:\s*(.+)", reply)
                body_match = re.search(r"BODY:\s*(.+)", reply, re.S)
                if to_match and subj_match and body_match:
                    return self._handle_send_flow(
                        to_match.group(1).strip(),
                        subj_match.group(1).strip(),
                        body_match.group(1).strip(),
                    )
            return AgentResult(
                content="Use: compose email to name@example.com subject Hello body Message text",
                agent=self.name,
            )

        # Draft creation.
        if "draft" in lowered:
            parsed = self._parse_email(task.instruction)
            if not parsed:
                return AgentResult(
                    content="Use: draft email to name@example.com subject Hello body Message text",
                    agent=self.name,
                )
            if not self.gmail:
                return AgentResult(content="Gmail service is not configured.", agent=self.name)
            to, subject, body = parsed
            if self.llm and self.llm.is_available() and len(body.split()) < 8:
                body = self.llm.chat(
                    [ChatMessage("user", f"Draft a concise email body for: {body}")]
                )
            try:
                draft_id = self.gmail.create_draft(to, subject, body)
            except Exception as exc:
                return AgentResult(content=f"Could not create Gmail draft: {exc}", agent=self.name, error=str(exc))
            return AgentResult(content=f"Created Gmail draft {draft_id}.", agent=self.name)

        # Direct send.
        if "send" in lowered:
            parsed = self._parse_email(task.instruction)
            if not parsed:
                return AgentResult(
                    content="Use: send email to name@example.com subject Hello body Message text",
                    agent=self.name,
                )
            return self._handle_send_flow(*parsed)

        # Reply.
        if "reply" in lowered:
            return AgentResult(
                content="Reply support coming soon. For now, use: send email to <recipient> subject Re: ... body ...",
                agent=self.name,
            )

        return AgentResult(
            content="Email agent supports: inbox summaries, search, drafts, compose, and confirmed sending.",
            agent=self.name,
        )

    def _handle_send_flow(self, to: str, subject: str, body: str, *, resolved_name: str | None = None) -> AgentResult:
        # Generate body with LLM if it's too short.
        if self.llm and self.llm.is_available() and body and len(body.split()) < 8:
            try:
                body = self.llm.chat(
                    [ChatMessage("user", f"Draft a concise, professional email body for: {body}")]
                )
            except Exception:
                pass  # Keep original body on LLM failure.

        action = HighRiskAction(
            type="send_email",
            description="Send an external email",
            scope=to,
            impact="The recipient will receive the message immediately.",
        )
        display_to = f"{resolved_name} <{to}>" if resolved_name else to
        return AgentResult(
            content=(
                f"Ready to send email:\n"
                f"  Recipient: {display_to}\n"
                f"  Subject: {subject}\n"
                f"  Body: {body[:200]}{'...' if len(body) > 200 else ''}\n\n"
                f"Type YES to confirm."
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "email.send_email",
                "to": to,
                "subject": subject,
                "body": body,
                "resolved_name": resolved_name,
            },
        )

    def send_confirmed(self, to: str, subject: str, body: str) -> str:
        if not self.gmail:
            raise RuntimeError("Gmail service is not configured.")
        return self.gmail.send_email(to, subject, body)

    def send_with_attachment_confirmed(self, to: str, subject: str, body: str, attachment: str) -> str:
        """Send an email with a file attachment after user confirms."""
        if not self.gmail:
            raise RuntimeError("Gmail service is not configured.")
        return self.gmail.send_email_with_attachment(to, subject, body, attachment)

    def _parse_email(self, text: str) -> tuple[str, str, str] | None:
        match = re.search(
            r"to\s+(\S+@\S+)\s+subject\s+(.+?)\s+body\s+(.+)$",
            text,
            flags=re.I | re.S,
        )
        if not match:
            return None
        return match.group(1), match.group(2).strip(), match.group(3).strip()

    def _resolve_recipient(self, name: str) -> tuple[str, str] | None:
        """Resolve a human name to (email, display_name) via the ContactStore.

        Returns None and produces an AgentResult internally if resolution fails
        (the caller should check and return the AgentResult from self._last_resolve_error).
        """
        if not self.contact_store:
            # No contact store — return the name as-is hoping it's an email.
            self._last_resolve_error = AgentResult(
                content=f"I don't have a contact database to look up '{name}'. Please use an email address.",
                agent=self.name,
            )
            return None

        contacts = self.contact_store.resolve(name)
        if not contacts:
            self._last_resolve_error = AgentResult(
                content=(
                    f"I don't know this contact yet. Who is '{name}'?\n"
                    f"You can add them with: add contact {name} -> email@example.com"
                ),
                agent=self.name,
                data={"pending_contact_learn": name},
            )
            return None

        if len(contacts) > 1:
            lines = [f"Which '{name}' do you mean?"]
            for i, c in enumerate(contacts, 1):
                desc = c.name
                if c.email:
                    desc += f" ({c.email})"
                lines.append(f"  {i}. {desc}")
            self._last_resolve_error = AgentResult(content="\n".join(lines), agent=self.name)
            return None

        contact = contacts[0]
        if not contact.email:
            self._last_resolve_error = AgentResult(
                content=(
                    f"I know {contact.name}, but they don't have an email address saved.\n"
                    f"Add it with: update {contact.name}'s email to address@example.com"
                ),
                agent=self.name,
            )
            return None

        # Bump frequency on successful resolution.
        self.contact_store.bump_frequency(contact.id)
        return contact.email, contact.name

    # Temporary attribute for resolve errors (set by _resolve_recipient).
    _last_resolve_error: AgentResult | None = None

    def _extract_recipient_name(self, text: str) -> tuple[str, str | None]:
        """Extract a human name from natural language like 'send mail about X to PersonName'.

        Returns (recipient_or_empty, resolved_display_name_or_None).
        """
        # Pattern: "... to PersonName" at end of sentence
        patterns = [
            # "send mail about Tamil Nadu to Vishnu Priya"
            re.compile(r"\bto\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*$", re.M),
            # "mail Vishnu Priya about ..."
            re.compile(r"^(?:send|mail|email|tell|message)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+", re.I),
            # "send ... to <name>" (lowercase, last resort)
            re.compile(r"\bto\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)\s*$"),
        ]
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                name = match.group(1).strip()
                # Skip if it looks like a preposition or common word.
                skip = {"the", "a", "an", "my", "this", "that", "it", "me", "all", "them"}
                if name.lower() in skip:
                    continue
                # Try resolving via contact store.
                if self.contact_store:
                    resolved = self._resolve_recipient(name)
                    if resolved:
                        return resolved  # (email, display_name)
                    # If resolution failed, _last_resolve_error is set.
                    return name, None
                return name, None
        return "", None

