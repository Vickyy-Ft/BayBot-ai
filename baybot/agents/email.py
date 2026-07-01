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
from baybot.services.research import WebResearchService
from baybot.stores.contacts import ContactStore

from .base import BaseAgent


# ── LLM output sanitation ──────────────────────────────────────────────────────

def _clean_llm_email_body(raw: str) -> str:  # noqa: C901
    """Strip common LLM leakage patterns from a generated email body.

    Processing order (each step feeds into the next):
    1. Leading preamble up to the first colon
       e.g. "Here's a concise email body:" / "Sure, here's a draft:"
    2. Trailing meta-commentary paragraph that talks *about* the email
       e.g. "This response is friendly..." / "This email is professional..."
       (must run before quote-unwrap so the double-newline boundary is intact)
    3. First unwrap of full-body quotation marks (straight or curly).
    4. Trailing placeholder signatures: "[Your Name]", "[Name]", "[Sender Name]"
       optionally preceded by a closing salutation ("Best regards," etc.).
       An optional trailing quote character after the placeholder is consumed.
    5. Second quote-unwrap pass in case step 4 exposed a fresh outer layer.

    Conservative by design: only removes text at the very start or end.
    """
    import re as _re

    text = raw.strip()
    if not text:
        return text

    # ── 1. Strip leading preamble (up to and including the first colon) ───────
    preamble_re = _re.compile(
        r"^\s*(?:sure[,!]?\s+)?(?:here(?:'?s| is)|below is|following is)"
        r"[^:\n]{0,120}:\s*",
        _re.I,
    )
    text = preamble_re.sub("", text).strip()

    # ── 2. Strip trailing meta-commentary paragraph ───────────────────────────
    # Must come before quote-unwrap so the double-newline separator is intact.
    meta_para_re = _re.compile(
        r"\n{2,}[ \t]*(?:this\s+(?:response|email|message|draft|note|letter)"
        r"|note(?:\s*that)?:|p\.?s\.?:)[^\n].*$",
        _re.I | _re.S,
    )
    text = meta_para_re.sub("", text).strip()

    # ── Inner helper: unwrap one layer of full-body quotation marks ───────────
    _QUOTE_PAIRS = [
        ('"', '"'),
        ('\u201c', '\u201d'),
        ("'", "'"),
        ('\u2018', '\u2019'),
    ]

    def _unwrap(t: str) -> str:
        for open_q, close_q in _QUOTE_PAIRS:
            if t.startswith(open_q) and t.endswith(close_q) and len(t) > 2:
                inner = t[len(open_q): -len(close_q)].strip()
                if inner:
                    return inner
        return t

    # ── 3. First quote-unwrap pass ────────────────────────────────────────────
    text = _unwrap(text)

    # ── 4. Strip trailing placeholder signature lines ─────────────────────────
    # The optional trailing [\"'] handles the edge case where [Your Name] is
    # followed by the LLM's closing quotation mark before we had a chance to
    # unwrap the whole-body quote.
    _CLOSE_Q = '"\'\u201d\u2019'
    placeholder_re = _re.compile(
        r"(?:\n[ \t]*(?:best regards|sincerely|warm regards|kind regards"
        r"|regards|yours truly|cheers|thanks|thank you),?[ \t]*)?\n"
        r"[ \t]*\[(?:your\s+(?:full\s+)?name|name|sender\s+name|your\s+name\s+here)[^\]]*\]"
        rf"[ \t]*[{_re.escape(_CLOSE_Q)}]?[ \t]*$",
        _re.I,
    )
    text = placeholder_re.sub("", text).strip()

    # ── 5. Second quote-unwrap pass ───────────────────────────────────────────
    text = _unwrap(text)

    return text


# ── Natural-language helpers ────────────────────────────────────────────────

def _extract_natural_topic(text: str, recipient: str = "") -> tuple[str, str]:
    """Extract subject and body from natural phrasing like 'about tamilnadu'.

    Returns (subject, topic_keyword).  The topic_keyword is kept minimal (not
    wrapped in a sentence) so downstream research can use it directly.
    Falls back to ('(no subject)', '') when nothing can be inferred.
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
        # Return topic as-is (not wrapped in a sentence) for research
        return (topic.title(), topic)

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
        # Return topic as-is for research
        return (topic.title(), topic)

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
        web: "WebResearchService | None" = None,
    ) -> None:
        self.gmail = gmail
        self.llm = llm
        self.contact_store = contact_store
        self.web = web
        self._parser = CommandParser(llm=llm)
        # Per-instance error state — never share across instances
        self._last_resolve_error: AgentResult | None = None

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
        from baybot.formatter import fmt_email_inbox
        return AgentResult(content=fmt_email_inbox(messages), agent=self.name)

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
        from baybot.formatter import fmt_email_search
        return AgentResult(content=fmt_email_search(results, query), agent=self.name)

    def _handle_draft_reply(self, intent: DraftReply) -> AgentResult:
        # If the "recipient" looks like a raw email address and there's body text,
        # treat this as a direct send rather than a reply-to-thread.
        recipient = intent.recipient or ""
        body_hint = intent.body_hint or ""
        if "@" in recipient and body_hint:
            subject, body = _extract_natural_topic(
                intent.raw_instruction, recipient
            )
            if not body:
                body = body_hint
            return self._handle_send_flow(recipient, subject, body)

        # Build a human-readable preview.
        thread_desc = f" (thread: {intent.thread_hint})" if intent.thread_hint else ""
        recipient_desc = f"To: {recipient}\n" if recipient else ""
        subject_desc = f"Subject: {intent.subject}\n" if intent.subject else ""
        body_desc = body_hint or "(no body specified)"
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
            scope=recipient or intent.thread_hint,
            impact="The recipient will receive the reply immediately.",
        )
        return AgentResult(
            content=preview,
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "email.draft_reply",
                "to": recipient,
                "recipient": recipient,
                "subject": intent.subject,
                "body": body_hint,
                "body_hint": body_hint,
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
            try:
                raw = self.llm.chat(
                    [
                        ChatMessage(
                            "user",
                            (
                                f"Write ONLY the plain-text body of a short, professional email "
                                f"for the following purpose: {body}\n\n"
                                "Rules:\n"
                                "- Output the body text directly. Do NOT include any preamble, "
                                "introduction, or explanation before the body.\n"
                                "- Do NOT wrap the body in quotation marks.\n"
                                "- Do NOT include a placeholder signature like "
                                "'[Your Name]' or '[Name]'. End the email naturally "
                                "without a sign-off, or use a generic closing without "
                                "a placeholder.\n"
                                "- Do NOT add any commentary or description after the body."
                            ),
                        )
                    ]
                )
                body = _clean_llm_email_body(raw)
            except Exception:
                body = _clean_llm_email_body(body)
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

        # If we have a recipient but no subject, try natural language extraction.
        # IMPORTANT: Even if body_hint exists, it might be raw like "about X" from parser
        # which should be cleaned via _extract_natural_topic.
        if to and not subject:
            extracted_subject, extracted_body = _extract_natural_topic(intent.raw_instruction, resolved_name or to)
            if not subject:
                subject = extracted_subject
            # Use extracted body only if we don't already have a body, or if the body looks like raw parser output
            if not body or (len(body.split()) <=3 and "about" in body.lower()):
                body = extracted_body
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
        from baybot.formatter import fmt_email_preview
        return AgentResult(
            content=fmt_email_preview(to, subject, body, attachment=attachment),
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
            from baybot.formatter import fmt_email_search
            return AgentResult(content=fmt_email_search(results, query), agent=self.name)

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
                try:
                    raw = self.llm.chat(
                        [
                            ChatMessage(
                                "user",
                                (
                                    f"Write ONLY the plain-text body of a short, professional "
                                    f"email for the following purpose: {body}\n\n"
                                    "Rules:\n"
                                    "- Output the body text directly. Do NOT include any preamble, "
                                    "introduction, or explanation before the body.\n"
                                    "- Do NOT wrap the body in quotation marks.\n"
                                    "- Do NOT include a placeholder signature like "
                                    "'[Your Name]' or '[Name]'.\n"
                                    "- Do NOT add any commentary or description after the body."
                                ),
                            )
                        ]
                    )
                    body = _clean_llm_email_body(raw)
                except Exception:
                    body = _clean_llm_email_body(body)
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
        # If the body is a short topic hint (< 8 words), generate real content.
        if self.llm and self.llm.is_available() and body and len(body.split()) < 8:
            topic = body.strip()
            research_context = ""
            research_error = None

            # Try web research first so the body contains real facts.
            if self.web:
                try:
                    results = self.web.search(topic)
                    if results:
                        research_context = "\n".join(
                            f"- {r.title}: {r.snippet}" for r in results[:4] if r.snippet
                        )
                    elif not results:
                        # Search succeeded but returned zero results — try Wikipedia
                        try:
                            wiki = self.web.wikipedia_summary(topic, sentences=4)
                            if wiki and not wiki.startswith("No Wikipedia article"):
                                research_context = f"[Wikipedia summary]\n{wiki}"
                            else:
                                research_error = "No search results or Wikipedia article found"
                        except Exception:
                            research_error = "No search results found"
                except Exception as exc:
                    # Web search failed — try Wikipedia as fallback
                    research_error = f"Search failed: {type(exc).__name__}"
                    try:
                        wiki = self.web.wikipedia_summary(topic, sentences=4)
                        if wiki and not wiki.startswith("No Wikipedia article"):
                            research_context = f"[Wikipedia summary]\n{wiki}"
                            research_error = None  # Successfully recovered via Wikipedia
                    except Exception:
                        pass  # research_error already set

            # Build a grounded compose prompt.
            if research_context:
                compose_prompt = (
                    f"Write a short, informative email body about: {topic}\n\n"
                    f"Use these research facts as your source — do NOT make things up:\n"
                    f"{research_context}\n\n"
                    "Rules:\n"
                    "- Output the body text directly, no preamble or explanation.\n"
                    "- Do NOT wrap in quotes.\n"
                    "- Do NOT add a placeholder signature.\n"
                    "- Keep it to 3-4 concise paragraphs.\n"
                    "- IMPORTANT: Use ONLY the facts provided above. Do not invent information."
                )
            else:
                # No research available — be explicit that the LLM should inform the user
                compose_prompt = (
                    f"The user wants to send an email about: {topic}\n\n"
                    f"However, web research is unavailable right now"
                    f"{f' ({research_error})' if research_error else ''}.\n\n"
                    "Write a brief, professional email body that:\n"
                    "1. Acknowledges you want to discuss the topic\n"
                    "2. Provides general information you're confident about (if any)\n"
                    "3. Offers to provide detailed information in a follow-up\n\n"
                    "Rules:\n"
                    "- Output the body text directly, no preamble or explanation.\n"
                    "- Do NOT wrap in quotes.\n"
                    "- Do NOT add a placeholder signature.\n"
                    "- Keep it to 2-3 concise paragraphs.\n"
                    "- Do NOT ask the sender for more details — you are the sender!"
                )
            try:
                raw = self.llm.chat([ChatMessage("user", compose_prompt)])
                body = _clean_llm_email_body(raw)
            except Exception:
                body = _clean_llm_email_body(body)

        action = HighRiskAction(
            type="send_email",
            description="Send an external email",
            scope=to,
            impact="The recipient will receive the message immediately.",
        )
        from baybot.formatter import fmt_email_preview
        display_to = f"{resolved_name} <{to}>" if resolved_name else to
        return AgentResult(
            content=fmt_email_preview(display_to, subject, body),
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

