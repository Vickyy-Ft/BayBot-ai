"""
BayBot Rich Output Formatter
----------------------------
Converts structured data into readable markdown-style text output with:
  - Unicode box-drawing tables
  - Emoji section headers
  - Bullet lists with icons
  - Status badges and dividers

All functions return plain strings (markdown-compatible).
The output renders well in the terminal, the GUI, and any markdown viewer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


# ── Dividers & Headers ────────────────────────────────────────────────────────

def header(title: str, icon: str = "") -> str:
    """Bold section header with optional emoji."""
    prefix = f"{icon}  " if icon else ""
    return f"**{prefix}{title}**"


def divider(width: int = 44) -> str:
    return "─" * width


def section(title: str, icon: str, body: str) -> str:
    return f"{header(title, icon)}\n{body}"


# ── Table builder ─────────────────────────────────────────────────────────────

def table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    """Render a list of dicts as a Unicode box-drawing table.

    Args:
        rows:    List of row dicts.
        columns: Column names to display (in order).  Defaults to first row keys.

    Returns:
        Multi-line string with top/bottom borders and column alignment.

    Example output:
        ┌──────────────┬──────────────────────────┬──────────────────────────┐
        │ From         │ Subject                  │ Preview                  │
        ├──────────────┼──────────────────────────┼──────────────────────────┤
        │ alice@x.com  │ Meeting tomorrow         │ Hi, can we move…         │
        └──────────────┴──────────────────────────┴──────────────────────────┘
    """
    if not rows:
        return "(no data)"

    cols = columns or list(rows[0].keys())

    # Compute column widths — header or longest value.
    widths: dict[str, int] = {}
    for col in cols:
        widths[col] = max(
            len(str(col)),
            max((len(_cell(row.get(col, ""))) for row in rows), default=0),
        )
        # Cap individual columns at 36 chars to avoid very wide output.
        widths[col] = min(widths[col], 36)

    def _row_line(row: dict[str, Any]) -> str:
        cells = [_cell(row.get(col, "")).ljust(widths[col]) for col in cols]
        return "│ " + " │ ".join(cells) + " │"

    def _border(left: str, mid: str, right: str) -> str:
        segments = [("─" * (widths[col] + 2)) for col in cols]
        return left + mid.join(segments) + right

    header_line = "│ " + " │ ".join(str(c).ljust(widths[c]) for c in cols) + " │"

    lines = [
        _border("┌", "┬", "┐"),
        header_line,
        _border("├", "┼", "┤"),
        *[_row_line(r) for r in rows],
        _border("└", "┴", "┘"),
    ]
    return "\n".join(lines)


def _cell(value: Any, max_len: int = 36) -> str:
    """Stringify and truncate a cell value."""
    text = str(value) if value is not None else ""
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


# ── Bullet lists ──────────────────────────────────────────────────────────────

def bullet_list(items: list[str], icon: str = "•") -> str:
    return "\n".join(f"  {icon} {item}" for item in items)


def numbered_list(items: list[str]) -> str:
    return "\n".join(f"  {i}. {item}" for i, item in enumerate(items, 1))


def key_value(pairs: list[tuple[str, str]], indent: int = 2) -> str:
    """Aligned key: value pairs."""
    if not pairs:
        return ""
    max_key = max(len(k) for k, _ in pairs)
    pad = " " * indent
    return "\n".join(f"{pad}{k.ljust(max_key)} : {v}" for k, v in pairs)


# ── Status badges ─────────────────────────────────────────────────────────────

def badge(label: str, kind: str = "info") -> str:
    icons = {
        "success": "✅",
        "warning": "⚠️",
        "error":   "❌",
        "info":    "ℹ️",
        "pending": "⏳",
        "locked":  "🔒",
        "star":    "⭐",
        "fire":    "🔥",
    }
    icon = icons.get(kind, "•")
    return f"{icon} {label}"


# ── Domain-specific formatters ────────────────────────────────────────────────

def fmt_email_inbox(messages: list[dict[str, Any]], title: str = "Inbox") -> str:
    """Format a list of Gmail message dicts into a clean inbox table."""
    if not messages:
        return badge("No unread messages.", "success")

    rows = []
    for msg in messages:
        sender = msg.get("from", "")
        # Shorten "Name <email@x.com>" → just "Name" or the address.
        name_part = sender.split("<")[0].strip().strip('"') or sender
        rows.append({
            "From":    name_part[:28],
            "Subject": msg.get("subject", "(no subject)")[:34],
            "Preview": msg.get("snippet", "")[:34],
        })

    count_label = f"{len(messages)} unread message{'s' if len(messages) != 1 else ''}"
    return (
        f"📬  **{title}** — {count_label}\n\n"
        + table(rows, ["From", "Subject", "Preview"])
    )


def fmt_email_search(messages: list[dict[str, Any]], query: str) -> str:
    """Format email search results."""
    if not messages:
        return badge(f"No emails found for '{query}'.", "info")

    rows = []
    for msg in messages:
        sender = msg.get("from", "").split("<")[0].strip().strip('"') or msg.get("from", "")
        rows.append({
            "From":    sender[:28],
            "Subject": msg.get("subject", "(no subject)")[:34],
            "Snippet": msg.get("snippet", "")[:34],
        })

    return (
        f"🔍  **Search:** \"{query}\" — {len(messages)} result{'s' if len(messages) != 1 else ''}\n\n"
        + table(rows, ["From", "Subject", "Snippet"])
    )


def fmt_email_preview(
    to: str,
    subject: str,
    body: str,
    attachment: str | None = None,
) -> str:
    """Format a send/draft confirmation preview."""
    pairs = [
        ("To",      to),
        ("Subject", subject),
        ("Body",    (body[:80] + "…") if len(body) > 80 else body),
    ]
    if attachment:
        pairs.append(("Attachment", attachment))
    return (
        "✉️  **Ready to send**\n\n"
        + key_value(pairs)
        + "\n\n"
        + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
    )


def fmt_calendar_events(
    events: list[dict[str, Any]],
    scope: str = "Upcoming",
) -> str:
    """Format a list of Google Calendar events into a table."""
    if not events:
        return badge(f"No events {scope.lower()}.", "success")

    rows = []
    for event in events:
        raw_start = (
            event.get("start", {}).get("dateTime")
            or event.get("start", {}).get("date", "")
        )
        rows.append({
            "When":  _fmt_dt(raw_start),
            "Event": event.get("summary", "(no title)")[:34],
            "End":   _fmt_dt(
                event.get("end", {}).get("dateTime")
                or event.get("end", {}).get("date", "")
            ),
        })

    return (
        f"📅  **{scope} Calendar Events** — {len(events)} item{'s' if len(events) != 1 else ''}\n\n"
        + table(rows, ["When", "Event", "End"])
    )


def fmt_calendar_busy(events: list[dict[str, Any]]) -> str:
    """Format busy-slot summary (free/conflict check)."""
    if not events:
        return badge("Your calendar is clear — no conflicts found.", "success")

    rows = []
    for e in events:
        s = e.get("start", {}).get("dateTime", "")
        end = e.get("end", {}).get("dateTime", "")
        rows.append({
            "Start": _fmt_dt(s),
            "End":   _fmt_dt(end),
            "Event": e.get("summary", "?")[:28],
        })

    return (
        "⚠️  **Busy slots today**\n\n"
        + table(rows, ["Start", "End", "Event"])
        + "\n\n  You are free outside these times."
    )


def fmt_calendar_action(
    action: str,
    event_name: str,
    old_time: str = "",
    new_time: str = "",
    conflict_msg: str = "",
) -> str:
    """Format a reschedule/cancel confirmation."""
    if action == "reschedule":
        pairs = [
            ("Event",    event_name),
            ("Old time", _fmt_dt(old_time)),
            ("New time", _fmt_dt(new_time)),
        ]
        extra = (f"\n{badge(conflict_msg.strip(), 'warning')}\n") if conflict_msg else ""
        return (
            "🗓️  **Reschedule Event**\n\n"
            + key_value(pairs)
            + extra
            + "\n\n"
            + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
        )
    else:  # cancel
        pairs = [
            ("Event", event_name),
            ("Time",  _fmt_dt(old_time)),
        ]
        return (
            "🗑️  **Cancel Event**\n\n"
            + key_value(pairs)
            + "\n\n"
            + badge("Type YES to permanently delete this event.", "warning")
        )


def fmt_memory_list(items: list[Any]) -> str:
    """Format stored memories as a clean numbered list."""
    if not items:
        return badge("No memories stored yet.", "info")

    rows = []
    for item in items:
        rows.append({
            "Type":    item.collection[:12],
            "Memory":  item.content[:44],
            "Saved":   str(item.timestamp.date()) if hasattr(item, "timestamp") else "",
        })

    return (
        f"🧠  **Stored Memories** — {len(items)} item{'s' if len(items) != 1 else ''}\n\n"
        + table(rows, ["Type", "Memory", "Saved"])
    )


def fmt_contacts_list(contacts: list[Any]) -> str:
    """Format contacts as a table."""
    if not contacts:
        return badge("No contacts saved yet.", "info")

    rows = []
    for c in contacts:
        rows.append({
            "Name":  c.name[:22],
            "Email": (c.email or "—")[:30],
            "Phone": (c.phone or "—")[:16],
        })

    return (
        f"👥  **Contacts** — {len(contacts)}\n\n"
        + table(rows, ["Name", "Email", "Phone"])
    )


def fmt_spending_summary(summary: dict[str, float], total: float) -> str:
    """Format finance spending summary as a table with a totals row."""
    if not summary:
        return badge("No finance entries yet.", "info")

    rows = []
    for category, amount in sorted(summary.items()):
        rows.append({
            "Category": category.title(),
            "Amount":   f"₹{amount:,.2f}",
        })

    return (
        "💰  **Spending Summary**\n\n"
        + table(rows, ["Category", "Amount"])
        + f"\n  {'─' * 28}\n"
        + f"  {'Total'.ljust(12)} :  ₹{total:,.2f}"
    )


def fmt_search_results(results: list[Any]) -> str:
    """Format web search results as a numbered card list."""
    if not results:
        return badge("No search results found.", "info")

    lines = [f"🔎  **Search Results** — {len(results)} found\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"  **{i}. {r.title}**")
        lines.append(f"     {r.url}")
        if r.snippet:
            snippet = r.snippet[:120] + ("…" if len(r.snippet) > 120 else "")
            lines.append(f"     {snippet}")
        lines.append("")
    return "\n".join(lines).rstrip()


def fmt_plan(steps: list[str], goal: str = "") -> str:
    """Format a numbered action plan."""
    title = f"📋  **Plan**" + (f": {goal}" if goal else "")
    return title + "\n\n" + numbered_list(steps)


def fmt_action_ledger(items: list[dict[str, Any]]) -> str:
    """Format recent action ledger entries as a table."""
    if not items:
        return badge("No actions recorded yet.", "info")

    rows = []
    for item in items:
        ts = item.get("timestamp", "")
        if ts:
            try:
                ts = datetime.fromisoformat(ts).strftime("%m-%d %H:%M")
            except ValueError:
                ts = str(ts)[:16]
        rows.append({
            "Time":   ts,
            "Agent":  item.get("agent", "?")[:18],
            "Tool":   item.get("tool", "?")[:20],
            "Status": item.get("status", "?")[:10],
        })

    return (
        "📜  **Action Ledger** — recent activity\n\n"
        + table(rows, ["Time", "Agent", "Tool", "Status"])
    )


def fmt_confirmation_required(description: str, impact: str) -> str:
    """Standard confirmation gate message."""
    return (
        badge("Confirmation required", "warning")
        + "\n\n"
        + key_value([
            ("Action", description),
            ("Impact", impact),
        ])
        + "\n\n"
        + badge("Type YES to proceed, or 'cancel' to abort.", "pending")
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _fmt_dt(iso: str) -> str:
    """Human-friendly datetime from ISO string."""
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(iso)
        return dt.strftime("%a %d %b  %H:%M")
    except (ValueError, TypeError):
        return iso[:16]
