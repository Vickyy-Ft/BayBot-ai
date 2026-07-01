from __future__ import annotations

import json
from typing import Any


def build_intent_prompt(user_query: str) -> str:
    return f"""You are BayBot's intent parser. Parse ONLY what the user is trying to do.
Return ONLY valid JSON. No markdown.

User message: {json.dumps(user_query)}

Return JSON with: base_intent, action_type, primary_entity, negated, entities, confidence, reasoning

INTENT TAXONOMY (exact strings):
log_expense, store_memory, recall_memory, update_memory, forget_memory (MEMORY intents)
compose_email, read_email, reply_email (EMAIL intents)
create_event, query_events, update_event (CALENDAR intents)
web_search, answer_question (RESEARCH intents)
open_app, run_command, check_screen (PC_CONTROL intents)
write_code, debug_code, explain_code (CODING intents)
create_plan, query_plan (PLANNING intents)
chat, unclear (GENERAL intents)

DETECTION RULES:
1. Verb is most important: "jot down" -> store_memory, "bought" -> log_expense
2. Negation flips intent: "don't remember" -> recall_memory + negated=true
3. Context resolves ambiguity: "remind me" + TIME -> create_event, "remind me" + NO TIME -> store_memory

ENTITY EXTRACTION:
- amount: "Rs 120", "500 rupees" -> number only
- item: noun after "spent on", "bought"
- person: proper noun before "email", "message"
- time: "tomorrow", "3pm", "next Monday"

EXAMPLES:
"I jotted down I spent Rs 120 on coffee this morning"
-> {{"base_intent":"log_expense","action_type":"create","primary_entity":"expense","negated":false,"entities":{{"amount":120,"item":"coffee","time":"morning"}},"confidence":0.96,"reasoning":"User is logging a past expense."}}

"I don't remember my PIN"
-> {{"base_intent":"recall_memory","action_type":"retrieve","primary_entity":"PIN","negated":true,"entities":{{"item":"PIN"}},"confidence":0.93,"reasoning":"User says they cannot remember a specific item."}}

"Remember to submit by tomorrow"
-> {{"base_intent":"create_event","action_type":"create","primary_entity":"submit assignment","negated":false,"entities":{{"item":"submit assignment","time":"tomorrow"}},"confidence":0.91,"reasoning":"User wants a time-bound reminder."}}
"""


def build_routing_prompt(intent_json: dict[str, Any] | str) -> str:
    if not isinstance(intent_json, str):
        intent_json = json.dumps(intent_json, ensure_ascii=True)
    return f"""You are BayBot's semantic router. Pick the best agent using MEANING, not keywords.

INTENT from Layer 1: {intent_json}

AGENT PROFILES:
- MemoryAgent: Store/retrieve personal facts, expenses, preferences. Scope: remember, jot, note, spent, expense
- EmailAgent: Gmail read, compose, reply. Scope: email, message, send, compose
- CalendarAgent: Schedule events, time-bound reminders. Scope: schedule, calendar, event, meeting, reminder (with time)
- ResearchAgent: Web search, fact-checking. Scope: search, look up, research, find
- CodingAgent: Write, debug, explain code. Scope: code, program, debug, error
- PCControlAgent: Open apps, run commands. Scope: open, launch, run, execute
- GeneralAgent: Fallback for unclear or chat

ROUTING MATRIX:
log_expense -> MemoryAgent (0.95-1.0 confidence)
store_memory -> MemoryAgent (0.90-0.98)
recall_memory -> MemoryAgent (0.90-0.95)
compose_email -> EmailAgent (0.90-0.98)
create_event + time -> CalendarAgent (0.90-0.98)
create_event + NO time -> MemoryAgent (0.70-0.80)
web_search -> ResearchAgent (0.90-0.97)
write_code -> CodingAgent (0.90-0.98)
open_app -> PCControlAgent (0.92-0.98)
chat/unclear -> GeneralAgent (0.30-0.70)

CRITICAL RULES:
1. Negation: "don't remember X" is a recall request unless it concerns sensitive secrets.
2. Time matters: "remind me at 3pm" -> Calendar, "remind me about X" -> Memory
3. Person name + action -> Email, Person name + time -> Calendar, Person name + fact -> Memory

Return ONLY JSON: {{"agent":"MemoryAgent|EmailAgent|CalendarAgent|ResearchAgent|CodingAgent|PCControlAgent|GeneralAgent","confidence":0.0,"reasoning":"20 words max","is_override":false,"override_reason":null,"needs_clarification":false,"clarify_question":null}}
"""


def build_parameter_prompt(
    intent_json: dict[str, Any] | str,
    agent_name: str,
    user_message: str,
) -> str:
    if not isinstance(intent_json, str):
        intent_json = json.dumps(intent_json, ensure_ascii=True)
    return f"""Extract exact parameters for agent execution.

INTENT: {intent_json}
AGENT: {agent_name}
MESSAGE: {json.dumps(user_message)}

Agent-specific schemas:
MemoryAgent log_expense: {{"amount":"required number","item":"required string","category":"optional string","date":"optional string"}}
MemoryAgent store_memory: {{"content":"required string","tags":"optional list"}}
EmailAgent compose_email: {{"to":"required string","subject":"required string","body":"required string"}}
CalendarAgent create_event: {{"title":"required string","date":"required string","time":"optional string","duration_minutes":"optional number"}}

Return JSON: {{"parameters":{{}},"confidence":0.0,"missing":[],"clarify":null,"alternatives":null}}
"""
