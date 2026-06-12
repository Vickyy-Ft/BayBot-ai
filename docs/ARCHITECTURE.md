# Baybot Architecture

A local-first personal AI operating system that runs entirely on your PC. Every feature degrades gracefully when its optional dependency is missing.

---

## System Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     CLI / Daemon                             │
│   chat │ ask │ status │ daemon │ listen │ speak │ setup      │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    Orchestrator                               │
│  ┌────────────┐ ┌──────────┐ ┌──────────────┐ ┌───────────┐ │
│  │ Route      │ │ Memory   │ │ Confirmation │ │ History   │ │
│  │ (keyword + │ │ Context  │ │ Gate         │ │ (sliding  │ │
│  │  LLM)      │ │ Inject   │ │              │ │  window)  │ │
│  └────────────┘ └──────────┘ └──────────────┘ └───────────┘ │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    Agent Registry                             │
│                                                               │
│  ┌─────────┐ ┌────────┐ ┌────────┐ ┌──────────┐ ┌────────┐ │
│  │ Memory  │ │Planner │ │Coding  │ │Research  │ │ Email  │ │
│  │ Agent   │ │ Agent  │ │ Agent  │ │ Agent    │ │ Agent  │ │
│  └─────────┘ └────────┘ └────────┘ └──────────┘ └────────┘ │
│  ┌─────────┐ ┌────────┐ ┌────────┐ ┌──────────┐ ┌────────┐ │
│  │Calendar │ │  PC    │ │Vision  │ │Automation│ │  Home  │ │
│  │ Agent   │ │Control │ │ Agent  │ │ Agent    │ │Asst.   │ │
│  └─────────┘ └────────┘ └────────┘ └──────────┘ └────────┘ │
│              ┌────────┐                                      │
│              │ Study  │                                      │
│              │ Mode   │                                      │
│              └────────┘                                      │
└──────────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                     Services Layer                            │
│                                                               │
│  ┌──────────┐ ┌────────┐ ┌──────────┐ ┌──────────────────┐  │
│  │ Ollama   │ │ Voice  │ │ Vision   │ │ Google Auth      │  │
│  │ Client   │ │Service │ │ Service  │ │ (Gmail+Calendar) │  │
│  └──────────┘ └────────┘ └──────────┘ └──────────────────┘  │
│  ┌──────────┐ ┌────────┐ ┌──────────┐ ┌──────────────────┐  │
│  │Scheduler │ │Passive │ │Research  │ │ Notifications    │  │
│  │          │ │Intel.  │ │ (Web)    │ │ (plyer/log)      │  │
│  └──────────┘ └────────┘ └──────────┘ └──────────────────┘  │
│  ┌──────────┐ ┌────────┐ ┌──────────┐ ┌──────────────────┐  │
│  │Credential│ │Gestures│ │Automation│ │ Home Assistant   │  │
│  │ Store    │ │        │ │          │ │                  │  │
│  └──────────┘ └────────┘ └──────────┘ └──────────────────┘  │
└──────────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                     Storage Layer                             │
│                                                               │
│  ┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐ │
│  │ SQLite Memory    │ │ Finance DB   │ │ Action Ledger    │ │
│  │ (FTS5 search)    │ │              │ │ (append-only)    │ │
│  └──────────────────┘ └──────────────┘ └──────────────────┘ │
│  ┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐ │
│  │ ChromaDB vectors │ │ FAISS index  │ │ Observations DB  │ │
│  │ (optional)       │ │ (optional)   │ │ (passive intel)  │ │
│  └──────────────────┘ └──────────────┘ └──────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## Request Lifecycle

```mermaid
flowchart TD
    A[User Input] --> B{Pending confirmation?}
    B -->|YES/NO/CANCEL| C[Confirm or Cancel]
    B -->|New request| D[Memory Context Injection]
    D --> E{Route to Agent}
    E -->|Keyword match| F[Agent.execute]
    E -->|LLM classification| F
    E -->|No match| G[General Chat via Ollama]
    F --> H{High-risk action?}
    H -->|Yes| I[Confirmation Gate]
    I --> J[Save pending + explain]
    H -->|No| K[Return result]
    G --> K
    K --> L[Store interaction in memory]
    L --> M[Passive observation]
    M --> N[Display to user]
```

1. **Input arrives** via CLI (`ask`/`chat`) or voice (daemon wake word).
2. **Pending check** — if a previous action awaits confirmation, YES/NO/CANCEL is handled first.
3. **Memory injection** — relevant memories are fetched and injected as context.
4. **Routing** — keyword scoring picks the best agent; if no match, LLM classifies the request.
5. **Agent execution** — the selected agent processes the task, with automatic retry on failure.
6. **Confirmation gate** — high-risk actions (file delete, send email, shutdown) require explicit YES.
7. **Storage** — the exchange is stored in conversation memory and the action ledger.
8. **Passive observation** — the interaction pattern is recorded for insights.

---

## Agent Design

Every agent extends `BaseAgent`:

```python
class BaseAgent(ABC):
    name: str                           # Registry key, e.g. "MEMORY_AGENT"

    @property
    @abstractmethod
    def capabilities(self) -> list[str]:  # Keywords for routing
        ...

    @abstractmethod
    def execute(self, task: AgentTask) -> AgentResult:
        ...
```

Agents return `AgentResult` which can include:
- `content` — user-facing text response
- `data` — structured data for confirmation flows
- `error` — error string (makes `result.ok` return False)
- `high_risk_action` — triggers the confirmation gate

---

## Memory Architecture

```
User: "remember my project is in D:\Work\Alpha"
  │
  ▼
MemoryAgent._collection_for("project...") → "projects"
  │
  ▼
SQLiteMemoryStore.store(content, collection="projects")
  │
  ├── Dedup check (skip if identical content exists)
  ├── INSERT into `memories` table
  └── FTS5 trigger auto-indexes for full-text search
```

### Retrieval Pipeline

1. **FTS5 full-text search** (if available) — Porter stemming, ranked by relevance
2. **Token-overlap scoring** (fallback) — word overlap + exact match bonus + recency boost
3. **ChromaDB/FAISS** (optional) — Ollama embeddings via `nomic-embed-text` for semantic search
4. **Mem0** (optional) — external memory layer for cross-session persistence

### Memory Collections

| Collection | Content |
|------------|---------|
| `conversations` | Chat history (auto-stored) |
| `preferences` | User preferences ("I prefer dark mode") |
| `projects` | Project/workspace references |
| `people` | Person names and relationships |
| `files` | File paths and locations |
| `finance` | Expense records |

---

## Security Model

1. **Local-first** — all data stays on disk under `~/.baybot/`, no cloud sync.
2. **Credential encryption** — Windows DPAPI (current user scope) or Fernet (with env key).
3. **Confirmation gates** — destructive actions blocked until explicit YES.
4. **Action ledger** — append-only audit trail of every tool invocation.
5. **Privacy mode** — disables all memory storage and passive observation.
6. **Safe command whitelist** — only read-only shell commands auto-execute.

---

## File Structure

```
baybot/
├── __init__.py
├── __main__.py
├── main.py              CLI entrypoint (chat, ask, status, daemon, etc.)
├── orchestrator.py      Central router, memory injection, confirmation flow
├── config.py            YAML config loading, dataclass defaults
├── models.py            Core data models (UserRequest, AgentResult, etc.)
├── llm.py               Ollama HTTP client (chat, vision, embeddings)
├── prompt.py            System prompt template
├── paths.py             ~/.baybot path resolution
├── errors.py            Error logging
├── confirmation.py      Confirmation gate for high-risk actions
├── action_ledger.py     Append-only audit trail
│
├── agents/
│   ├── base.py          BaseAgent ABC + AgentRegistry
│   ├── memory.py        Memory recall, storage, finance, export
│   ├── planner.py       Goal planning and study schedules
│   ├── coding.py        Code gen, file reading, test runner
│   ├── research.py      Web search, Wikipedia, URL fetch
│   ├── email.py         Gmail inbox, drafts, send
│   ├── calendar.py      Google Calendar read/write
│   ├── pc_control.py    App launch, volume, brightness, shell
│   ├── vision.py        Screen capture, OCR, LLaVA analysis
│   ├── automation.py    Workflows, Playwright, folder watch
│   ├── home_assistant.py Smart home control
│   └── study.py         Pomodoro timer, distraction blocking
│
├── services/
│   ├── voice.py         STT (Whisper), TTS (Piper), wake word
│   ├── vision.py        Screen capture, OCR engines, LLaVA
│   ├── research.py      DuckDuckGo, Wikipedia, URL fetch
│   ├── google.py        Gmail + Calendar OAuth
│   ├── automation.py    Workflow DB, Playwright
│   ├── credentials.py   DPAPI/Fernet encrypted storage
│   ├── notifications.py Desktop notifications (plyer)
│   ├── passive.py       Observation DB + insight queries
│   ├── scheduler.py     Morning/evening briefings, health checks
│   ├── study.py         Pomodoro timer + app control
│   ├── gestures.py      MediaPipe hand gesture recognition
│   ├── home_assistant.py REST API client
│   ├── system_health.py CPU, battery, disk monitoring
│   └── optional.py      Capability matrix checker
│
├── stores/
│   ├── memory.py        SQLite + FTS5 memory store
│   ├── vector_memory.py ChromaDB + FAISS + Mem0 adapters
│   └── finance.py       Expense tracking DB
│
└── tests/
    ├── test_orchestrator.py
    ├── test_agents.py
    ├── test_services.py
    └── test_config.py
```

---

## Graceful Degradation

Every optional feature uses lazy imports inside try/except:

```python
def some_method(self):
    try:
        import optional_package  # imported here, not at module level
        # ... use it
    except ImportError:
        return "Install optional_package to enable this feature."
```

This means:
- **Core always works** with zero pip dependencies beyond pyyaml + requests
- Each optional feature group installs independently
- `python -m baybot capabilities` shows what's installed vs missing
