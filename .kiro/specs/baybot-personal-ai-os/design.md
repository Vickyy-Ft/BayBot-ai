# Design Document: Baybot Personal AI OS

## Overview

Baybot is a fully local, privacy-first personal AI operating system. It runs as a background Python process on the user's machine, orchestrating nine specialised agents via a central routing layer. All LLM inference is served by Ollama on localhost; no user data leaves the machine unless the user explicitly enables optional integrations (Gmail, Google Calendar, Home Assistant).

The system is activated by the wake word "Hey Baybot", processes audio through faster-whisper STT, routes the transcribed intent through the Orchestrator, and responds via Piper TTS. Interaction is also possible via a text UI. All persistent state lives under `~/.baybot/`.

### Design Goals

- **Privacy by default**: all inference, memory, and logs are local.
- **Resilience**: each agent runs in an isolated context; one failure does not crash the system.
- **Extensibility**: new agents are registered via a simple decorator/registry pattern.
- **Responsiveness**: wake-word-to-first-token latency target ≤ 3 s on reference hardware.

---

## Architecture

### High-Level Component Diagram

```mermaid
graph TD
    MIC[Microphone] --> WW[Wake Word Detector\nopenwakeword]
    WW --> STT[STT Pipeline\nfaster-whisper]
    STT --> ORCH[Orchestrator\nLangGraph / Strands]
    TUI[Text UI] --> ORCH

    ORCH --> PA[Planner_Agent]
    ORCH --> MA[Memory_Agent]
    ORCH --> CA[Coding_Agent]
    ORCH --> RA[Research_Agent]
    ORCH --> EA[Email_Agent]
    ORCH --> CAL[Calendar_Agent]
    ORCH --> PCA[PC_Control_Agent]
    ORCH --> VA[Vision_Agent]
    ORCH --> AA[Automation_Agent]

    PA & MA & CA & RA & EA & CAL & PCA & VA & AA --> ORCH

    ORCH --> TTS[TTS Pipeline\nPiper]
    ORCH --> NOTIF[Notification System\nplyer]
    TTS --> SPEAKER[Audio Output]

    MA --> MEMSTORE[(Memory Store\nChromaDB + FAISS)]
    EA --> GMAIL[Gmail API v1]
    CAL --> GCAL[Google Calendar API v3]
    VA --> VLLM[Vision LLM\nllava:13b via Ollama]
    ORCH --> LLM[Primary LLM\nllama3.1:8b via Ollama]
    AA --> PW[Playwright]
    AA --> WD[watchdog]
    GC[Gesture Controller\nOpenCV + MediaPipe] --> ORCH

    MEMSTORE --> CHROMA[(ChromaDB)]
    MEMSTORE --> FAISS[(FAISS index)]
    MA --> SQLITE[(Finance Store\nSQLite)]
```

### Process Architecture

```
~/.baybot/
├── config.yaml              # User configuration (hot-reloadable params)
├── credentials/
│   ├── gmail_token.enc      # Encrypted OAuth token
│   └── gcal_token.enc       # Encrypted OAuth token
├── db/
│   ├── chroma/              # ChromaDB persistence directory
│   ├── faiss/               # FAISS index files
│   └── finance.db           # SQLite finance store
└── logs/
    ├── errors.log
    ├── audit.log
    └── notifications.log
```

The main process (`baybot/main.py`) spawns:
- A **microphone listener thread** running the wake-word detector.
- A **gesture controller thread** (optional, when webcam is configured).
- A **scheduler thread** running APScheduler for proactive behaviours and cron tasks.
- The **Orchestrator event loop** (asyncio) that handles all agent calls.

Each agent executes within the Orchestrator's async event loop but is wrapped in a `try/except` boundary so an unhandled exception is caught, logged, and returned as an error result rather than propagating.

### Orchestration Framework

The Orchestrator is implemented as a **LangGraph StateGraph** (or Strands SDK equivalent). The graph has the following nodes:

1. `classify_intent` – classifies user input into one or more agent targets using the primary LLM.
2. `memory_fetch` – calls Memory_Agent to retrieve relevant context before delegation.
3. Agent nodes (one per agent, running in parallel when multiple are needed).
4. `memory_store` – stores the interaction result in Memory_Agent.
5. `response_synthesise` – merges agent results into a final user-facing response.
6. `confirmation_gate` – conditional node invoked before high-risk actions.

```mermaid
stateDiagram-v2
    [*] --> classify_intent
    classify_intent --> memory_fetch
    memory_fetch --> agent_dispatch
    agent_dispatch --> confirmation_gate : high-risk action
    agent_dispatch --> response_synthesise : normal action
    confirmation_gate --> agent_dispatch : confirmed
    confirmation_gate --> response_synthesise : cancelled
    response_synthesise --> memory_store
    memory_store --> [*]
```

---

## Components and Interfaces

### Wake Word Detector

```python
class WakeWordDetector:
    def start(self) -> None: ...          # Starts background thread
    def stop(self) -> None: ...           # Stops background thread
    def on_detection(self, cb: Callable) -> None: ...  # Register callback
```

- Uses `openwakeword` with the bundled "hey_baybot" model or a user-supplied ONNX model.
- Runs in a dedicated daemon thread; calls the registered callback with a confidence score.
- Logs failures to `errors.log`; stays in listening state on error.

### STT Pipeline

```python
class STTPipeline:
    def record_until_silence(self) -> bytes: ...       # Returns raw PCM audio
    def transcribe(self, audio: bytes) -> str: ...     # Returns transcribed text
```

- Uses `faster-whisper` (model configurable, default `base.en`).
- Silence detection via a configurable energy threshold and trailing silence window (default 1.5 s).

### TTS Pipeline

```python
class TTSPipeline:
    def speak(self, text: str) -> None: ...    # Synthesise and play (blocking)
    def speak_async(self, text: str) -> None:  # Non-blocking; cancellable
    def stop(self) -> None: ...                # Interrupt playback immediately
```

- Uses `piper-tts` Python bindings with a locally downloaded voice model.
- Streams audio chunks to `sounddevice` for low-latency playback start.

### Orchestrator

```python
class Orchestrator:
    def handle(self, request: UserRequest) -> AgentResponse: ...
    def register_agent(self, name: str, agent: BaseAgent) -> None: ...
```

`UserRequest` and `AgentResponse` are typed dataclasses. The Orchestrator maintains a **session context** dict that is passed as additional context to every agent call within the session.

### Base Agent Interface

```python
class BaseAgent(ABC):
    @abstractmethod
    async def execute(self, task: AgentTask) -> AgentResult: ...

    @property
    @abstractmethod
    def capabilities(self) -> list[str]: ...  # Keywords used for intent routing
```

`AgentTask` carries: `instruction` (str), `context` (dict), `session_id` (str), `attachments` (list of file paths or image bytes).

`AgentResult` carries: `content` (str), `data` (dict | None), `error` (str | None), `high_risk_action` (HighRiskAction | None).

### Memory Agent

```python
class MemoryAgent(BaseAgent):
    def store(self, item: MemoryItem) -> str: ...           # Returns memory_id
    def retrieve(self, query: str, k: int = 5) -> list[MemoryItem]: ...
    def delete(self, memory_id: str) -> None: ...
    def clear_all(self) -> None: ...                         # After confirmation gate
    def link_entities(self, item: MemoryItem) -> None: ...
```

Collections in ChromaDB: `conversations`, `people`, `projects`, `preferences`, `files`, `finance`.

### Vision Agent

```python
class VisionAgent(BaseAgent):
    def capture_screen(self, region: Region | None = None) -> Image: ...
    def ocr(self, image: Image) -> str: ...
    def analyse(self, image: Image, question: str) -> str: ...
```

Falls back to OCR-only mode when `llava:13b` is unavailable.

### Confirmation Gate

```python
class ConfirmationGate:
    async def request(
        self,
        action: HighRiskAction,
        timeout: float = 30.0,
    ) -> bool: ...  # Returns True if confirmed, False if cancelled/timeout
```

Surfaces the confirmation via TTS + desktop notification. Records result in `audit.log`.

### Gesture Controller

```python
class GestureController:
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def load_mappings(self, path: Path) -> None: ...
```

Runs in a daemon thread. On detection above threshold, dispatches a `GestureEvent` to the Orchestrator's input queue.

### Notification System

```python
class NotificationSystem:
    def send(self, title: str, body: str, tag: NotifTag) -> None: ...
```

Uses `plyer.notification`. All notifications are logged to `notifications.log`.

### Scheduler

Uses `APScheduler` (AsyncIOScheduler) for:
- Morning briefing
- Evening summary
- Calendar reminders (polling interval: 5 min)
- Finance budget check (daily)
- Cron tasks registered by Automation_Agent

---

## Data Models

### Configuration (`config.yaml`)

```yaml
llm:
  model: llama3.1:8b          # hot-reloadable
  vision_model: llava:13b
  base_url: http://localhost:11434

stt:
  model: base.en
  silence_threshold: 300       # energy units
  trailing_silence_s: 1.5

tts:
  voice_model: en_US-lessac-medium

wake_word:
  model: hey_baybot
  false_activation_limit: 3    # per hour

memory:
  chroma_path: ~/.baybot/db/chroma
  faiss_path: ~/.baybot/db/faiss
  recency_boost_days: 7
  top_k: 5

finance:
  db_path: ~/.baybot/db/finance.db
  monthly_budget: null          # Optional; triggers alert when exceeded

schedule:
  morning_briefing: "07:00"
  evening_summary: "21:00"

study_mode:
  pomodoro_work_min: 25
  pomodoro_break_min: 5
  distraction_apps: []
  study_materials: []

notifications:
  calendar_lead_time_min: 10

privacy:
  mode: false

home_assistant:
  url: null
  token: null

logging:
  retention_days: 30
```

### Core Data Types

```python
@dataclass
class MemoryItem:
    id: str                          # UUID
    content: str
    memory_type: Literal["episodic", "semantic", "procedural", "working"]
    collection: str                  # ChromaDB collection name
    timestamp: datetime
    source: str                      # e.g. "voice", "email_agent"
    entity_refs: list[str]           # Linked entity IDs
    embedding: list[float] | None    # Populated after embed step

@dataclass
class AgentTask:
    instruction: str
    context: dict
    session_id: str
    attachments: list[Path | bytes] = field(default_factory=list)

@dataclass
class AgentResult:
    content: str
    data: dict | None = None
    error: str | None = None
    high_risk_action: "HighRiskAction | None" = None

@dataclass
class HighRiskAction:
    type: Literal[
        "file_delete", "send_email", "system_shutdown",
        "system_restart", "batch_file_op", "purchase"
    ]
    description: str
    scope: str
    impact: str

@dataclass
class Transaction:
    id: str                          # UUID
    amount: float
    category: str
    description: str
    timestamp: datetime

@dataclass
class GestureEvent:
    gesture_name: str
    confidence: float
    action: str

@dataclass
class Region:
    x: int
    y: int
    width: int
    height: int

@dataclass
class UserRequest:
    text: str
    session_id: str
    source: Literal["voice", "text", "gesture"]
    attachments: list[Path | bytes] = field(default_factory=list)
```

### SQLite Finance Schema

```sql
CREATE TABLE transactions (
    id          TEXT PRIMARY KEY,
    amount      REAL NOT NULL,
    category    TEXT NOT NULL,
    description TEXT NOT NULL,
    timestamp   TEXT NOT NULL    -- ISO 8601
);

CREATE INDEX idx_transactions_timestamp ON transactions(timestamp);
CREATE INDEX idx_transactions_category  ON transactions(category);
```

### Audit Log Format

Each line in `audit.log` is a JSON object:

```json
{
  "ts": "2025-01-15T09:42:00Z",
  "session_id": "abc123",
  "agent": "Email_Agent",
  "action": "send_email",
  "detail": "To: user@example.com, Subject: Hello",
  "confirmed_by": "user",
  "confirmation_response": "yes, send it"
}
```

