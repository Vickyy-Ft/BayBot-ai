# Requirements Document

## Introduction

Baybot is a fully local, privacy-first personal AI operating system running on the user's PC via Ollama. It is not a chatbot — it is a proactive, multi-agent AI layer that can see, hear, remember, and act on behalf of the user. Baybot uses a wake word ("Hey Baybot"), runs 90% of tasks fully offline, and responds in the user's language. It exposes nine specialised agents orchestrated by a central routing layer.

## Glossary

- **Baybot**: The overall personal AI operating system described in this document.
- **Orchestrator**: The central routing component that receives user intent and delegates tasks to the appropriate agent.
- **Planner_Agent**: The agent responsible for multi-step goal planning, project plans, and study schedules.
- **Memory_Agent**: The agent responsible for storing, retrieving, and linking memories across sessions.
- **Coding_Agent**: The agent responsible for code generation, debugging, repository analysis, and security review.
- **Research_Agent**: The agent responsible for web search, PDF/article summarisation, and retrieval-augmented generation (RAG).
- **Email_Agent**: The agent responsible for reading, drafting, replying to, and organising Gmail messages.
- **Calendar_Agent**: The agent responsible for reading, creating, and managing Google Calendar events.
- **PC_Control_Agent**: The agent responsible for controlling applications, system settings, and desktop state.
- **Vision_Agent**: The agent responsible for screen capture, OCR, and visual question answering.
- **Automation_Agent**: The agent responsible for browser automation, file watching, scheduled tasks, and workflow execution.
- **STT**: Speech-to-text; converts spoken audio to text.
- **TTS**: Text-to-speech; converts text to spoken audio.
- **Wake_Word_Detector**: The component that continuously listens for the trigger phrase "Hey Baybot".
- **Memory_Store**: The local vector database (ChromaDB or FAISS) that persists all memory collections.
- **Embedder**: The component that converts text into vector embeddings using nomic-embed-text.
- **LLM**: Large language model served locally via Ollama (primary: llama3.1:8b).
- **Vision_LLM**: The vision-capable large language model (llava:13b) used for image understanding.
- **Confirmation_Gate**: A mandatory user-approval step before executing a high-risk action.
- **Privacy_Mode**: A runtime mode in which Baybot suspends all proactive monitoring and external calls.
- **Study_Mode**: A curated runtime mode that minimises distractions and enables Pomodoro-style focus sessions.
- **Pomodoro_Timer**: A focus-interval timer (default 25 min work / 5 min break).
- **Finance_Store**: A local SQLite database used to record and query personal finance transactions.
- **Gesture_Controller**: The component that uses OpenCV and MediaPipe to interpret hand gestures as system commands.
- **Error_Log**: The file at `~/.baybot/logs/errors.log` where runtime errors are persisted.

---

## Requirements

### Requirement 1: Wake Word Activation

**User Story:** As a user, I want Baybot to listen for "Hey Baybot" so that I can activate it hands-free without pressing a button.

#### Acceptance Criteria

1. WHILE the system is running, THE Wake_Word_Detector SHALL continuously monitor microphone input for the phrase "Hey Baybot".
2. WHEN the wake word is detected, THE Baybot SHALL activate the STT pipeline and begin recording the user's spoken request.
3. WHEN the user stops speaking (silence threshold exceeded), THE STT SHALL transcribe the audio to text and forward it to the Orchestrator.
4. IF the microphone is unavailable or the audio level is below the configured threshold, THEN THE Wake_Word_Detector SHALL log the error to the Error_Log and remain in a listening state.
5. THE Wake_Word_Detector SHALL achieve a false-activation rate of fewer than 3 events per hour under normal ambient noise conditions.

---

### Requirement 2: Orchestrator Routing

**User Story:** As a user, I want my requests automatically routed to the right agent so that I do not need to specify which capability to invoke.

#### Acceptance Criteria

1. WHEN the Orchestrator receives a transcribed or typed request, THE Orchestrator SHALL classify the intent and delegate the request to the most appropriate agent within 500 ms.
2. THE Orchestrator SHALL support parallel delegation to multiple agents when a request spans more than one capability.
3. WHEN no agent can fulfil a request with confidence above the configured threshold, THE Orchestrator SHALL respond with a clarification prompt rather than hallucinating an answer.
4. THE Orchestrator SHALL maintain a working-memory context window of the current conversation session and pass relevant context to each delegated agent.
5. IF an agent returns an error, THEN THE Orchestrator SHALL retry the delegation once, then surface a human-readable error message to the user.

---

### Requirement 3: Language Model Inference

**User Story:** As a user, I want all AI inference to run locally so that my data never leaves my machine.

#### Acceptance Criteria

1. THE LLM SHALL be served exclusively via Ollama running on localhost, with no calls to external AI APIs unless the user has explicitly enabled an optional cloud fallback.
2. WHEN a text generation request is issued, THE LLM SHALL return a response within 10 seconds on the reference hardware (8 GB VRAM GPU or 16 GB RAM CPU).
3. WHERE the Vision_Agent is active, THE Vision_LLM SHALL process image inputs locally using the llava:13b model served via Ollama.
4. IF Ollama is not running when a request is received, THEN THE Baybot SHALL attempt to start the Ollama service and retry the request once before reporting failure to the user.

---

### Requirement 4: Memory Storage and Retrieval

**User Story:** As a user, I want Baybot to remember things I tell it so that I don't have to repeat context across sessions.

#### Acceptance Criteria

1. THE Memory_Agent SHALL persist memories across sessions in the Memory_Store using ChromaDB collections: `conversations`, `people`, `projects`, `preferences`, `files`, and `finance`.
2. WHEN the user provides new information, THE Memory_Agent SHALL embed the content using the Embedder and store it in the appropriate collection with a timestamp and source tag.
3. WHEN the Memory_Agent is queried, THE Memory_Agent SHALL perform a semantic similarity search and return the top-5 most relevant results, with a recency boost applied to results within the last 7 days.
4. THE Memory_Agent SHALL perform entity linking so that references to the same person, project, or topic are connected across memory collections.
5. WHEN the user issues a "forget that" command, THE Memory_Agent SHALL delete the most recently stored memory entry and confirm deletion to the user.
6. WHILE Privacy_Mode is active, THE Memory_Agent SHALL suspend all writes to the Memory_Store and discard working memory at session end.

---

### Requirement 5: Episodic, Semantic, Procedural, and Working Memory

**User Story:** As a user, I want Baybot to maintain different types of memory so that it can recall past events, facts, skills, and current context appropriately.

#### Acceptance Criteria

1. THE Memory_Agent SHALL classify each stored item as episodic (event), semantic (fact), procedural (how-to), or working (current session) memory before persisting it.
2. WHEN retrieving context for an agent, THE Memory_Agent SHALL merge relevant results from all applicable memory types into a unified context block.
3. THE Memory_Agent SHALL expire working memory entries at the end of each session unless the user instructs Baybot to retain them.

---

### Requirement 6: Voice Output

**User Story:** As a user, I want Baybot to speak its responses so that I can receive information without looking at a screen.

#### Acceptance Criteria

1. WHEN Baybot generates a textual response, THE TTS SHALL synthesise speech using Piper and play it through the system audio output.
2. THE TTS SHALL complete speech synthesis and begin audio playback within 2 seconds of receiving the response text for responses under 100 words.
3. WHEN the user says "stop" or "cancel" during speech playback, THE TTS SHALL halt audio output immediately.
4. IF the audio output device is unavailable, THEN THE Baybot SHALL display the response as text in the UI and log the failure to the Error_Log.

---

### Requirement 7: Multi-Step Planning

**User Story:** As a user, I want Baybot to help me plan complex goals so that I have a clear, actionable breakdown of what to do.

#### Acceptance Criteria

1. WHEN the user requests a plan for a multi-step goal, THE Planner_Agent SHALL decompose the goal into an ordered list of subtasks, each with a description, estimated duration, and success criterion.
2. THE Planner_Agent SHALL present the plan to the user for confirmation before taking any actions on their behalf.
3. WHEN the user approves a plan, THE Planner_Agent SHALL coordinate task execution by delegating each subtask to the appropriate agent via the Orchestrator.
4. WHEN a subtask fails, THE Planner_Agent SHALL pause execution, notify the user, and offer revised options before continuing.
5. THE Planner_Agent SHALL support study plan generation including daily schedules, topic breakdowns, and review intervals based on the user's stated deadline and available hours.

---

### Requirement 8: Web Search and Research

**User Story:** As a user, I want Baybot to search the web and summarise findings so that I can get concise answers without leaving my workflow.

#### Acceptance Criteria

1. WHEN the user requests a web search, THE Research_Agent SHALL perform the search using DuckDuckGo or Playwright without requiring the user to switch to a browser.
2. THE Research_Agent SHALL summarise search results into a concise response of no more than 300 words, citing source URLs.
3. WHEN the user provides a PDF or article URL, THE Research_Agent SHALL extract the text, embed it into a temporary RAG context, and answer the user's questions about it.
4. IF a requested URL is unreachable, THEN THE Research_Agent SHALL notify the user and offer to search for an alternative source.
5. WHILE Privacy_Mode is active, THE Research_Agent SHALL not initiate any outbound network requests.

---

### Requirement 9: Email Management

**User Story:** As a user, I want Baybot to manage my Gmail inbox so that I can read, reply to, and organise emails through voice or text commands.

#### Acceptance Criteria

1. THE Email_Agent SHALL authenticate with the Gmail API v1 using OAuth 2.0 and store credentials locally in an encrypted file.
2. WHEN the user requests an inbox summary, THE Email_Agent SHALL retrieve unread messages and present a summary including sender, subject, and a one-sentence synopsis for each.
3. WHEN the user instructs Baybot to draft or reply to an email, THE Email_Agent SHALL generate the draft using the LLM and present it to the user for review before sending.
4. WHEN the user confirms a draft, THE Confirmation_Gate SHALL require explicit "yes, send it" or equivalent confirmation before THE Email_Agent transmits the message via the Gmail API.
5. THE Email_Agent SHALL support label-based organisation, allowing the user to apply, remove, or create Gmail labels by voice or text command.
6. IF the Gmail API returns an authentication error, THEN THE Email_Agent SHALL prompt the user to re-authorise and not retry with stale credentials.

---

### Requirement 10: Calendar Management

**User Story:** As a user, I want Baybot to manage my Google Calendar so that I can create, view, and be reminded of events without opening a browser.

#### Acceptance Criteria

1. THE Calendar_Agent SHALL authenticate with the Google Calendar API v3 using OAuth 2.0 and store credentials locally in an encrypted file.
2. WHEN the user asks for upcoming events, THE Calendar_Agent SHALL retrieve and present events for the requested time range sorted by start time.
3. WHEN the user requests a new event, THE Calendar_Agent SHALL detect conflicts with existing events and warn the user before creating the event.
4. THE Calendar_Agent SHALL send a desktop notification via the notifications system at a configurable lead time (default 10 minutes) before each event.
5. IF the Google Calendar API is unreachable, THEN THE Calendar_Agent SHALL serve the most recently cached calendar data and notify the user that data may be stale.

---

### Requirement 11: PC Control

**User Story:** As a user, I want Baybot to open and close applications and adjust system settings so that I can control my PC by voice.

#### Acceptance Criteria

1. WHEN the user instructs Baybot to open an application, THE PC_Control_Agent SHALL launch the application using the operating system's process management interface.
2. WHEN the user instructs Baybot to close an application, THE Confirmation_Gate SHALL require confirmation before THE PC_Control_Agent terminates the process.
3. WHEN the user instructs Baybot to adjust system volume or screen brightness, THE PC_Control_Agent SHALL apply the change within 1 second.
4. WHEN the user requests a screenshot, THE PC_Control_Agent SHALL capture the full screen or the specified window and save it to a user-configured directory.
5. IF a requested application is not installed, THEN THE PC_Control_Agent SHALL inform the user and offer to search for an installation source.
6. WHEN the user instructs a system shutdown or restart, THE Confirmation_Gate SHALL require explicit confirmation before THE PC_Control_Agent issues the OS command.

---

### Requirement 12: Vision and Screen Understanding

**User Story:** As a user, I want Baybot to see my screen and answer questions about what is displayed so that I can get contextual help without describing the screen manually.

#### Acceptance Criteria

1. WHEN the user asks Baybot to look at the screen, THE Vision_Agent SHALL capture the current screen state using mss and pass the image to the Vision_LLM for analysis.
2. THE Vision_Agent SHALL perform OCR on the captured image using EasyOCR or Tesseract and include the extracted text in the context sent to the Vision_LLM.
3. WHEN the user asks a question about screen content, THE Vision_Agent SHALL return a response grounded in the captured image and OCR output within 15 seconds.
4. THE Vision_Agent SHALL support region-of-interest capture, allowing the user to specify a screen region by coordinates or by naming the active window.
5. IF the Vision_LLM is unavailable, THEN THE Vision_Agent SHALL fall back to OCR-only analysis and notify the user that visual reasoning is unavailable.

---

### Requirement 13: Browser and File Automation

**User Story:** As a user, I want Baybot to automate repetitive browser and file tasks so that I can save time on routine workflows.

#### Acceptance Criteria

1. WHEN the user defines a browser automation workflow, THE Automation_Agent SHALL execute it using Playwright without requiring manual browser interaction.
2. WHEN the user creates a file-watch rule, THE Automation_Agent SHALL monitor the specified directory using watchdog and trigger the configured action when the rule condition is met.
3. WHEN the user schedules a recurring task using a cron expression, THE Automation_Agent SHALL register the task and execute it at the scheduled time.
4. WHEN an automated workflow involves deleting more than 10 files, THE Confirmation_Gate SHALL require user confirmation before THE Automation_Agent proceeds.
5. IF a Playwright step fails, THEN THE Automation_Agent SHALL retry the step once, then log the failure to the Error_Log and notify the user.

---

### Requirement 14: Gesture Control

**User Story:** As a user, I want to control Baybot and system functions with hand gestures so that I can interact without touching my keyboard or mouse.

#### Acceptance Criteria

1. WHILE the Gesture_Controller is active, THE Gesture_Controller SHALL continuously process webcam frames using OpenCV and MediaPipe to detect predefined hand gestures.
2. THE Gesture_Controller SHALL map recognised gestures to system actions including volume up/down, screen brightness up/down, media play/pause, and window management operations.
3. WHEN a gesture is recognised with confidence above the configured threshold, THE Gesture_Controller SHALL execute the mapped action within 500 ms.
4. THE Gesture_Controller SHALL support a user-defined gesture-to-action mapping stored in a local configuration file.
5. IF the webcam is unavailable, THEN THE Gesture_Controller SHALL log the failure to the Error_Log and disable gesture input without affecting other Baybot functions.

---

### Requirement 15: Proactive Behaviours

**User Story:** As a user, I want Baybot to proactively brief me and alert me to important events so that I stay informed without asking.

#### Acceptance Criteria

1. THE Baybot SHALL deliver a morning briefing at a user-configured time containing: today's calendar events, unread email count, weather summary (if network is available), and any pending reminders.
2. THE Baybot SHALL deliver an evening summary at a user-configured time containing: tasks completed, tasks pending, and a motivational closing.
3. WHEN an exam or deadline stored in the Memory_Store or Calendar_Agent is within 48 hours, THE Baybot SHALL proactively notify the user.
4. WHEN system CPU usage exceeds 90% for more than 60 seconds or available disk space falls below 5 GB, THE Baybot SHALL alert the user with a system health notification.
5. IF the user has configured a finance budget threshold, THEN WHEN total monthly spending in the Finance_Store exceeds that threshold, THE Baybot SHALL notify the user.

---

### Requirement 16: Study Mode

**User Story:** As a user, I want to activate a Study Mode so that Baybot helps me focus by removing distractions and managing my time.

#### Acceptance Criteria

1. WHEN the user activates Study_Mode, THE PC_Control_Agent SHALL close or minimise applications on a user-configured distraction list and mute system notifications.
2. WHEN Study_Mode is active, THE Baybot SHALL open the user's configured study materials (files, browser tabs, or applications).
3. WHILE Study_Mode is active, THE Pomodoro_Timer SHALL run focus intervals of 25 minutes followed by break intervals of 5 minutes, notifying the user at each transition.
4. WHERE the user has configured a custom Pomodoro interval, THE Pomodoro_Timer SHALL use the user's configured durations instead of the defaults.
5. WHEN the user deactivates Study_Mode, THE PC_Control_Agent SHALL restore the previous application and notification state.

---

### Requirement 17: Finance Tracking

**User Story:** As a user, I want Baybot to track my personal finances so that I have a clear picture of my spending without using an external service.

#### Acceptance Criteria

1. THE Finance_Store SHALL store all transactions locally in a SQLite database at a user-configured path, with no data transmitted to external services.
2. WHEN the user records a transaction by voice or text, THE Baybot SHALL parse the amount, category, and description and persist the entry to the Finance_Store.
3. THE Baybot SHALL generate a weekly spending summary grouped by category and present it to the user every Sunday at a configured time.
4. WHEN the user queries spending for a time range or category, THE Baybot SHALL query the Finance_Store and return a formatted summary within 2 seconds.
5. IF a transaction entry is missing a required field (amount or category), THEN THE Baybot SHALL prompt the user to supply the missing information before persisting the record.

---

### Requirement 18: Coding Assistance

**User Story:** As a user, I want Baybot to help me write, debug, and review code so that I can get AI assistance without sending my code to a cloud service.

#### Acceptance Criteria

1. WHEN the user requests code generation, THE Coding_Agent SHALL generate syntactically correct code in the requested language using the local LLM.
2. WHEN the user requests debugging help and provides code or an error message, THE Coding_Agent SHALL analyse the input and return a root-cause explanation and corrected code.
3. WHEN the user provides a repository path for analysis, THE Coding_Agent SHALL scan the files, identify structural issues or anti-patterns, and present a prioritised list of findings.
4. WHEN the user requests a security review of code or a repository, THE Coding_Agent SHALL identify common vulnerability classes (injection, insecure secrets, unvalidated input) and report findings with remediation suggestions.
5. THE Coding_Agent SHALL operate entirely on local files and local LLM inference, with no code transmitted to external services.

---

### Requirement 19: Privacy and Security

**User Story:** As a user, I want confidence that my data stays on my machine so that I can use Baybot for sensitive personal and professional tasks.

#### Acceptance Criteria

1. THE Baybot SHALL store all persistent data (memories, logs, credentials, finance records) on the local filesystem under `~/.baybot/`, with no data replicated to external servers without explicit user consent.
2. THE Baybot SHALL store API credentials (Gmail, Google Calendar) in an encrypted local file, and SHALL NOT store secrets in plain text.
3. WHEN Privacy_Mode is activated, THE Baybot SHALL suspend all outbound network requests, all memory writes, and all screen capture operations for the duration of the session.
4. THE Baybot SHALL provide a "forget that" command that deletes the most recent memory entry, and a "clear all memories" command that purges the entire Memory_Store after a Confirmation_Gate.
5. THE Baybot SHALL log all agent actions and API calls to `~/.baybot/logs/audit.log` for user review, retaining logs for a configurable retention period (default 30 days).

---

### Requirement 20: Error Handling and Resilience

**User Story:** As a user, I want Baybot to handle failures gracefully so that a single error does not disrupt my workflow.

#### Acceptance Criteria

1. WHEN any agent encounters a runtime error, THE Baybot SHALL retry the operation once before surfacing a human-readable error message to the user.
2. WHEN a retry fails, THE Baybot SHALL log the full error details to the Error_Log and continue operating normally for unrelated requests.
3. IF a critical dependency (Ollama, ChromaDB) fails to start, THEN THE Baybot SHALL notify the user with a clear diagnostic message and degrade gracefully by disabling the affected capability.
4. THE Baybot SHALL not terminate the main process due to an unhandled exception in any individual agent; each agent SHALL run in an isolated execution context.
5. WHEN the user reports a bug, THE Baybot SHALL provide the contents of the Error_Log and the audit log in a format suitable for issue reporting.

---

### Requirement 21: Configuration and Personalisation

**User Story:** As a user, I want to customise Baybot's behaviour so that it fits my preferences and workflow.

#### Acceptance Criteria

1. THE Baybot SHALL load its configuration from a YAML file at `~/.baybot/config.yaml` on startup, applying user-defined values for all configurable parameters.
2. WHEN the configuration file is missing or malformed, THE Baybot SHALL fall back to default values and notify the user with the path of the expected configuration file.
3. THE Baybot SHALL support runtime configuration changes via voice or text command without requiring a restart, for parameters designated as hot-reloadable.
4. THE Baybot SHALL respond to the user in the language detected from the user's input, defaulting to English if language detection is inconclusive.
5. WHERE the user has configured a custom LLM model name in the configuration file, THE Baybot SHALL use that model for inference instead of the default llama3.1:8b.

---

### Requirement 22: Confirmation Gates for High-Risk Actions

**User Story:** As a user, I want Baybot to ask for my confirmation before performing irreversible or high-impact actions so that I don't accidentally lose data or send unintended messages.

#### Acceptance Criteria

1. THE Confirmation_Gate SHALL be invoked before any of the following actions: file deletion, sending an email, system shutdown or restart, making a purchase, and any batch file operation affecting more than 10 files.
2. WHEN the Confirmation_Gate is invoked, THE Baybot SHALL clearly describe the action, its scope, and its potential impact before requesting user approval.
3. WHEN the user does not respond to a Confirmation_Gate within 30 seconds, THE Baybot SHALL cancel the pending action and notify the user.
4. IF the user responds with a negative or ambiguous confirmation, THEN THE Baybot SHALL cancel the action and return to an idle listening state.
5. THE Confirmation_Gate SHALL record each confirmed high-risk action in the audit log with a timestamp and the user's confirmation response.

---

### Requirement 23: Home Assistant Integration (Optional)

**User Story:** As a user, I want Baybot to optionally control my smart home devices so that I can manage home automation alongside my PC tasks.

#### Acceptance Criteria

1. WHERE the user has configured a Home Assistant server URL and API token, THE Baybot SHALL connect to the Home Assistant REST API to read device states and issue commands.
2. WHEN the user issues a smart home command, THE Baybot SHALL translate it to the appropriate Home Assistant service call and execute it.
3. IF the Home Assistant server is unreachable, THEN THE Baybot SHALL notify the user and not affect other Baybot functions.
4. WHILE Privacy_Mode is active, THE Baybot SHALL not send any commands to the Home Assistant API.

---

### Requirement 24: Notifications

**User Story:** As a user, I want Baybot to surface important alerts as desktop notifications so that I am informed even when I am not actively talking to it.

#### Acceptance Criteria

1. THE Baybot SHALL deliver desktop notifications using the platform's native notification system (via plyer) for: calendar reminders, system health alerts, proactive briefings, and Confirmation_Gate requests.
2. WHEN a notification is delivered, THE Baybot SHALL also log the notification content and timestamp to `~/.baybot/logs/notifications.log`.
3. WHEN the user dismisses a Confirmation_Gate notification, THE Baybot SHALL treat the dismissal as a negative confirmation and cancel the pending action.
