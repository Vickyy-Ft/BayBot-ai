# Baybot

Baybot is a local-first personal AI operating system for Windows/Linux/macOS. The project is built so the core assistant runs immediately, while hardware-heavy or credential-heavy capabilities activate when their local packages, devices, models, and OAuth credentials are available.

- Ollama-backed local chat when `localhost:11434` is available
- Agent routing for planning, memory, coding, research, email, calendar, PC control, vision, automation, Home Assistant, and study mode
- Local SQLite memory under `~/.baybot/db/memory.sqlite`, with optional ChromaDB or FAISS embeddings
- Local finance tracking under `~/.baybot/db/finance.db`
- Confirmation gates for risky actions
- Append-only action and audit logs under `~/.baybot/logs/`
- Voice STT/TTS hooks through faster-whisper and Piper
- Wake word listener through openWakeWord
- Screen capture, OCR, and LLaVA vision analysis
- DuckDuckGo research and Playwright page automation
- Gmail and Google Calendar OAuth adapters
- Encrypted local credential storage
- Desktop notifications, health checks, briefings, daemon mode, and passive observations

## Quick Start

```powershell
cd E:\BayBot
python -m baybot status
python -m baybot ask remember I prefer concise answers
python -m baybot ask what do you remember about concise answers
python -m baybot chat
```

For one-shot confirmation flows, reuse a session id:

```powershell
python -m baybot ask --session-id setup1 study mode
python -m baybot ask --session-id setup1 YES
```

For local model responses, start Ollama and pull a model:

```powershell
ollama pull llama3.1:8b
ollama serve
```

Baybot creates its local config at:

```text
~/.baybot/config.yaml
```

Change `owner_name` there before using it daily.

## Commands

```powershell
python -m baybot status
python -m baybot capabilities
python -m baybot health
python -m baybot chat
python -m baybot daemon
python -m baybot listen
python -m baybot speak "Focus session started"
python -m baybot notify "Baybot" "This is a test"
python -m baybot store-secret home_assistant_token "<TOKEN>"
```

## Useful Requests

```text
remember my AWS notes are in D:\Notes\aws
what do you remember about AWS notes
I spent 120 on lunch
show spending summary
plan my Python study week
open notepad
search web local AI assistants
read text on my screen
summarize unread Gmail
what is on my calendar today
study mode
clear all memories
YES
```

Risky actions do not run silently. Baybot records planned, confirmed, cancelled, successful, and failed tool actions in the action ledger.

## Project Layout

```text
baybot/
  agents/          Specialist agents and local routing capabilities
  stores/          SQLite memory and finance stores
  action_ledger.py Append-only local tool/action audit trail
  config.py        Config defaults and YAML loading
  orchestrator.py  Central router, memory injection, confirmation flow
  main.py          CLI entrypoint
```

## Optional Feature Installs

```powershell
pip install -e ".[voice]"
pip install -e ".[vision]"
pip install -e ".[automation]"
pip install -e ".[google]"
pip install -e ".[memory]"
pip install -e ".[pc]"
pip install -e ".[gestures]"
```

After installing Playwright:

```powershell
python -m playwright install chromium
```

For Gmail and Calendar, place your OAuth client secret at:

```text
~/.baybot/credentials/google_client_secret.json
```

For Home Assistant, set `home_assistant.url` in `~/.baybot/config.yaml`, then store the token:

```powershell
python -m baybot store-secret home_assistant_token "<LONG_LIVED_ACCESS_TOKEN>"
```

## Tests

The core test suite uses only the Python standard library:

```powershell
python -B -m unittest discover -s tests
```
