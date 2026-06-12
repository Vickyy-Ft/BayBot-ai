# Baybot Setup Guide

Complete instructions for activating every optional feature, including Google OAuth (Gmail + Calendar), voice, vision, and web automation.

---

## Quick Start (Core Features — No Extras Needed)

```powershell
cd E:\BayBot
pip install -e .
python -m baybot status
python -m baybot chat
```

Core features that work immediately (Ollama required for chat):
- Memory storage and recall
- Finance expense logging
- PC control (open apps, volume, screenshots)
- Research (DuckDuckGo search, Wikipedia)
- Coding assistant
- Planning
- Study mode (Pomodoro timer)
- Action ledger / audit trail

---

## Ollama Setup (Required for AI responses)

1. **Download Ollama**: https://ollama.com/download
2. **Install and start**:
   ```powershell
   ollama serve
   ```
3. **Pull a model** (one of these):
   ```powershell
   ollama pull llama3.1:8b          # recommended, ~4.7 GB
   ollama pull mistral:7b           # alternative, ~4.1 GB
   ollama pull phi3:mini            # lightweight, ~2.3 GB
   ```
4. **For vision features**, pull a vision model:
   ```powershell
   ollama pull llava:13b            # for screen analysis
   ```
5. **Test it**:
   ```powershell
   python -m baybot ask "hello, who are you?"
   ```

---

## Voice Input/Output

### faster-whisper (Speech-to-Text)

```powershell
pip install -e ".[voice]"
```

Test:
```powershell
python -m baybot listen          # records 8s from mic → transcribes
```

### Piper TTS (Text-to-Speech)

Piper is a fast local neural TTS engine.

**Option A — Piper auto-download (recommended)**

Baybot will automatically download the English voice model (`en_US-lessac-medium`) on first use. Just run:
```powershell
python -m baybot speak "Hello, I am Baybot"
```

**Option B — Manual Piper install**

1. Download Piper from: https://github.com/rhasspy/piper/releases
   - For Windows: `piper_windows_amd64.zip`
2. Extract to `C:\piper\` (or any folder on your PATH)
3. Download a voice model: https://huggingface.co/rhasspy/piper-voices
   - Recommended: `en_US-lessac-medium.onnx` + `en_US-lessac-medium.onnx.json`
4. Place both model files in `~/.baybot/models/piper/`
5. Update `~/.baybot/config.yaml`:
   ```yaml
   voice:
     piper_executable: C:\piper\piper.exe
     piper_voice_model: C:\Users\YourName\.baybot\models\piper\en_US-lessac-medium.onnx
   ```

Test:
```powershell
python -m baybot speak "Baybot voice is working"
```

### Wake Word ("Hey Baybot")

```powershell
pip install -e ".[voice]"
```

Enable in `~/.baybot/config.yaml`:
```yaml
wake_word:
  enabled: true
  model: hey_baybot
  threshold: 0.6
```

Start the daemon with wake word:
```powershell
python -m baybot daemon
```

---

## Google OAuth (Gmail + Calendar)

### Step 1 — Create a Google Cloud Project

1. Go to https://console.cloud.google.com/
2. Click **New Project** → name it "Baybot"
3. Select your new project

### Step 2 — Enable APIs

1. Go to **APIs & Services → Library**
2. Search and enable **Gmail API** → Enable
3. Search and enable **Google Calendar API** → Enable

### Step 3 — Configure OAuth Consent Screen

1. Go to **APIs & Services → OAuth consent screen**
2. Select **External** (unless you have a Google Workspace)
3. Fill in:
   - App name: `Baybot`
   - User support email: your Gmail
   - Developer contact: your Gmail
4. Click **Save and Continue**
5. On **Scopes** → click **Add or Remove Scopes**:
   - Add: `https://www.googleapis.com/auth/gmail.modify`
   - Add: `https://www.googleapis.com/auth/calendar`
6. Click **Save and Continue**
7. On **Test users** → Add your Gmail address
8. Click **Save and Continue** → Back to Dashboard

### Step 4 — Create OAuth 2.0 Credentials

1. Go to **APIs & Services → Credentials**
2. Click **Create Credentials → OAuth client ID**
3. Application type: **Desktop app**
4. Name: `Baybot Desktop`
5. Click **Create**
6. Click **Download JSON**
7. Rename the downloaded file to `google_client_secret.json`
8. Move it to: `~/.baybot/credentials/google_client_secret.json`
   ```powershell
   # Windows PowerShell
   Move-Item "$env:USERPROFILE\Downloads\client_secret_*.json" "$env:USERPROFILE\.baybot\credentials\google_client_secret.json"
   ```

### Step 5 — Install Google packages and Authorize

```powershell
pip install -e ".[google]"
```

First use triggers an OAuth browser flow:
```powershell
python -m baybot ask "check my inbox"
```

A browser window opens → sign in → grant permissions → tokens are saved encrypted locally.

### Step 6 — Test

```powershell
python -m baybot ask "show unread emails"
python -m baybot ask "what's on my calendar today"
python -m baybot ask "schedule Team meeting tomorrow at 2pm for 1 hour"
```

---

## Vision (Screen Capture + OCR)

```powershell
pip install -e ".[vision]"
```

For OCR, install Tesseract:
1. Download from: https://github.com/UB-Mannheim/tesseract/wiki
2. Install to `C:\Program Files\Tesseract-OCR\`
3. Add to PATH or set in environment

Test:
```powershell
python -m baybot ask "take a screenshot"
python -m baybot ask "read text on my screen"
python -m baybot ask "what's on my screen?"
```

---

## Browser Automation (Playwright)

```powershell
pip install -e ".[automation]"
python -m playwright install chromium
```

Test:
```powershell
python -m baybot ask "scrape https://example.com"
python -m baybot ask "search web latest Python news"
```

---

## PC Control

```powershell
pip install -e ".[pc]"
```

Enables:
- Volume control: `volume up`, `volume down`
- Brightness control: `brightness up 20`
- System health with CPU/battery: `python -m baybot health`

---

## Gesture Control

```powershell
pip install -e ".[gestures]"
```

Requires a working webcam. Gestures map to commands:
- **Open palm** → wake Baybot
- **Closed fist** → cancel
- **Two fingers right** → next

---

## Vector Memory (ChromaDB / FAISS)

```powershell
pip install -e ".[memory]"
```

Update `~/.baybot/config.yaml`:
```yaml
memory:
  backend: chroma    # or: faiss
```

Pull the embedding model:
```powershell
ollama pull nomic-embed-text
```

---

## Desktop Notifications

```powershell
pip install plyer
```

Test:
```powershell
python -m baybot notify "Baybot" "Notifications are working!"
```

---

## Privacy Mode

Toggle anytime during chat:
```
/privacy on     # Stop storing any interactions
/privacy off    # Resume normal memory
```

Or permanently in `~/.baybot/config.yaml`:
```yaml
privacy:
  mode: true
```

---

## Config Reference (`~/.baybot/config.yaml`)

```yaml
owner_name: YourName          # Baybot addresses you by this

llm:
  model: llama3.1:8b          # Ollama model for chat
  vision_model: llava:13b     # For screen analysis
  base_url: http://localhost:11434
  timeout_s: 30

memory:
  backend: sqlite             # sqlite | chroma | faiss
  top_k: 5                    # memories returned per query
  recency_boost_days: 7

schedule:
  morning_briefing: "07:00"
  evening_summary: "18:00"

voice:
  stt_model: base.en          # Whisper model size
  record_seconds: 8
  piper_voice_model: ""       # auto-downloaded if blank

wake_word:
  enabled: false
  threshold: 0.6

privacy:
  mode: false

notifications:
  enabled: true
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Ollama is not reachable` | Run `ollama serve` in a separate terminal |
| `No model found` | Run `ollama pull llama3.1:8b` |
| `Gmail service not configured` | Complete Google OAuth steps above |
| `Voice listen failed` | Install `pip install -e ".[voice]"` and check microphone |
| `Piper failed` | Download Piper or let Baybot auto-download the model |
| `Screenshot needs Pillow` | Run `pip install -e ".[vision]"` |
| Capability check | Run `python -m baybot capabilities` |

---

## All Commands Reference

```powershell
python -m baybot chat                          # Interactive chat (recommended)
python -m baybot ask "your question"           # One-shot ask
python -m baybot status                        # Show config & Ollama status
python -m baybot capabilities                  # Show installed vs missing deps
python -m baybot health                        # CPU, battery, disk
python -m baybot listen                        # Record voice → transcribe
python -m baybot speak "text"                  # Text to speech
python -m baybot notify "Title" "Body"         # Desktop notification
python -m baybot daemon                        # Background mode (briefings + wake word)
python -m baybot logs                          # Show recent error log
python -m baybot setup                         # Run setup wizard
python -m baybot store-secret token_name val   # Store encrypted credential
```
