from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

# pyrefly: ignore [missing-import]
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .main import _build
from .models import UserRequest

logger = logging.getLogger(__name__)

app = FastAPI(title="BayBot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development, allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Baybot orchestrator globally
try:
    paths, config, orchestrator = _build()
except Exception as e:
    logger.error(f"Failed to initialize BayBot orchestrator: {e}")
    paths, config, orchestrator = None, None, None


class ChatRequest(BaseModel):
    text: str
    session_id: str | None = None


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not orchestrator:
        return JSONResponse(status_code=500, content={"error": "Orchestrator not initialized."})
    
    session_id = req.session_id or str(uuid4())
    user_request = UserRequest(text=req.text, session_id=session_id, source="web")
    result = orchestrator.handle(user_request)
    
    response_data = {
        "content": result.content,
        "agent": result.agent,
        "session_id": session_id,
        "error": result.error,
        "ok": result.ok
    }
    
    # If there's a pending action, include it so the UI can show it
    if request_session_pending := orchestrator._pending.get(session_id):
        response_data["pending_action"] = {
            "type": request_session_pending.action.type,
            "description": request_session_pending.action.description,
        }
        
    return response_data


@app.get("/api/status")
async def status():
    if not orchestrator:
        return JSONResponse(status_code=500, content={"error": "Orchestrator not initialized."})
    return orchestrator.status()


@app.get("/api/ledger")
async def ledger():
    if not orchestrator:
        return JSONResponse(status_code=500, content={"error": "Orchestrator not initialized."})
    return {"ledger": orchestrator.ledger.summarize_recent(limit=20)}


@app.get("/api/history/{session_id}")
async def history(session_id: str):
    if not orchestrator:
        return JSONResponse(status_code=500, content={"error": "Orchestrator not initialized."})
    messages = orchestrator._history.get(session_id, [])
    return {"messages": [{"role": m.role, "content": m.content} for m in messages]}


# Mount static files for the React UI
ui_path = Path(__file__).resolve().parents[1] / "ui" / "dist"
if ui_path.exists():
    app.mount("/", StaticFiles(directory=str(ui_path), html=True), name="ui")
else:
    @app.get("/")
    async def index():
        return JSONResponse(content={
            "message": "BayBot API is running, but the React UI is not built. "
                       "Please run `npm install` and `npm run build` in the `ui/` directory."
        })
