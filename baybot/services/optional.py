from __future__ import annotations

import importlib
import shutil
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CapabilityStatus:
    name: str
    available: bool
    detail: str


def optional_import(module_name: str) -> tuple[Any | None, str | None]:
    try:
        return importlib.import_module(module_name), None
    except Exception as exc:
        return None, str(exc)


def capability_matrix() -> list[CapabilityStatus]:
    modules = {
        "voice.stt.faster_whisper": "faster_whisper",
        "voice.audio.sounddevice": "sounddevice",
        "voice.wake_word.openwakeword": "openwakeword",
        "tts.piper_executable": "piper",
        "memory.chromadb": "chromadb",
        "memory.faiss": "faiss",
        "memory.mem0": "mem0",
        "automation.playwright": "playwright",
        "automation.watchdog": "watchdog",
        "vision.mss": "mss",
        "vision.pillow": "PIL",
        "vision.easyocr": "easyocr",
        "vision.pytesseract": "pytesseract",
        "pc.pyautogui": "pyautogui",
        "pc.brightness": "screen_brightness_control",
        "notifications.plyer": "plyer",
        "google.api_client": "googleapiclient",
        "google.oauth": "google_auth_oauthlib",
        "gestures.opencv": "cv2",
        "gestures.mediapipe": "mediapipe",
        "system.psutil": "psutil",
    }
    statuses: list[CapabilityStatus] = []
    for name, module in modules.items():
        if name == "tts.piper_executable":
            path = shutil.which("piper")
            statuses.append(
                CapabilityStatus(
                    name=name,
                    available=path is not None,
                    detail=path or "piper executable not found on PATH",
                )
            )
        else:
            _, error = optional_import(module)
            statuses.append(
                CapabilityStatus(
                    name=name,
                    available=error is None,
                    detail="installed" if error is None else error,
                )
            )
    return statuses
