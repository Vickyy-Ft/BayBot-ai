#!/usr/bin/env python3
"""Baybot one-shot setup script.

Run from the project root:
    python scripts/setup.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ANSI_GREEN = "\033[92m"
ANSI_YELLOW = "\033[93m"
ANSI_RED = "\033[91m"
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"


def _ok(msg: str) -> None:
    print(f"  {ANSI_GREEN}✓{ANSI_RESET} {msg}")


def _warn(msg: str) -> None:
    print(f"  {ANSI_YELLOW}⚠{ANSI_RESET} {msg}")


def _fail(msg: str) -> None:
    print(f"  {ANSI_RED}✗{ANSI_RESET} {msg}")


def _section(title: str) -> None:
    print(f"\n{ANSI_BOLD}▸ {title}{ANSI_RESET}")


def install_base() -> None:
    _section("Installing Baybot core + base dependencies")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-e", "."],
        cwd=str(ROOT),
    )
    _ok("Core installed")


def install_extras() -> None:
    extras = ["voice", "vision", "automation", "google", "pc", "gestures", "memory", "dev"]
    for extra in extras:
        _section(f"Installing optional [{extra}] dependencies")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-e", f".[{extra}]"],
                cwd=str(ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            _ok(f"[{extra}] installed")
        except subprocess.CalledProcessError:
            _warn(f"[{extra}] install had errors — some packages may be unavailable")


def install_playwright() -> None:
    _section("Setting up Playwright (browser automation)")
    try:
        import playwright  # noqa: F401

        subprocess.check_call(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        _ok("Playwright chromium browser installed")
    except Exception:
        _warn("Playwright not available — browser automation disabled")


def check_ollama() -> None:
    _section("Checking Ollama")
    try:
        import urllib.request

        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as resp:
            if resp.status == 200:
                import json

                data = json.loads(resp.read())
                models = [m["name"] for m in data.get("models", [])]
                _ok(f"Ollama is running — models: {', '.join(models) or 'none pulled'}")
                if not models:
                    _warn("Pull a model: ollama pull llama3.1:8b")
            else:
                _warn("Ollama responded but with unexpected status")
    except Exception:
        _fail("Ollama is not running on localhost:11434")
        _warn("Start it with: ollama serve")
        _warn("Pull a model with: ollama pull llama3.1:8b")


def check_piper() -> None:
    _section("Checking Piper TTS")
    path = shutil.which("piper")
    if path:
        _ok(f"Piper found at {path}")
    else:
        _warn("Piper not on PATH — voice output disabled")
        _warn("Download from: https://github.com/rhasspy/piper/releases")
        _warn("Then set voice.piper_voice_model in ~/.baybot/config.yaml")


def ensure_config() -> None:
    _section("Ensuring default config")
    home = Path(os.path.expanduser("~/.baybot"))
    config = home / "config.yaml"
    if config.exists():
        _ok(f"Config exists at {config}")
    else:
        subprocess.check_call(
            [sys.executable, "-m", "baybot", "status"],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        _ok(f"Created default config at {config}")


def show_capabilities() -> None:
    _section("Capability matrix")
    subprocess.call([sys.executable, "-m", "baybot", "capabilities"], cwd=str(ROOT))


def main() -> None:
    print(f"\n{ANSI_BOLD}═══ Baybot Setup ═══{ANSI_RESET}\n")
    install_base()
    install_extras()
    install_playwright()
    check_ollama()
    check_piper()
    ensure_config()
    show_capabilities()
    print(f"\n{ANSI_BOLD}Setup complete.{ANSI_RESET}")
    print("  Start chatting: python -m baybot chat")
    print("  Check status:   python -m baybot status")
    print()


if __name__ == "__main__":
    main()
