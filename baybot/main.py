from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from uuid import uuid4

from .config import load_config
from .models import UserRequest
from .orchestrator import build_orchestrator
from .paths import get_paths
from .services.credentials import CredentialStore
from .services.optional import capability_matrix
from .services.system_health import SystemHealthService

# ── ANSI helpers (no dependency) ─────────────────────────────────────────────

_SUPPORTS_COLOR = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _SUPPORTS_COLOR else text

def _bold(t: str) -> str:   return _c("1", t)
def _dim(t: str) -> str:    return _c("2", t)
def _green(t: str) -> str:  return _c("92", t)
def _cyan(t: str) -> str:   return _c("96", t)
def _yellow(t: str) -> str: return _c("93", t)
def _red(t: str) -> str:    return _c("91", t)
def _magenta(t: str) -> str: return _c("95", t)

# ── Builder ──────────────────────────────────────────────────────────────────

def _build():
    paths = get_paths()
    paths.ensure()
    config = load_config(paths)
    return paths, config, build_orchestrator(paths, config)


# ── Commands ─────────────────────────────────────────────────────────────────

def print_status() -> int:
    paths, config, orchestrator = _build()
    status = orchestrator.status()
    print(_bold("Baybot status"))
    print(f"  {_dim('home:')}      {paths.home}")
    print(f"  {_dim('config:')}    {paths.config}")
    print(f"  {_dim('owner:')}     {config.owner_name}")
    print(f"  {_dim('model:')}     {config.llm.model}")
    ollama = _green("available") if status["ollama"] else _red("not reachable")
    print(f"  {_dim('ollama:')}    {ollama}")
    privacy = _yellow("on") if status["privacy_mode"] else _dim("off")
    print(f"  {_dim('privacy:')}   {privacy}")
    print(f"  {_dim('memory:')}    {status['memory_backend']}")
    notif = _green("on") if status["notifications"] else _dim("off")
    print(f"  {_dim('notify:')}    {notif}")
    wake = _green("on") if status["wake_word_enabled"] else _dim("off")
    print(f"  {_dim('wake word:')} {wake}")
    print(f"  {_dim('agents:')}    {', '.join(status['agents'])}")
    insights = status.get("passive_insights") or []
    if insights:
        print(f"  {_dim('insights:')}")
        for insight in insights:
            print(f"    - {insight}")
    return 0


def ask_once(text: str, *, session_id: str | None = None) -> int:
    _, _, orchestrator = _build()
    result = orchestrator.handle(
        UserRequest(text=text, session_id=session_id or str(uuid4()), source="text")
    )
    if result.error:
        print(_red(f"baybot> {result.content}"))
    else:
        print(f"{_cyan('baybot>')} {result.content}")
    return 1 if result.error else 0


def chat() -> int:
    paths, config, orchestrator = _build()
    session_id = str(uuid4())
    print(_bold("Baybot text console.") + " Type " + _cyan("/help") + " for commands, " + _cyan("/exit") + " to quit.")
    print(f"  {_dim('config:')} {paths.config}  {_dim('session:')} {session_id[:8]}")
    print()
    while True:
        try:
            text = input(_green("you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not text:
            continue
        lowered = text.lower()
        if lowered in {"/exit", "/quit"}:
            return 0
        if lowered == "/help":
            print(_bold("  Commands:"))
            print(f"    {_cyan('/status')}    Show Ollama & agent status")
            print(f"    {_cyan('/ledger')}    Show recent action log")
            print(f"    {_cyan('/privacy on|off')}  Toggle privacy mode")
            print(f"    {_cyan('/history')}   Show conversation context size")
            print(f"    {_cyan('/exit')}      Quit")
            print(_bold("  Try:"))
            print(f"    {_dim('remember I prefer concise answers')}")
            print(f"    {_dim('I spent 120 on lunch')}")
            print(f"    {_dim('plan my Python study week')}")
            print(f"    {_dim('search web local AI assistants')}")
            continue
        if lowered == "/status":
            status = orchestrator.status()
            ollama = _green("available") if status["ollama"] else _red("not reachable")
            print(f"  Ollama: {ollama}")
            privacy = _yellow("on") if status["privacy_mode"] else _dim("off")
            print(f"  Privacy: {privacy}")
            print(f"  Agents: {', '.join(status['agents'])}")
            continue
        if lowered == "/ledger":
            print(orchestrator.ledger.summarize_recent())
            continue
        if lowered == "/history":
            hist = orchestrator._history.get(session_id, [])
            print(f"  Session history: {len(hist)} messages")
            continue
        if lowered == "/privacy on":
            config.privacy.mode = True
            print(_yellow("  Privacy mode on for this session."))
            continue
        if lowered == "/privacy off":
            config.privacy.mode = False
            print(_dim("  Privacy mode off for this session."))
            continue

        result = orchestrator.handle(UserRequest(text=text, session_id=session_id, source="text"))
        agent_tag = _dim(f"[{result.agent}]") if result.agent != "ORCHESTRATOR" else ""
        if result.error:
            print(f"{_red('baybot>')} {agent_tag} {result.content}")
        else:
            print(f"{_cyan('baybot>')} {agent_tag} {result.content}")
        print()


def capabilities() -> int:
    print(_bold("Baybot capability matrix\n"))
    for item in capability_matrix():
        if item.available:
            marker = _green("YES")
        else:
            marker = _red(" NO")
        print(f"  {marker}  {item.name:35s} {_dim(item.detail)}")
    return 0


def health() -> int:
    snapshot = SystemHealthService().snapshot()
    print(_bold("System health"))
    for key, value in snapshot.items():
        print(f"  {_dim(key + ':')} {value}")
    return 0


def listen_once() -> int:
    _, _, orchestrator = _build()
    try:
        text = orchestrator.voice.listen_once()
    except Exception as exc:
        print(_red(f"Voice listen failed: {exc}"))
        return 1
    print(text)
    return 0


def speak(text: str) -> int:
    _, _, orchestrator = _build()
    try:
        path = orchestrator.voice.speak(text)
    except Exception as exc:
        print(_red(f"TTS failed: {exc}"))
        return 1
    print(f"Spoken. Audio saved to {path}")
    return 0


def notify(title: str, body: str) -> int:
    _, _, orchestrator = _build()
    sent = orchestrator.notifications.send(title, body, tag="cli")
    print("Notification sent." if sent else "Notification logged; desktop notifier unavailable.")
    return 0


def store_secret(name: str, value: str) -> int:
    paths = get_paths()
    paths.ensure()
    CredentialStore(paths.credentials).set_text(name, value)
    print(_green(f"Stored encrypted secret: {name}"))
    return 0


def reauth(service: str) -> int:
    """Delete a stored OAuth token so the next request triggers a fresh login.

    Supported service names: gmail, calendar, drive
    (These map to the token names in config.google.*)
    """
    paths = get_paths()
    paths.ensure()
    config = load_config(paths)
    store = CredentialStore(paths.credentials)

    token_map = {
        "gmail":    config.google.gmail_token_name,
        "calendar": config.google.calendar_token_name,
        "drive":    config.google.drive_token_name,
        "all":      None,  # handled below
    }

    if service not in token_map:
        print(_red(f"Unknown service '{service}'. Choose from: gmail, calendar, drive, all"))
        return 1

    if service == "all":
        for svc_name, token_name in [
            ("gmail",    config.google.gmail_token_name),
            ("calendar", config.google.calendar_token_name),
            ("drive",    config.google.drive_token_name),
        ]:
            deleted = store.delete(token_name)
            status = _green("deleted") if deleted else _dim("not found")
            print(f"  {svc_name:10s} token  →  {status}")
        print(_green("\nAll Google tokens cleared. Next request will trigger re-authentication."))
    else:
        token_name = token_map[service]
        deleted = store.delete(token_name)
        if deleted:
            print(_green(f"Cleared {service} token ('{token_name}')."))
            print(f"Next time you use {service} BayBot will open a browser to log in.")
        else:
            print(_yellow(f"No stored token found for {service} ('{token_name}'). Nothing to clear."))

    return 0


def show_logs(lines: int = 30) -> int:
    paths = get_paths()
    for label, path in [("errors", paths.error_log), ("actions", paths.action_log)]:
        if not path.exists():
            print(_dim(f"  No {label} log yet."))
            continue
        print(_bold(f"\n{label.title()} log (last {lines} lines):"))
        all_lines = path.read_text(encoding="utf-8").splitlines()
        for line in all_lines[-lines:]:
            print(f"  {_dim(line)}")
    return 0


def setup_wizard() -> int:
    import subprocess
    script = Path(__file__).resolve().parents[1] / "scripts" / "setup.py"
    if not script.exists():
        print(_red(f"Setup script not found at {script}"))
        return 1
    return subprocess.call([sys.executable, str(script)])


def daemon() -> int:
    _, config, orchestrator = _build()

    # ── Optional GUI overlay ──────────────────────────────────────────────────
    overlay = None
    if config.gui.enabled:
        try:
            from baybot.gui import BaybotOverlay

            def _on_gui_submit(text: str) -> None:
                """Handle user text typed into the overlay input field."""
                from uuid import uuid4
                result = orchestrator.handle(
                    UserRequest(text=text, session_id=str(uuid4()), source="text")
                )
                overlay.add_message("assistant", result.content)  # type: ignore[union-attr]
                overlay.set_status("idle")  # type: ignore[union-attr]

            overlay = BaybotOverlay(on_submit=_on_gui_submit)
            overlay.start()
            print(_green("GUI overlay started."))
        except Exception as exc:
            print(_yellow(f"GUI overlay unavailable: {exc}"))
            overlay = None

    def morning() -> str:
        content = orchestrator.handle(UserRequest("morning briefing", str(uuid4()))).content
        if overlay:
            overlay.add_message("assistant", content)
        return content

    def evening() -> str:
        content = orchestrator.handle(UserRequest("evening summary", str(uuid4()))).content
        if overlay:
            overlay.add_message("assistant", content)
        return content

    def wake_detected() -> None:
        session_id = str(uuid4())
        orchestrator.notifications.send("Baybot", "Wake word detected.", tag="wake_word")
        if overlay:
            overlay.set_status("listening")
        try:
            text = orchestrator.voice.listen_once()
            if overlay:
                overlay.add_message("user", text)
                overlay.set_status("thinking")
            result = orchestrator.handle(UserRequest(text, session_id=session_id, source="voice"))
            if overlay:
                overlay.add_message("assistant", result.content)
                overlay.set_status("speaking")
            orchestrator.notifications.send("Baybot response", result.content[:240], tag="voice")
            try:
                orchestrator.voice.speak(result.content)
            except Exception:
                pass
            if overlay:
                overlay.set_status("idle")
        except Exception as exc:
            orchestrator.notifications.send("Baybot voice error", str(exc), tag="error")
            if overlay:
                overlay.set_status("error")

    orchestrator.scheduler.set_callback("morning", morning)
    orchestrator.scheduler.set_callback("evening", evening)
    orchestrator.scheduler.start()

    if config.wake_word.enabled:
        orchestrator.wake_word.on_detection(wake_detected)
        try:
            orchestrator.wake_word.start()
            print(_green("Wake word listener started."))
        except Exception as exc:
            print(_yellow(f"Wake word unavailable: {exc}"))

    if config.gestures.enabled:
        def on_gesture(gesture: str, confidence: float) -> None:
            action = None
            if gesture == "open_palm_up":
                action = config.gestures.open_palm
            elif gesture == "closed_fist":
                action = config.gestures.closed_fist
            elif gesture == "two_fingers_right":
                action = config.gestures.two_fingers
            
            if action == "wake_word":
                wake_detected()
            elif action:
                orchestrator.handle(UserRequest(action, str(uuid4()), source="gesture"))

        try:
            from baybot.services.gestures import GestureController
            gc = GestureController(on_gesture)
            gc.start()
            print(_green("Gesture controller started."))
        except Exception as exc:
            print(_yellow(f"Gestures unavailable: {exc}"))

    print(_bold("Baybot daemon running.") + " Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        orchestrator.scheduler.stop()
        orchestrator.wake_word.stop()
        print()
        print("Baybot daemon stopped.")
        return 0


def run_web(host: str = "127.0.0.1", port: int = 8000) -> int:
    """Launch the FastAPI server for the React web UI."""
    try:
        import uvicorn
    except ImportError:
        print(_red("FastAPI/Uvicorn is not installed. Run: pip install -e .[web]"))
        return 1
    
    import sys
    if sys.platform == "win32":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    print(_bold(f"Starting BayBot web API on http://{host}:{port} ..."))
    uvicorn.run("baybot.api:app", host=host, port=port, log_level="info")
    return 0


def gui_launch() -> int:
    """Launch the GUI overlay standalone (for testing / manual use)."""
    _, _, orchestrator = _build()

    try:
        from baybot.gui import BaybotOverlay
    except ImportError:
        print(_red("tkinter is not available in this environment."))
        return 1

    session_id_holder: list[str] = []

    def _on_submit(text: str) -> None:
        from uuid import uuid4
        if not session_id_holder:
            session_id_holder.append(str(uuid4()))
        result = orchestrator.handle(
            UserRequest(text=text, session_id=session_id_holder[0], source="text")
        )
        overlay.add_message("assistant", result.content)
        overlay.set_status("idle")

    overlay = BaybotOverlay(on_submit=_on_submit)
    overlay.start()
    overlay.add_message("assistant", "Baybot overlay ready. Type a message below.")

    print(_bold("Baybot GUI overlay running.") + " Close the window or press Ctrl+C to stop.")
    try:
        import time
        while overlay._running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        overlay.stop()
    return 0


# ── Install / autostart commands ──────────────────────────────────────────────

def cmd_install(autostart: bool = False) -> int:
    """Run first-time setup and optionally register autostart."""
    from .install.setup import run_setup
    from .install.windows_autostart import register as _register

    result = run_setup()

    if autostart:
        ok = _register()
        if ok:
            print(_green("Autostart registered successfully."))
        else:
            print(_yellow("Autostart registration skipped (Windows only or failed)."))
    else:
        try:
            answer = input("Register Baybot to start automatically with Windows? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        if answer in {"y", "yes"}:
            ok = _register()
            if ok:
                print(_green("Autostart registered successfully."))
            else:
                print(_yellow("Autostart registration skipped (Windows only or failed)."))

    return 0


def cmd_autostart(action: str) -> int:
    """Manage Windows autostart registration.

    action must be one of: enable, disable, status.
    """
    from .install.windows_autostart import (
        is_registered as _is_registered,
        register as _register,
        unregister as _unregister,
    )

    if action == "enable":
        ok = _register()
        if ok:
            print(_green("Baybot autostart enabled."))
        else:
            print(_red("Failed to enable autostart (Windows only or permission denied)."))
        return 0 if ok else 1

    if action == "disable":
        ok = _unregister()
        if ok:
            print(_green("Baybot autostart disabled."))
        else:
            print(_red("Failed to disable autostart."))
        return 0 if ok else 1

    if action == "status":
        registered = _is_registered()
        if registered:
            print(_green("Autostart: ENABLED"))
        else:
            print(_dim("Autostart: not registered"))
        return 0

    print(_red(f"Unknown autostart action: {action!r}. Use --enable, --disable, or --status."))
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Baybot local-first AI OS")
    subparsers = parser.add_subparsers(dest="command")

    ask_parser = subparsers.add_parser("ask", help="Send one request to Baybot")
    ask_parser.add_argument("--session-id", help="Reuse a session id for confirmation flows")
    ask_parser.add_argument("text", nargs="+", help="Request text")

    subparsers.add_parser("chat", help="Start the text console")
    subparsers.add_parser("status", help="Show local Baybot status")
    subparsers.add_parser("capabilities", help="Show optional dependency capability status")
    subparsers.add_parser("health", help="Show system health snapshot")
    subparsers.add_parser("listen", help="Record and transcribe one voice request")
    subparsers.add_parser("daemon", help="Run scheduler and optional wake-word listener")
    subparsers.add_parser("gui",    help="Launch the GUI overlay (requires display)")
    
    web_parser = subparsers.add_parser("web", help="Launch the FastAPI web server for the React UI")
    web_parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind to")
    web_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")

    subparsers.add_parser("setup", help="Run the one-shot setup wizard")
    subparsers.add_parser("logs", help="Show recent error and action logs")

    speak_parser = subparsers.add_parser("speak", help="Speak text through Piper")
    speak_parser.add_argument("text", nargs="+")

    notify_parser = subparsers.add_parser("notify", help="Send/log a desktop notification")
    notify_parser.add_argument("title")
    notify_parser.add_argument("body", nargs="+")

    secret_parser = subparsers.add_parser("store-secret", help="Store an encrypted local secret")
    secret_parser.add_argument("name")
    secret_parser.add_argument("value")

    reauth_parser = subparsers.add_parser(
        "reauth",
        help="Clear a stored Google OAuth token to force re-authentication",
    )
    reauth_parser.add_argument(
        "service",
        choices=["gmail", "calendar", "drive", "all"],
        help="Which Google service to re-authenticate (or 'all')",
    )

    # ── Install subcommand ────────────────────────────────────────────────────
    install_parser = subparsers.add_parser(
        "install",
        help="Run first-time setup (create dirs, write default config, check Ollama)",
    )
    install_parser.add_argument(
        "--autostart",
        action="store_true",
        help="Automatically register Baybot to start with Windows (skips interactive prompt)",
    )

    # ── Autostart subcommand ──────────────────────────────────────────────────
    autostart_parser = subparsers.add_parser(
        "autostart",
        help="Manage Windows autostart registration",
    )
    autostart_group = autostart_parser.add_mutually_exclusive_group(required=True)
    autostart_group.add_argument(
        "--enable",
        dest="autostart_action",
        action="store_const",
        const="enable",
        help="Register Baybot to start automatically with Windows",
    )
    autostart_group.add_argument(
        "--disable",
        dest="autostart_action",
        action="store_const",
        const="disable",
        help="Remove the Baybot autostart entry",
    )
    autostart_group.add_argument(
        "--status",
        dest="autostart_action",
        action="store_const",
        const="status",
        help="Check whether autostart is registered",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "status":
        return print_status()
    if args.command == "ask":
        return ask_once(" ".join(args.text), session_id=args.session_id)
    if args.command == "capabilities":
        return capabilities()
    if args.command == "health":
        return health()
    if args.command == "listen":
        return listen_once()
    if args.command == "speak":
        return speak(" ".join(args.text))
    if args.command == "notify":
        return notify(args.title, " ".join(args.body))
    if args.command == "store-secret":
        return store_secret(args.name, args.value)
    if args.command == "reauth":
        return reauth(args.service)
    if args.command == "daemon":
        return daemon()
    if args.command == "web":
        return run_web(host=args.host, port=args.port)
    if args.command == "gui":
        return gui_launch()
    if args.command == "setup":
        return setup_wizard()
    if args.command == "logs":
        return show_logs()
    if args.command == "install":
        return cmd_install(autostart=getattr(args, "autostart", False))
    if args.command == "autostart":
        return cmd_autostart(args.autostart_action)
    if args.command == "chat" or args.command is None:
        return chat()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
