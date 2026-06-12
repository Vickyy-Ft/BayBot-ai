"""
baybot.install.windows_autostart
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Register / unregister Baybot in the Windows autostart registry key
(HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Run).

On non-Windows platforms every public function returns False / None and
prints an informational message so calling code does not need to branch on
``sys.platform``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_REGISTRY_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_APP_NAME = "Baybot"


def _make_command() -> str:
    """Return the command string used to launch Baybot at startup."""
    return f'"{sys.executable}" -m baybot daemon'


def _startup_folder_bat() -> Path:
    """Return the path of the .bat file in the Windows Startup folder."""
    import os

    startup_dir = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    return startup_dir / "baybot_autostart.bat"


# ── Public API ────────────────────────────────────────────────────────────────

def register(use_bat_fallback: bool = False) -> bool:
    """Add Baybot to the Windows autostart registry.

    Parameters
    ----------
    use_bat_fallback:
        When *True*, also write a ``.bat`` file to the Startup folder as a
        secondary fallback in case the registry entry is blocked by policy.

    Returns
    -------
    bool
        *True* on success, *False* on failure or when not running on Windows.
    """
    if sys.platform != "win32":
        logger.info("Autostart registration is only supported on Windows.")
        return False

    import winreg  # type: ignore[import]  # stdlib on Windows only

    cmd = _make_command()
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            _REGISTRY_KEY,
            0,
            winreg.KEY_SET_VALUE,
        )
        with key:
            winreg.SetValueEx(key, _APP_NAME, 0, winreg.REG_SZ, cmd)
        logger.info("Registered Baybot autostart: %s", cmd)
    except OSError as exc:
        logger.error("Failed to write registry key: %s", exc)
        return False

    if use_bat_fallback:
        _write_bat_fallback(cmd)

    return True


def unregister() -> bool:
    """Remove the Baybot autostart entry.

    Returns
    -------
    bool
        *True* if the entry was removed (or did not exist),
        *False* on error or non-Windows.
    """
    if sys.platform != "win32":
        logger.info("Autostart removal is only supported on Windows.")
        return False

    import winreg  # type: ignore[import]

    removed_registry = False
    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            _REGISTRY_KEY,
            0,
            winreg.KEY_SET_VALUE,
        )
        with key:
            try:
                winreg.DeleteValue(key, _APP_NAME)
                removed_registry = True
                logger.info("Removed Baybot autostart registry entry.")
            except FileNotFoundError:
                removed_registry = True  # already absent
    except OSError as exc:
        logger.error("Failed to open registry key for removal: %s", exc)
        return False

    # Also remove the .bat fallback if present
    bat = _startup_folder_bat()
    if bat.exists():
        try:
            bat.unlink()
            logger.info("Removed Baybot startup bat: %s", bat)
        except OSError as exc:
            logger.warning("Could not remove startup bat: %s", exc)

    return removed_registry


def is_registered() -> bool:
    """Return *True* if the Baybot autostart registry entry exists.

    Always returns *False* on non-Windows platforms without raising.
    """
    if sys.platform != "win32":
        return False

    import winreg  # type: ignore[import]

    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            _REGISTRY_KEY,
            0,
            winreg.KEY_READ,
        )
        with key:
            try:
                winreg.QueryValueEx(key, _APP_NAME)
                return True
            except FileNotFoundError:
                return False
    except OSError:
        return False


# ── Internal helpers ──────────────────────────────────────────────────────────

def _write_bat_fallback(cmd: str) -> None:
    """Write a .bat launcher to the Windows Startup folder."""
    bat = _startup_folder_bat()
    try:
        bat.parent.mkdir(parents=True, exist_ok=True)
        bat.write_text(f"@echo off\r\n{cmd}\r\n", encoding="utf-8")
        logger.info("Wrote Startup folder fallback: %s", bat)
    except OSError as exc:
        logger.warning("Could not write startup bat: %s", exc)
