"""
baybot.install
~~~~~~~~~~~~~~
Installation helpers: directory setup and Windows autostart registration.
"""

from .setup import run_setup
from .windows_autostart import is_registered, register, unregister

__all__ = ["run_setup", "register", "unregister", "is_registered"]
