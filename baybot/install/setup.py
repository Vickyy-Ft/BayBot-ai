"""
baybot.install.setup
~~~~~~~~~~~~~~~~~~~~~
First-run setup: creates the ``~/.baybot/`` directory structure, writes the
default ``config.yaml`` if it is absent, and verifies that Ollama is reachable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

_OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


class SetupResult(NamedTuple):
    home: Path
    dirs_created: list[Path]
    config_written: bool
    ollama_reachable: bool


def run_setup(home: Path | None = None) -> SetupResult:
    """Create the Baybot directory layout and seed the default config.

    Parameters
    ----------
    home:
        Override the Baybot home directory.  Defaults to ``~/.baybot/``
        (respects the ``BAYBOT_HOME`` environment variable).

    Returns
    -------
    SetupResult
        A named tuple describing what was done.
    """
    if home is None:
        home = Path(os.path.expandvars(os.path.expanduser(
            os.environ.get("BAYBOT_HOME", "~/.baybot")
        )))

    dirs_created: list[Path] = []

    # ── Create directory layout ───────────────────────────────────────────────
    required_dirs = [
        home,
        home / "logs",
        home / "db",
        home / "db" / "chroma",
        home / "db" / "faiss",
        home / "credentials",
    ]
    for directory in required_dirs:
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            dirs_created.append(directory)
            logger.info("Created directory: %s", directory)

    # ── Write default config if absent ────────────────────────────────────────
    config_path = home / "config.yaml"
    config_written = False
    if not config_path.exists():
        from baybot.config import DEFAULT_CONFIG_TEXT

        config_path.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")
        config_written = True
        logger.info("Wrote default config: %s", config_path)

    # ── Check Ollama reachability ─────────────────────────────────────────────
    ollama_reachable = _check_ollama()

    # ── Print summary ─────────────────────────────────────────────────────────
    _print_summary(home, dirs_created, config_written, ollama_reachable, config_path)

    return SetupResult(
        home=home,
        dirs_created=dirs_created,
        config_written=config_written,
        ollama_reachable=ollama_reachable,
    )


def _check_ollama() -> bool:
    """Try to reach the local Ollama API and return *True* on success."""
    try:
        import urllib.request

        req = urllib.request.urlopen(_OLLAMA_TAGS_URL, timeout=3)  # noqa: S310
        return req.status == 200
    except Exception as exc:  # noqa: BLE001
        logger.debug("Ollama not reachable: %s", exc)
        return False


def _print_summary(
    home: Path,
    dirs_created: list[Path],
    config_written: bool,
    ollama_reachable: bool,
    config_path: Path,
) -> None:
    """Print a human-readable setup summary to stdout."""
    print("\n── Baybot Setup ──────────────────────────────────────────────────")
    print(f"  Home directory : {home}")

    if dirs_created:
        print("  Directories created:")
        for d in dirs_created:
            print(f"    + {d}")
    else:
        print("  Directories    : already present, no changes made.")

    if config_written:
        print(f"  Config         : written → {config_path}")
    else:
        print(f"  Config         : already exists at {config_path} (not overwritten).")

    if ollama_reachable:
        print("  Ollama         : ✓ reachable at localhost:11434")
    else:
        print(
            "  Ollama         : ✗ not reachable — make sure Ollama is installed and running.\n"
            "                   See https://ollama.com for installation instructions."
        )

    print("──────────────────────────────────────────────────────────────────\n")
