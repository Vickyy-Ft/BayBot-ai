from __future__ import annotations

import atexit
import shutil
import threading
from pathlib import Path
from uuid import uuid4

from baybot.config import BaybotConfig, LLMConfig, SemanticRoutingConfig, RoutingConfig
from baybot.paths import BaybotPaths


TEST_TMP_ROOT = Path(__file__).resolve().parents[1] / ".test-runtime"
TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)

# Track every case directory created in this process so we can clean them all
# up on exit.  A lock guards the set for any test parallelism.
_created_dirs: list[Path] = []
_lock = threading.Lock()


def temp_path() -> Path:
    """Create an isolated temporary directory for one test case.

    The directory is registered for automatic deletion when the test process
    exits, so the ``.test-runtime`` tree never accumulates stale directories.
    """
    path = TEST_TMP_ROOT / f"case-{uuid4()}"
    path.mkdir(parents=True, exist_ok=False)
    with _lock:
        _created_dirs.append(path)
    return path


def _cleanup_all() -> None:
    """Delete every test-case directory created in this process."""
    with _lock:
        dirs = list(_created_dirs)
    for path in dirs:
        try:
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def cleanup_test_runtime(root: Path | None = None) -> None:
    """Manually remove a specific root or all registered directories.

    Args:
        root: specific directory to remove; ``None`` removes all registered dirs.
    """
    if root is not None:
        try:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
            with _lock:
                try:
                    _created_dirs.remove(root)
                except ValueError:
                    pass
        except Exception:
            pass
    else:
        _cleanup_all()


# ── Fast-test config helpers ──────────────────────────────────────────────────

def fast_config() -> BaybotConfig:
    """Return a BaybotConfig that fails Ollama calls almost instantly.

    - LLM timeout 0.5 s  → any Ollama attempt times out in <1 s instead of 30 s.
    - Semantic routing disabled → no routing LLM calls at all; falls straight
      to keyword fallback which is synchronous and dependency-free.

    Use this in every test that calls ``build_orchestrator`` but does not need
    a live Ollama connection.
    """
    cfg = BaybotConfig()
    cfg.llm = LLMConfig(timeout_s=0.5)
    cfg.routing = RoutingConfig(
        semantic=SemanticRoutingConfig(
            enabled=False,           # skip all LLM routing calls
            hybrid_enabled=False,
            fallback_to_keywords=True,
        )
    )
    return cfg


def make_paths(root: Path) -> BaybotPaths:
    """Build a BaybotPaths object rooted at *root* (for use in tests)."""
    logs = root / "logs"
    db = root / "db"
    return BaybotPaths(
        home=root,
        config=root / "config.yaml",
        credentials=root / "credentials",
        db=db,
        logs=logs,
        chroma=db / "chroma",
        faiss=db / "faiss",
        finance_db=db / "finance.db",
        memory_db=db / "memory.sqlite",
        contacts_db=db / "contacts.sqlite",
        entities_db=db / "entities.sqlite",
        audit_log=logs / "audit.log",
        action_log=logs / "actions.log",
        error_log=logs / "errors.log",
        notification_log=logs / "notifications.log",
    )


# Register the cleanup hook once at import time.
atexit.register(_cleanup_all)
