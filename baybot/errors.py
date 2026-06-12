from __future__ import annotations

import traceback
from datetime import datetime, timezone
from pathlib import Path


class BaybotError(RuntimeError):
    """Base class for Baybot runtime errors."""


def log_error(path: Path, message: str, exc: BaseException | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    detail = f"[{ts}] {message}\n"
    if exc is not None:
        detail += "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(detail.rstrip() + "\n")
