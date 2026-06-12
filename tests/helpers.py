from __future__ import annotations

from pathlib import Path
from uuid import uuid4


TEST_TMP_ROOT = Path(__file__).resolve().parents[1] / ".test-runtime"
TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)


def temp_path() -> Path:
    path = TEST_TMP_ROOT / f"case-{uuid4()}"
    path.mkdir(parents=True, exist_ok=False)
    return path
