from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from baybot.llm import ChatMessage, OllamaClient
from baybot.models import AgentResult, AgentTask

from .base import BaseAgent


class CodingAgent(BaseAgent):
    name = "CODING_AGENT"

    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm

    @property
    def capabilities(self) -> list[str]:
        return [
            "code", "debug", "repo", "test", "bug", "error", "refactor",
            "security", "read file", "explain code", "run tests",
            "analyze", "generate", "script",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        lowered = task.instruction.lower()

        # ── Repository summary ─────────────────────────────────────────
        if "repo" in lowered or "repository" in lowered:
            return self._repo_summary(Path.cwd())

        # ── Read a file ────────────────────────────────────────────────
        if lowered.startswith("read file") or lowered.startswith("show file") or lowered.startswith("cat "):
            return self._read_file(task.instruction)

        # ── Explain code in a file ─────────────────────────────────────
        if "explain" in lowered and ("file" in lowered or "/" in lowered or "\\" in lowered):
            return self._explain_file(task.instruction)

        # ── Run tests ──────────────────────────────────────────────────
        if "run test" in lowered or "run the test" in lowered:
            return self._run_tests(task.instruction)

        # ── General coding request via LLM ─────────────────────────────
        if self.llm and self.llm.is_available():
            prompt = (
                "You are Baybot's local coding agent. Be concise and include code only when useful.\n"
                + task.instruction
            )
            return AgentResult(
                content=self.llm.chat([ChatMessage("user", prompt)]),
                agent=self.name,
            )
        return AgentResult(
            content="Coding agent is ready. Start Ollama to enable local code generation.",
            agent=self.name,
        )

    def _read_file(self, instruction: str) -> AgentResult:
        """Read and display a file's contents."""
        import re
        path_match = re.search(r"(?:read file|show file|cat)\s+(.+)", instruction, re.I)
        if not path_match:
            return AgentResult(content="Specify a file path. E.g., read file src/main.py", agent=self.name)
        file_path = Path(path_match.group(1).strip().strip('"').strip("'"))
        if not file_path.is_absolute():
            file_path = Path.cwd() / file_path
        if not file_path.exists():
            return AgentResult(content=f"File not found: {file_path}", agent=self.name)
        if not file_path.is_file():
            return AgentResult(content=f"Not a file: {file_path}", agent=self.name)
        if file_path.stat().st_size > 256_000:
            return AgentResult(content=f"File is too large ({file_path.stat().st_size:,} bytes).", agent=self.name)
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return AgentResult(content=f"Cannot read file: {exc}", agent=self.name, error=str(exc))
        lines = content.splitlines()
        preview = "\n".join(lines[:200])
        suffix = f"\n... ({len(lines)} lines total)" if len(lines) > 200 else ""
        return AgentResult(
            content=f"```\n{preview}{suffix}\n```",
            agent=self.name,
            data={"path": str(file_path), "lines": len(lines)},
        )

    def _explain_file(self, instruction: str) -> AgentResult:
        """Read a file and explain its code using LLM."""
        import re
        path_match = re.search(r"([\w./\\:-]+\.\w{1,6})", instruction)
        if not path_match:
            return AgentResult(content="Specify a file path. E.g., explain file src/main.py", agent=self.name)
        file_path = Path(path_match.group(1).strip())
        if not file_path.is_absolute():
            file_path = Path.cwd() / file_path
        if not file_path.exists():
            return AgentResult(content=f"File not found: {file_path}", agent=self.name)
        if not self.llm or not self.llm.is_available():
            return AgentResult(content="Start Ollama to enable code explanation.", agent=self.name)
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")[:8000]
        except Exception as exc:
            return AgentResult(content=f"Cannot read file: {exc}", agent=self.name, error=str(exc))
        explanation = self.llm.chat([
            ChatMessage(
                "user",
                f"Explain this code concisely. Cover purpose, key functions, and notable patterns:\n\n```\n{content}\n```",
            )
        ])
        return AgentResult(content=explanation, agent=self.name, data={"path": str(file_path)})

    def _run_tests(self, instruction: str) -> AgentResult:
        """Run project test suite."""
        cwd = Path.cwd()
        # Detect test framework.
        if (cwd / "pytest.ini").exists() or (cwd / "pyproject.toml").exists():
            cmd = [sys.executable, "-B", "-m", "pytest", "-q", "--tb=short"]
        elif (cwd / "tests").is_dir():
            cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"]
        else:
            return AgentResult(content="No test directory or pytest config found.", agent=self.name)
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, cwd=str(cwd),
            )
            output = (result.stdout + "\n" + result.stderr).strip()
            if result.returncode == 0:
                return AgentResult(content=f"Tests passed.\n{output[-1500:]}", agent=self.name)
            return AgentResult(
                content=f"Tests failed (exit {result.returncode}).\n{output[-2000:]}",
                agent=self.name,
                error=f"exit {result.returncode}",
            )
        except subprocess.TimeoutExpired:
            return AgentResult(content="Tests timed out after 120 seconds.", agent=self.name, error="timeout")
        except Exception as exc:
            return AgentResult(content=f"Test run failed: {exc}", agent=self.name, error=str(exc))

    def _repo_summary(self, root: Path) -> AgentResult:
        files = [
            path
            for path in root.rglob("*")
            if path.is_file()
            and ".git" not in path.parts
            and "__pycache__" not in path.parts
            and "node_modules" not in path.parts
            and path.stat().st_size < 512_000
        ]
        suffixes: dict[str, int] = {}
        total_size = 0
        for path in files:
            suffixes[path.suffix or "<none>"] = suffixes.get(path.suffix or "<none>", 0) + 1
            total_size += path.stat().st_size
        top = ", ".join(f"{suffix}: {count}" for suffix, count in sorted(suffixes.items(), key=lambda x: -x[1])[:10])
        size_mb = total_size / (1024 * 1024)
        return AgentResult(
            content=f"Repository summary: {len(files)} files, {size_mb:.1f} MB.\nFile types: {top or 'none'}.",
            agent=self.name,
        )
