from __future__ import annotations

import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
from pathlib import Path

from baybot.action_ledger import ActionLedger
from baybot.llm import ChatMessage, OllamaClient
from baybot.models import ActionRecord, AgentResult, AgentTask, HighRiskAction
from baybot.services.research import WebResearchService

from .base import BaseAgent


def _fmt_size(path: "Path") -> str:
    """Human-readable file size string."""
    try:
        size = path.stat().st_size
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"
    except OSError:
        return "unknown size"


# ── File-type categorisation ──────────────────────────────────────────────────
_FILE_CATEGORIES: dict[str, set[str]] = {
    "Images":     {"jpg", "jpeg", "png", "gif", "bmp", "webp", "svg", "heic", "tiff", "ico"},
    "Documents":  {"pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "txt", "md", "csv", "rtf"},
    "Archives":   {"zip", "rar", "7z", "tar", "gz", "bz2", "xz", "tgz"},
    "Audio":      {"mp3", "wav", "flac", "aac", "ogg", "m4a", "wma", "opus"},
    "Video":      {"mp4", "mkv", "avi", "mov", "wmv", "flv", "webm", "m4v"},
    "Code":       {"py", "js", "ts", "html", "css", "json", "xml", "sh", "bat", "ps1", "rb", "go", "rs", "java", "c", "cpp", "h"},
    "Installers": {"exe", "msi", "dmg", "pkg", "deb", "rpm", "appimage"},
}


class PCControlAgent(BaseAgent):
    """Local PC agent — open apps, create/manage local files, run shell commands, screenshots."""
    name = "PC_CONTROL_AGENT"

    # Commands that are safe to run without confirmation (read-only, no side-effects).
    SAFE_COMMANDS: set[str] = {"dir", "ls", "pwd", "whoami", "git status"}
    SAFE_PREFIXES: tuple[str, ...] = ("python --version", "python -V", "git status")

    # Keywords that signal a destructive command regardless of where they appear.
    DESTRUCTIVE_MARKERS: set[str] = {
        "del ", "erase ", "rm ", "rmdir ", "remove-item",
        "format ", "shutdown", "rd /s",
    }

    def __init__(self, ledger: ActionLedger, llm: OllamaClient | None = None, web: WebResearchService | None = None) -> None:
        self.ledger = ledger
        self.llm = llm
        self.web = web

    @property
    def capabilities(self) -> list[str]:
        return [
            "open",
            "launch",
            "close",
            "focus",
            "screenshot",
            "volume",
            "brightness",
            "shutdown",
            "restart",
            "sleep",
            "run command",
            "shell",
            "rename",
            "delete file",
            "move file",
            "create folder",
            "folder",
            "file",
            "desktop",
            "kill",
            "summarize local file",
            "summarize the file",
            "create file about",
            "create file",
            "create a file",
            "organize",
            "clean up",
            "cleanup",
            "sort files",
            "tidy up",
            "organize downloads",
            "organize desktop",
            "organize documents",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        text = task.instruction.strip()
        lowered = text.lower()

        if any(word in lowered for word in ["shutdown", "restart", "sleep", "sign out"]):
            action = HighRiskAction(
                type="system_shutdown" if "shutdown" in lowered else "system_restart",
                description=f"Run system operation requested by: {text}",
                scope=f"{platform.system()} current user session",
                impact="Open applications may close and unsaved work may be lost.",
            )
            return AgentResult(
                content="That system operation needs confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "pc.system_operation", "instruction": text},
            )

        if lowered.startswith("close ") or " close " in lowered:
            app = lowered.replace("close", "", 1).strip()
            action = HighRiskAction(
                type="process_kill",
                description=f"Close application or process: {app}",
                scope=app or "requested process",
                impact="Unsaved work in that application may be lost.",
            )
            return AgentResult(
                content="Closing apps requires confirmation.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "pc.close_application", "app": app},
            )

        if "screenshot" in lowered:
            return self._screenshot(task)

        if lowered.startswith("run command") or lowered.startswith("shell"):
            command = re.sub(r"^(run command|shell)\s*:?", "", text, flags=re.I).strip()
            return self._run_command(command, task)

        if "volume" in lowered:
            return self._volume(text, task)

        if "brightness" in lowered:
            return self._brightness(text, task)

        if lowered.startswith("open ") or lowered.startswith("launch "):
            app = re.sub(r"^(open|launch)\s+", "", text, flags=re.I).strip()
            return self._open_application(app, task)

        if "create file" in lowered or "create a file" in lowered or "make a file" in lowered:
            return self._create_file(text, task)

        if "create folder" in lowered or "make folder" in lowered or "make a folder" in lowered:
            return self._create_folder(text, task)

        if ("summarize" in lowered or "summarise" in lowered) and "file" in lowered:
            return self._summarize_local_file(text, task)

        # ── File management: rename, delete, move ──────────────────────────────
        # Guard: these are LOCAL operations only — if "drive" appears in the
        # instruction the router should have sent it to DriveAgent already, but
        # we double-check here to avoid shadowing.

        if "rename" in lowered and "drive" not in lowered:
            # Require "rename X to Y" pattern before dispatching.
            if re.search(r"\brename\s+.+\s+to\s+\S", lowered):
                return self._rename_file(text, task)

        if any(kw in lowered for kw in [
            "delete file", "delete the file",
            "remove file", "remove the file",
        ]) and "drive" not in lowered:
            return self._delete_file(text, task)

        # Bare "delete/remove <name>" without the word "file" — still route here
        # as long as it's not a folder-create/email/drive command.
        if re.search(r"^(?:delete|remove)\s+\S", lowered) and "drive" not in lowered and "folder" not in lowered:
            return self._delete_file(text, task)

        if any(kw in lowered for kw in [
            "move file", "move the file",
        ]) and "drive" not in lowered:
            return self._move_file(text, task)

        # "move X to Y" — require explicit "to" clause so bare "move" doesn't fire.
        if re.search(r"\bmove\s+.+\s+to\s+\S", lowered) and "drive" not in lowered:
            return self._move_file(text, task)

        # ── Smart organize ────────────────────────────────────────────────────
        if any(kw in lowered for kw in [
            "organize", "organise", "clean up", "cleanup", "sort files", "tidy up", "tidy",
        ]) and "drive" not in lowered:
            return self._organize_folder(text, task)

        return AgentResult(
            content=(
                "PC control supports: opening/closing apps, file creation, folder creation, "
                "renaming/deleting/moving files, folder organisation, screenshots, volume, "
                "brightness, local file summarisation, and guarded shell commands."
            ),
            agent=self.name,
        )

    def _open_application(self, app: str, task: AgentTask) -> AgentResult:
        if not app:
            return AgentResult(content="Tell me which app to open.", agent=self.name)
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="open_application",
            params={"app": app},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            if platform.system() == "Windows":
                aliases = {
                    "google chrome": "chrome",
                    "instagram": "https://instagram.com",
                    "youtube": "https://youtube.com",
                    "whatsapp": "whatsapp:",
                }
                app_target = aliases.get(app.lower(), app)
                if Path(app_target).exists():
                    os.startfile(app_target)  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(f"start {app_target}", shell=True)
            else:
                subprocess.Popen(shlex.split(app), shell=False)
            record.status = "success"
            record.result = f"launched {app}"
            record.affected = [app]
            self.ledger.record(record)
            return AgentResult(content=f"Opened {app}.", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(content=f"Could not open {app}: {exc}", agent=self.name, error=str(exc))

    def _create_file(self, text: str, task: AgentTask) -> AgentResult:
        lowered = text.lower()
        target_dir = Path.home() / "Desktop"
        if (Path.home() / "OneDrive" / "Desktop").exists():
            target_dir = Path.home() / "OneDrive" / "Desktop"

        if "documents" in lowered:
            target_dir = Path.home() / "Documents"
            if (Path.home() / "OneDrive" / "Documents").exists():
                target_dir = Path.home() / "OneDrive" / "Documents"
            
        name = "new_file.txt"
        match = re.search(r"name it as ([\w.-]+)", lowered) or re.search(r"named ([\w.-]+)", lowered) or re.search(r"file\s+([\w.-]+\.[a-z]{2,4})", lowered)
        if match:
            name = match.group(1)
            if "." not in name:
                name += ".txt"
        
        topic_match = re.search(r"about\s+(.+?)(?:\s+and name|\s+named|$)", lowered) or re.search(r"topic (?:of )?(.+?)(?:\s+and name|\s+named|$)", lowered)
        content = "Created by BayBot."
        
        if topic_match:
            topic = topic_match.group(1).strip()
            if self.llm and self.llm.is_available():
                prompt = f"Write a comprehensive 500-word document about: {topic}"
                if self.web:
                    try:
                        results = self.web.search(topic)
                        if results:
                            source_text = "\n".join(f"{r.title}: {r.snippet}" for r in results[:3])
                            prompt += f"\n\nUse this recent information:\n{source_text}"
                    except Exception:
                        pass
                content = self.llm.chat([ChatMessage("user", prompt)])
            else:
                content = f"Topic: {topic}\n\n(LLM unavailable to generate full content.)"
        
        path = target_dir / name
        if path.exists():
            return AgentResult(
                content=f"File already exists at {path}. I will not overwrite it.",
                agent=self.name,
                error="file_exists",
            )
            
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return AgentResult(content=f"Created file at {path} with topic {topic if topic_match else 'default'}", agent=self.name)
        except Exception as exc:
            return AgentResult(content=f"Could not create file: {exc}", agent=self.name, error=str(exc))

    def _summarize_local_file(self, text: str, task: AgentTask) -> AgentResult:
        if not self.llm or not self.llm.is_available():
            return AgentResult(content="LLM is not available for summarization.", agent=self.name)
            
        lowered = text.lower()
        target_dir = Path.home() / "Desktop"
        if "documents" in lowered:
            target_dir = Path.home() / "Documents"
        elif "downloads" in lowered:
            target_dir = Path.home() / "Downloads"
            
        match = re.search(r"(?:summarize|read)\s+(?:the\s+)?(?:file\s+)?(?:called|named|about)?\s*['\"]?([\w.-]+)['\"]?", text, re.I)
        keyword = ""
        if match:
            keyword = match.group(1).lower().replace("in", "").strip()
            
        if not keyword or keyword in ("file", "in", "my", "pc", "on"):
            words = lowered.split()
            stops = {"summarize", "the", "file", "in", "on", "my", "pc", "desktop", "documents", "downloads", "called", "named"}
            candidates = [w for w in words if w not in stops]
            if candidates:
                keyword = candidates[0]
                
        if not keyword:
            return AgentResult(content="Please specify the name or part of the name of the file to summarize.", agent=self.name)

        matched_file = None
        try:
            for f in target_dir.iterdir():
                if f.is_file() and keyword in f.name.lower():
                    matched_file = f
                    break
        except Exception as exc:
            return AgentResult(content=f"Could not scan directory: {exc}", agent=self.name)
            
        if not matched_file:
            return AgentResult(content=f"Could not find a file matching '{keyword}' in {target_dir.name}.", agent=self.name)
            
        try:
            content = matched_file.read_text(encoding="utf-8", errors="ignore")
            if not content.strip():
                return AgentResult(content=f"File {matched_file.name} is empty.", agent=self.name)
                
            words = content.split()
            if len(words) > 3000:
                content = " ".join(words[:3000]) + "\n\n[Content truncated due to length limits.]"
                
            summary = self.llm.chat([
                ChatMessage("user", f"Summarize the following document concisely, highlighting the main points:\n\n{content}")
            ])
            return AgentResult(content=f"**Summary of {matched_file.name}**:\n\n{summary}", agent=self.name)
        except Exception as exc:
            return AgentResult(content=f"Could not read or summarize {matched_file.name}: {exc}", agent=self.name, error=str(exc))

    def _create_folder(self, text: str, task: AgentTask) -> AgentResult:
        lowered = text.lower()
        target_dir = Path.home() / "Desktop"
        if "documents" in lowered:
            target_dir = Path.home() / "Documents"

        name = "New Folder"
        match = re.search(r"name it as ([\w.-]+)", lowered) or re.search(r"named ([\w.-]+)", lowered)
        if match:
            name = match.group(1)

        path = target_dir / name
        try:
            path.mkdir(parents=True, exist_ok=True)
            return AgentResult(content=f"Created folder at {path}", agent=self.name)
        except Exception as exc:
            return AgentResult(content=f"Could not create folder: {exc}", agent=self.name, error=str(exc))

    # ── Smart folder organiser ───────────────────────────────────────────────

    #: Maps category label → set of lowercase extensions.
    _LOCAL_CATEGORIES: dict[str, set[str]] = {
        "Images":     {"jpg", "jpeg", "png", "gif", "bmp", "webp", "svg", "heic", "tiff", "ico"},
        "Documents":  {"pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "txt", "md", "csv", "rtf"},
        "Archives":   {"zip", "rar", "7z", "tar", "gz", "bz2", "xz", "tgz"},
        "Audio":      {"mp3", "wav", "flac", "aac", "ogg", "m4a", "wma", "opus"},
        "Video":      {"mp4", "mkv", "avi", "mov", "wmv", "flv", "webm", "m4v"},
        "Code":       {"py", "js", "ts", "html", "css", "json", "xml", "sh", "bat", "ps1", "rb", "go", "rs"},
        "Installers": {"exe", "msi", "dmg", "pkg", "deb", "rpm"},
    }

    def _resolve_target_dir(self, lowered: str) -> Path:
        """Return the local folder to organise based on keywords in *lowered*."""
        home = Path.home()
        od = home / "OneDrive"

        if "downloads" in lowered or "download" in lowered:
            return od / "Downloads" if (od / "Downloads").exists() else home / "Downloads"
        if "documents" in lowered or "document" in lowered:
            return od / "Documents" if (od / "Documents").exists() else home / "Documents"
        if "desktop" in lowered:
            return od / "Desktop" if (od / "Desktop").exists() else home / "Desktop"
        if "pictures" in lowered or "images" in lowered or "photos" in lowered:
            return od / "Pictures" if (od / "Pictures").exists() else home / "Pictures"

        # Default: Desktop.
        return od / "Desktop" if (od / "Desktop").exists() else home / "Desktop"

    def _organize_folder(self, text: str, task: AgentTask) -> AgentResult:  # noqa: C901
        """Scan a local folder, group files by type, detect duplicates, return a preview.

        The returned AgentResult always carries a HighRiskAction so the user
        must confirm before any files are actually moved.
        """
        lowered = text.lower()

        # Allow an explicit path override.
        m = re.search(r"([A-Za-z]:[\\/].+?)(?:\s|$)", text)
        if m:
            candidate = Path(m.group(1).strip().rstrip(",;'\""))
            target_dir = candidate if candidate.is_dir() else self._resolve_target_dir(lowered)
        else:
            target_dir = self._resolve_target_dir(lowered)

        if not target_dir.exists():
            return AgentResult(
                content=f"Directory not found: {target_dir}",
                agent=self.name,
                error="dir_not_found",
            )

        # Scan direct children only.
        try:
            entries = list(target_dir.iterdir())
        except PermissionError as exc:
            return AgentResult(
                content=f"Permission denied reading {target_dir}: {exc}",
                agent=self.name,
                error=str(exc),
            )

        files = [e for e in entries if e.is_file()]

        if not files:
            return AgentResult(
                content=f"No files found directly in {target_dir}.",
                agent=self.name,
            )

        # Categorise.
        category_map: dict[str, list[Path]] = {cat: [] for cat in self._LOCAL_CATEGORIES}
        category_map["Other"] = []

        for f in files:
            ext = f.suffix.lstrip(".").lower()
            placed = False
            for cat, exts in self._LOCAL_CATEGORIES.items():
                if ext in exts:
                    category_map[cat].append(f)
                    placed = True
                    break
            if not placed:
                category_map["Other"].append(f)

        # Duplicate detection by lowercased stem.
        stem_groups: dict[str, list[str]] = {}
        for f in files:
            stem = re.sub(r"\s*[\(\[](\d+|copy|Copy)[\)\]]", "", f.stem).strip().lower()
            stem_groups.setdefault(stem, []).append(f.name)
        duplicates = {s: ns for s, ns in stem_groups.items() if len(ns) > 1}

        import time
        now = time.time()
        thirty_days = 30 * 24 * 60 * 60
        old_files = [f for f in files if (now - f.stat().st_mtime) > thirty_days]

        # Build plan + preview using formatter.
        plan: list[dict] = []
        from baybot.formatter import table, badge, bullet_list, divider

        table_rows = []
        for cat, cat_files in category_map.items():
            if not cat_files:
                continue
            for f in cat_files:
                table_rows.append({"Category": cat, "File": f.name})
                plan.append({"src": str(f), "category": cat})

        total = len(plan)
        preview_parts = [
            f"📁  **Organise Preview** — `{target_dir}`\n",
            table(table_rows, ["Category", "File"]) if table_rows else "(nothing to move)",
        ]

        if duplicates:
            dup_items = [", ".join(names) for names in duplicates.values()]
            preview_parts += [
                f"\n{divider(44)}",
                badge("Possible duplicates (flagged only — not deleted)", "warning"),
                bullet_list(dup_items, icon="⚠️"),
            ]

        if old_files:
            preview_parts += [
                f"\n{divider(44)}",
                badge("Old files  >30 days (flagged only)", "info"),
                bullet_list([f.name for f in old_files], icon="📅"),
            ]

        preview_parts += [
            f"\n{divider(44)}",
            f"  {total} file{'s' if total != 1 else ''} will be moved into sub-folders of `{target_dir.name}`.",
            badge("Type YES to confirm, or 'cancel' to abort.", "pending"),
        ]

        action = HighRiskAction(
            type="folder_organize",
            description=f"Organise {total} files in {target_dir.name} into category sub-folders",
            scope=str(target_dir),
            impact="Files will be moved into sub-folders. Duplicates and old files are flagged but not deleted.",
        )
        return AgentResult(
            content="\n".join(preview_parts),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "pc.organize_folder",
                "target_dir": str(target_dir),
                "plan": plan,
                "duplicate_count": len(duplicates),
                "old_files_count": len(old_files),
            },
        )

    def organize_folder_confirmed(self, target_dir: str, plan: list[dict], task: AgentTask) -> str:
        """Execute the reorganisation after user confirmation.

        *plan* is the list of dicts from the preview's data["plan"]:
            [{"src": str, "category": str}, ...]

        Creates a sub-folder for each category and moves each file into it.
        Returns a human-readable summary.
        """
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="organize_folder_confirmed",
            params={"target_dir": target_dir, "plan": plan},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            base = Path(target_dir)
            moved, skipped, errors = 0, 0, 0

            for entry in plan:
                src = Path(entry["src"])
                cat = entry["category"]

                if not src.exists():
                    skipped += 1
                    continue

                dest_dir = base / cat
                try:
                    dest_dir.mkdir(exist_ok=True)
                except Exception:
                    errors += 1
                    continue

                dest = dest_dir / src.name
                if dest.exists():
                    skipped += 1
                    continue

                try:
                    shutil.move(str(src), str(dest))
                    moved += 1
                except Exception:
                    errors += 1

            parts = [f"Organised {moved} files into category sub-folders of '{base.name}'."]
            if skipped:
                parts.append(f"({skipped} already in place or missing.)")
            if errors:
                parts.append(f"({errors} could not be moved — check permissions.)")
            result_str = " ".join(parts)
            
            record.status = "success"
            record.result = result_str
            self.ledger.record(record)
            return result_str
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    # ── File management handlers ────────────────────────────────────────────

    def _resolve_file_path(self, name_hint: str, text: str) -> Path | None:
        """Search common locations for a file matching *name_hint*.

        Checks the path hint literally first, then Desktop, Documents, and
        Downloads.  Returns the first existing file found, or None.
        """
        # Literal absolute path.
        p = Path(name_hint)
        if p.exists() and p.is_file():
            return p

        # Common user directories in preference order.
        search_dirs: list[Path] = [
            Path.home() / "Desktop",
            Path.home() / "Documents",
            Path.home() / "Downloads",
        ]
        # OneDrive mirrors.
        for base in ["Desktop", "Documents", "Downloads"]:
            od = Path.home() / "OneDrive" / base
            if od.exists():
                search_dirs.insert(0, od)

        # Inject any explicitly mentioned directory.
        lowered = text.lower()
        if "documents" in lowered:
            search_dirs.insert(0, Path.home() / "Documents")
        elif "downloads" in lowered:
            search_dirs.insert(0, Path.home() / "Downloads")

        hint_lower = name_hint.lower()
        for d in search_dirs:
            try:
                for f in d.iterdir():
                    if f.is_file() and hint_lower in f.name.lower():
                        return f
            except Exception:
                continue
        return None

    def _rename_file(self, text: str, task: AgentTask) -> AgentResult:
        """Parse 'rename <src> to <dst>' and return a HighRiskAction confirmation."""
        # Patterns: "rename resume to resume_final", "rename file resume.docx to resume_final.docx"
        m = re.search(
            r"rename\s+(?:file\s+|the\s+file\s+)?(.+?)\s+to\s+([^\n]+?)\s*$",
            text,
            re.I,
        )
        if not m:
            return AgentResult(
                content="Use: rename <filename> to <new name>  (e.g. rename resume to resume_final)",
                agent=self.name,
            )
        _STRIP_CHARS = "'\"\u2018\u2019\u201c\u201d"
        src_hint = m.group(1).strip().strip(_STRIP_CHARS)
        dst_name = m.group(2).strip().strip(_STRIP_CHARS)

        src_path = self._resolve_file_path(src_hint, text)
        if src_path is None:
            return AgentResult(
                content=f"Could not find a file matching '{src_hint}'. Check the name and try again.",
                agent=self.name,
                error="file_not_found",
            )

        # Preserve extension if the destination has none.
        dst_path = src_path.parent / dst_name
        if not dst_path.suffix and src_path.suffix:
            dst_path = dst_path.with_suffix(src_path.suffix)

        action = HighRiskAction(
            type="file_rename",
            description=f"Rename '{src_path.name}' to '{dst_path.name}'",
            scope=str(src_path),
            impact="The original filename will no longer exist after this operation.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "📝  **Rename File**\n\n"
                + key_value([
                    ("From", str(src_path)),
                    ("To",   str(dst_path)),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "pc.rename_file",
                "src": str(src_path),
                "dst": str(dst_path),
            },
        )

    def rename_file_confirmed(self, src: str, dst: str, task: AgentTask) -> str:
        """Execute the rename after user confirmation."""
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="rename_file_confirmed",
            params={"src": src, "dst": dst},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            src_path, dst_path = Path(src), Path(dst)
            if not src_path.exists():
                raise FileNotFoundError(f"Source file no longer exists: {src_path}")
            if dst_path.exists():
                raise FileExistsError(f"Destination already exists: {dst_path}")
            src_path.rename(dst_path)
            
            result_str = f"Renamed '{src_path.name}' to '{dst_path.name}'."
            record.status = "success"
            record.result = result_str
            self.ledger.record(record)
            return result_str
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    def _delete_file(self, text: str, task: AgentTask) -> AgentResult:
        """Parse 'delete/remove file <name>' and return a HighRiskAction confirmation."""
        m = re.search(
            r"(?:delete|remove)\s+(?:the\s+)?(?:file\s+)?([^\n]+?)\s*$",
            text,
            re.I,
        )
        if not m:
            return AgentResult(
                content="Use: delete file <filename>  (e.g. delete file old_draft.txt)",
                agent=self.name,
            )
        _STRIP_CHARS = "'\"\u2018\u2019\u201c\u201d"
        name_hint = m.group(1).strip().strip(_STRIP_CHARS)
        # Reject trivial matches (e.g. bare 'delete file' with no actual name).
        if not name_hint or name_hint.lower() in {"file", "the", "it"}:
            return AgentResult(
                content="Use: delete file <filename>  (e.g. delete file old_draft.txt)",
                agent=self.name,
            )

        target = self._resolve_file_path(name_hint, text)
        if target is None:
            return AgentResult(
                content=f"Could not find a file matching '{name_hint}'. Check the name and try again.",
                agent=self.name,
                error="file_not_found",
            )

        action = HighRiskAction(
            type="file_delete",
            description=f"Permanently delete '{target.name}'",
            scope=str(target),
            impact="This file will be permanently removed and cannot be recovered.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "🗑️  **Delete File**\n\n"
                + key_value([
                    ("File", str(target)),
                    ("Size", _fmt_size(target)),
                ])
                + "\n\n"
                + badge("This cannot be undone. Type YES to confirm.", "warning")
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "pc.delete_file",
                "path": str(target),
            },
        )

    def delete_file_confirmed(self, path: str, task: AgentTask) -> str:
        """Execute the deletion after user confirmation."""
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="delete_file_confirmed",
            params={"path": path},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"File no longer exists: {p}")
            p.unlink()
            
            result_str = f"Deleted '{p.name}'."
            record.status = "success"
            record.result = result_str
            self.ledger.record(record)
            return result_str
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    def _move_file(self, text: str, task: AgentTask) -> AgentResult:
        """Parse 'move <src> to <dst>' and return a HighRiskAction confirmation."""
        m = re.search(
            r"move\s+(?:file\s+|the\s+file\s+)?(.+?)\s+to\s+([^\n]+?)\s*$",
            text,
            re.I,
        )
        if not m:
            return AgentResult(
                content="Use: move <filename> to <destination>  (e.g. move report.pdf to Documents)",
                agent=self.name,
            )
        _STRIP_CHARS = "'\"\u2018\u2019\u201c\u201d"
        src_hint = m.group(1).strip().strip(_STRIP_CHARS)
        dst_hint = m.group(2).strip().strip(_STRIP_CHARS)

        src_path = self._resolve_file_path(src_hint, text)
        if src_path is None:
            return AgentResult(
                content=f"Could not find a file matching '{src_hint}'. Check the name and try again.",
                agent=self.name,
                error="file_not_found",
            )

        # Resolve destination — could be a named directory shorthand.
        _dir_aliases: dict[str, Path] = {
            "desktop": Path.home() / "Desktop",
            "documents": Path.home() / "Documents",
            "downloads": Path.home() / "Downloads",
            "pictures": Path.home() / "Pictures",
            "videos": Path.home() / "Videos",
            "music": Path.home() / "Music",
        }
        for od_base in ["Desktop", "Documents", "Downloads", "Pictures"]:
            od = Path.home() / "OneDrive" / od_base
            if od.exists():
                _dir_aliases[od_base.lower()] = od

        dst_lower = dst_hint.lower().strip()
        if dst_lower in _dir_aliases:
            dst_dir = _dir_aliases[dst_lower]
        else:
            dst_dir = Path(dst_hint)
            if not dst_dir.is_absolute():
                dst_dir = src_path.parent / dst_hint

        dst_path = dst_dir / src_path.name

        action = HighRiskAction(
            type="file_move",
            description=f"Move '{src_path.name}' to '{dst_dir}'",
            scope=str(src_path),
            impact="The file will be removed from its current location.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "📦  **Move File**\n\n"
                + key_value([
                    ("From", str(src_path)),
                    ("To",   str(dst_path)),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "pc.move_file",
                "src": str(src_path),
                "dst": str(dst_path),
            },
        )

    def move_file_confirmed(self, src: str, dst: str, task: AgentTask) -> str:
        """Execute the move after user confirmation."""
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="move_file_confirmed",
            params={"src": src, "dst": dst},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            import shutil
            src_path, dst_path = Path(src), Path(dst)
            if not src_path.exists():
                raise FileNotFoundError(f"Source file no longer exists: {src_path}")
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_path), str(dst_path))
            
            result_str = f"Moved '{src_path.name}' to '{dst_path.parent}'."
            record.status = "success"
            record.result = result_str
            self.ledger.record(record)
            return result_str
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise


    def close_application_confirmed(self, app: str, task: AgentTask) -> str:
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="close_application",
            params={"app": app},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            if platform.system() == "Windows":
                completed = subprocess.run(
                    ["taskkill", "/IM", app if app.endswith(".exe") else f"{app}.exe", "/F"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            else:
                completed = subprocess.run(["pkill", "-f", app], capture_output=True, text=True, timeout=15)
            output = (completed.stdout or completed.stderr).strip()
            record.status = "success" if completed.returncode == 0 else "error"
            record.result = output
            self.ledger.record(record)
            if completed.returncode != 0:
                raise RuntimeError(output or "process close failed")
            return output or f"Closed {app}."
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    def _screenshot(self, task: AgentTask) -> AgentResult:
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="screenshot",
            params={},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            from PIL import ImageGrab  # type: ignore

            target = Path.home() / "Pictures" / "Baybot"
            target.mkdir(parents=True, exist_ok=True)
            path = target / "screenshot.png"
            ImageGrab.grab().save(path)
            record.status = "success"
            record.result = str(path)
            record.affected = [str(path)]
            self.ledger.record(record)
            return AgentResult(content=f"Saved screenshot to {path}", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(
                content="Screenshot support needs Pillow installed and screen access enabled.",
                agent=self.name,
                error=str(exc),
            )

    def _volume(self, text: str, task: AgentTask) -> AgentResult:
        direction = "up" if any(word in text.lower() for word in ["up", "increase", "+"]) else "down"
        presses = max(1, min(10, _first_number(text) // 2 or 5))
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="volume",
            params={"direction": direction, "presses": presses},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            import pyautogui  # type: ignore

            pyautogui.press("volumeup" if direction == "up" else "volumedown", presses=presses)
            record.status = "success"
            record.result = f"volume {direction}"
            self.ledger.record(record)
            return AgentResult(content=f"Volume {direction}.", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(content="Install pyautogui to control volume.", agent=self.name, error=str(exc))

    def _brightness(self, text: str, task: AgentTask) -> AgentResult:
        direction = "up" if any(word in text.lower() for word in ["up", "increase", "+"]) else "down"
        amount = max(1, min(100, _first_number(text) or 10))
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="brightness",
            params={"direction": direction, "amount": amount},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            import screen_brightness_control as sbc  # type: ignore

            current = int(sbc.get_brightness(display=0)[0])
            target = current + amount if direction == "up" else current - amount
            sbc.set_brightness(max(0, min(100, target)))
            record.status = "success"
            record.result = f"brightness {direction}"
            self.ledger.record(record)
            return AgentResult(content=f"Brightness {direction}.", agent=self.name)
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(
                content="Install screen-brightness-control to control brightness.",
                agent=self.name,
                error=str(exc),
            )

    def _run_command(self, command: str, task: AgentTask) -> AgentResult:
        if not command:
            return AgentResult(content="Provide the command after 'run command'.", agent=self.name)
        
        cmd_lower = command.lower().strip()
        
        # Check for destructive patterns anywhere in the command (whole-word aware).
        import re as _re
        if any(
            _re.search(r"(?<!\w)" + _re.escape(marker.strip()) + r"(?!\w)", cmd_lower)
            for marker in self.DESTRUCTIVE_MARKERS
        ):
            action = HighRiskAction(
                type="batch_file_op",
                description=f"Run potentially destructive shell command: {command}",
                scope="Current shell environment",
                impact="The command may change or delete files, processes, or system state.",
            )
            return AgentResult(
                content="That command needs confirmation before it can run.",
                agent=self.name,
                high_risk_action=action,
                data={"pending_tool": "pc.run_command", "command": command},
            )
        
        # Allow exact safe commands or known safe prefixes.
        is_safe = (
            cmd_lower in self.SAFE_COMMANDS
            or any(cmd_lower.startswith(p.lower()) for p in self.SAFE_PREFIXES)
        )
        if not is_safe:
            return AgentResult(
                content=(
                    "I only auto-run a small set of read-only commands. "
                    "To run anything else, ask me to 'run command: <cmd>' and I will ask for confirmation."
                ),
                agent=self.name,
            )
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="run_command",
            params={"command": command},
            confirm=False,
            user_request=task.instruction,
        )
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                shell=True,
                timeout=15,
                cwd=os.getcwd(),
            )
            output = (completed.stdout or completed.stderr).strip()
            record.status = "success" if completed.returncode == 0 else "error"
            record.result = output[:1000]
            self.ledger.record(record)
            return AgentResult(
                content=output or f"Command exited with {completed.returncode}.",
                agent=self.name,
                error=None if completed.returncode == 0 else output,
            )
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            return AgentResult(content=f"Command failed: {exc}", agent=self.name, error=str(exc))

    def run_command_confirmed(self, command: str, task: AgentTask) -> str:
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="run_command_confirmed",
            params={"command": command},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                shell=True,
                timeout=60,
                cwd=os.getcwd(),
            )
            output = (completed.stdout or completed.stderr).strip()
            record.status = "success" if completed.returncode == 0 else "error"
            record.result = output[:1000]
            self.ledger.record(record)
            if completed.returncode != 0:
                raise RuntimeError(output or f"Command exited with {completed.returncode}")
            return output or "Command completed."
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise

    def system_operation_confirmed(self, instruction: str, task: AgentTask) -> str:
        lowered = instruction.lower()
        record = ActionRecord.create(
            session_id=task.session_id,
            agent=self.name,
            tool="system_operation",
            params={"instruction": instruction},
            confirm=True,
            user_request=task.instruction,
        )
        try:
            if platform.system() == "Windows":
                if "restart" in lowered:
                    cmd = ["shutdown", "/r", "/t", "15"]
                elif "sleep" in lowered:
                    cmd = ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"]
                else:
                    cmd = ["shutdown", "/s", "/t", "15"]
            else:
                if "restart" in lowered:
                    cmd = ["shutdown", "-r", "+1"]
                elif "sleep" in lowered:
                    cmd = ["systemctl", "suspend"]
                else:
                    cmd = ["shutdown", "-h", "+1"]
            subprocess.Popen(cmd)
            record.status = "success"
            record.result = " ".join(cmd)
            self.ledger.record(record)
            return "System operation scheduled."
        except Exception as exc:
            record.status = "error"
            record.result = str(exc)
            self.ledger.record(record)
            raise


def _first_number(text: str) -> int:
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else 0
