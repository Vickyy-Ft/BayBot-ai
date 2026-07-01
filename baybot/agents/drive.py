from __future__ import annotations

import re
from pathlib import Path

from baybot.llm import ChatMessage, OllamaClient
from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.services.google import DriveService

from .base import BaseAgent


# ── File-type categorisation ──────────────────────────────────────────────────
# Maps a category label to the set of lowercase extensions that belong to it.
_FILE_CATEGORIES: dict[str, set[str]] = {
    "Images":     {"jpg", "jpeg", "png", "gif", "bmp", "webp", "svg", "heic", "tiff", "ico"},
    "Documents":  {"pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "txt", "md", "csv", "rtf"},
    "Archives":   {"zip", "rar", "7z", "tar", "gz", "bz2", "xz", "tgz"},
    "Audio":      {"mp3", "wav", "flac", "aac", "ogg", "m4a", "wma", "opus"},
    "Video":      {"mp4", "mkv", "avi", "mov", "wmv", "flv", "webm", "m4v"},
    "Code":       {"py", "js", "ts", "html", "css", "json", "xml", "sh", "bat", "ps1", "rb", "go", "rs", "java", "c", "cpp", "h"},
    "Installers": {"exe", "msi", "dmg", "pkg", "deb", "rpm", "appimage"},
}


class DriveAgent(BaseAgent):
    """Google Drive agent — list, search, upload, download, and manage files."""

    name = "DRIVE_AGENT"

    def __init__(self, drive: DriveService | None = None, llm: OllamaClient | None = None) -> None:
        self.drive = drive
        self.llm = llm

    @property
    def capabilities(self) -> list[str]:
        return [
            "drive", "google drive", "upload", "upload file", "upload to drive",
            "download from drive", "search drive", "list drive", "drive files",
            "create folder in drive", "move file in drive", "rename in drive",
            "delete from drive", "my drive", "shared drive", "summarize drive file", "read drive file",
            "summarise", "summarize", "summarise pdf", "summarize pdf", "read pdf", "read document",
            "organize drive", "clean up drive", "clean drive", "sort drive", "tidy drive",
        ]

    def execute(self, task: AgentTask) -> AgentResult:
        if not self.drive:
            return AgentResult(
                content="Google Drive service is not configured. See docs/SETUP.md for OAuth setup.",
                agent=self.name,
            )

        lowered = task.instruction.lower()

        # ── Upload ─────────────────────────────────────────────────────
        if any(kw in lowered for kw in ["upload", "put on drive", "save to drive", "back up to drive"]):
            return self._handle_upload(task.instruction)

        # ── Download ───────────────────────────────────────────────────
        if any(kw in lowered for kw in ["download from drive", "get from drive", "pull from drive"]):
            return self._handle_download(task.instruction)

        # ── Create folder ──────────────────────────────────────────────
        if any(kw in lowered for kw in ["create folder", "new folder", "make folder"]) and "drive" in lowered:
            return self._handle_create_folder(task.instruction)

        # ── Delete ─────────────────────────────────────────────────────
        if any(kw in lowered for kw in ["delete from drive", "remove from drive", "trash"]) and "drive" in lowered:
            return self._handle_delete(task.instruction)

        # ── Rename ─────────────────────────────────────────────────────
        if "rename" in lowered and "drive" in lowered:
            return self._handle_rename(task.instruction)

        # ── Move ───────────────────────────────────────────────────────
        if "move" in lowered and "drive" in lowered:
            return self._handle_move(task.instruction)

        # ── Organize / smart-clean ─────────────────────────────────────
        if any(kw in lowered for kw in [
            "organize drive", "organise drive", "clean up drive", "clean drive",
            "sort drive", "tidy drive", "sort my drive", "tidy my drive",
            "organize my drive", "organise my drive", "clean up my drive",
        ]):
            return self._organize_drive(task.instruction)

        # ── Summarize ──────────────────────────────────────────────────
        if "summarize" in lowered or "summarise" in lowered or "read pdf" in lowered or "read document" in lowered:
            return self._handle_summarize(task.instruction)

        # ── Search ─────────────────────────────────────────────────────
        if any(kw in lowered for kw in ["search drive", "find in drive", "look for", "search my drive"]):
            return self._handle_search(task.instruction)

        # ── List files (default) ───────────────────────────────────────
        if any(kw in lowered for kw in [
            "list drive", "drive files", "show drive", "my drive",
            "what's in my drive", "what is in my drive", "show files",
            "list files in", "list the files in",
        ]):
            return self._handle_list(task.instruction)

        # If just "drive" is mentioned, show file listing as default.
        return self._handle_list(task.instruction)

    # ── Handlers ───────────────────────────────────────────────────────────

    def _handle_list(self, instruction: str) -> AgentResult:
        folder_id = None
        folder_name = ""
        
        match = re.search(r"(?:in|from|inside)\s+['\"]?([\w\s.-]+?)['\"]?(?:\s+folder|\s+directory)?(?:\s+(?:in|on)\s+(?:my\s+)?(?:google\s+)?drive)?$", instruction, flags=re.I)
        if match:
            folder_name = match.group(1).strip()
            try:
                results = self.drive.search(f"mimeType='application/vnd.google-apps.folder' and name='{folder_name}'", limit=1)
                if results:
                    folder_id = results[0]["id"]
                else:
                    return AgentResult(content=f"Could not find a folder named '{folder_name}' in Drive.", agent=self.name)
            except Exception as exc:
                return AgentResult(content=f"Failed to search for folder: {exc}", agent=self.name, error=str(exc))

        try:
            files = self.drive.list_files(folder_id=folder_id)
        except Exception as exc:
            return AgentResult(content=f"Drive list failed: {exc}", agent=self.name, error=str(exc))
            
        if not files:
            msg = f"Your Google Drive folder '{folder_name}' is empty." if folder_name else "Your Google Drive is empty."
            return AgentResult(content=msg, agent=self.name)

        from baybot.formatter import table
        title_label = f"Drive — '{folder_name}'" if folder_name else "Google Drive (Recent)"
        rows = []
        for f in files:
            size = _human_size(int(f.get("size", 0) or 0))
            icon = "📁" if "folder" in f.get("mimeType", "") else "📄"
            rows.append({
                "Type": icon,
                "Name": f["name"][:34],
                "Size": size,
                "Modified": f.get("modifiedTime", "")[:10],
            })
        content = (
            f"☁️  **{title_label}** — {len(files)} item{'s' if len(files) != 1 else ''}\n\n"
            + table(rows, ["Type", "Name", "Size", "Modified"])
        )
        return AgentResult(content=content, agent=self.name)

    def _handle_summarize(self, instruction: str) -> AgentResult:
        if not self.llm or not self.llm.is_available():
            return AgentResult(content="LLM is not available for summarization.", agent=self.name)
            
        name = re.sub(r"^.*?(?:summarize|summarise|read)\s+(?:the\s+)?(?:document\s+)?(?:pdf\s+)?(?:from\s+)?(?:drive\s+)?(?:file\s+)?", "", instruction, flags=re.I).strip()
        name = re.sub(r"\s+(?:from|in|on)\s+(?:my\s+)?drive\s*$", "", name, flags=re.I).strip()
        
        if not name:
            return AgentResult(content="What file should I summarize? E.g., summarize report.pdf from drive", agent=self.name)
            
        try:
            results = self.drive.search(name, limit=1)
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
            
        if not results:
            return AgentResult(content=f"No file named '{name}' found in Drive.", agent=self.name)
            
        file_info = results[0]
        
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / file_info["name"]
                
                self.drive.download_file(file_info["id"], str(tmp_path))
                content = tmp_path.read_text(encoding="utf-8", errors="ignore")
                
                if not content.strip():
                    return AgentResult(content=f"File {file_info['name']} is empty or could not be read.", agent=self.name)
                    
                words = content.split()
                if len(words) > 3000:
                    content = " ".join(words[:3000]) + "\n\n[Content truncated due to length limits.]"
                    
                summary = self.llm.chat([
                    ChatMessage("user", f"Summarize the following document concisely, highlighting the main points:\n\n{content}")
                ])
                return AgentResult(content=f"**Summary of {file_info['name']}**:\n\n{summary}", agent=self.name)
                
        except Exception as exc:
            return AgentResult(content=f"Could not read or summarize {file_info['name']}: {exc}", agent=self.name, error=str(exc))

    def _handle_search(self, instruction: str) -> AgentResult:
        # Extract query: everything after "search drive", "find in drive", etc.
        query = re.sub(
            r"^.*?(?:search\s+(?:my\s+)?drive|find\s+in\s+drive|look\s+for\s+(?:in\s+drive)?)\s*",
            "", instruction, flags=re.I,
        ).strip()
        if not query:
            return AgentResult(content="What should I search for? E.g., search drive project notes", agent=self.name)
        try:
            files = self.drive.search(query)
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
        if not files:
            return AgentResult(content=f"No files found matching '{query}'.", agent=self.name)
        from baybot.formatter import table
        rows = []
        for f in files:
            size = _human_size(int(f.get("size", 0) or 0))
            icon = "📁" if "folder" in f.get("mimeType", "") else "📄"
            rows.append({
                "Type": icon,
                "Name": f["name"][:34],
                "Size": size,
                "Modified": f.get("modifiedTime", "")[:10],
            })
        content = (
            f"🔍  **Drive Search:** \"{query}\" — {len(files)} result{'s' if len(files) != 1 else ''}\n\n"
            + table(rows, ["Type", "Name", "Size", "Modified"])
        )
        return AgentResult(content=content, agent=self.name)

    def _handle_upload(self, instruction: str) -> AgentResult:
        # Try to extract file path from the instruction.
        file_path = self._extract_path(instruction)
        if not file_path:
            return AgentResult(
                content="Please specify the file to upload. E.g., upload E:\\docs\\report.pdf to drive",
                agent=self.name,
            )
        if not Path(file_path).exists():
            return AgentResult(
                content=f"File not found: {file_path}",
                agent=self.name,
                error="file_not_found",
            )
        action = HighRiskAction(
            type="external_submit",
            description=f"Upload file to Google Drive: {Path(file_path).name}",
            scope=file_path,
            impact="The file will be uploaded to your Google Drive root folder.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "☁️  **Upload to Drive**\n\n"
                + key_value([
                    ("File",        Path(file_path).name),
                    ("Path",        file_path),
                    ("Destination", "Google Drive root"),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={"pending_tool": "drive.upload", "path": file_path},
        )

    def _handle_download(self, instruction: str) -> AgentResult:
        # Extract filename to search for.
        name = re.sub(
            r"^.*?(?:download|get|pull)\s+(?:from\s+drive\s+)?",
            "", instruction, flags=re.I,
        ).strip()
        if not name:
            return AgentResult(
                content="What file should I download? E.g., download from drive report.pdf",
                agent=self.name,
            )
        # Search for the file in Drive first.
        try:
            results = self.drive.search(name, limit=1)
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
        if not results:
            return AgentResult(content=f"No file named '{name}' found in Drive.", agent=self.name)
        file_info = results[0]
        downloads = str(Path.home() / "Downloads" / file_info["name"])
        action = HighRiskAction(
            type="external_submit",
            description=f"Download from Google Drive: {file_info['name']}",
            scope=file_info["id"],
            impact=f"File will be saved to {downloads}",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "⬇️  **Download from Drive**\n\n"
                + key_value([
                    ("File",        file_info["name"]),
                    ("Save to",     downloads),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "drive.download",
                "file_id": file_info["id"],
                "file_name": file_info["name"],
                "dest_path": downloads,
            },
        )

    def _handle_create_folder(self, instruction: str) -> AgentResult:
        name = re.sub(
            r"^.*?(?:create|new|make)\s+(?:a\s+)?folder\s+(?:in\s+drive\s+)?(?:called\s+|named\s+)?",
            "", instruction, flags=re.I,
        ).strip()
        name = re.sub(r"\s+(?:in|on)\s+(?:my\s+)?drive\s*$", "", name, flags=re.I).strip()
        if not name:
            return AgentResult(
                content="What should I name the folder? E.g., create folder in drive called Projects",
                agent=self.name,
            )
        action = HighRiskAction(
            type="external_submit",
            description=f"Create folder in Google Drive: {name}",
            scope="root",
            impact="A new folder will appear in your Drive root.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "📂  **Create Drive Folder**\n\n"
                + key_value([
                    ("Name",     name),
                    ("Location", "Google Drive root"),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={"pending_tool": "drive.create_folder", "name": name},
        )

    def _handle_delete(self, instruction: str) -> AgentResult:
        name = re.sub(
            r"^.*?(?:delete|remove|trash)\s+(?:from\s+drive\s+)?",
            "", instruction, flags=re.I,
        ).strip()
        name = re.sub(r"\s+(?:from|in|on)\s+(?:my\s+)?drive\s*$", "", name, flags=re.I).strip()
        if not name:
            return AgentResult(content="Which file should I delete? E.g., delete report.pdf from drive", agent=self.name)
        try:
            results = self.drive.search(name, limit=1)
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
        if not results:
            return AgentResult(content=f"No file named '{name}' found in Drive.", agent=self.name)
        file_info = results[0]
        action = HighRiskAction(
            type="file_delete",
            description=f"Trash file in Google Drive: {file_info['name']}",
            scope=file_info["id"],
            impact="The file will be moved to Drive trash (recoverable for 30 days).",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "🗑️  **Trash Drive File**\n\n"
                + key_value([
                    ("File", file_info["name"]),
                    ("ID",   file_info["id"]),
                    ("Note", "Recoverable from Drive trash for 30 days"),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "warning")
            ),
            agent=self.name,
            high_risk_action=action,
            data={"pending_tool": "drive.delete", "file_id": file_info["id"], "file_name": file_info["name"]},
        )

    def _handle_rename(self, instruction: str) -> AgentResult:
        # Pattern: "rename X to Y in drive"
        match = re.search(r"rename\s+(.+?)\s+to\s+(.+?)(?:\s+(?:in|on)\s+(?:my\s+)?drive)?$", instruction, re.I)
        if not match:
            return AgentResult(content="Use: rename old_name to new_name in drive", agent=self.name)
        old_name = match.group(1).strip()
        new_name = match.group(2).strip()
        try:
            results = self.drive.search(old_name, limit=1)
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
        if not results:
            return AgentResult(content=f"No file named '{old_name}' found in Drive.", agent=self.name)
        file_info = results[0]
        action = HighRiskAction(
            type="external_submit",
            description=f"Rename in Drive: {file_info['name']} → {new_name}",
            scope=file_info["id"],
            impact="The file name will change in Drive.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "✏️  **Rename Drive File**\n\n"
                + key_value([
                    ("From", file_info["name"]),
                    ("To",   new_name),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "drive.rename",
                "file_id": file_info["id"],
                "new_name": new_name,
            },
        )

    def _handle_move(self, instruction: str) -> AgentResult:
        """Parse 'move <file> to <folder> in drive' and produce a confirm prompt."""
        m = re.search(
            r"move\s+(.+?)\s+to\s+(.+?)(?:\s+(?:in|on)\s+(?:my\s+)?(?:google\s+)?drive)?\s*$",
            instruction, re.I,
        )
        if not m:
            return AgentResult(
                content="Use: move <file name> to <folder name> in drive",
                agent=self.name,
            )
        src_name = m.group(1).strip().strip("'\"")
        dst_name = m.group(2).strip().strip("'\"")

        # Look up the source file.
        try:
            src_results = self.drive.search(src_name, limit=1)
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
        if not src_results:
            return AgentResult(content=f"No file named '{src_name}' found in Drive.", agent=self.name)
        src = src_results[0]

        # Look up the destination folder.
        try:
            dst_results = self.drive.search(
                f"mimeType='application/vnd.google-apps.folder' and name='{dst_name}'", limit=1
            )
        except Exception as exc:
            return AgentResult(content=f"Drive search failed: {exc}", agent=self.name, error=str(exc))
        if not dst_results:
            return AgentResult(
                content=(
                    f"No folder named '{dst_name}' found in Drive.\n"
                    f"Create it first with: create folder in drive called {dst_name}"
                ),
                agent=self.name,
            )
        dst = dst_results[0]

        action = HighRiskAction(
            type="file_move",
            description=f"Move '{src['name']}' into folder '{dst['name']}' in Drive",
            scope=src["id"],
            impact="The file will be removed from its current location in Drive.",
        )
        from baybot.formatter import key_value, badge
        return AgentResult(
            content=(
                "📦  **Move File in Drive**\n\n"
                + key_value([
                    ("File",   src["name"]),
                    ("To",     dst["name"]),
                ])
                + "\n\n"
                + badge("Type YES to confirm, or 'cancel' to abort.", "pending")
            ),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "drive.move",
                "file_id": src["id"],
                "file_name": src["name"],
                "folder_id": dst["id"],
                "folder_name": dst["name"],
            },
        )

    def _organize_drive(self, instruction: str) -> AgentResult:
        """Scan Drive root (or named folder), group files by type, detect duplicates.

        Returns a human-readable preview and a HighRiskAction whose data payload
        contains the full reorganisation plan so organize_drive_confirmed() can
        execute it without re-scanning.
        """
        # Optionally target a specific folder mentioned in the instruction.
        folder_id: str | None = None
        folder_name = "Drive root"
        m = re.search(r"(?:in|inside|folder)\s+([^\n]+?)\s*$", instruction, re.I)
        if m:
            _STRIP_CHARS = "'\"\u2018\u2019\u201c\u201d"
            candidate = m.group(1).strip().strip(_STRIP_CHARS)
            if candidate.lower() not in {"drive", "my drive", "google drive"}:
                try:
                    results = self.drive.search(
                        f"mimeType='application/vnd.google-apps.folder' and name='{candidate}'",
                        limit=1,
                    )
                    if results:
                        folder_id = results[0]["id"]
                        folder_name = results[0]["name"]
                except Exception:
                    pass  # Fall back to root.

        try:
            files = self.drive.list_files(folder_id=folder_id)
        except Exception as exc:
            return AgentResult(content=f"Could not list Drive files: {exc}", agent=self.name, error=str(exc))

        if not files:
            return AgentResult(content=f"No files found in {folder_name}.", agent=self.name)

        # Categorise each file (skip Google Workspace docs that have no extension).
        category_map: dict[str, list[dict]] = {cat: [] for cat in _FILE_CATEGORIES}
        category_map["Other"] = []
        uncategorised: list[dict] = []  # Google Docs / Sheets / etc.

        for f in files:
            mime = f.get("mimeType", "")
            if mime == "application/vnd.google-apps.folder":
                continue  # Skip sub-folders.
            if mime.startswith("application/vnd.google-apps."):
                uncategorised.append(f)
                continue
            ext = Path(f["name"]).suffix.lstrip(".").lower()
            placed = False
            for cat, exts in _FILE_CATEGORIES.items():
                if ext in exts:
                    category_map[cat].append(f)
                    placed = True
                    break
            if not placed:
                category_map["Other"].append(f)

        # Duplicate detection: files sharing the same lowercased name stem, ignoring copy suffixes.
        stem_groups: dict[str, list[str]] = {}
        for f in files:
            stem = Path(f["name"]).stem.lower()
            # Strip " (1)", "(1)", " - copy", " - copy (1)"
            stem = re.sub(r"(\s*-\s*copy)?\s*(?:\(\d+\))?$", "", stem).strip()
            stem_groups.setdefault(stem, []).append(f["name"])
        duplicates = {stem: names for stem, names in stem_groups.items() if len(names) > 1}

        # Build preview lines.
        from baybot.formatter import table, badge, bullet_list, divider
        plan_entries: list[dict] = []
        table_rows: list[dict] = []
        for cat, cat_files in category_map.items():
            if not cat_files:
                continue
            for f in cat_files:
                table_rows.append({"Category": cat, "File": f["name"][:34]})
                plan_entries.append({"file_id": f["id"], "file_name": f["name"], "category": cat})

        total = len(plan_entries)

        preview_parts = [
            f"☁️  **Drive Organise Preview** — `{folder_name}`\n",
            table(table_rows, ["Category", "File"]) if table_rows else "(nothing to move)",
        ]

        if uncategorised:
            preview_parts += [
                f"\n{divider(44)}",
                badge(f"Google Docs/Sheets/etc. ({len(uncategorised)}) — left in place", "info"),
            ]

        if duplicates:
            dup_items = [", ".join(names) for names in duplicates.values()]
            preview_parts += [
                f"\n{divider(44)}",
                badge("Possible duplicates (flagged only — not deleted)", "warning"),
                bullet_list(dup_items, icon="⚠️"),
            ]

        preview_parts += [
            f"\n{divider(44)}",
            f"  {total} file{'s' if total != 1 else ''} will be moved into category folders.",
            badge("Type YES to confirm, or 'cancel' to abort.", "pending"),
        ]

        if total == 0:
            return AgentResult(
                content=f"Nothing to organise in {folder_name} — all files are already in folders or unrecognised.",
                agent=self.name,
            )

        action = HighRiskAction(
            type="drive_organize",
            description=f"Organise {total} files in {folder_name} into category folders",
            scope=folder_id or "root",
            impact="Files will be moved into sub-folders. Google Docs/Sheets are left untouched.",
        )
        return AgentResult(
            content="\n".join(preview_parts),
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "drive.organize",
                "folder_id": folder_id or "root",
                "folder_name": folder_name,
                "plan": plan_entries,
            },
        )

    # ── Confirmed action executors (called by orchestrator after YES) ──────

    def upload_confirmed(self, path: str) -> str:
        """Execute a confirmed upload.  Returns file ID."""
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")
        result = self.drive.upload_file(path)
        return f"Uploaded {result['name']} (ID: {result['id']})"

    def download_confirmed(self, file_id: str, dest_path: str) -> str:
        """Execute a confirmed download.  Returns local path."""
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")
        path = self.drive.download_file(file_id, dest_path)
        return f"Downloaded to {path}"

    def create_folder_confirmed(self, name: str) -> str:
        """Execute a confirmed folder creation.  Returns folder ID."""
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")
        result = self.drive.create_folder(name)
        return f"Created folder '{result['name']}' (ID: {result['id']})"

    def delete_confirmed(self, file_id: str) -> str:
        """Execute a confirmed file deletion (trash)."""
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")
        self.drive.delete_file(file_id)
        return f"Trashed file {file_id}"

    def move_confirmed(self, file_id: str, folder_id: str) -> str:
        """Execute a confirmed Drive file move."""
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")
        result = self.drive.move_file(file_id, folder_id)
        return f"Moved '{result.get('name', file_id)}' to folder {folder_id}."

    def organize_drive_confirmed(self, plan: list[dict], folder_id: str = "root") -> str:
        """Execute the Drive reorganisation after user confirmation.

        *plan* is the list of dicts from the preview's data["plan"]:
            [{"file_id": str, "file_name": str, "category": str}, ...]
        """
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")

        # Ensure each category folder exists (create if absent).
        parent = None if folder_id == "root" else folder_id
        folder_cache: dict[str, str] = {}  # category -> folder_id
        for entry in plan:
            cat = entry["category"]
            if cat not in folder_cache:
                # Search for existing folder with that name.
                try:
                    q = f"mimeType='application/vnd.google-apps.folder' and name='{cat}'"
                    if parent:
                        q += f" and '{parent}' in parents"
                    existing = self.drive.search(q, limit=1)
                    if existing:
                        folder_cache[cat] = existing[0]["id"]
                    else:
                        result = self.drive.create_folder(
                            cat, **({"parent_id": parent} if parent else {})
                        )
                        folder_cache[cat] = result["id"]
                except Exception as exc:
                    # Skip this category on error rather than aborting everything.
                    folder_cache[cat] = "__error__"
                    continue

        moved, errors = 0, 0
        for entry in plan:
            cat = entry["category"]
            dest_id = folder_cache.get(cat, "__error__")
            if dest_id == "__error__":
                errors += 1
                continue
            try:
                self.drive.move_file(entry["file_id"], dest_id)
                moved += 1
            except Exception:
                errors += 1

        summary = f"Organised {moved} files into category folders."
        if errors:
            summary += f" ({errors} files could not be moved — check Drive permissions.)"
        return summary



    # ── Utilities ──────────────────────────────────────────────────────────

    @staticmethod
    def _extract_path(text: str) -> str | None:
        """Extract a file path from the instruction text."""
        # Windows absolute paths like E:\docs\file.pdf or C:/Users/...
        match = re.search(r"([A-Za-z]:[\\\/]\S+)", text)
        if match:
            return match.group(1).strip().rstrip(".,;")
        # Unix-style absolute paths
        match = re.search(r"(\/[\w\-\/\.]+)", text)
        if match:
            return match.group(1).strip().rstrip(".,;")
        # Relative paths with extension
        match = re.search(r"(\S+\.\w{1,6})", text)
        if match:
            candidate = match.group(1).strip().rstrip(".,;")
            # Skip common keywords that look like paths
            if candidate.lower() not in {"e.g.", "i.e.", "drive.py"}:
                return candidate
        return None


def _human_size(size_bytes: int) -> str:
    """Convert bytes to a human-readable string."""
    if size_bytes == 0:
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.0f} {unit}" if unit == "B" else f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024  # type: ignore[assignment]
    return f"{size_bytes:.1f} TB"
