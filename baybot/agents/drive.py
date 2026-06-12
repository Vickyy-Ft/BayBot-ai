from __future__ import annotations

import os
import re
from pathlib import Path

from baybot.models import AgentResult, AgentTask, HighRiskAction
from baybot.services.google import DriveService

from .base import BaseAgent


class DriveAgent(BaseAgent):
    """Google Drive agent — list, search, upload, download, and manage files."""

    name = "DRIVE_AGENT"

    def __init__(self, drive: DriveService | None = None) -> None:
        self.drive = drive

    @property
    def capabilities(self) -> list[str]:
        return [
            "drive", "google drive", "upload", "upload file", "upload to drive",
            "download from drive", "search drive", "list drive", "drive files",
            "create folder in drive", "move file in drive", "rename in drive",
            "delete from drive", "my drive", "shared drive",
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

        # ── Search ─────────────────────────────────────────────────────
        if any(kw in lowered for kw in ["search drive", "find in drive", "look for", "search my drive"]):
            return self._handle_search(task.instruction)

        # ── List files (default) ───────────────────────────────────────
        if any(kw in lowered for kw in [
            "list drive", "drive files", "show drive", "my drive",
            "what's in my drive", "what is in my drive", "show files",
        ]):
            return self._handle_list()

        # If just "drive" is mentioned, show file listing as default.
        return self._handle_list()

    # ── Handlers ───────────────────────────────────────────────────────────

    def _handle_list(self) -> AgentResult:
        try:
            files = self.drive.list_files()
        except Exception as exc:
            return AgentResult(content=f"Drive list failed: {exc}", agent=self.name, error=str(exc))
        if not files:
            return AgentResult(content="Your Google Drive root is empty.", agent=self.name)
        lines = [f"Google Drive files ({len(files)}):"]
        for f in files:
            size = _human_size(int(f.get("size", 0) or 0))
            icon = "📁" if "folder" in f.get("mimeType", "") else "📄"
            lines.append(f"  {icon} {f['name']}  ({size})  — {f['modifiedTime'][:10]}")
        return AgentResult(content="\n".join(lines), agent=self.name)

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
        lines = [f"Search results for '{query}' ({len(files)} files):"]
        for f in files:
            size = _human_size(int(f.get("size", 0) or 0))
            icon = "📁" if "folder" in f.get("mimeType", "") else "📄"
            lines.append(f"  {icon} {f['name']}  ({size})  — {f['modifiedTime'][:10]}")
        return AgentResult(content="\n".join(lines), agent=self.name)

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
        return AgentResult(
            content=f"Ready to upload:\n  File: {file_path}\n  Destination: Google Drive root\n\nType YES to confirm.",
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
        return AgentResult(
            content=f"Found: {file_info['name']}\n  Destination: {downloads}\n\nType YES to confirm.",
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
        return AgentResult(
            content=f"Ready to create folder:\n  Name: {name}\n  Location: Google Drive root\n\nType YES to confirm.",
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
        return AgentResult(
            content=f"Ready to trash:\n  File: {file_info['name']}\n  ID: {file_info['id']}\n\nType YES to confirm.",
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
        return AgentResult(
            content=f"Ready to rename:\n  {file_info['name']} → {new_name}\n\nType YES to confirm.",
            agent=self.name,
            high_risk_action=action,
            data={
                "pending_tool": "drive.rename",
                "file_id": file_info["id"],
                "new_name": new_name,
            },
        )

    def _handle_move(self, instruction: str) -> AgentResult:
        return AgentResult(
            content=(
                "To move files, I need the file name and destination folder name.\n"
                "E.g., move report.pdf to Projects folder in drive\n\n"
                "For now, you can search drive to find file IDs and folder IDs."
            ),
            agent=self.name,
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

    def rename_confirmed(self, file_id: str, new_name: str) -> str:
        """Execute a confirmed rename."""
        if not self.drive:
            raise RuntimeError("Google Drive service is not configured.")
        result = self.drive.rename_file(file_id, new_name)
        return f"Renamed to '{result['name']}'"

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
