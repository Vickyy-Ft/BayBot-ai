from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential, RetryError

from baybot.config import GoogleConfig
from baybot.services.credentials import CredentialStore


GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
CALENDAR_SCOPES = ["https://www.googleapis.com/auth/calendar"]
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]


def _unwrap_retry_error(exc: Exception) -> str:
    """Extract the real error message from a tenacity RetryError.

    tenacity wraps the last exception inside ``RetryError.last_attempt``.
    Without this, callers see the useless ``RetryError[<Future...>]`` string.
    """
    if isinstance(exc, RetryError):
        try:
            inner = exc.last_attempt.exception()
            if inner is not None:
                return _friendly_google_error(inner)
        except Exception:
            pass
    return _friendly_google_error(exc)


def _friendly_google_error(exc: Exception) -> str:
    """Convert raw Google API / network errors into actionable user messages."""
    msg = str(exc)

    # Empty-body / JSON parse errors → token almost always expired
    if "Expecting value" in msg or "JSONDecodeError" in msg or "line 1 column 1" in msg:
        return (
            "Google returned an empty response — your OAuth token is likely expired. "
            "Re-authenticate: delete the stored token then run baybot again."
        )
    if "invalid_grant" in msg or "Token has been expired" in msg:
        return (
            "Your Google OAuth token has been revoked or expired. "
            "Re-authenticate by running: baybot ask 'check my inbox'"
        )
    if "HttpError 401" in msg or "status: 401" in msg.lower():
        return "Google API returned 401 Unauthorized. Re-authenticate your Google account."
    if "HttpError 403" in msg or "status: 403" in msg.lower():
        return "Google API returned 403 Forbidden. Check your OAuth scopes and permissions."
    if "HttpError 429" in msg or "status: 429" in msg.lower():
        return "Google API rate limit hit (429). Wait a moment and try again."
    if "Connection" in msg or "timeout" in msg.lower() or "socket" in msg.lower():
        return "Could not reach Google's servers. Check your internet connection."
    return msg


class GoogleAuthService:
    def __init__(self, config: GoogleConfig, credentials: CredentialStore) -> None:
        self.config = config
        self.credentials = credentials

    def _load_credentials(self, token_name: str, scopes: list[str]) -> Any:
        token = self.credentials.get_json(token_name)
        if token:
            from google.oauth2.credentials import Credentials  # type: ignore

            creds = Credentials.from_authorized_user_info(token, scopes)
            if creds and creds.valid:
                return creds
            if creds and creds.expired and creds.refresh_token:
                try:
                    from google.auth.transport.requests import Request  # type: ignore
                    creds.refresh(Request())
                    self.credentials.set_json(
                        token_name,
                        __import__('json').loads(creds.to_json()),
                    )
                    return creds
                except Exception as exc:
                    raise RuntimeError(
                        f"Google token refresh failed for '{token_name}'. "
                        f"Re-authenticate by deleting the token and running: "
                        f"baybot ask 'check my inbox'\n  Cause: {exc}"
                    ) from exc
            if creds and creds.expired and not creds.refresh_token:
                raise RuntimeError(
                    f"Google token '{token_name}' is expired and has no refresh token. "
                    f"Delete the stored token and re-authenticate:\n"
                    f"  python -m baybot ask 'check my inbox'"
                )
        return self._run_oauth(token_name, scopes)

    def _run_oauth(self, token_name: str, scopes: list[str]) -> Any:
        client_secret = Path(self.config.client_secret_file)
        if not client_secret.exists():
            raise RuntimeError(f"Missing Google OAuth client secret: {client_secret}")
        from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore

        flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), scopes)
        creds = flow.run_local_server(port=0)
        self.credentials.set_json(token_name, __import__('json').loads(creds.to_json()))
        return creds

    def gmail(self) -> Any:
        from googleapiclient.discovery import build  # type: ignore

        return build(
            "gmail",
            "v1",
            credentials=self._load_credentials(self.config.gmail_token_name, GMAIL_SCOPES),
        )

    def calendar(self) -> Any:
        from googleapiclient.discovery import build  # type: ignore

        return build(
            "calendar",
            "v3",
            credentials=self._load_credentials(self.config.calendar_token_name, CALENDAR_SCOPES),
        )

    def drive(self) -> Any:
        from googleapiclient.discovery import build  # type: ignore

        return build(
            "drive",
            "v3",
            credentials=self._load_credentials(self.config.drive_token_name, DRIVE_SCOPES),
        )


class GmailService:
    def __init__(self, auth: GoogleAuthService) -> None:
        self.auth = auth

    def unread_summary(self, *, limit: int = 10) -> list[dict[str, str]]:
        try:
            svc = self.auth.gmail()
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        try:
            response = (
                svc.users()
                .messages()
                .list(userId="me", labelIds=["UNREAD"], maxResults=limit)
                .execute()
            )
        except Exception as exc:
            raise RuntimeError(_unwrap_retry_error(exc)) from exc
        messages = []
        for item in response.get("messages", []):
            try:
                msg = (
                    svc.users()
                    .messages()
                    .get(userId="me", id=item["id"], format="metadata")
                    .execute()
                )
            except Exception:
                continue
            headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
            messages.append(
                {
                    "id": item["id"],
                    "from": headers.get("from", ""),
                    "subject": headers.get("subject", ""),
                    "snippet": msg.get("snippet", ""),
                }
            )
        return messages

    def create_draft(self, to: str, subject: str, body: str) -> str:
        svc = self.auth.gmail()
        raw = _email_raw(to=to, subject=subject, body=body)
        draft = svc.users().drafts().create(userId="me", body={"message": {"raw": raw}}).execute()
        return str(draft["id"])

    def send_email(self, to: str, subject: str, body: str) -> str:
        svc = self.auth.gmail()
        raw = _email_raw(to=to, subject=subject, body=body)
        sent = svc.users().messages().send(userId="me", body={"raw": raw}).execute()
        return str(sent["id"])

    def send_email_with_attachment(self, to: str, subject: str, body: str, attachment_path: str) -> str:
        """Send an email with a file attachment."""
        svc = self.auth.gmail()
        raw = _email_raw_with_attachment(to=to, subject=subject, body=body, attachment_path=attachment_path)
        sent = svc.users().messages().send(userId="me", body={"raw": raw}).execute()
        return str(sent["id"])

    def search(self, query: str, *, limit: int = 10) -> list[dict[str, str]]:
        """Search Gmail by query string (e.g., 'from:john invoices')."""
        try:
            svc = self.auth.gmail()
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        try:
            response = (
                svc.users()
                .messages()
                .list(userId="me", q=query, maxResults=limit)
                .execute()
            )
        except Exception as exc:
            raise RuntimeError(_unwrap_retry_error(exc)) from exc
        messages = []
        for item in response.get("messages", []):
            try:
                msg = (
                    svc.users()
                    .messages()
                    .get(userId="me", id=item["id"], format="metadata")
                    .execute()
                )
            except Exception:
                continue
            headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
            messages.append(
                {
                    "id": item["id"],
                    "from": headers.get("from", ""),
                    "subject": headers.get("subject", ""),
                    "snippet": msg.get("snippet", ""),
                }
            )
        return messages


class CalendarService:
    def __init__(self, auth: GoogleAuthService) -> None:
        self.auth = auth

    def upcoming(self, *, days: int = 7, limit: int = 10) -> list[dict[str, Any]]:
        svc = self.auth.calendar()
        now = datetime.now(timezone.utc)
        events = (
            svc.events()
            .list(
                calendarId="primary",
                timeMin=now.isoformat(),
                timeMax=(now + timedelta(days=days)).isoformat(),
                maxResults=limit,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        return list(events.get("items", []))

    def create_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        recurrence: str = "",
    ) -> str:
        svc = self.auth.calendar()
        event = {
            "summary": summary,
            "description": description,
            "start": {"dateTime": start_iso},
            "end": {"dateTime": end_iso},
        }
        if recurrence:
            event["recurrence"] = [recurrence]
            
        created = svc.events().insert(calendarId="primary", body=event).execute()
        return str(created["id"])

    def find_events(self, keyword: str, *, days: int = 30, limit: int = 10) -> list[dict[str, Any]]:
        """Return events whose summary contains *keyword* (case-insensitive), within *days* days."""
        events = self.upcoming(days=days, limit=50)
        kw = keyword.lower()
        matched = [e for e in events if kw in e.get("summary", "").lower()]
        return matched[:limit]

    def delete_event(self, event_id: str) -> None:
        """Permanently delete a calendar event by ID."""
        svc = self.auth.calendar()
        svc.events().delete(calendarId="primary", eventId=event_id).execute()

    def patch_event(self, event_id: str, *, start_iso: str, end_iso: str) -> dict[str, Any]:
        """Reschedule an event by patching its start/end times."""
        svc = self.auth.calendar()
        body = {
            "start": {"dateTime": start_iso},
            "end": {"dateTime": end_iso},
        }
        return svc.events().patch(
            calendarId="primary", eventId=event_id, body=body
        ).execute()



def _email_raw(*, to: str, subject: str, body: str) -> str:
    msg = EmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def _email_raw_with_attachment(*, to: str, subject: str, body: str, attachment_path: str) -> str:
    """Build a raw email with a file attachment."""
    import mimetypes
    from email.mime.base import MIMEBase
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    from email import encoders

    msg = MIMEMultipart()
    msg["To"] = to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    file_path = Path(attachment_path)
    mime_type, _ = mimetypes.guess_type(str(file_path))
    mime_type = mime_type or "application/octet-stream"
    main_type, sub_type = mime_type.split("/", 1)

    with open(file_path, "rb") as f:
        attachment = MIMEBase(main_type, sub_type)
        attachment.set_payload(f.read())
    encoders.encode_base64(attachment)
    attachment.add_header("Content-Disposition", "attachment", filename=file_path.name)
    msg.attach(attachment)

    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


class DriveService:
    """Google Drive API wrapper — list, search, upload, download, manage files."""

    def __init__(self, auth: GoogleAuthService) -> None:
        self.auth = auth

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def list_files(
        self,
        *,
        folder_id: str | None = None,
        limit: int = 20,
        mime_type: str | None = None,
    ) -> list[dict[str, str]]:
        """List files (default: recent across all drive)."""
        try:
            svc = self.auth.drive()
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        query_parts = ["trashed = false"]
        if folder_id:
            query_parts.append(f"'{folder_id}' in parents")
        if mime_type:
            query_parts.append(f"mimeType = '{mime_type}'")
        q = " and ".join(query_parts)
        try:
            response = (
                svc.files()
                .list(
                    q=q,
                    pageSize=limit,
                    fields="files(id, name, mimeType, size, modifiedTime, parents)",
                    orderBy="modifiedTime desc",
                )
                .execute()
            )
        except RetryError as exc:
            raise RuntimeError(_unwrap_retry_error(exc)) from exc
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        return [
            {
                "id": f["id"],
                "name": f["name"],
                "mimeType": f.get("mimeType", ""),
                "size": f.get("size", "0"),
                "modifiedTime": f.get("modifiedTime", ""),
            }
            for f in response.get("files", [])
        ]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def search(self, query: str, *, limit: int = 20) -> list[dict[str, str]]:
        """Full-text search across Drive."""
        try:
            svc = self.auth.drive()
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        q = f"fullText contains '{query}' and trashed = false"
        try:
            response = (
                svc.files()
                .list(
                    q=q,
                    pageSize=limit,
                    fields="files(id, name, mimeType, size, modifiedTime)",
                    orderBy="modifiedTime desc",
                )
                .execute()
            )
        except RetryError as exc:
            raise RuntimeError(_unwrap_retry_error(exc)) from exc
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        return [
            {
                "id": f["id"],
                "name": f["name"],
                "mimeType": f.get("mimeType", ""),
                "size": f.get("size", "0"),
                "modifiedTime": f.get("modifiedTime", ""),
            }
            for f in response.get("files", [])
        ]

    def upload_file(
        self,
        local_path: str,
        *,
        folder_id: str = "root",
        name: str | None = None,
    ) -> dict[str, str]:
        """Upload a local file to Drive.  Returns {id, name, mimeType}."""
        import mimetypes
        from googleapiclient.http import MediaFileUpload  # type: ignore

        svc = self.auth.drive()
        file_path = Path(local_path)
        file_name = name or file_path.name
        mime, _ = mimetypes.guess_type(str(file_path))
        mime = mime or "application/octet-stream"

        metadata: dict[str, Any] = {"name": file_name, "parents": [folder_id]}
        media = MediaFileUpload(str(file_path), mimetype=mime, resumable=True)
        created = (
            svc.files()
            .create(body=metadata, media_body=media, fields="id, name, mimeType")
            .execute()
        )
        return {
            "id": created["id"],
            "name": created["name"],
            "mimeType": created.get("mimeType", ""),
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def download_file(self, file_id: str, dest_path: str) -> str:
        """Download a Drive file to a local path.  Returns the destination path."""
        from googleapiclient.http import MediaIoBaseDownload  # type: ignore

        try:
            svc = self.auth.drive()
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        try:
            request = svc.files().get_media(fileId=file_id)
            dest = Path(dest_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
        except RetryError as exc:
            raise RuntimeError(_unwrap_retry_error(exc)) from exc
        except Exception as exc:
            raise RuntimeError(_friendly_google_error(exc)) from exc
        return str(dest)

    def create_folder(self, name: str, *, parent_id: str = "root") -> dict[str, str]:
        """Create a folder in Drive.  Returns {id, name}."""
        svc = self.auth.drive()
        metadata: dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        }
        folder = svc.files().create(body=metadata, fields="id, name").execute()
        return {"id": folder["id"], "name": folder["name"]}

    def move_file(self, file_id: str, new_parent_id: str) -> dict[str, str]:
        """Move a file to a different folder."""
        svc = self.auth.drive()
        # Get current parents to remove.
        file = svc.files().get(fileId=file_id, fields="parents").execute()
        previous_parents = ",".join(file.get("parents", []))
        updated = (
            svc.files()
            .update(
                fileId=file_id,
                addParents=new_parent_id,
                removeParents=previous_parents,
                fields="id, name, parents",
            )
            .execute()
        )
        return {"id": updated["id"], "name": updated["name"]}

    def rename_file(self, file_id: str, new_name: str) -> dict[str, str]:
        """Rename a file or folder."""
        svc = self.auth.drive()
        updated = (
            svc.files()
            .update(fileId=file_id, body={"name": new_name}, fields="id, name")
            .execute()
        )
        return {"id": updated["id"], "name": updated["name"]}

    def delete_file(self, file_id: str) -> str:
        """Move a file to trash.  Returns the file ID."""
        svc = self.auth.drive()
        svc.files().update(fileId=file_id, body={"trashed": True}).execute()
        return file_id

    def get_file_metadata(self, file_id: str) -> dict[str, Any]:
        """Get detailed metadata for a single file."""
        svc = self.auth.drive()
        return svc.files().get(
            fileId=file_id,
            fields="id, name, mimeType, size, modifiedTime, createdTime, owners, parents, webViewLink",
        ).execute()
