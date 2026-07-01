from __future__ import annotations

import base64
import json
import logging
import os
import platform
import stat
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

# Credential envelope version written alongside every secret.
_ENVELOPE_VERSION = 1

# How long (seconds) before a stored credential is considered expired and a
# warning is emitted.  Callers may pass their own ttl_s to set_* methods.
_DEFAULT_TTL_S: int | None = None  # None = never expires by default


class CredentialStore:
    """Encrypted local credential storage.

    Security properties
    -------------------
    * **Encryption** — Windows DPAPI when running on Windows (user-scope,
      no portable key material); Fernet + BAYBOT_SECRET_KEY on other platforms.
    * **File permissions** — credential files are restricted to the current
      user on POSIX systems (mode 0o600).
    * **Metadata envelope** — every credential is stored with a creation
      timestamp and optional TTL so callers can detect stale tokens.
    * **Key separation** — each logical credential lives in its own ``.enc``
      file; a compromise of one file does not expose others.

    Parameters
    ----------
    root:
        Directory used to store ``.enc`` files.  Created if it does not exist.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        # Restrict the credentials directory itself on POSIX.
        if platform.system() != "Windows":
            try:
                os.chmod(self.root, stat.S_IRWXU)
            except OSError as exc:
                logger.warning("Could not restrict credentials directory permissions: %s", exc)

    # ── Public API ────────────────────────────────────────────────────────────

    def set_json(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        ttl_s: int | None = _DEFAULT_TTL_S,
    ) -> Path:
        """Encrypt and persist *payload* as JSON.

        Args:
            name:    Logical credential name (used as the filename stem).
            payload: Arbitrary JSON-serialisable dict.
            ttl_s:   Optional lifetime in seconds.  ``None`` means no expiry.

        Returns:
            Path to the written ``.enc`` file.
        """
        data = json.dumps(payload).encode("utf-8")
        return self._write(name, data, ttl_s=ttl_s)

    def get_json(self, name: str) -> dict[str, Any] | None:
        """Decrypt and return a previously stored JSON credential.

        Returns ``None`` if the credential does not exist.
        Logs a warning if the stored credential has expired.
        """
        raw = self._read(name)
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))

    def set_text(
        self,
        name: str,
        value: str,
        *,
        ttl_s: int | None = _DEFAULT_TTL_S,
    ) -> Path:
        """Encrypt and persist a plain-text *value*.

        Args:
            name:  Logical credential name.
            value: The secret string to store.
            ttl_s: Optional lifetime in seconds.

        Returns:
            Path to the written ``.enc`` file.
        """
        return self._write(name, value.encode("utf-8"), ttl_s=ttl_s)

    def get_text(self, name: str) -> str | None:
        """Decrypt and return a previously stored text credential.

        Returns ``None`` if the credential does not exist.
        Logs a warning if the stored credential has expired.
        """
        raw = self._read(name)
        if raw is None:
            return None
        return raw.decode("utf-8")

    def delete(self, name: str) -> bool:
        """Remove a stored credential.

        Returns:
            ``True`` if the file existed and was deleted, ``False`` otherwise.
        """
        path = self.root / f"{name}.enc"
        if path.exists():
            path.unlink()
            return True
        return False

    def is_expired(self, name: str) -> bool | None:
        """Check whether a credential has passed its TTL.

        Returns:
            ``True``  — expired.
            ``False`` — still valid or no TTL was set.
            ``None``  — credential does not exist.
        """
        path = self.root / f"{name}.enc"
        if not path.exists():
            return None
        try:
            envelope = self._load_envelope(path.read_bytes())
            return self._check_expiry(name, envelope, warn=False)
        except Exception:
            return None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _write(self, name: str, data: bytes, *, ttl_s: int | None) -> Path:
        """Wrap *data* in a metadata envelope, encrypt, and write to disk."""
        envelope = {
            "v": _ENVELOPE_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "ttl_s": ttl_s,
            "payload": base64.b64encode(data).decode("ascii"),
        }
        raw = json.dumps(envelope).encode("utf-8")
        encrypted = self._encrypt(raw)
        path = self.root / f"{name}.enc"
        path.write_bytes(encrypted)
        # Restrict the file to the owner only on POSIX.
        if platform.system() != "Windows":
            try:
                os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
            except OSError as exc:
                logger.warning("Could not restrict credential file permissions for %s: %s", name, exc)
        return path

    def _read(self, name: str) -> bytes | None:
        """Decrypt and unwrap the stored credential for *name*.

        Returns the raw payload bytes, or ``None`` if not found.
        """
        path = self.root / f"{name}.enc"
        if not path.exists():
            return None
        try:
            encrypted = path.read_bytes()
            raw = self._decrypt(encrypted)
            envelope = self._load_envelope(raw)
            self._check_expiry(name, envelope, warn=True)
            payload_b64 = envelope.get("payload", "")
            return base64.b64decode(payload_b64)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.error("Credential '%s' envelope is corrupt: %s", name, exc)
            return None
        except RuntimeError:
            # Decryption failed — could be a legacy file without envelope.
            # Attempt a direct decrypt for backwards-compatibility.
            try:
                return self._decrypt(encrypted)
            except Exception:
                logger.error("Failed to decrypt credential '%s'; it may need to be re-stored.", name)
                return None

    @staticmethod
    def _load_envelope(raw: bytes) -> dict[str, Any]:
        """Parse the JSON envelope wrapping a payload."""
        return json.loads(raw.decode("utf-8"))

    @staticmethod
    def _check_expiry(name: str, envelope: dict[str, Any], *, warn: bool) -> bool:
        """Return ``True`` if the credential has expired.

        Emits a warning via the module logger when *warn* is True.
        """
        ttl_s = envelope.get("ttl_s")
        if ttl_s is None:
            return False
        created_str = envelope.get("created_at", "")
        try:
            created = datetime.fromisoformat(created_str)
        except ValueError:
            return False
        now = datetime.now(timezone.utc)
        # Ensure both datetimes are timezone-aware for comparison.
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age_s = (now - created).total_seconds()
        if age_s > ttl_s:
            if warn:
                logger.warning(
                    "Credential '%s' expired %.0f seconds ago (TTL was %d s). "
                    "Re-authenticate to refresh it.",
                    name,
                    age_s - ttl_s,
                    ttl_s,
                )
            return True
        return False

    def _encrypt(self, data: bytes) -> bytes:
        if platform.system() == "Windows":
            return b"dpapi:" + _dpapi_protect(data)
        return b"fernet:" + _fernet_encrypt(data)

    def _decrypt(self, data: bytes) -> bytes:
        if data.startswith(b"dpapi:"):
            return _dpapi_unprotect(data[len(b"dpapi:"):])
        if data.startswith(b"fernet:"):
            return _fernet_decrypt(data[len(b"fernet:"):])
        raise RuntimeError("Unsupported credential encryption format")


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> _DataBlob:
    buffer = ctypes.create_string_buffer(data)
    return _DataBlob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))


def _dpapi_protect(data: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = _blob(data)
    out_blob = _DataBlob()
    if not crypt32.CryptProtectData(
        ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)
    ):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(data: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = _blob(data)
    out_blob = _DataBlob()
    if not crypt32.CryptUnprotectData(
        ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)
    ):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _fernet() -> Any:
    key = os.environ.get("BAYBOT_SECRET_KEY")
    if not key:
        raise RuntimeError(
            "Encrypted credentials require BAYBOT_SECRET_KEY on non-Windows systems"
        )
    from cryptography.fernet import Fernet  # type: ignore

    return Fernet(key.encode("utf-8"))


def generate_fernet_key() -> str:
    try:
        from cryptography.fernet import Fernet  # type: ignore

        return Fernet.generate_key().decode("utf-8")
    except Exception:
        return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


def _fernet_encrypt(data: bytes) -> bytes:
    return _fernet().encrypt(data)


def _fernet_decrypt(data: bytes) -> bytes:
    return _fernet().decrypt(data)
