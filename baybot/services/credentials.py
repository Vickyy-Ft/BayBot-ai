from __future__ import annotations

import base64
import json
import os
import platform
import ctypes
from ctypes import wintypes
from pathlib import Path
from typing import Any


class CredentialStore:
    """Encrypted local credential storage.

    Uses Windows DPAPI when available. On other platforms it requires `cryptography` and a
    BAYBOT_SECRET_KEY environment variable containing a Fernet key.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def set_json(self, name: str, payload: dict[str, Any]) -> Path:
        data = json.dumps(payload).encode("utf-8")
        encrypted = self._encrypt(data)
        path = self.root / f"{name}.enc"
        path.write_bytes(encrypted)
        return path

    def get_json(self, name: str) -> dict[str, Any] | None:
        path = self.root / f"{name}.enc"
        if not path.exists():
            return None
        data = self._decrypt(path.read_bytes())
        return json.loads(data.decode("utf-8"))

    def set_text(self, name: str, value: str) -> Path:
        path = self.root / f"{name}.enc"
        path.write_bytes(self._encrypt(value.encode("utf-8")))
        return path

    def get_text(self, name: str) -> str | None:
        path = self.root / f"{name}.enc"
        if not path.exists():
            return None
        return self._decrypt(path.read_bytes()).decode("utf-8")

    def _encrypt(self, data: bytes) -> bytes:
        if platform.system() == "Windows":
            return b"dpapi:" + _dpapi_protect(data)
        return b"fernet:" + _fernet_encrypt(data)

    def _decrypt(self, data: bytes) -> bytes:
        if data.startswith(b"dpapi:"):
            return _dpapi_unprotect(data[len(b"dpapi:") :])
        if data.startswith(b"fernet:"):
            return _fernet_decrypt(data[len(b"fernet:") :])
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
