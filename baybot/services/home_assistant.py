from __future__ import annotations

import json
import urllib.request
from typing import Any

from baybot.config import HomeAssistantConfig
from baybot.services.credentials import CredentialStore


class HomeAssistantService:
    def __init__(self, config: HomeAssistantConfig, credentials: CredentialStore) -> None:
        self.config = config
        self.credentials = credentials

    def _token(self) -> str:
        token = self.credentials.get_text(self.config.token_name)
        if not self.config.url or not token:
            raise RuntimeError("Configure home_assistant.url and store its token first.")
        return token

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        token = self._token()
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.config.url.rstrip("/") + path,
            data=data,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method="POST" if payload is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))

    def states(self) -> Any:
        return self._request("/api/states")

    def call_service(self, domain: str, service: str, data: dict[str, Any]) -> Any:
        return self._request(f"/api/services/{domain}/{service}", data)
