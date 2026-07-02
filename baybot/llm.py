from __future__ import annotations

import json
import urllib.error
import urllib.request
import socket
import time
from dataclasses import dataclass, field
from typing import Any

from .config import LLMConfig
from .errors import BaybotError
from .services.rate_limiter import RateLimiter


@dataclass
class ChatMessage:
    role: str
    content: str


class OllamaClient:
    def __init__(self, config: LLMConfig, *, rate_limiter: RateLimiter | None = None) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        # Shared rate limiter; falls back to a private one when not provided.
        self._limiter: RateLimiter = rate_limiter or RateLimiter()

        # Short-lived cache for availability check
        self._is_available_cache: bool | None = None
        self._last_available_check: float = 0
        self._cache_ttl = 10.0  # seconds

    def is_available(self) -> bool:
        now = time.time()
        if self._is_available_cache is not None and (now - self._last_available_check) < self._cache_ttl:
            return self._is_available_cache

        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=2) as response:
                available = response.status == 200
        except OSError:
            available = False

        self._is_available_cache = available
        self._last_available_check = now
        return available

    def chat(self, messages: list[ChatMessage], *, model: str | None = None) -> str:
        self._limiter.acquire("ollama")
        payload: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": [message.__dict__ for message in messages],
            "stream": False,
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BaybotError(f"Ollama returned HTTP {exc.code}") from exc
        except (socket.timeout, TimeoutError) as exc:
            raise BaybotError(f"Ollama took too long to respond (exceeded timeout of {self.config.timeout_s}s). Try a smaller file or faster model.") from exc
        except OSError as exc:
            raise BaybotError("Ollama is not reachable on localhost") from exc
        try:
            return str(body["message"]["content"]).strip()
        except (KeyError, TypeError) as exc:
            raise BaybotError("Unexpected Ollama response format") from exc

    def chat_with_images(self, prompt: str, images_base64: list[str], *, model: str | None = None) -> str:
        self._limiter.acquire("ollama")
        payload: dict[str, Any] = {
            "model": model or self.config.vision_model,
            "messages": [{"role": "user", "content": prompt, "images": images_base64}],
            "stream": False,
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s * 2) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BaybotError(f"Ollama vision returned HTTP {exc.code}") from exc
        except (socket.timeout, TimeoutError) as exc:
            raise BaybotError(f"Ollama took too long to respond (exceeded timeout of {self.config.timeout_s*2}s). Try a smaller file or faster model.") from exc
        except OSError as exc:
            raise BaybotError("Ollama is not reachable on localhost") from exc
        try:
            return str(body["message"]["content"]).strip()
        except (KeyError, TypeError) as exc:
            raise BaybotError("Unexpected Ollama vision response format") from exc

    def embed(self, text: str, *, model: str = "nomic-embed-text") -> list[float]:
        self._limiter.acquire("ollama")
        payload: dict[str, Any] = {"model": model, "prompt": text}
        request = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BaybotError(f"Ollama embeddings returned HTTP {exc.code}") from exc
        except OSError as exc:
            raise BaybotError("Ollama is not reachable on localhost") from exc
        embedding = body.get("embedding")
        if not isinstance(embedding, list):
            raise BaybotError("Unexpected Ollama embedding response format")
        return [float(value) for value in embedding]
