"""
Token-bucket rate limiter for BayBot external API calls.

Each integration (Ollama, Google APIs, web search) gets its own named
bucket so limits are enforced independently without shared state.

Usage
-----
    from baybot.services.rate_limiter import RateLimiter

    limiter = RateLimiter()

    # Block until a call is allowed (max 60 Ollama calls/min):
    limiter.acquire("ollama")

    # Non-blocking check — returns False if quota exhausted:
    if limiter.try_acquire("google", tokens=1):
        make_google_api_call()
    else:
        raise QuotaExceededError("google", retry_after=limiter.retry_after("google"))

Bucket defaults
---------------
    "ollama"       – 60 req/min  (local model, generous)
    "google"       – 30 req/min  (Gmail + Calendar + Drive share one quota)
    "web_search"   – 20 req/min  (DuckDuckGo / Playwright)
    "home_assistant" – 60 req/min (LAN calls, generous)

All defaults can be overridden by passing ``buckets`` to the constructor.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict

logger = logging.getLogger(__name__)


class QuotaExceededError(RuntimeError):
    """Raised when a non-blocking acquire finds the bucket empty."""

    def __init__(self, bucket: str, retry_after: float) -> None:
        self.bucket = bucket
        self.retry_after = retry_after
        super().__init__(
            f"Rate limit exceeded for '{bucket}'. "
            f"Retry after {retry_after:.1f}s."
        )


@dataclass
class _Bucket:
    """Token-bucket with a fixed refill rate.

    Tokens accumulate at ``rate`` per second up to ``capacity``.
    A single acquire costs ``cost`` tokens (default 1).
    """
    capacity: float        # Max tokens
    rate: float            # Tokens added per second
    tokens: float = field(init=False)
    _last_refill: float = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.tokens = self.capacity
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        added = elapsed * self.rate
        self.tokens = min(self.capacity, self.tokens + added)
        self._last_refill = now

    def try_acquire(self, cost: float = 1.0) -> bool:
        """Return True and deduct tokens if available; False otherwise."""
        with self._lock:
            self._refill()
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False

    def acquire(self, cost: float = 1.0, timeout: float | None = None) -> None:
        """Block until tokens are available, or raise TimeoutError."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                self._refill()
                if self.tokens >= cost:
                    self.tokens -= cost
                    return
                # How long until enough tokens arrive.
                wait = (cost - self.tokens) / self.rate if self.rate > 0 else float("inf")

            if wait == float("inf") or (
                deadline is not None and time.monotonic() + wait > deadline
            ):
                raise TimeoutError(
                    f"Rate limiter timed out waiting for bucket (cost={cost}, wait={wait:.2f}s)"
                )
            time.sleep(min(wait, 0.1))

    def retry_after(self, cost: float = 1.0) -> float:
        """Seconds until ``cost`` tokens will be available."""
        with self._lock:
            self._refill()
            shortfall = max(0.0, cost - self.tokens)
            return shortfall / self.rate if self.rate > 0 else float("inf")


# ── Default bucket specs (capacity, rate in tokens/second) ──────────────────
_DEFAULT_SPECS: Dict[str, tuple[float, float]] = {
    # 60 calls/min → 1 token/s, burst of 10
    "ollama":          (10.0, 1.0),
    # 30 calls/min → 0.5 token/s, burst of 5
    "google":          (5.0, 0.5),
    # 20 calls/min → 0.33 token/s, burst of 4
    "web_search":      (4.0, 0.33),
    # 60 calls/min → 1 token/s, burst of 10
    "home_assistant":  (10.0, 1.0),
}


class RateLimiter:
    """Manages one token-bucket per named service.

    Parameters
    ----------
    buckets:
        Override default bucket specs.  Dict mapping bucket name →
        (capacity, rate_per_second).  Missing names fall back to defaults;
        completely unknown names get a permissive default (60/min, burst 10).
    """

    def __init__(self, buckets: Dict[str, tuple[float, float]] | None = None) -> None:
        specs = dict(_DEFAULT_SPECS)
        if buckets:
            specs.update(buckets)
        self._buckets: Dict[str, _Bucket] = {
            name: _Bucket(capacity=cap, rate=rate)
            for name, (cap, rate) in specs.items()
        }

    def _get_bucket(self, name: str) -> _Bucket:
        if name not in self._buckets:
            logger.debug("RateLimiter: unknown bucket %r — using permissive default", name)
            self._buckets[name] = _Bucket(capacity=10.0, rate=1.0)
        return self._buckets[name]

    def acquire(self, bucket: str, *, cost: float = 1.0, timeout: float | None = 30.0) -> None:
        """Block until a token is available in *bucket*.

        Parameters
        ----------
        bucket:  Name of the service bucket (e.g. "ollama", "google").
        cost:    Number of tokens this call consumes (default 1).
        timeout: Max seconds to wait before raising ``TimeoutError``.
                 ``None`` waits forever.
        """
        self._get_bucket(bucket).acquire(cost=cost, timeout=timeout)
        logger.debug("RateLimiter: acquired %s (cost=%.1f)", bucket, cost)

    def try_acquire(self, bucket: str, *, cost: float = 1.0) -> bool:
        """Non-blocking acquire.  Returns ``True`` if the call is allowed."""
        result = self._get_bucket(bucket).try_acquire(cost=cost)
        if not result:
            logger.warning(
                "RateLimiter: quota exhausted for %r — retry after %.1fs",
                bucket,
                self.retry_after(bucket, cost=cost),
            )
        return result

    def retry_after(self, bucket: str, *, cost: float = 1.0) -> float:
        """Seconds until *cost* tokens are available in *bucket*."""
        return self._get_bucket(bucket).retry_after(cost=cost)

    def reset(self, bucket: str) -> None:
        """Fully refill a bucket (useful in tests)."""
        b = self._get_bucket(bucket)
        with b._lock:
            b.tokens = b.capacity
            b._last_refill = time.monotonic()
