"""Tests for the token-bucket rate limiter."""

from __future__ import annotations

import time
import unittest

from baybot.services.rate_limiter import QuotaExceededError, RateLimiter, _Bucket


class TestBucket(unittest.TestCase):
    def test_full_bucket_allows_acquire(self) -> None:
        b = _Bucket(capacity=5.0, rate=1.0)
        self.assertTrue(b.try_acquire())

    def test_empty_bucket_denies_acquire(self) -> None:
        b = _Bucket(capacity=1.0, rate=0.0)  # rate=0 so tokens never refill
        b.try_acquire()  # drain
        self.assertFalse(b.try_acquire())

    def test_tokens_refill_over_time(self) -> None:
        # Very fast refill: capacity 1, rate 100/s
        b = _Bucket(capacity=1.0, rate=100.0)
        b.try_acquire()  # drain completely
        self.assertFalse(b.try_acquire())
        time.sleep(0.02)  # 20ms → should add ~2 tokens at 100/s
        self.assertTrue(b.try_acquire())

    def test_retry_after_zero_when_tokens_available(self) -> None:
        b = _Bucket(capacity=5.0, rate=1.0)
        self.assertEqual(b.retry_after(), 0.0)

    def test_retry_after_positive_when_empty(self) -> None:
        b = _Bucket(capacity=1.0, rate=2.0)
        b.try_acquire()  # drain
        ra = b.retry_after()
        self.assertGreater(ra, 0.0)

    def test_acquire_blocks_until_token_available(self) -> None:
        # rate=50/s so 1 token arrives in 20ms
        b = _Bucket(capacity=1.0, rate=50.0)
        b.try_acquire()  # drain
        start = time.monotonic()
        b.acquire(timeout=1.0)
        elapsed = time.monotonic() - start
        self.assertGreater(elapsed, 0.01)  # waited at least 10ms

    def test_acquire_raises_on_timeout(self) -> None:
        b = _Bucket(capacity=1.0, rate=0.0)  # never refills
        b.try_acquire()  # drain
        with self.assertRaises(TimeoutError):
            b.acquire(timeout=0.05)


class TestRateLimiter(unittest.TestCase):
    def test_acquire_known_bucket(self) -> None:
        limiter = RateLimiter()
        limiter.reset("ollama")
        limiter.acquire("ollama")  # should not raise

    def test_try_acquire_returns_false_when_exhausted(self) -> None:
        limiter = RateLimiter(buckets={"test_svc": (1.0, 0.0)})
        limiter.acquire("test_svc")  # drain
        self.assertFalse(limiter.try_acquire("test_svc"))

    def test_unknown_bucket_gets_permissive_default(self) -> None:
        limiter = RateLimiter()
        limiter.acquire("some_unknown_service")  # must not raise

    def test_reset_refills_bucket(self) -> None:
        limiter = RateLimiter(buckets={"svc": (1.0, 0.0)})
        limiter.acquire("svc")
        self.assertFalse(limiter.try_acquire("svc"))
        limiter.reset("svc")
        self.assertTrue(limiter.try_acquire("svc"))

    def test_retry_after_non_negative(self) -> None:
        limiter = RateLimiter()
        ra = limiter.retry_after("ollama")
        self.assertGreaterEqual(ra, 0.0)

    def test_quota_exceeded_error_carries_bucket_name(self) -> None:
        exc = QuotaExceededError("google", 2.5)
        self.assertEqual(exc.bucket, "google")
        self.assertAlmostEqual(exc.retry_after, 2.5)
        self.assertIn("google", str(exc))

    def test_all_default_buckets_acquirable(self) -> None:
        limiter = RateLimiter()
        for name in ("ollama", "google", "web_search", "home_assistant"):
            limiter.reset(name)
            limiter.acquire(name)  # must not raise


if __name__ == "__main__":
    unittest.main()
