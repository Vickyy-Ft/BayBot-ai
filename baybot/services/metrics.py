"""
BayBot lightweight observability layer.

Collects in-process metrics (request counts, latency, error rates, routing
accuracy, agent execution times) with zero external dependencies.  Metrics
live in memory and can be queried as a plain dict at any time.

Usage
-----
    from baybot.services.metrics import MetricsCollector

    metrics = MetricsCollector()

    # Time an agent execution:
    with metrics.timer("MEMORY_AGENT"):
        result = agent.execute(task)

    # Record a routing decision:
    metrics.record_routing(
        agent="MEMORY_AGENT",
        method="hybrid",
        confidence=0.87,
        success=True,
    )

    # Inspect everything:
    snapshot = metrics.snapshot()
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Generator, Iterator

logger = logging.getLogger(__name__)

# Keep the last N timing samples per agent for percentile computation.
_TIMING_WINDOW = 200
# Keep the last N routing records for accuracy computation.
_ROUTING_WINDOW = 500


@dataclass
class _TimingStats:
    """Rolling window of execution times (seconds) for one agent."""
    _samples: Deque[float] = field(default_factory=lambda: deque(maxlen=_TIMING_WINDOW))
    total_calls: int = 0
    total_errors: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record(self, duration: float, *, error: bool = False) -> None:
        with self._lock:
            self._samples.append(duration)
            self.total_calls += 1
            if error:
                self.total_errors += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            calls = self.total_calls
            errors = self.total_errors
        if not samples:
            return {
                "calls": calls,
                "errors": errors,
                "error_rate": 0.0,
                "avg_s": None,
                "p50_s": None,
                "p95_s": None,
                "p99_s": None,
            }
        sorted_s = sorted(samples)
        n = len(sorted_s)
        return {
            "calls": calls,
            "errors": errors,
            "error_rate": round(errors / calls, 4) if calls else 0.0,
            "avg_s": round(sum(sorted_s) / n, 4),
            "p50_s": round(sorted_s[int(n * 0.50)], 4),
            "p95_s": round(sorted_s[min(int(n * 0.95), n - 1)], 4),
            "p99_s": round(sorted_s[min(int(n * 0.99), n - 1)], 4),
        }


@dataclass
class _RoutingRecord:
    agent: str | None
    method: str
    confidence: float
    success: bool
    ts: float = field(default_factory=time.monotonic)


class MetricsCollector:
    """Thread-safe in-process metrics store.

    Tracks:
    - Per-agent call counts, error rates, and latency percentiles.
    - Overall request counts and top-level error rate.
    - Routing method distribution and confidence histogram.
    - Routing accuracy (success rate per routing method).
    - LLM token-level counters (when callers supply token counts).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # ── Request counters ────────────────────────────────────────────────
        self._total_requests: int = 0
        self._total_errors: int = 0
        # ── Agent timing ────────────────────────────────────────────────────
        self._agent_stats: Dict[str, _TimingStats] = defaultdict(_TimingStats)
        # ── Routing ─────────────────────────────────────────────────────────
        self._routing_records: Deque[_RoutingRecord] = deque(maxlen=_ROUTING_WINDOW)
        self._routing_method_counts: Dict[str, int] = defaultdict(int)
        # ── LLM usage ───────────────────────────────────────────────────────
        self._llm_call_count: int = 0
        self._llm_prompt_tokens: int = 0
        self._llm_completion_tokens: int = 0
        # ── Startup time ────────────────────────────────────────────────────
        self._started_at: str = datetime.now(timezone.utc).isoformat()

    # ── Public recording API ──────────────────────────────────────────────────

    @contextmanager
    def timer(self, agent_name: str) -> Iterator[None]:
        """Context manager that times the block and records results.

        Marks the execution as an error if an exception propagates out.

        Example::

            with metrics.timer("EMAIL_AGENT"):
                result = agent.execute(task)
        """
        start = time.perf_counter()
        error = False
        try:
            yield
        except Exception:
            error = True
            raise
        finally:
            duration = time.perf_counter() - start
            self._agent_stats[agent_name].record(duration, error=error)
            with self._lock:
                self._total_requests += 1
                if error:
                    self._total_errors += 1
            logger.debug("metrics: %s %.3fs error=%s", agent_name, duration, error)

    def record_request(self, *, agent: str, error: bool = False) -> None:
        """Record a completed request without timing (for pre-timed paths)."""
        with self._lock:
            self._total_requests += 1
            if error:
                self._total_errors += 1
        self._agent_stats[agent].total_calls += 1
        if error:
            self._agent_stats[agent].total_errors += 1

    def record_routing(
        self,
        *,
        agent: str | None,
        method: str,
        confidence: float,
        success: bool,
    ) -> None:
        """Record one routing decision.

        Parameters
        ----------
        agent:      The chosen agent name, or None for general chat.
        method:     Routing tier label (e.g. ``"hybrid"``, ``"keyword_fallback"``).
        confidence: Confidence score [0, 1].
        success:    Whether the downstream agent call succeeded.
        """
        record = _RoutingRecord(
            agent=agent,
            method=method,
            confidence=round(float(confidence), 4),
            success=success,
        )
        with self._lock:
            self._routing_records.append(record)
            self._routing_method_counts[method] += 1

    def record_llm_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        """Accumulate LLM token usage counters.

        Call this whenever an Ollama response includes token-count metadata.
        """
        with self._lock:
            self._llm_call_count += 1
            self._llm_prompt_tokens += prompt_tokens
            self._llm_completion_tokens += completion_tokens

    # ── Query API ─────────────────────────────────────────────────────────────

    def snapshot(self) -> Dict[str, Any]:
        """Return a complete metrics snapshot as a JSON-serialisable dict."""
        with self._lock:
            total = self._total_requests
            errors = self._total_errors
            routing_records = list(self._routing_records)
            method_counts = dict(self._routing_method_counts)
            llm_calls = self._llm_call_count
            llm_prompt = self._llm_prompt_tokens
            llm_completion = self._llm_completion_tokens

        agent_snapshot = {
            name: stats.snapshot()
            for name, stats in self._agent_stats.items()
        }

        routing_accuracy = self._compute_routing_accuracy(routing_records)

        return {
            "started_at": self._started_at,
            "snapshot_at": datetime.now(timezone.utc).isoformat(),
            "requests": {
                "total": total,
                "errors": errors,
                "error_rate": round(errors / total, 4) if total else 0.0,
            },
            "agents": agent_snapshot,
            "routing": {
                "method_counts": method_counts,
                "accuracy_by_method": routing_accuracy,
                "recent_decisions": len(routing_records),
            },
            "llm": {
                "calls": llm_calls,
                "prompt_tokens": llm_prompt,
                "completion_tokens": llm_completion,
                "total_tokens": llm_prompt + llm_completion,
            },
        }

    def routing_summary(self) -> str:
        """Human-readable routing accuracy summary."""
        snap = self.snapshot()
        lines = ["Routing accuracy by method:"]
        for method, stats in snap["routing"]["accuracy_by_method"].items():
            lines.append(
                f"  {method:30s}  {stats['success_rate']:.1%}  "
                f"({stats['success']}/{stats['total']} calls)"
            )
        if not snap["routing"]["accuracy_by_method"]:
            lines.append("  No routing data recorded yet.")
        return "\n".join(lines)

    def agent_summary(self) -> str:
        """Human-readable per-agent call and latency summary."""
        snap = self.snapshot()
        lines = ["Agent execution stats:"]
        for agent, stats in sorted(snap["agents"].items()):
            avg = f"{stats['avg_s']:.3f}s" if stats["avg_s"] is not None else "  n/a  "
            p95 = f"{stats['p95_s']:.3f}s" if stats["p95_s"] is not None else "  n/a  "
            lines.append(
                f"  {agent:30s}  calls={stats['calls']:4d}  "
                f"errors={stats['errors']:3d}  avg={avg}  p95={p95}"
            )
        if not snap["agents"]:
            lines.append("  No agent execution data recorded yet.")
        return "\n".join(lines)

    def reset(self) -> None:
        """Clear all accumulated metrics (useful in tests)."""
        with self._lock:
            self._total_requests = 0
            self._total_errors = 0
            self._agent_stats.clear()
            self._routing_records.clear()
            self._routing_method_counts.clear()
            self._llm_call_count = 0
            self._llm_prompt_tokens = 0
            self._llm_completion_tokens = 0
        logger.debug("MetricsCollector: all metrics reset")

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _compute_routing_accuracy(
        records: list[_RoutingRecord],
    ) -> Dict[str, Dict[str, Any]]:
        """Compute success rate per routing method."""
        by_method: Dict[str, list[bool]] = defaultdict(list)
        for r in records:
            by_method[r.method].append(r.success)
        result: Dict[str, Dict[str, Any]] = {}
        for method, outcomes in sorted(by_method.items()):
            total = len(outcomes)
            success = sum(outcomes)
            result[method] = {
                "total": total,
                "success": success,
                "failure": total - success,
                "success_rate": round(success / total, 4) if total else 0.0,
            }
        return result


# ── Module-level singleton ─────────────────────────────────────────────────────
# Convenience shared instance; callers can import this directly or create
# their own isolated instance (e.g. in tests).

_default_collector: MetricsCollector | None = None
_singleton_lock = threading.Lock()


def get_metrics() -> MetricsCollector:
    """Return the process-wide singleton MetricsCollector."""
    global _default_collector
    if _default_collector is None:
        with _singleton_lock:
            if _default_collector is None:
                _default_collector = MetricsCollector()
    return _default_collector
