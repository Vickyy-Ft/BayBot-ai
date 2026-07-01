"""Tests for the MetricsCollector observability layer."""

from __future__ import annotations

import time
import unittest

from baybot.services.metrics import MetricsCollector


class TestTimingStats(unittest.TestCase):

    def setUp(self) -> None:
        self.m = MetricsCollector()

    def test_timer_records_duration(self) -> None:
        with self.m.timer("TEST_AGENT"):
            time.sleep(0.01)
        snap = self.m.snapshot()
        self.assertEqual(snap["agents"]["TEST_AGENT"]["calls"], 1)
        self.assertIsNotNone(snap["agents"]["TEST_AGENT"]["avg_s"])
        self.assertGreater(snap["agents"]["TEST_AGENT"]["avg_s"], 0.005)

    def test_timer_records_error(self) -> None:
        try:
            with self.m.timer("ERR_AGENT"):
                raise ValueError("boom")
        except ValueError:
            pass
        snap = self.m.snapshot()
        self.assertEqual(snap["agents"]["ERR_AGENT"]["errors"], 1)
        self.assertEqual(snap["agents"]["ERR_AGENT"]["error_rate"], 1.0)

    def test_multiple_calls_compute_percentiles(self) -> None:
        for _ in range(20):
            with self.m.timer("PERC_AGENT"):
                time.sleep(0.001)
        snap = self.m.snapshot()
        stats = snap["agents"]["PERC_AGENT"]
        self.assertEqual(stats["calls"], 20)
        self.assertIsNotNone(stats["p50_s"])
        self.assertIsNotNone(stats["p95_s"])
        self.assertGreaterEqual(stats["p95_s"], stats["p50_s"])

    def test_request_counters_increment(self) -> None:
        with self.m.timer("A"):
            pass
        with self.m.timer("A"):
            pass
        snap = self.m.snapshot()
        self.assertEqual(snap["requests"]["total"], 2)
        self.assertEqual(snap["requests"]["errors"], 0)

    def test_record_request_increments_without_timing(self) -> None:
        self.m.record_request(agent="B", error=False)
        self.m.record_request(agent="B", error=True)
        snap = self.m.snapshot()
        self.assertEqual(snap["requests"]["total"], 2)
        self.assertEqual(snap["requests"]["errors"], 1)


class TestRoutingMetrics(unittest.TestCase):

    def setUp(self) -> None:
        self.m = MetricsCollector()

    def test_routing_record_counted(self) -> None:
        self.m.record_routing(agent="MEMORY_AGENT", method="hybrid", confidence=0.9, success=True)
        snap = self.m.snapshot()
        self.assertEqual(snap["routing"]["method_counts"]["hybrid"], 1)

    def test_accuracy_per_method(self) -> None:
        self.m.record_routing(agent="A", method="hybrid", confidence=0.9, success=True)
        self.m.record_routing(agent="A", method="hybrid", confidence=0.8, success=True)
        self.m.record_routing(agent="A", method="hybrid", confidence=0.6, success=False)
        snap = self.m.snapshot()
        acc = snap["routing"]["accuracy_by_method"]["hybrid"]
        self.assertEqual(acc["total"], 3)
        self.assertEqual(acc["success"], 2)
        self.assertAlmostEqual(acc["success_rate"], 2 / 3, places=3)

    def test_routing_summary_is_string(self) -> None:
        self.m.record_routing(agent="X", method="keyword_fallback", confidence=0.5, success=True)
        summary = self.m.routing_summary()
        self.assertIsInstance(summary, str)
        self.assertIn("keyword_fallback", summary)

    def test_multiple_methods_tracked_separately(self) -> None:
        self.m.record_routing(agent="A", method="hybrid", confidence=0.9, success=True)
        self.m.record_routing(agent="B", method="keyword_fallback", confidence=0.5, success=False)
        snap = self.m.snapshot()
        counts = snap["routing"]["method_counts"]
        self.assertEqual(counts["hybrid"], 1)
        self.assertEqual(counts["keyword_fallback"], 1)


class TestLLMMetrics(unittest.TestCase):

    def setUp(self) -> None:
        self.m = MetricsCollector()

    def test_llm_usage_accumulates(self) -> None:
        self.m.record_llm_usage(prompt_tokens=100, completion_tokens=50)
        self.m.record_llm_usage(prompt_tokens=200, completion_tokens=80)
        snap = self.m.snapshot()
        self.assertEqual(snap["llm"]["calls"], 2)
        self.assertEqual(snap["llm"]["prompt_tokens"], 300)
        self.assertEqual(snap["llm"]["completion_tokens"], 130)
        self.assertEqual(snap["llm"]["total_tokens"], 430)

    def test_zero_token_usage_by_default(self) -> None:
        snap = self.m.snapshot()
        self.assertEqual(snap["llm"]["calls"], 0)
        self.assertEqual(snap["llm"]["total_tokens"], 0)


class TestMetricsReset(unittest.TestCase):

    def test_reset_clears_all_data(self) -> None:
        m = MetricsCollector()
        with m.timer("SOME_AGENT"):
            pass
        m.record_routing(agent="X", method="hybrid", confidence=0.8, success=True)
        m.record_llm_usage(prompt_tokens=50, completion_tokens=20)
        m.reset()
        snap = m.snapshot()
        self.assertEqual(snap["requests"]["total"], 0)
        self.assertEqual(snap["routing"]["method_counts"], {})
        self.assertEqual(snap["llm"]["calls"], 0)
        self.assertEqual(snap["agents"], {})


class TestSnapshotStructure(unittest.TestCase):

    def test_snapshot_has_required_keys(self) -> None:
        m = MetricsCollector()
        snap = m.snapshot()
        for key in ("started_at", "snapshot_at", "requests", "agents", "routing", "llm"):
            self.assertIn(key, snap)

    def test_agent_summary_string(self) -> None:
        m = MetricsCollector()
        m.record_request(agent="X")
        summary = m.agent_summary()
        self.assertIsInstance(summary, str)
        self.assertIn("Agent execution stats", summary)

    def test_empty_summary_does_not_crash(self) -> None:
        m = MetricsCollector()
        self.assertIn("No agent", m.agent_summary())
        self.assertIn("No routing", m.routing_summary())


if __name__ == "__main__":
    unittest.main()
