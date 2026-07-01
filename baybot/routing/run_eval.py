"""
BayBot Routing Evaluation Harness
==================================
Runs all eval cases against the live SemanticRouter and reports accuracy,
confusion matrix, score distribution, and per-case detail.

Usage:
    python -m baybot.routing.run_eval
    python -m baybot.routing.run_eval --no-llm      # skip LLM fallback (faster)
    python -m baybot.routing.run_eval --threshold 0.42 --margin 0.05
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# ── path bootstrap (works whether run as module or script) ────────────────────
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baybot.agents.base import AgentRegistry, BaseAgent
from baybot.routing.semantic_router import SemanticRouter


# ─────────────────────────────────────────────────────────────────────────────
# Minimal stubs so we can build a registry without real service credentials
# ─────────────────────────────────────────────────────────────────────────────

class _StubAgent(BaseAgent):
    def __init__(self, name: str, caps: list[str]):
        self.name = name
        self._caps = caps

    @property
    def capabilities(self) -> list[str]:
        return self._caps

    def execute(self, task):  # type: ignore[override]
        raise NotImplementedError


_AGENT_CAPS: dict[str, list[str]] = {
    "EMAIL_AGENT":         ["email", "gmail", "inbox", "draft", "reply", "send", "compose", "mail", "unread"],
    "CALENDAR_AGENT":      ["calendar", "meeting", "appointment", "schedule", "event", "availability"],
    "MEMORY_AGENT":        ["remember", "recall", "memory", "contact", "expense", "spending", "finance"],
    "VISION_AGENT":        ["screenshot", "screen", "capture", "image", "visual"],
    "PC_CONTROL_AGENT":    ["open app", "file", "shell", "command", "desktop", "launch", "close app"],
    "DRIVE_AGENT":         ["drive", "google drive", "upload", "download file", "share", "folder"],
    "HOME_ASSISTANT_AGENT":["light", "smart home", "thermostat", "lock", "sensor", "home assistant"],
    "RESEARCH_AGENT":      ["search", "research", "web", "look up", "find information", "news"],
    "CODING_AGENT":        ["code", "python", "debug", "script", "function", "programming"],
    "STUDY_MODE_AGENT":    ["study", "pomodoro", "focus", "study session"],
    "AUTOMATION_AGENT":    ["automate", "workflow", "automation", "scheduled task"],
    "PLANNER_AGENT":       ["plan", "task breakdown", "prioritise", "strategy"],
}


class _MockLLM:
    """Real Ollama client wrapper — only falls back to a simple stub if Ollama is down."""

    def __init__(self, base_url: str = "http://localhost:11434",
                 model: str = "llama3.1:8b", skip_llm: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.skip_llm = skip_llm

    def is_available(self) -> bool:
        if self.skip_llm:
            return False
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def embed(self, text: str, model: str = "nomic-embed-text") -> list[float]:
        import json as _json, time as _time
        payload = _json.dumps({"model": model, "prompt": text}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return _json.loads(r.read())["embedding"]
            except Exception:
                if attempt < 2:
                    _time.sleep(2)
        raise RuntimeError(f"embedding failed after 3 attempts: {text[:50]}")

    def chat(self, messages: list, *, model: str | None = None) -> str:
        import json as _json
        payload = _json.dumps({
            "model": model or self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            body = _json.loads(r.read())
        return str(body["message"]["content"]).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Eval runner
# ─────────────────────────────────────────────────────────────────────────────

def build_registry() -> AgentRegistry:
    reg = AgentRegistry()
    for name, caps in _AGENT_CAPS.items():
        reg.register(_StubAgent(name, caps))
    return reg


def run_eval(threshold: float, margin: float, skip_llm: bool) -> dict:
    eval_path = Path(__file__).parent / "eval_set.json"
    cases = json.loads(eval_path.read_text())

    llm = _MockLLM(skip_llm=skip_llm)
    registry = build_registry()
    router = SemanticRouter(
        registry=registry,
        llm=llm,
        cache_path=None,
        similarity_threshold=threshold,
        margin_threshold=margin,
        top_k_candidates=3,
    )

    results = []
    all_scores: list[float] = []

    for case in cases:
        query = case["query"]
        expected = case["expected_agent"]
        category = case["category"]

        decision = router.route(query)
        actual = decision.primary_agent.name if decision.primary_agent else None
        method = decision.decision_method
        top_score = decision.candidates[0].similarity_score if decision.candidates else 0.0
        margin_val = (
            decision.candidates[0].similarity_score - decision.candidates[1].similarity_score
            if len(decision.candidates) > 1 else 0.0
        )

        if top_score > 0:
            all_scores.append(top_score)

        # Ambiguous cases: correct if no agent was confidently chosen (None or failed)
        if expected is None:
            correct = actual is None or method == "failed"
        else:
            correct = (actual == expected)

        results.append({
            "query": query,
            "expected": expected,
            "actual": actual,
            "correct": correct,
            "category": category,
            "method": method,
            "top_score": round(top_score, 4),
            "margin": round(margin_val, 4),
            "notes": case.get("notes", ""),
        })

    return {"results": results, "all_scores": all_scores}


def print_report(data: dict, threshold: float, margin: float) -> bool:
    results = data["results"]
    all_scores = data["all_scores"]
    total = len(results)
    correct_count = sum(1 for r in results if r["correct"])

    print("=" * 70)
    print(f"  BayBot Routing Eval  —  {datetime.now():%Y-%m-%d %H:%M}")
    print(f"  threshold={threshold}  margin={margin}  n={total}")
    print("=" * 70)

    # ── Score distribution ────────────────────────────────────────────────
    if all_scores:
        import statistics
        buckets = [0] * 10
        for s in all_scores:
            buckets[min(9, int(s * 10))] += 1
        print("\nScore distribution (nomic-embed-text cosine similarity):")
        for i, count in enumerate(buckets):
            bar = "█" * count
            lo, hi = i / 10, (i + 1) / 10
            print(f"  {lo:.1f}-{hi:.1f}  {bar} ({count})")
        print(f"  mean={statistics.mean(all_scores):.4f}  "
              f"median={statistics.median(all_scores):.4f}  "
              f"max={max(all_scores):.4f}  min={min(all_scores):.4f}")

    # ── Overall accuracy ─────────────────────────────────────────────────
    print(f"\nOverall accuracy: {correct_count}/{total} = {correct_count/total*100:.1f}%")

    # ── By category ──────────────────────────────────────────────────────
    by_cat: dict[str, list] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["correct"])
    print("\nBy category:")
    for cat in ["direct", "paraphrase", "near_miss", "ambiguous"]:
        vals = by_cat.get(cat, [])
        if vals:
            pct = sum(vals) / len(vals) * 100
            print(f"  {cat:12s}  {sum(vals)}/{len(vals)} = {pct:.0f}%")

    # ── By decision method ───────────────────────────────────────────────
    by_method: dict[str, list] = defaultdict(list)
    for r in results:
        by_method[r["method"]].append(r["correct"])
    print("\nBy decision method:")
    for method, vals in sorted(by_method.items()):
        pct = sum(vals) / len(vals) * 100
        print(f"  {method:15s}  {sum(vals)}/{len(vals)} = {pct:.0f}%")

    # ── Confusion matrix ─────────────────────────────────────────────────
    agents_order = sorted(_AGENT_CAPS.keys()) + [None]
    expected_agents = sorted({r["expected"] for r in results if r["expected"]})
    actual_agents   = sorted({r["actual"]   for r in results if r["actual"]})
    all_agents = sorted(set(expected_agents) | set(actual_agents))

    confusion: dict[str | None, dict[str | None, int]] = defaultdict(lambda: defaultdict(int))
    for r in results:
        confusion[r["expected"]][r["actual"]] += 1

    print("\nConfusion matrix (rows=expected, cols=actual, only misses shown):")
    mismatches = [(exp, act, cnt)
                  for exp, row in confusion.items()
                  for act, cnt in row.items()
                  if exp != act and cnt > 0]
    if not mismatches:
        print("  (none — perfect routing!)")
    else:
        for exp, act, cnt in sorted(mismatches, key=lambda x: -x[2]):
            print(f"  {exp or 'None':25s} → {act or 'None':25s}  x{cnt}")

    # ── Failing cases ────────────────────────────────────────────────────
    failures = [r for r in results if not r["correct"]]
    print(f"\nFailing cases ({len(failures)}):")
    if not failures:
        print("  (none)")
    else:
        for r in failures:
            print(f"  [{r['category']}] {r['query']!r}")
            print(f"    expected={r['expected']}  actual={r['actual']}")
            print(f"    method={r['method']}  score={r['top_score']}  margin={r['margin']}")
            if r["notes"]:
                print(f"    note: {r['notes']}")

    # ── Pass/fail ────────────────────────────────────────────────────────
    accuracy = correct_count / total * 100
    passed = accuracy >= 75.0
    print("\n" + "=" * 70)
    print(f"  {'PASS' if passed else 'FAIL'}  —  {accuracy:.1f}% accuracy  "
          f"(pass bar: 75%)")
    print("=" * 70 + "\n")
    return passed


def save_report(data: dict, threshold: float, margin: float) -> Path:
    """Write a timestamped JSON report to baybot/routing/eval_reports/."""
    reports_dir = Path(__file__).parent / "eval_reports"
    reports_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = reports_dir / f"eval_{ts}.json"
    payload = {
        "timestamp": ts,
        "threshold": threshold,
        "margin": margin,
        "results": data["results"],
        "summary": {
            "total": len(data["results"]),
            "correct": sum(1 for r in data["results"] if r["correct"]),
            "accuracy_pct": round(
                sum(1 for r in data["results"] if r["correct"]) / len(data["results"]) * 100, 1
            ),
        },
    }
    path.write_text(json.dumps(payload, indent=2))
    print(f"Report saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="BayBot routing eval harness")
    parser.add_argument("--threshold", type=float, default=0.42,
                        help="Similarity threshold for direct routing (default: 0.42)")
    parser.add_argument("--margin", type=float, default=0.05,
                        help="Margin threshold between top-2 candidates (default: 0.05)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Disable LLM fallback (faster, tests embedding-only path)")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip writing the report file")
    args = parser.parse_args()

    print(f"Running eval with threshold={args.threshold} margin={args.margin} "
          f"llm={'off' if args.no_llm else 'on'}...")

    data = run_eval(
        threshold=args.threshold,
        margin=args.margin,
        skip_llm=args.no_llm,
    )

    passed = print_report(data, args.threshold, args.margin)

    if not args.no_save:
        save_report(data, args.threshold, args.margin)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
