# BayBot Routing Evaluation System

## Quick Start

```bash
# Run full eval (requires Ollama running with nomic-embed-text)
python -m baybot.routing.run_eval

# Run without LLM fallback (faster, tests embedding path only)
python -m baybot.routing.run_eval --no-llm

# Tune thresholds
python -m baybot.routing.run_eval --threshold 0.45 --margin 0.06
```

Exit code `0` = PASS (≥75% accuracy), `1` = FAIL.

---

## Files

| File | Purpose |
|------|---------|
| `eval_set.json` | 90+ labelled test cases covering all 12 agents |
| `run_eval.py` | Eval harness — loads cases, runs router, prints report |
| `semantic_router.py` | The live router used by the orchestrator |
| `eval_reports/` | Timestamped JSON reports from each run |
| `README.md` | This file |

---

## How to Add Eval Cases

Edit `eval_set.json`. Each entry:

```json
{
  "query": "the user's exact message",
  "expected_agent": "EMAIL_AGENT",
  "category": "direct | paraphrase | near_miss | ambiguous",
  "notes": "why this case is interesting or tricky"
}
```

**Category guide:**
- `direct` — contains an obvious keyword, should be easy
- `paraphrase` — colloquial phrasing, no exact keyword (the hard ones)
- `near_miss` — deliberately similar to a different agent's territory
- `ambiguous` — too vague for any agent; `expected_agent` should be `null`

**For ambiguous cases**, set `"expected_agent": null`. The eval counts it correct
if the router returns `None` or `"failed"`.

When adding cases from real misroutes in production logs, include the original
query verbatim and a note explaining why it failed.

---

## How to Read the Confusion Matrix

The confusion matrix shows **expected (rows) → actual (cols)** for incorrect routes only.

```
DRIVE_AGENT        → PC_CONTROL_AGENT   x2
RESEARCH_AGENT     → STUDY_MODE_AGENT   x1
```

This means: 2 queries that should go to DRIVE are going to PC_CONTROL. To fix:
1. Look at the failing queries' scores in the report
2. If the margin is close, improve both agents' descriptions to be more distinct
3. If it's an LLM fallback failure, audit the LLM prompt

---

## Routing Architecture

```
Query
  ↓
Priority Routes    ← hard-coded, zero-ambiguity patterns only
  ↓ (no match)
Embedding Similarity  ← nomic-embed-text cosine similarity vs agent descriptions
  ↓
Threshold check (score ≥ 0.42 AND margin ≥ 0.05)
  ↓ pass              ↓ fail
Direct route       LLM Fallback (top-3 shortlist)
```

---

## Tuning Guide

### Step 1: Read the score distribution

The eval prints a histogram of cosine similarity scores. For nomic-embed-text,
scores typically cluster around **0.40–0.60** for relevant matches. The threshold
must be set within this range.

### Step 2: Find the confusion pairs

Look at the confusion matrix. For each repeated pair (A→B), read the failing
queries and identify whether the problem is:

- **Description overlap** → rewrite both descriptions to be maximally distinct,
  explicitly stating what each agent does NOT handle
- **LLM fallback picking wrong agent** → check the LLM prompt for those queries
  (add `--debug` flag or inspect `eval_reports/`)
- **Priority route overreaching** → narrow the priority pattern

### Step 3: Re-run, compare delta

```
Baseline:  79/92 = 85.9%
After fix: 87/92 = 94.6%   (+8.7pp)
```

**Rule: never accept a routing change that improves one query but regresses overall accuracy.**

---

## Rule: No Routing Change Without Re-Running Eval

Before merging any change to:
- `semantic_router.py` (descriptions, thresholds, priority routes)
- `run_eval.py`
- `eval_set.json`

Run the full eval and confirm the accuracy does not drop. Add the before/after
numbers to your commit message.

---

## Runtime Logging

Every production routing decision is logged to `.local-baybot/logs/routing.log`:

```json
{
  "ts": "2026-06-19T10:23:01",
  "query": "say hi to jisha",
  "agent": "EMAIL_AGENT",
  "score": 0.0,
  "margin": 0.0,
  "method": "priority"
}
```

When you spot a misroute in the logs, add it to `eval_set.json` immediately
so it can't regress silently.
