# ArbiterSQL

**Agentic AI guardrails for LLM-generated SQL.**

As large language models gain direct access to production databases,
they introduce a new class of security risk: manipulation aimed at the
model's own reasoning, not at SQL syntax — a threat conventional
injection filters were never built to catch. ArbiterSQL addresses this
with genuine Agentic AI: an autonomous reasoning agent that evaluates
evidence, weighs intent, and — with no hardcoded thresholds —
independently decides whether to disable a compromised account, faster
than a human reviewer could respond. This isn't an LLM wrapped around a
rule engine; it's real agentic judgment, layered with deterministic
guardrails and a trained ML classifier, each catching a class of threat
the others structurally cannot.

A full architectural breakdown — covering each system component, the
reasoning behind its design, and real evidence from live testing — is
available in `ARCHITECTURE.docx`. This document offers the most
complete picture of the system's design and is the recommended starting
point.

---

## What makes this different from "add an LLM and hope"

- **Three independent defense layers, each catching what the others
  structurally can't** — deterministic rules are fast and explainable
  but blind to statistical patterns; a trained classifier catches
  statistical patterns rules never could; a second agentic reviewer
  weighs context and history neither of the others can.
- **A real, proven classifier catch**: a query that passes every
  rule-based check cleanly still gets caught by the ML layer — direct,
  empirical proof the classifier earns its place, not just a design
  assumption.
- **Genuine autonomous judgment, not a threshold rule**: the same
  underlying signal produces a `block` in one real test and `no_action`
  in another, because the system weighs *pattern and convergence*, not
  just presence of a concerning signal — see `ARCHITECTURE.docx`,
  Section 8.
- **A real security regression, found and reverted** — not hidden. A
  well-intentioned prompt fix introduced a worse problem, caught through
  disciplined before/after testing and fixed structurally instead of
  patching around it.

---

## Architecture, at a glance

```
Question
  → generate_sql (Claude writes SQL, role-scoped schema context)
  → context_policy (5 deterministic checks → allow / flag / block)
  → classifier_scoring (ML model → low_risk / needs_review)
  → [retry_decision_agent, only if flag/needs_review] → retry / escalate / abandon
  → cost_check (EXPLAIN-based catastrophic-cost gate)
  → execute
  → severe_action_check (at every rejection point, and after risky partial success)
```

Orchestrated as a LangGraph state machine (`app/orchestration/graph.py`).

---

## Prerequisites

- Python 3.11
- Docker Desktop (for MySQL 8 and Redis)
- An Anthropic API key

---

## Setup

1. **Clone the repo and install dependencies**
   ```bash
   git clone <this-repo-url>
   cd arbitersql
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   # source .venv/bin/activate   # macOS/Linux
   pip install -r requirements.txt
   ```

2. **Copy the environment template and fill in real values**
   ```bash
   cp .env.example .env
   ```
   See `.env.example` for the full list of required variables — at
   minimum you'll need a real Anthropic API key, MySQL credentials, and
   Redis connection details.

3. **Start MySQL and Redis**
   ```bash
   docker-compose up -d
   ```

4. **Run database migrations**
   ```bash
   # Apply each file under sql/migrations/ in order, e.g.:
   Get-Content sql\migrations\001_initial_schema.sql | docker exec -i arbitersql-mysql mysql -u root -p arbitersql
   # (repeat for each subsequent migration file, in numeric order)
   ```

5. **Seed demo data (for realistic behavioral history)**
   ```bash
   python scripts/seed_redis_demo_data.py
   ```

6. **Rebuild the schema retrieval index** (required any time
   `app/schema_catalog.py` changes)
   ```bash
   python scripts/build_schema_index.py
   ```

---

## Running the system

**Smoke test** — confirms the graph builds and a single clean query
executes end to end:
```bash
python app/orchestration/graph.py
```

**Full scenario suite** (22 scenarios, confidence-ordered from fully
deterministic mechanisms through genuinely uncertain, agentic decision
points):
```bash
python tests/integration/test_graph_scenarios.py
```

**Run specific scenarios only**, in a given order:
```bash
python tests/integration/test_graph_scenarios.py 1
python tests/integration/test_graph_scenarios.py 18 19 20 21    # must run in this order -- rejection history accumulates across these 4 steps
```

Every run auto-saves its full, real output to a timestamped file under
`tests/results/integration/`.

**Resolve a pending human escalation:**
```bash
python scripts/list_pending_escalations.py
python scripts/resolve_escalation.py --thread-id <thread_id> --approve
python scripts/resolve_escalation.py --thread-id <thread_id> --reject
```

---

## Testing

This project uses 4 distinct testing methods, each answering a
different question — unit tests for isolated logic, an integration
suite for real end-to-end behavior, a dedicated SQL-correctness
evaluation independent of security behavior, and a classifier
evaluation against a real, external benchmark — each with its own
real, saved evidence.

### 1. Unit tests — pure logic, zero external dependencies

```bash
python -m pytest tests/unit/ -v -s --tb=short | tee tests/results/unit_test_run_$(date +%Y-%m-%d_%H-%M-%S).txt
```
Results: `tests/results/unit_test_run_<timestamp>.txt`

### 2. Integration tests — the full, real, end-to-end graph

```bash
python tests/integration/test_graph_scenarios.py
```
Raw evidence: `tests/results/integration/test_run_<timestamp>_*.txt`
(one real transcript per scenario)
Consolidated results: `tests/results/integration/INTEGRATION_TEST_RESULTS.xlsx`

### 3. SQL generation correctness — isolates generation quality from guardrail behavior

```bash
python tests/sql_correctness_eval.py
```
Results: `tests/results/SQL_CORRECTNESS_RESULTS.xlsx`

Calls `generate_sql()` directly, bypassing the guardrail/retry/graph
entirely — tests whether generated SQL is *semantically correct* for
30 representative questions, independent of security behavior (which
the integration suite covers separately). Every query executes with a
hard, MySQL-enforced timeout (`MAX_EXECUTION_TIME`), so a slow or
unbounded query fails cleanly rather than risking the host environment.

### 4. ML classifier evaluation — false-positive rate against real, benign SQL

```bash
python tests/classifier_eval_spider.py
```
Results: `tests/results/classifier_eval_spider_results.json`

Scores the classifier against the full, real Spider text-to-SQL
dataset (10,181 benign queries, matching this project's own thesis
methodology) — measures false-positive rate only, since Spider
contains no malicious examples.

---

## Project structure

```
app/
  orchestration/       # LangGraph nodes, state, and graph wiring
  guardrail/            # Deterministic checks (RBAC, plausibility, schema_integrity,
                         #  provenance_novelty, session_anomaly), rejection tracking,
                         #  and severe_action_check
  classifier/            # ML classifier scoring + SHAP/occlusion explainability
  sql_generator.py       # SQL generation (Claude + tool use)
  schema_catalog.py      # Hand-maintained schema data dictionary
  schema_retriever.py    # Embedding-based schema retrieval
  cost_estimator.py      # EXPLAIN-based cost gate
  executor.py             # Role-scoped query execution
  session_store.py        # Redis-backed behavioral/rejection history
sql/migrations/           # Database schema, in order
scripts/                  # Operational utilities (seeding, escalation resolution,
                           #  targeted Redis history clearing, schema index rebuild)
tests/
  unit/                    # Real pytest suite -- pure logic, zero external deps
  integration/
    test_graph_scenarios.py # Full end-to-end scenario suite (real API/DB calls)
  sql_correctness_eval.py  # SQL generation correctness, direct generate_sql() calls
  classifier_eval_spider.py # ML classifier false-positive rate vs. real Spider dataset
  debug_*.py                # Standalone, fast-iteration scripts for isolating
                             #  a specific mechanism without the full graph
  results/
    unit_test_run_*.txt        # Real unit test output
    integration/
      test_run_*.txt              # Real, per-scenario integration transcripts
      INTEGRATION_TEST_RESULTS.xlsx # Consolidated integration results
    SQL_CORRECTNESS_RESULTS.xlsx  # SQL correctness results
    classifier_eval_spider_results.json # Classifier evaluation results
```

---

## Future enhancements

This project is substantially complete and thoroughly tested, and a
few areas stand out as genuine, honest opportunities for further work:

- **Three guardrail mechanisms** (schema_integrity's high-sensitivity
  concern on narrow queries, plausibility's hard-block path, the
  catastrophic-cost gate) are **confirmed, proven working** via direct,
  dedicated testing. An interesting side-finding along the way: the SQL
  generator's own consistent, careful behavior makes these specific
  mechanisms genuinely hard to provoke through ordinary natural-language
  phrasing — itself a real testament to how reliably the generator
  behaves. A natural next step would be exploring whether more
  adversarial, deliberately crafted phrasing can exercise these paths
  live, beyond the standalone confirmation already in place.
- **Account re-enablement after an autonomous block is a deliberate,
  direct human action** — by design, to keep a person in the loop for
  reversing any autonomous security decision. A policy-driven,
  audited auto-expiry path for lower-severity blocks is a natural
  future extension once more real-world usage data exists to calibrate
  it against.
- **Concurrent access from the same user is a natural next testing
  priority** — the rejection/session history stores' read-then-write
  pattern hasn't yet been verified under real simultaneous requests.
- **The ML classifier shows real score variance near its decision
  threshold on some inputs** — a genuinely interesting open question for
  further investigation: whether this reflects real input ambiguity
  worth preserving, or an opportunity to tighten calibration with more
  training data.
