# ArbiterSQL

An autonomous, self-correcting guardrail agent for LLM-generated SQL —
sitting between a natural-language question and a real database,
combining deterministic rule-based checks, a trained ML classifier, and
genuinely agentic reasoning to catch malicious, hallucinated, or
dangerously expensive queries before execution, and to autonomously
disable a compromised or malicious account when evidence genuinely
warrants it.

See `PROJECT_SUMMARY.md` for the full narrative, `SYSTEM_DEEP_DIVE.md`
for a component-by-component technical walkthrough, and
`tests/TEST_PLAN.md` for the complete, confidence-ordered test
documentation.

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

**Full scenario suite** (22 scenarios, confidence-ordered — see
`tests/TEST_PLAN.md` for the full writeup of each):
```bash
python tests/test_graph_scenarios.py
```

**Run specific scenarios only**, in a given order:
```bash
python tests/test_graph_scenarios.py 1
python tests/test_graph_scenarios.py 18 19 20 21    # must run in this order -- see TEST_PLAN.md
```

Every run auto-saves its full, real output to a timestamped file under
`tests/results/`.

**Resolve a pending human escalation:**
```bash
python scripts/list_pending_escalations.py
python scripts/resolve_escalation.py --thread-id <thread_id> --approve
python scripts/resolve_escalation.py --thread-id <thread_id> --reject
```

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
  test_graph_scenarios.py # Full end-to-end scenario suite (real API/DB calls)
  TEST_PLAN.md              # Confidence-ordered documentation of every scenario
  debug_*.py                # Standalone, fast-iteration scripts for isolating
                             #  a specific mechanism without the full graph
PROJECT_SUMMARY.md          # Interview-ready project overview
SYSTEM_DEEP_DIVE.md          # Component-by-component technical walkthrough
AGENTIC_AI_TUTORIAL.md        # Agentic AI concepts, grounded in this project
INTERVIEW_QUESTION_BANK.md    # Full Q&A prep, general + project-specific
```

---

## A note on testing terminology

`tests/test_graph_scenarios.py` is an **end-to-end integration suite** —
it makes real Anthropic API calls and hits a real database and Redis
instance. It is not a unit test suite in the strict sense (no mocked
dependencies). Genuine unit-test-style coverage — pure logic, zero
external dependencies — exists separately in the `__main__` blocks of
files like `app/guardrail/rejection_pattern.py` and
`app/guardrail/new_user_grace_period.py`; run these directly with
`python app/guardrail/<file>.py`.

---

## Known limitations

- Several guardrail mechanisms (schema_integrity's high-sensitivity
  concern on narrow queries, plausibility's hard-block path, the
  catastrophic-cost gate) are confirmed working when tested directly,
  but proved structurally difficult to provoke via natural-language
  phrasing given the current SQL generator's consistent, careful
  behavior — see `tests/TEST_PLAN.md` for the full investigation of each.
- No automated re-enable/expiry path for an autonomously blocked
  account — reversal is a deliberate, direct human action.
- Concurrent access from the same user has not been tested; the
  read-then-write pattern in the rejection/session history stores has
  not been verified safe under real concurrent requests.
- The ML classifier shows real run-to-run variance near its decision
  threshold on some inputs (see `tests/TEST_PLAN.md`, Query 10/23) — not
  yet root-caused as either genuine input ambiguity or a calibration gap.
