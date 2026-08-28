# ArbiterSQL — Project Summary

*A one-page-deep briefing for explaining this project in interviews. For full engineering detail, see `DATA_PIPELINE_NOTES.md`.*

---

## The 30-second version

**ArbiterSQL is a production-grade agentic AI system that lets bank employees query a real 16-million-row database in plain English — safely.** It takes a natural-language question, has an LLM agent write SQL for it, and before that SQL ever touches the database, runs it through a multi-layer security guardrail that decides to allow it, block it outright, or flag it for a second, smarter attempt by the agent itself. It's a direct engineering extension of my MSc thesis, *SecureDBAgent: Shielding Databases from Agentic AI* — turning a research prototype into something that actually runs, against real data, with real bugs found and fixed along the way.

---

## Why this matters — the actual industry problem

Every company racing to let AI agents query their databases faces the same unsolved question: **an LLM can hallucinate a table, get manipulated by prompt injection, or simply make a well-intentioned but dangerous query — how do you let it act autonomously without trusting it blindly?** This isn't hypothetical; it's the #1 objection enterprises raise when evaluating "AI data analyst" products right now. ArbiterSQL is a working answer to that question, not a demo that only works on toy data.

---

## From thesis to production system — and why the thesis couldn't be this

My thesis proved something genuinely novel: combining **deterministic policy rules**, **behavioral/session anomaly detection**, and a **trained ML classifier** catches malicious or hallucinated SQL more effectively than any single technique alone — validated through controlled experiments on curated datasets.

**A thesis is not, and isn't meant to be, a deployed system.** Its job is to prove one specific idea rigorously, on data scoped for that purpose. It doesn't need a real database, real users, real infrastructure, or to survive contact with messy real-world data — and mine didn't have any of that. That's not a shortcoming of the thesis; it's simply outside what a thesis is *for*.

**ArbiterSQL is what happens when you take that proven idea and actually build the system around it**: a real 16M-row MySQL database, a live LLM agent writing real SQL, Redis-backed behavioral tracking across real simulated users, Docker-containerized deployment, and — critically — every threshold and design decision re-validated against real data rather than trusted from the thesis's original experiments. Several things the thesis's clean experimental setup never had to confront (a Windows line-ending bug, a UNION-injection parser blind spot, a Redis truncation bug that silently dropped exactly the data needed under real load) only surfaced once this became a real, running system.

---

## System architecture

```mermaid
flowchart TD
    U[User asks a question<br/>in plain English] --> RET[Schema Retrieval<br/>embedding search + FK graph]
    RET --> GEN[SQL Generation Agent<br/>Claude, structured tool output]
    GEN --> CPE{Context Policy Engine}
    CPE -->|BLOCK| REJ[Rejected: hard security violation<br/>RBAC denial, or a foreign/attack-shaped<br/>hallucinated reference]
    CPE -->|ALLOW or FLAG| AGENT{Retry Decision Agent<br/>deterministic fast-path first,<br/>real reasoning only when genuinely ambiguous}
    AGENT -->|retry with guidance| GEN
    AGENT -->|escalate| PAUSE[Real pause: LangGraph interrupt<br/>Redis-persisted, survives a process restart]
    PAUSE -->|admin logs into the outer app,<br/>approves| COST
    PAUSE -->|admin rejects| STOP2[Rejected by human]
    AGENT -->|abandon| STOP[Abandoned after N attempts]
    CPE -->|ALLOW, no concern| COST{Cost Gate<br/>EXPLAIN-based, catches only<br/>genuine disasters}
    COST -->|catastrophic| CREJ[Rejected: cost]
    COST -->|normal| EXEC[Execution Agent<br/>role-scoped MySQL connection,<br/>configurable statement timeout]
    EXEC --> RESULT[Real result, real data]

    subgraph CPE_detail [Context Policy Engine: 4 detectors]
        RBAC[Role Policy: hard RBAC rules]
        PLAUS[Plausibility: hallucination safety net]
        SI[Schema Integrity: report-shaped vs ad-hoc]
        PN[Provenance Novelty: vs this user's history]
        SA[Session Anomaly: rate spikes, novel tables/ops]
    end
```

**The flow in one sentence:** a question gets turned into SQL, judged by 5 independent security signals fused into one verdict, then checked against a cost gate before ever touching the database — and at the one place the verdict is genuinely ambiguous rather than a clear yes/no, an LLM agent reasons about *what to do next*, including a genuine, Redis-persisted pause when a human needs to decide, with execution only resuming after a real, authenticated approval. Worth being precise, not just impressive: across this entire pipeline, that retry decision is the *only* place real judgment happens — everything else (RBAC, plausibility, schema integrity, behavioral detection, the cost gate, the rejection-pattern tracker) is deliberately deterministic or statistical, by design, not because agency was missing from those layers by accident.

---

## Each component, in plain English

- **Schema Retrieval** — instead of showing the agent the entire database schema every time (wasteful and risky at real scale), this finds just the tables relevant to the question, using semantic search plus the database's own foreign-key relationships.
- **SQL Generation Agent** — Claude, given the relevant schema and the question, writes the actual SQL, using structured tool-calling so the output is reliably parseable, not free text.
- **Context Policy Engine** — the security core, 4 independent detectors plus a fusion layer:
  - *Role Policy*: hard rules; a teller can never touch credit bureau data, full stop.
  - *Plausibility*: checks every table and column against the real schema. A reference that doesn't exist gets classified as either a **near-miss** (closely resembles a real name, most likely an LLM generation slip — e.g. "loan" instead of "loans" — flagged for one bounded correction attempt) or **foreign** (resembles nothing in the real schema at all — hard-blocked outright, no retry). The similarity check itself is hybrid: character-level matching for typos, plus semantic embedding similarity (reusing the same model as schema retrieval) for conceptual matches character comparison alone would miss, with each known table/column also compared at the level of its individual word components so a compound name like `bank_employees` isn't only matched as one blended concept. Adversarially reviewed against camouflage attempts (e.g. `bank_secrets`, disguising a foreign reference behind a real word) — verified to still block correctly.
  - *Schema Integrity*: distinguishes a legitimate wide report from a narrow, suspicious-looking lookup at sensitive data.
  - *Provenance Novelty*: is this access typical of what *this specific person* normally does?
  - *Session Anomaly*: sudden rate spikes, brand-new tables, or operations this user has never performed before.
- **Execution Agent** — actually runs the approved query, connecting as a role-scoped database user (a teller's connection literally cannot write to the database, enforced by MySQL itself, not just application code), protected by a configurable statement timeout so a genuinely slow-but-legitimate query can't hold a database thread forever.
- **Cost Gate** — before execution, a lightweight `EXPLAIN`-based check catches only genuine disasters (an unconditioned cross-join, a missing join condition) — calibrated against real query-cost data across the actual schema, not a guessed number. Deliberately narrow: ordinary large-table scans and multi-table joins are common and expected for this schema, not treated as suspicious.
- **Retry Decision Agent** — the one genuinely agentic decision point in the system. A deterministic fast-path resolves mechanically-clear cases with zero LLM calls (a near-miss table name has an obvious fix; a pure rate-spike has an obvious non-fix); a real Claude call only happens when multiple concerns fire together or a retry has already failed once — reasoning over the full history to distinguish a converging correction from a thrashing dead end, then choosing to retry with specific guidance, escalate to a human, or abandon the request. Its decision is now genuine tool-selection (3 distinct tools) rather than a value inside a shared schema, matching the pattern real production agentic systems use.
- **Human-in-the-loop escalation** — when the agent escalates, the system doesn't just log it: execution genuinely **pauses**, using a real LangGraph interrupt persisted to Redis — proven to survive not just within one run, but an actual process restart, with zero shared memory between the pausing and resuming process. An email alert goes out immediately (best-effort, non-blocking — a failed email can never break the underlying pause). The actual approve/reject decision deliberately happens through the outer application's real, authenticated login — not a clickable email link, which would only prove "someone had mailbox access," not a real identity accountable for the decision. Approval resumes execution genuinely, all the way through the cost gate to real results — not just a status label.
- **Rejection-Pattern Tracking** — every genuine rejection (RBAC block, plausibility block, abandoned retry, catastrophic cost, human rejection) feeds a per-user rejection history, scored on two axes: rate (is this user being rejected more than their own baseline predicts?) and diversity (are rejections spanning many different concerns, or the same one repeated?). Deliberately kept deterministic, like every other detector — the judgment of "confused employee vs. probing attacker" is reserved for a future agentic decision node that will look at the real evidence, not baked into a threshold.
- **Query Parser** — independently re-parses the actual generated SQL (never trusts the agent's self-reported table list) using a real AST parser, not regex — a deliberate upgrade made after three separate regex edge cases (an arithmetic expression, a function's default-value argument, `COUNT(*)` mixed with real columns) each individually patchable but signaling the same underlying ceiling.

---

## The data: real, plus deliberately engineered synthetic

- **Real**: Kaggle's Lending Club loan dataset (~2.26M real historical loans), normalized into a proper relational MySQL schema.
- **Synthetic, by design**: `loan_payments` (9.6M rows, generated via real amortization math, not random numbers) to reach genuine production scale; `bank_employees` for realistic RBAC roles; and simulated behavioral histories (Redis) for demo users, needed because a brand-new system has no real usage history yet to learn from.
- **Total: ~16.4 million rows** — a real number worth citing directly, not a rounded-up estimate.

---

## Context Policy Engine: what changed from the thesis, and why

| Thesis (research prototype) | ArbiterSQL (production system) | Why |
|---|---|---|
| Table plausibility learned statistically from an unknown, externally-observed schema | Deterministic lookup against a schema we authored ourselves | We know our own schema with certainty; no need to estimate what's already known |
| Table tags inferred via regex heuristics | Hand-authored tag taxonomy | Small, known schema; no need to guess at an arbitrary/unknown one |
| Behavioral state simulated for evaluation only | Redis-backed, live, shared across app instances | Real production requirement; multiple app servers need one consistent view of a user's behavior |
| Continuous weighted scores throughout | Deterministic checks return categorical verdicts; only genuinely probabilistic signals (behavioral) stay continuous | A hallucinated table is a fact, not a probability; blending it into a score risks diluting an unambiguous signal |

---

## Engineering discipline this project demonstrates (the "how," not just the "what")

- **Every tunable threshold is derived from labeled evidence, not intuition** — a config-driven architecture where swapping in real production data and rerunning a script updates the system, with zero code changes. Including catching my own mistake: an initial cost-gate threshold, set from a partial calibration run, would have wrongly rejected legitimate multi-table joins as catastrophic — caught and corrected once the complete dataset was in, not shipped on a hunch.
- **Real bugs found by testing at real scale, not toy examples** — a Redis truncation bug that silently dropped exactly the data needed for anomaly detection once history exceeded 200 events; a UNION-injection parser blind spot; a rate-anomaly formula that was mathematically correct but practically miscalibrated; a security-critical gap where behavioral history was never actually being recorded from live execution at all, despite being fully documented and wired-looking; and a parser bug where a query's own `WITH`-clause CTE name was mistaken for a hallucinated table — actively triggered by the system's *own* retry guidance telling the model to use a CTE.
- **Defense in depth, deliberately** — destructive SQL operations are blocked at the code level *and* the database permission level *and* the role policy level, independently, not relying on any single layer.
- **A real, measured performance investigation** — diagnosed and fixed a slow query (5.8s to 0.16s, ~36x) using actual `EXPLAIN ANALYZE` evidence, and, just as importantly, correctly recognized when an index *didn't* fix a different slow query, rather than declaring false victory.
- **Honest about the limits of automated retry** — found, through real testing, that an LLM-based retry loop cannot fix a query that's slow because of the underlying data distribution (not the SQL's wording), and said so directly rather than forcing a mechanism to look like it worked.

---

## Where the project stands

**Fully built and tested**: data pipeline, schema retrieval, SQL generation, execution, the complete Context Policy Engine (4 detectors + fusion), the full LangGraph orchestration layer — the real retry loop, a genuine human-in-the-loop escalation path (real interrupt/pause, Redis-persisted across process restarts, resumed only through authenticated approval), email notifications, an `EXPLAIN`-based cost gate, and a rejection-pattern tracker feeding the future severe-action decision. All verified against real seeded data and real infrastructure, with real bugs found and fixed at every stage — including two found only once human-in-the-loop testing began: a missing behavioral-recording wiring gap, and a parser bug where the system's own retry guidance triggered a false hallucination block.

**Remaining**: the ML classifier (23 statistical features + CNN query embedding, ported from the original thesis) and SHAP-based explainability layer, which will sit alongside the current Context Policy Engine in a joint risk-tier fusion — followed by the final piece, bounded and reversible autonomous action against high-confidence threats (a temporary access block with a mandatory 24-hour human review window before any permanent action, never a silent one), triggered only when multiple independent signals — including the rejection-pattern tracker already built — genuinely converge.
