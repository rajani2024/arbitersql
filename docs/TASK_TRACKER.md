# ArbiterSQL — Task Tracker: Agentic Layer Expansion

*Consolidates everything discussed and agreed to regarding the retry-decision agent, the ML classifier integration, and the severe-threat autonomous-action design. Ordered by dependency, not just discussion order — some tasks genuinely can't start before an earlier one exists. Complete each task, test it against real evidence, then move to the next.*

---

## Task 1 — Escalate-to-human: real interrupt/pause, plus tool-calling refactor

**What it achieves:** Closes the honest gap identified in our "what is agentic AI, really" discussion — `escalated_node` currently prints a message and stops; it doesn't actually pause and wait for a human. This task makes `escalate_to_human` a genuine LangGraph interrupt: execution truly pauses, state persists, and resumes correctly once a human responds — the one capability LangGraph offers that we hadn't yet used to justify the framework choice.

**Bundled in:** the tool-calling refactor — `retry_decision_node` currently returns one tool call with an `action` enum field (`"retry"`/`"escalate_to_human"`/`"abandon"`). Refactor to 3 separate real tools (`retry_query()`, `escalate_to_human()`, `abandon_request()`) so the model's decision *is* which tool it invokes, matching the idiomatic pattern used by production agentic systems (e.g. Claude Code).

**Why first:** Proves the architecture's core justification before building more on top of it. Smaller, more contained than the classifier work — better to close this out before a long, separate undertaking interrupts its own momentum.

---

## Task 2 — Notification channel for escalate-to-human

**What it achieves:** Completes the human-in-the-loop story properly — a real email (or equivalent) to an admin with an approve/reject action, not just an internal queue entry nobody's watching. Natural extension of Task 1's interrupt mechanism; low risk, no autonomous-action concerns (still fundamentally "notify and wait").

**Depends on:** Task 1 (needs the real pause/resume mechanism to attach a notification and response-handling flow to).

---

## Task 3 — Rejection-rate anomaly detector

**What it achieves:** Directly addresses the IoT-flooding scenario — detects when a user's aggregate *rejection* rate (not query rate, which `session_anomaly` already covers) itself constitutes an attack signature, even if each individual query was correctly blocked in isolation. The genuinely agentic piece: distinguishing a **confused user** (repeatedly hitting the *same* misunderstood restriction) from a **probing attacker** (systematically varying across different restricted tables/columns) — a real judgment call over a pattern, not a fixed threshold.

**Standalone**, no dependency on other tasks — can be built any time after Task 1/2, but is itself a prerequisite for Task 6.

---

## Task 4 — ML Classifier + Explainability (ported from thesis)

**What it achieves:** The centerpiece deferred since early in this project — 23 statistical features + CNN query-token embedding + MLP classifier, producing `threat_prob` for a given query. Explainability (SHAP) layered on top, per the thesis's original scope. Source: `SecureDBAgent.ipynb` (already available, no re-upload needed).

**This is the largest single undertaking remaining** — assembling/labeling the augmented dataset (WikiSQL + SQLiV5 + Kaggle SQLi + PayloadsAllTheThings + synthesized adversarial examples), feature extraction, training, evaluation. Treat as its own multi-session body of work, not something to rush alongside other tasks.

**Depends on:** nothing else in this list — can start independently, though it's the long pole for everything below it.

---

## Task 5 — Risk-tier fusion + retry-routing rework

**What it achieves:** Wires the classifier into the main pipeline, per the corrected architecture we confirmed this session — **both** `FLAG` and `ALLOW` from the Context Policy Engine now route through the classifier before reaching execution, not just `ALLOW`. Two parts:
- **Risk-tier fusion**: combines `policy_verdict` (context policy's reasons/scores) + `threat_prob` (classifier) → final `ALLOW`/`DENY`. Stays **deterministic and evidence-tuned** (same discipline as every other threshold in this project) — this is a calibration problem, not a strategy problem, consistent with our reasoning throughout.
- **`retry_routing.py` rework**: the existing deterministic rules (A/B/C/D/E) currently key entirely off `policy_verdict`. Once `threat_prob` is part of the picture, "mechanically resolvable vs. genuinely ambiguous" needs to be reconsidered against *both* signals, not just one. `retry_decision_node`'s `_format_context` also needs to surface the classifier's output (and eventually its SHAP explanation) to the agent.

**Depends on:** Task 4 (classifier must exist to fuse against).

---

## Task 6 — Severe-threat autonomous action: temporary block → 24h auto-permanent

**What it achieves:** The most consequential piece — real, bounded autonomous action against high-confidence malicious activity, resolving the tension between "agent should never unilaterally override a human's role" and "waiting for a human is too slow to stop an active attack" (the core insight from your IoT experience).

**Design, as agreed:**
- Trigger requires **multiple independent signals converging** — not one classifier score alone. At minimum: plausibility's foreign-classification (attack-shaped, not near-miss) + the rejection-rate detector (Task 3) showing genuine flooding + `threat_prob` (Task 4/5) at high confidence + no plausible connection to the user's actual role.
- On trigger: **immediate temporary block** — a status flag (new column, likely on `bank_employees`) set to disabled, checked by the application on every request. Immediate, not delayed — a delayed block would let an active flood continue during the delay window, defeating the purpose.
- **Durable audit record** written at the moment of block — permanent storage, not just logs — capturing which signals triggered it.
- **24-hour window**: if no admin reverses it, the block auto-finalizes to permanent. Any admin retains full DB access to reverse at any point, even after finalization — this is what makes skipping acknowledgment/extension logic safe (per our discussion: worst case is a bounded delay, never a truly unrecoverable action).
- **Explicitly out of scope**: any new authentication-time check in our own graph. `role`/`user_id` are treated as already-authenticated inputs (true since `create_initial_state()` was first built) — the status flag is checked by whatever external application layer handles login/session validation, not by us. (Known, accepted nuance: a long-lived session could theoretically outlast a mid-session block without a fresh login check — acceptable, since we don't control or know that layer's session design.)

**Depends on:** Task 3 (rejection-rate signal) AND Task 4/5 (classifier + fusion, for the `threat_prob` convergence signal) — this is the last task in the sequence because it's the only one requiring signals from multiple earlier tasks simultaneously.

---

## Quick-reference sequence

```
1. Escalate-to-human interrupt + tool-calling refactor
2. Notification channel (email approve/reject)
3. Rejection-rate anomaly detector
4. ML Classifier + Explainability  (large, multi-session)
5. Risk-tier fusion + retry-routing rework
6. Severe-threat autonomous action (temp block -> 24h auto-permanent)
```

Each task: build -> test against real evidence -> confirm -> move to next. No task begins before its dependencies are closed.
