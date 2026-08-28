# ArbiterSQL — Engineering Notes

Consolidated record of engineering decisions, issues, and their resolutions.
Written for future reference and for explaining this work in interviews.

---

## Part 1 — Data loading: 5 issues hit and fixed

### Issue 1: "Out of memory" reading the raw CSV
- **Root cause:** `pandas.read_csv()` loads the whole file into memory at once; a multi-GB file exceeded available RAM (worse with `low_memory=False`).
- **Fix:** switched to chunked reading (`chunksize=200_000`), processing and writing each chunk before the next loads.

### Issue 2: MySQL authentication failure (`cryptography` package missing)
- **Root cause:** MySQL 8's default auth method (`caching_sha2_password`) needs a package PyMySQL doesn't install automatically.
- **Fix:** `pip install cryptography`, added to `requirements.txt`.

### Issue 3: Silent row loss — `loans` loaded 1.34M of 2.26M rows, zero warnings
- **Root cause:** `LOAD DATA LOCAL INFILE` streams the file from client to server; for large files this can silently truncate on some client/OS combos, with no clean error.
- **Diagnosis:** wrote a script to verify the source CSV was byte-complete (it was), which isolated the bug to the transfer mechanism, not our code.
- **Fix:** switched to server-side `LOAD DATA INFILE` (reads the file directly off the MySQL server's own disk via a Docker volume mount) — more reliable, and the standard approach for real bulk imports anyway.

### Issue 4: NULL values breaking numeric columns (two-layer bug)
- **Root cause 1:** pandas writes missing values as empty strings; MySQL correctly refuses `''` as a decimal.
- **Root cause 2:** after fixing that, a Windows-specific bug surfaced — Windows line endings (`\r\n`) didn't match what `LOAD DATA` was told to expect (`\n`), corrupting the `\N` NULL marker into `N\r`.
- **Fix:** `na_rep="\\N"` (write MySQL's real NULL marker) + `lineterminator="\n"` (force Unix line endings regardless of OS).

### Issue 5: Column too narrow (`Data too long for column 'loan_status'`)
- **Root cause:** two legacy status labels (~50 chars, e.g. `"Does not meet the credit policy. Status:Fully Paid"`) exceeded `VARCHAR(30)`.
- **Fix:** widened to `VARCHAR(60)`.

**Theme:** none of these were "gotchas" — they're the normal texture of real, large, messy data. Each was diagnosed with evidence (real row counts, real warnings, real errors), not guessed and patched blindly.

---

## Part 2 — Synthetic data generation

Two tables don't exist in the Kaggle source and are generated:

- **`bank_employees`** (60 rows): Faker-generated names, weighted-random roles (35% teller, 30% loan officer, 15% auditor, 15% support agent, 5% admin) — needed for RBAC in later parts.
- **`loan_payments`** (9.6M rows): simulated monthly repayment history via simplified amortization math (declining balance — each month's payment split into interest-on-remaining-balance and principal, balance shrinks over time). Generated for ~1/7th of loans (sampled evenly across the ID range, not just the first N) — a deliberate scope decision: full history for all 2.26M loans would be 60-100M+ rows, more than needed to prove production scale.

**Final database size: ~16.4M rows** across 5 tables (real, not inflated).

---

## Part 3 — Schema-aware retrieval (RAG layer)

**Goal:** given a natural-language question, determine which tables are relevant — matters at large schema scale (hundreds of tables) even though our 5-table schema doesn't strictly need it.

**Design that stuck:** embedding similarity (local `sentence-transformers`, free, no extra API) + a **relative distance threshold** (not absolute — no universal "correct" cutoff exists for raw embedding distances) + **foreign-key expansion** (structurally include any table directly FK-linked to a semantic match, since join relevance is structural, not topical).

**A real bug caught and fixed:** initial version used a fixed `k=3` (always return exactly 3 tables). For "Which employees are auditors?" this forced in 2 irrelevant tables just to fill the quota, which then dragged in a 3rd via FK expansion. **Fixed by switching to relative-threshold filtering** (only keep matches within `threshold × best_distance`) instead of a forced count.

**Detour and reversal — an LLM "judge" step:** briefly added a second Claude call to have the LLM decide final relevance from a candidate pool, reasoning it would be more robust than a numeric threshold. **This was correctly identified as redundant** — the SQL Generation Agent (next component) already has to read candidate tables and decide relevance while writing SQL; a separate judge call duplicates that work for no accuracy gain. **Reverted** to threshold + FK expansion, with the actual relevance decision deferred to the single SQL generation call.

**Evidence-based tuning, not a guess:** built a 13-question labeled eval set (question → minimum required tables) and swept threshold values, measuring recall (hard requirement — missing a required table breaks correctness) and precision (soft — extra tables cost tokens/noise but not correctness). **Result: threshold = 1.15** achieves 100% recall with best precision among thresholds that do. Precision tops out around ~51% at our scale — traced to our schema's FK graph being densely connected (everything links to everything except `bank_employees`), so this is a structural ceiling, not a tuning failure. Retrieval's real value shows up at large, *sparse* schemas.

---

## Part 4 — SQL Generation Agent

- Retrieves relevant schema (Part 3), then calls Claude with a **forced tool call** (`write_sql_query`) for structured `{sql, explanation}` output instead of parsing free text.
- **Clarified scope honestly:** this is a single prompted API call with structured output — not yet "agentic" in the full sense (no autonomy, no branching). The real agentic behavior comes from Week 3's orchestration graph routing between components based on outcomes.
- **Retry/feedback interface built proactively:** `generate_sql(question, previous_attempt=None)` — when a prior attempt was rejected, the reason is included so the model can correct course. The actual *looping* logic doesn't exist yet (needs the real Guardrail Agent's rejection reasons); the interface is ready ahead of that dependency to avoid a rework later.
- **Finding from a simulated rejection test:** a vague rejection reason ("these two columns can't be combined") forced the model to *guess* which column to remove. **Concrete requirement for Week 2:** rejection messages must specify exactly which column/condition is the problem — rejection specificity directly determines retry quality.

### Worked example — the complete, literal prompt sent to Claude

For `"What is the average loan amount for customers in California?"`, retrieval returned `loans`, `loan_payments`, `customers` (the last two via semantic match / FK expansion). The actual `messages.create()` call used `model=claude-sonnet-4-6`, a forced `write_sql_query` tool call for structured output, a system prompt restricting to MySQL SELECT-only using only the provided schema, and a user message containing the full 3-table schema documentation followed by the question.

**Three things this worked example makes visible, worth remembering:**
1. `loan_payments` was included (via FK expansion) but never actually used in the resulting SQL — retrieval's precision ceiling in action; costs tokens without affecting correctness.
2. `[SENSITIVE]` tags are present in the text but **currently inert** — nothing instructs Claude to treat them specially yet. This is exactly the gap Week 2's Context Policy Engine closes.
3. **No role, session, or conversation history is present anywhere in this prompt.** Claude sees each question in total isolation. This matters directly for Week 2: the thesis's actual novel contribution (session/behavioral anomaly detection) needs information that doesn't exist anywhere in the current pipeline yet — it has to be deliberately added, not assumed to already be there.

---

## Part 5 — Execution Agent & role-based database access

**First version (rejected on review):** single hardcoded MySQL user, blanket "SELECT-only for everyone." **Correctly flagged as unrealistic** — real roles (admin, support agent) legitimately need write access; a blanket restriction doesn't reflect real banking operations.

**Redesigned:** role → DB-permission-tier mapping. Two tiers built as proof of the mechanism (fine-grained per-column rules are Week 2's Context Policy Engine):
- `readonly` (teller, auditor): `SELECT` only, enforced by a real MySQL `GRANT`.
- `readwrite` (support_agent, loan_officer, admin): `SELECT, INSERT, UPDATE`.
- **System-wide floor, no exceptions for any role:** `DROP`, `TRUNCATE`, `ALTER`, `DELETE`, `GRANT`, `REVOKE` blocked at the code level *and* never granted at the DB level either — bulk-destructive/schema-altering actions require a separate, more deliberate administrative process, not a chat agent under any role.
- **Verified, not just trusted:** tested that a `readonly` role's `UPDATE` attempt is refused by MySQL itself (real permission error, not just app logic), and a `readwrite` role's `UPDATE` succeeds.
- Error messages standardized (`error`, `error_source`: `validation` | `policy_floor` | `database`) — raw exception tuple text cleaned up into consistent, parseable strings, since the Week 3 retry loop needs to reason about *why* something failed.

---

## Part 6 — Performance investigation

Triggered by real timing data from the first end-to-end pipeline run showing 3 of 4 queries taking 6-32 seconds.

**Method:** `EXPLAIN ANALYZE` (MySQL 8, real execution stats, not estimates) on the 3 slow queries, plus a check of buffer pool size vs. actual dataset size (ruled out — 2GB buffer pool comfortably covers the 1.72GB dataset).

| Query | Time | Root cause |
|---|---|---|
| Q1: CA avg loan amount | ~14-17s | **Nested-loop join volume** — 314,533 individual index lookups, each cheap (0.04ms) but numerous. Confirmed (not just guessed) by adding a composite covering index and testing with `FORCE INDEX`: time was unchanged, proving the index was never the bottleneck. Real fix would be a different join strategy (hash join), not more indexing. |
| Q3: 5 largest late loans | ~26-32s | Three compounding costs: full 9.6M-row table scan (~16-24s, possibly partly cold-cache), 480K individual join lookups (~3-14s), and — the most important finding — `Aggregate using temporary table` from a **`GROUP BY` on all 11 columns** when only `loan_id` (already unique) was needed. This is a flaw in the *generated SQL itself*, not the schema — a concrete input for improving `sql_generator.py`'s prompting. |
| Q4: high-DTI customer count | ~5.8s → **0.16s (~36x)** | Missing index on `dti` (full 2.26M-row scan). **Fixed cleanly** — added `idx_customers_dti`, confirmed via before/after `EXPLAIN ANALYZE` showing the plan switched to a covering index range scan. |

**Also enabled:** MySQL slow query log (`long-query-time=1`) — ongoing, automatic capture of real query performance going forward, rather than relying on manually noticing slowness.

**Honest conclusion:** 1 of 3 issues was cleanly fixed with an index (Q4). 1 was diagnosed precisely but not fully resolved (Q1 — real fix identified as a join-strategy issue, not pursued further given diminishing returns for a portfolio investigation). 1 was diagnosed precisely as a generated-SQL quality issue, not a database issue (Q3). This is treated as a *stronger* portfolio finding than "everything got fixed" would be — it demonstrates correctly recognizing when a fix doesn't address the real cause, not just declaring victory.

**Broader design discussion this investigation led to:** automated SQL generation risks losing the query-optimization discipline experienced engineers apply by default. Decided approach — layered, not a silver bullet:
1. **Mandatory pre-execution cost gate**: plain `EXPLAIN` (not `EXPLAIN ANALYZE` — doesn't execute, just estimates) on every generated query before it runs; reject/retry through the same feedback loop already built for security if estimated cost/rows exceeds a threshold.
2. **Deterministic SQL linting** for known anti-patterns (wide `GROUP BY` beyond a unique key, function-wrapped indexed columns in `WHERE`, leading-wildcard `LIKE`, etc.) — fast, explainable, catches what cost estimation alone might miss.
3. **Schema-specific few-shot examples**, grown from real discovered issues (e.g., Q3's `GROUP BY` problem becomes a permanent prompt example).
4. **Continuous evaluation** of the SQL generator's efficiency over time, not just correctness — same eval-harness discipline as Part 3.
- **Explicitly considered and rejected: third-party AI SQL-optimization SaaS tools** (e.g. SQLAI.ai, dbForge AI Assistant). Real products, but wrong fit here — they'd introduce a new external data-exposure surface (conflicts with the project's own security thesis), remove the demonstrated engineering skill this project is meant to showcase, and reintroduce the kind of black-box opacity the whole guardrail design is meant to avoid. The "division of labor" is instead Claude (rewriting) + MySQL's own `EXPLAIN` (ground-truth cost estimation) — no new vendor dependency.

**Conclusion:** this cost-gate work is folded into Week 2's Guardrail Agent scope rather than treated as separate — one unified pre-execution gate checking correctness, security, *and* cost, all via the same reject → explain → retry mechanism.

---

## Part 7 — Prompt caching: investigated, understood, and deliberately NOT used

Triggered by a real production-scale question: with thousands of concurrent customers, isn't resending full context on every API call wasteful?

### 7.1 — Why "permanent model memory" doesn't exist, for any LLM

- **LLM APIs are fundamentally stateless.** Every call is processed completely independently — no persistent hidden state carried between calls, for Claude or any other vendor (GPT, Gemini included). This is an architectural fact of how transformer models work, not a product limitation to shop around and find solved elsewhere.
- **Even chat products that *feel* like they remember don't, mechanically.** Claude.ai's "Memory" feature and "Projects" work by the *product* automatically re-injecting stored content into the token stream on the backend, on every single message — invisible to the user, but still literally resending the content each time. The model itself never permanently "learns" it.
- **Fine-tuning was considered and rejected as the alternative.** Baking the schema into the model's weights would remove the need to send it in context at all, but: (1) expensive/slow to retrain every time the schema changes, (2) fine-tuned knowledge is fuzzy/probabilistic — bad for something requiring *exact* recall, directly conflicting with this project's core goal of preventing hallucination, (3) not auditable — RAG-based explicit context injection lets us show *exactly* what schema information was present when a query was generated; a fine-tuned model offers no equivalent trail. **RAG + explicit context injection is the architecturally correct choice, not just a workaround.**

### 7.2 — How prompt caching actually works

- Mark a **cache breakpoint**; the next call checks if the content up to that point is byte-for-byte identical to something cached recently. Identical → cheap read (~90% off input cost for that portion). Different → cache miss, full price plus a write premium, treated as new.
- TTL-based (default ~5 min, extendable to 1 hour), refreshed on each hit — not permanent.
- Only affects input token cost, never output.
- **Worked example** (Sonnet rates, 1,000 questions/day): without caching ≈ $5.33/day; with caching ≈ $2.63/day (~50% off total, ~90% off the input-token portion specifically).
- Helps: static, frequently-repeated prefix content with traffic frequent enough to keep the cache warm. Doesn't help (or wastes money): content that varies most of the time, or infrequent/sparse traffic.

### 7.3 — Why prompt caching was deliberately excluded from ArbiterSQL's architecture

- Our 5-table schema is small enough that "cache everything, always" would work today — but that's optimizing for our current toy scale, not the production-realistic architecture this project demonstrates.
- Real enterprise schemas can't fit entirely in every prompt — **this is exactly why retrieval (Part 3) exists.** With retrieval, schema content sent per question *varies*, so the cacheable prefix rarely repeats identically at real scale — caching's benefit becomes traffic-pattern-dependent, not guaranteed.
- **The correct, scale-invariant principle: minimize context size per query via relevant-table retrieval** — this benefit *improves* as the schema grows, the opposite of prompt caching, whose benefit *degrades* as per-question context becomes more variable. Not a total rejection of caching as a concept (the static system-prompt portion remains a valid minor future optimization) — just not treated as a core piece of the cost architecture.

---

## Part 8 — Context Policy Engine: build begins (Guardrail Agent, Week 2)

### 8.1 — Re-grounded in the actual thesis architecture before building

Initial pass at planning Week 2 skipped straight to the "standard" ML classifier piece (statistical features + CNN + MLP) and missed the actual novel core of the thesis — corrected after review. Re-extracted the real function signatures from the notebook:

- `compute_plausibility` — table/join/column existence, thesis used Bayesian-smoothed historical frequency (needed because the system observed an *unknown* schema through a query log).
- `compute_provenance_novelty` — cosine similarity between a user's historical table-tag access pattern and the current query's pattern.
- `compute_session_anomaly_for_row` — query-rate spikes, table-access novelty, operation-surprise, against a live per-user window.
- `compute_schema_integrity` — flags unusual joins via historical co-occurrence, extra scrutiny for HIGH-sensitivity tables, distinguishes report-shaped queries from ad-hoc ones.
- `prefilter_evaluate_full` — fuses hard RBAC policy + all 4 detectors into one ALLOW/FLAG/BLOCK verdict.

**Key architectural adaptation decided:** the thesis's plausibility/schema-integrity detectors needed statistical estimation because they observed an *external, unknown* schema. ArbiterSQL authored its own schema (`schema_catalog.py` is ground truth) — so these two become **deterministic lookups**, not learned estimates. Provenance novelty and session anomaly still genuinely need real behavioral history (no shortcut exists for these) — same cold-start handling as the thesis (`user has no history → neutral/default`), and the thesis's own evaluation code simulated user histories for testing, which we'll do too.

### 8.2 — Redis added for session/behavioral state

**Decision: Redis over an in-memory dict**, specifically for production realism — a real deployment runs multiple app instances behind a load balancer; an in-memory dict would give each instance an inconsistent view of a user's history, silently breaking session-anomaly detection the moment there's more than one instance. Redis gives all instances one shared source of truth.

Added as a new Docker Compose service (`redis:7-alpine`, `--appendonly yes` for persistence — without it, behavioral history would vanish on every container restart, undercutting the "production-grade" claim).

**Data model** (`app/session_store.py`):
- `session:events:{user_id}` — **Sorted Set**, score = timestamp, member = JSON event `{ts, tables, ops}`. O(log n) chronological range queries, e.g. "this user's queries in the last hour."
- `session:tags:{user_id}` — **Hash**, field = tag name, value = running count. Incrementally updatable (`HINCRBYFLOAT`), directly readable as a vector for cosine similarity.

Verified via direct `redis-cli` inspection (`KEYS *`, `ZRANGE ... WITHSCORES`, `HGETALL`), not just trusting the Python client's own round-trip.

### 8.3 — Query parser built, and 2 real bugs found by testing

`app/guardrail/query_parser.py` — deliberately re-parses the actual SQL text independently rather than trusting the SQL Generation Agent's self-reported table list (self-reported metadata should never be the basis for a security decision). Regex-based rather than a full parser library (`sqlparse`), by choice — simpler and directly testable, verified against real project queries and classic SQLi patterns before being relied on.

**Bug 1 — column extraction only handled `SELECT`.** `UPDATE`/`INSERT` silently returned no columns at all, which would have made the role policy's `restricted_columns_by_tag` enforcement blind to every write operation — arguably the higher-stakes half of what the guardrail protects. **Fixed:** operation-aware dispatch — `SELECT` list, `UPDATE ... SET`, `INSERT INTO (...)` each parsed correctly now.

**Bug 2 — `UNION` queries only captured columns from the first `SELECT` branch.** `SELECT username FROM users UNION SELECT password FROM admin_secrets` only extracted `username`, missing `password` entirely — a real blind spot, since UNION-based injection is a classic technique specifically because it smuggles a second `SELECT` past defenses inspecting only the first. **Fixed:** loop over every `SELECT ... FROM` occurrence via `re.finditer`, not just the first via `re.search`.

### 8.4 — Tag taxonomy + role policies (`app/guardrail/policy_catalog.py`)

Ported concept from the thesis's `write_default_policies()`, but hand-authored rather than regex-inferred — we know our own 5 tables, no need to guess. 5 role policies defined (`teller`, `loan_officer`, `auditor`, `support_agent`, `admin`) with `allowed_operations`, `allowed_tags`, `denied_tags`, `restricted_columns_by_tag`, `sensitivity_policy`.

**`ddl_allowed: False` set for every role, including admin** — deliberate overlap with Week 1's executor floor (`DROP`/`TRUNCATE`/`ALTER`/`DELETE`/`GRANT`/`REVOKE` refused for everyone, code level and DB level both). Two independent layers reaching the same conclusion is real defense-in-depth, not redundancy to clean up.

### 8.5 — Plausibility detector: built, then redesigned after a design critique

First version returned a continuous weighted score (0.0-1.0) with hand-picked penalty weights, mirroring the thesis's structure. **Correctly challenged**: since table/column/join existence is now a *deterministic* check (not a statistical estimate, per 8.1's adaptation), a blended numeric score was actually a design mistake, not just imprecise — hand-picked weights implied a false sense of calibration, and worse, risked *diluting* an unambiguous signal (a hallucinated table) if later blended with genuinely uncertain behavioral signals in a fused score.

**Redesigned to a categorical verdict:** `action: "block" | "flag" | "allow"`.
- Any unknown table or column → hard `block`, unconditional — no legitimate scenario makes this acceptable (either an LLM hallucination or an attack).
- Implausible joins (real tables, no known FK relationship) → `flag`, not `block` — softer, since this could reflect a legitimate edge case the FK graph doesn't anticipate.
- Otherwise → `allow`.

**A second real bug found via testing, not assumed away:** the join-plausibility check originally tested *every pairwise combination* of referenced tables for a direct FK relationship. This wrongly flagged a completely legitimate 3-table chain join (`customers → loans → loan_payments`, joined properly through `loans` as the bridge) because `customers` and `loan_payments` aren't *directly* related — only adjacent tables in a join chain need to be. **Fixed:** replaced all-pairs checking with a proper graph-connectivity check (are the referenced tables one connected component in the FK graph, via BFS over the induced subgraph) — correctly passes multi-hop legitimate chains while still catching genuinely disconnected joins (e.g. `bank_employees` ↔ `customers`, which has no FK path at all).

Verified end-to-end on: a clean legitimate query, a UNION-injection with hallucinated tables+columns, a genuinely disconnected join, hallucinated columns on a real table, a legitimate 2-table join, and the 3-table chain that exposed the connectivity bug.

### 8.6 — Schema integrity detector

`app/guardrail/schema_integrity.py` — distinguishes report-shaped queries (≥2 tables, wide column selection) from narrow, ad-hoc-looking queries touching HIGH-sensitivity tables. Simplified the same way as plausibility: sensitivity tiers come directly from the hand-authored `policy_catalog.py`, no learned co-occurrence statistics needed. Verified: identical table pair (`customers`+`credit_profile`) correctly flags when narrow (2 columns) and correctly passes when shaped like real analytics (7 columns).

### 8.7 — Config-driven thresholds + eval set expansion

**Decision, prompted by a direct request for production-realism:** thresholds should never be hardcoded constants — they should be read from a config file (`config/guardrail_thresholds.json`) generated by tuning scripts against labeled data in `eval_data/`. Retuning for real-world data becomes: replace the eval file, rerun the tuning script, done — no code changes anywhere that reads the threshold. Built as a shared utility (`app/threshold_config.py`, `get_threshold()`/`write_thresholds()`), not just a one-off for this detector.

**First tuning run (12 examples): found `min_tables=1, min_columns=6`** — genuinely different from, and better than, the original hand-picked `min_tables=2, min_columns=5` (relaxing to 1 table catches legitimate single-table wide exports; raising to 6 columns compensates by requiring more evidence before trusting a single-table query isn't just a detailed single-row lookup).

**Correctly challenged as too small a sample.** Expanded to 23 examples specifically targeting edge cases the first set didn't cover: bare aggregates without `GROUP BY`, single-row lookups with many columns, broad-filter-but-few-columns cases. **This immediately surfaced a real, previously-invisible gap**: report recall dropped from 100% to 92% on the larger set — `SELECT AVG(loan_amnt) FROM loans WHERE grade = 'A'` (a genuine whole-set summary query) was misclassified as narrow, because it has no `GROUP BY`, no literal `*`, and only 1 column.

**Root cause: a missing signal, not a miscalibrated number** — no threshold combination could have fixed this, since the detector had no way to know the query contained an aggregate function at all. **Fixed at the source**: added `has_aggregate` detection to the parser (`COUNT`/`AVG`/`SUM`/`MAX`/`MIN` presence), wired as a third independent `is_report_like` trigger alongside `has_group_by` and the table/column threshold. Re-tuning after the fix: **100% recall, 0 misses, same `min_tables=1, min_columns=6`** — confirmed as a genuine fix, not a threshold workaround.

**General lesson, consistent with everything else found this session:** a small eval set can validate a detector against the cases you already thought to test, but only a genuinely broader set reliably surfaces the cases you didn't think of — which is usually where the real bugs live.

### Still to build in Part 8's continuation
- Provenance novelty + session anomaly (behavioral, Redis-backed, need simulated demo-user histories to actually demonstrate).
- `prefilter_evaluate_full` equivalent — the final fusion of hard RBAC + all 4 detectors into one verdict.
- ~~Retrieval's threshold (`1.15`) still hardcoded in `schema_retriever.py`~~ — **migrated to config in Part 9, no longer a gap.**

---

## Part 9 — Data-derived thresholds: what, why, how, and how to port

### 9.1 — The thresholds, where they're used, and why they matter

| Threshold | Current value | Component | Used in | Why it matters |
|---|---|---|---|---|
| `relative_distance_threshold` | `1.15` | Schema retrieval (RAG) | `app/schema_retriever.py`, `retrieve_relevant_tables()` | Decides which tables' schema get included in the SQL Generation Agent's prompt. Too loose → irrelevant tables flood the prompt (wasted tokens, more hallucination risk, unnecessary exposure of sensitive schema). Too tight → a genuinely needed table gets missed → the agent can't write a correct query at all. |
| `min_tables`, `min_columns` | `1`, `6` | Guardrail — schema integrity detector | `app/guardrail/schema_integrity.py`, `compute_schema_integrity()` | Decides whether a query touching a HIGH-sensitivity table (`credit_profile`) *looks* like a legitimate wide report vs. a narrow, targeted lookup worth flagging. Too loose → narrow, potentially malicious lookups slip through unflagged (a real security gap). Too strict → legitimate reports get flagged constantly (alert fatigue, erodes trust in the system). |

Both are stored in `config/guardrail_thresholds.json`, generated by their respective tuning scripts against labeled data in `eval_data/` — never hand-picked, never hardcoded in application code.

### 9.2 — Plain-English explanation (interview-ready)

**Retrieval threshold:** *"Instead of guessing a cutoff for 'how similar does a table need to be to a question to count as relevant,' I built a small labeled test set of real questions with the correct answer already known — which tables should be pulled in for each — tried a range of candidate cutoff values, and picked the one that never missed a required table while pulling in the least unnecessary noise. It's the same idea as tuning a spam filter's sensitivity against a labeled set of real spam and real legitimate email, rather than guessing a number."*

**Schema integrity thresholds:** *"I built a labeled set of example queries where I judged, as a human, whether each one looked like a legitimate report or a narrow, targeted lookup. Then I tried different combinations of 'how many tables and columns makes something look like a report,' and picked the combination that never let a genuinely narrow query slip through unflagged, while still correctly recognizing real reports as legitimate — rather than trusting my first guess."*

### 9.3 — Technical details (for reference)

**Retrieval threshold:**
1. Embed the question and every table's description with `sentence-transformers` (`all-MiniLM-L6-v2`).
2. Rank all tables by distance to the question (ascending — smaller = more similar).
3. `best_distance` = the smallest distance found.
4. Keep any table where `distance <= threshold × best_distance` — **relative**, not absolute, since raw embedding distances have no universal "good" cutoff across different questions or models.
5. FK-expand the surviving set (structural completeness, unrelated to the threshold itself).
6. **Sweep** candidate thresholds (`1.05` to `2.0`); for each, compute **recall** (did every truly-required table get included, across the whole labeled set?) and **precision** (average fraction of retrieved tables that were actually required).
7. **Selection rule:** among thresholds achieving 100% recall, pick the one with the best average precision.

**Schema integrity thresholds:**
1. Parser extracts per query: table count, column count (or `SELECT *`), presence of `GROUP BY`, presence of an aggregate function (`COUNT`/`AVG`/`SUM`/`MAX`/`MIN`).
2. `is_report_like = has_group_by OR has_aggregate OR (num_tables >= min_tables AND (num_columns >= min_columns OR SELECT *))`.
3. **Sweep** candidate `(min_tables, min_columns)` pairs; for each, compute **narrow misses** (labeled-narrow examples wrongly classified as report-like — the critical error, since it would suppress a needed flag) and **report recall** (fraction of labeled-report examples correctly recognized).
4. **Selection rule:** among combinations with **zero** narrow misses, pick the one maximizing report recall.
5. `deviation_score` (added later) is a **linear shortfall** from the same tuned `min_columns`/`min_tables` values — e.g. `max(0, (min_columns - actual_columns) / min_columns)` — giving a continuous severity gradient derived from the same evidence, not new invented weights.

### 9.4 — Porting to a new/different real-world system: the steps

This is the actual point of the config-driven architecture — porting should only ever touch **data**, never **code**.

1. **Update the schema catalog** (`app/schema_catalog.py` equivalent) with the new system's real tables, columns, relationships, and sensitivity tags. Foundational — everything downstream depends on this being accurate.
2. **Rebuild the vector index** (`scripts/build_schema_index.py`) from the new schema catalog.
3. **Replace `eval_data/schema_retrieval_eval.json`** with real questions from the new domain, each labeled with its actual minimum required tables — ideally sourced from real historical questions/query logs if available, not invented from scratch. More examples = a more reliable threshold, same lesson as the 12→23 example expansion earlier.
4. **Rerun `scripts/evaluate_schema_retrieval.py`** — writes the new `relative_distance_threshold` to config automatically.
5. **Update `app/guardrail/policy_catalog.py`** with the new system's real roles and which tables/tags are actually sensitive for that domain (this will differ meaningfully system to system).
6. **Replace `eval_data/schema_integrity_eval.json`** with real labeled examples reflecting the new system's actual sensitive tables and query patterns.
7. **Rerun `scripts/tune_schema_integrity_thresholds.py`** — writes the new `min_tables`/`min_columns` to config automatically.
8. **Run both test scripts** (`test_schema_retrieval.py`, `test_schema_integrity_deviation_score.py`) against the new config as a sanity check before deploying.
9. **No changes needed to `schema_retriever.py`, `schema_integrity.py`, or `threshold_config.py` themselves** — this is the entire point of the indirection built in Part 8.7/Part 9.
10. **Treat this as ongoing, not one-time:** as real usage accumulates, periodically add genuinely representative (anonymized) examples — especially disagreements or edge cases discovered in production — back into the eval sets and re-run the tuning scripts, the same way a real ML system gets periodically retrained on fresh data rather than tuned once and frozen forever.


---

## Part 10 — Behavioral detectors: provenance novelty + session anomaly

### 10.1 — Built, then genuinely stress-tested against real seeded data

Both detectors (ported from the thesis's `compute_provenance_novelty` / `compute_session_anomaly_for_row`) built with a pure-computation core (testable without Redis) plus a thin Redis-connected wrapper. Requested explicitly: seed *substantial* realistic data (not 20-30 toy records) — `scripts/seed_redis_demo_data.py` generates ~30 simulated days per demo user (one per role), ~120-250 events each, with genuinely distinct per-role table/operation patterns (a teller's history looks nothing like an auditor's).

**Real testing against this seeded data surfaced 3 genuine issues — none were bugs in the math, all were design flaws, found only because real data was used instead of a handful of synthetic cases:**

**Finding 1 — tag overlap diluted novelty.** `credit_profile` was tagged both `financial` and `credit_bureau`. Sharing the generic `financial` tag with a user's dominant history tag made genuinely novel credit-bureau access (a teller who'd never touched it) score only `0.359` novelty instead of near-`1.0`. **Fix:** `credit_profile` now tagged `credit_bureau` only — the child tag, not also the parent.

**Finding 2 — cosine similarity on a cumulative vector answers the wrong question for minority-but-legitimate activity.** `loan_officer_demo_1`'s real, substantial `credit_bureau` history (78 occurrences) still scored `0.613` novelty, because it was a minority share (`~24%`) of their overall tag mix (`financial` dominated). Confirmed on a *second* role (`auditor_demo_1`/`hr`, 32 occurrences, `0.792` novelty) — this generalizes, not a one-off. **Root cause:** cosine similarity measures "is this proportionally typical of my overall mix," not "have I genuinely done this enough to call it established" — those are different questions.

**Finding 3 — rate anomaly baseline was fundamentally miscalibrated, plus a reproducibility bug.** `avg_rate_per_hour = events / calendar_hours_since_first_event` diluted the baseline with every inactive night/weekend, making a single normal query look like a "3x spike" against an artificially tiny average. **Fix:** rate now computed over *active* hours only (`distinct hours with ≥1 event`), not the full calendar span. **Separately:** the seed script and test script independently called real `time.time()` in separate process invocations, making "how many events fall in the last hour" depend on real wall-clock drift between runs — non-reproducible. **Fix:** added `session_store.get_latest_event_ts()`, used to anchor test evaluation to shortly after each user's own last simulated event, decoupling tests from real elapsed time. Production code is untouched — still defaults to real `time.time()` when no explicit `now_ts` is given.

### 10.2 — Finding 2's proper fix: evidence-based frequency gate, not a quick patch

Explicitly declined to rush a fix. Considered two designs:
- **Binary tag-presence gate** (mirroring session anomaly's `table_novelty`) — rejected: would make provenance novelty redundant with an existing detector, and creates a "single-touch vaccination" problem (one occurrence, even a questionable one, permanently exempts a tag forever).
- **Frequency gate** — adopted: if every tag in the current query has at least `N` real historical occurrences, treat the pattern as established (novelty capped to `0.0`) regardless of its proportional share of the user's overall mix; otherwise cosine similarity still governs. Targets the actual failure precisely — the problem was never "we don't know if this is established," it's that proportional similarity can't distinguish "genuinely established minority activity" from "never happened."

**`N` determined by evidence, same discipline as every other threshold:** built `eval_data/provenance_novelty_eval.json` — 14 labeled examples (realistic occurrence counts over the standard 30-day window, human judgment on whether each represents a genuine regular pattern). Swept candidate `N` values with the same hard-constraint pattern used throughout (never let a genuinely rare count get gated as "established"). **Result: N=4** (roughly weekly-or-more reads as established) — a clean boundary between labeled `3→False` and `4→True`.

**Verified against the real failing cases, not just the synthetic eval:** `loan_officer_demo_1`/`credit_bureau` (78 count) and `auditor_demo_1`/`hr` (32 count) both correctly gate to `novelty_score=0.0` post-fix. Full behavioral test suite: **13/13 passing**, up from the original 8/13.

### 10.3 — Honest, still-open limitations

- Session anomaly's 3 sub-signals are combined via `max()`, not a weighted/learned combination — a defensible starting choice (avoids inventing unjustified relative weights) but not proven optimal. Real behavioral-incident data would be needed to tune this properly, which doesn't exist yet for a brand-new system.
- The frequency-gate eval labels (like every eval set in this project) reflect one person's judgment calls, not an independent ground truth — the tuning process is rigorous, but only as trustworthy as the labels it's tuned against.

---

## Part 11 — Context Policy Engine complete: fusion function built and verified

`app/guardrail/context_policy_engine.py` — the thesis's `prefilter_evaluate_full()` equivalent. Combines hard RBAC role-policy checks + all 4 detectors into one ALLOW/FLAG/BLOCK verdict.

**Precedence design:** hard deterministic violations (role policy, plausibility block) win outright, short-circuiting before the more expensive behavioral checks run at all — both a correctness choice (deterministic facts shouldn't be diluted by probabilistic signals, consistent with the plausibility redesign in Part 8.5) and a real efficiency win (avoids unnecessary Redis calls for queries already destined to be blocked). Among signals that don't hard-block, **any single one firing is enough to flag** — false positives are cheap here (the query gets a chance to self-correct via the existing retry interface), false negatives are what the whole layered design exists to avoid.

**Verified end to end, 6/6 test cases correct**, including the precedence test that actually matters most: a loan officer's narrow, HIGH-sensitivity query correctly resolves to `FLAG` (schema integrity concern) rather than `BLOCK` — proving genuine security concerns get surfaced without being conflated with outright policy violations. Confirmed short-circuiting works too — hard-block cases only ever populate 2 of the 5 possible `detector_results` keys, proving the expensive checks genuinely didn't run.

**Honest open item:** the two soft-signal flag thresholds (`PROVENANCE_NOVELTY_FLAG_THRESHOLD=0.7`, `SESSION_ANOMALY_FLAG_THRESHOLD=0.7`) are documented defaults, not yet evidence-tuned the way every other threshold in this project was — that would need a labeled end-to-end eval set of `(query, role, user, expected final verdict)` scenarios, a natural next step if these need refining rather than trusting a round number indefinitely.

**Status: the Context Policy Engine (all 4 detectors + fusion) is functionally complete but not yet wired into the live pipeline** — it exists as a standalone, tested component; `sql_generator.py` → `executor.py` still has no guardrail sitting between them in the actual running system.

---

## Part 12 — Response cleanup + a critical bug found via live burst testing

**Response format cleanup:** `deviation_score` (and `novelty_score`/`anomaly_score`) moved out of embedded reason text into a structured top-level `scores` field (`null` when a detector never ran, not `0` — avoids implying "checked, no deviation" for something that was never evaluated). `evaluate_query()` responses now include `sql`/`role`/`user_id` for full self-contained traceability, and are emitted as real JSON (`json.dumps`), not Python dict repr.

**Critical bug found via a dedicated live bulk-request burst scenario** (`scripts/test_session_anomaly_bulk_scenario.py`, seeds a normal 30-day baseline then injects 25 rapid-fire events): `session_store.get_user_window()` used ascending-order `ZRANGEBYSCORE` with `limit=200` — meaning once a user's total history exceeded 200 events, the **oldest** 200 were kept and the **most recent** events were silently dropped. With 224 baseline events + 25 burst events = 249 total, the entire burst was truncated away before `session_anomaly` ever saw it — not a math bug, the detector was never looking at the right data at all.

**Fix:** switched to `ZREVRANGEBYSCORE` (most-recent-first) so truncation drops the oldest data instead, and raised the default limit `200 → 1000` as additional headroom. **Verified fixed:** post-fix, the same burst correctly produces `rate_anomaly_score=1.0`, `recent_query_count=26`, and the full fusion function correctly resolves to `flag` (not `block` — precedence still correct for a soft signal).

**Why this matters as a finding:** this class of bug — silent truncation that drops exactly the data a detector needs most — would never surface in small-scale testing. It only appeared because we deliberately tested at real volume (200+ events) with a live burst layered on top, directly validating the "decent amount of data" instinct from earlier in this session, not just a coincidence.

---

## Part 13 — Plausibility: near-miss vs foreign, hybrid similarity, and adversarial review

**Redesigned to distinguish LLM generation slips from genuinely foreign/attack-shaped references**: a hallucinated table used to be a uniform hard `BLOCK`. Real-world reasoning surfaced that this conflated two different root causes — "loan" instead of "loans" (an honest typo, deserves one bounded retry) vs "admin_secrets" (attack-shaped, deserves no retry at all). Redesigned to classify by similarity to the real schema: **near-miss** (similarity ≥ threshold) → `flag`, one bounded retry via the orchestration layer; **foreign** (below threshold) → `block`, unconditional, matching the original hard-stop design.

**Similarity method evolved twice, both times based on real evidence, not guessed upfront:**
1. Character-level only (`difflib.SequenceMatcher`) — caught pure typos but missed conceptual matches.
2. Added semantic embedding similarity (reusing schema retrieval's `sentence-transformers` model, no new dependency) — but real testing found `'employe'` vs `bank_employees` still scored only `0.36` semantic similarity, because the model embeds the whole compound string as one blended concept ("bank" + "employees" together), diluting the match to just the relevant component.
3. **Fix**: comparison candidates now include each known name's underscore-split components, not just the whole name — `bank_employees` also contributes `bank` and `employees` as separate match targets. Verified: `'employe'` now correctly matches `employees` at `0.875` character similarity, no embedding needed.

**Adversarial review, requested explicitly before trusting the fix**: does adding component-level matching let an attacker camouflage a genuinely foreign reference by attaching a real component word (e.g. `bank_secrets`, `employee_backdoor`)? **Verified empirically, real model, not assumed**: all such attempts correctly still `BLOCK`. Root cause of why it's safe: `SequenceMatcher`'s ratio formula (`2×matches / total_length`) inherently penalizes a short real fragment embedded in a much longer, mostly-unexplained string — a small perfect match can't be inflated by the unmatched remainder. `bank_secrets` scored `0.68` semantic similarity (closest of the tested cases to the `0.75` threshold, and the one case where semantic beat character) — held safely, but with a real, if modest, margin worth remembering if the threshold or schema vocabulary changes later.

**Still a documented default, not yet evidence-tuned**: `NEAR_MISS_SIMILARITY_THRESHOLD=0.75` is reasonable and adversarially reviewed, but not derived from a labeled eval set the way other thresholds in this project were.

---

## Part 14 — Orchestration layer: first real LangGraph, confirmed working

Deliberately paced slowly (explicit request): State defined and understood field-by-field before any node existed; each node tested as a direct function call in isolation before ever being wired into a graph; the deterministic retry-routing logic (below) built and fully tested before the graph itself.

**`app/orchestration/retry_routing.py`** — a design correction worth recording precisely, since it came from a direct, correct challenge: is the "retry decision agent" *actually* making a decision, or just rephrasing a prompt around a decision a rule already made? Answer: for many single-cause, first-attempt cases, a rule genuinely can determine the right response — routing those through an LLM anyway would be exactly the "agent-washing" this project set out to avoid. Built a deterministic fast-path with 4 explicit rules (plausibility near-miss alone, schema-integrity alone, pure rate-spike alone, max-retries-reached) that resolve with zero LLM calls; everything else (multiple simultaneous causes, a 2nd+ retry attempt, provenance/session-anomaly cases that aren't mechanically resolvable) explicitly falls through to the not-yet-built agent. 8/8 tests passing, including cases specifically designed to prove the *boundary* is right (e.g. an otherwise-simple schema-integrity case correctly routes to the agent once it's a 2nd attempt, not the 1st).

**`app/orchestration/state.py`, `generate_sql_node.py`, `context_policy_node.py`, `graph.py`** — State defined as a TypedDict "case file"; both nodes are thin wrappers around already-tested functions (`generate_sql()`, `evaluate_query()`); the first compiled graph connects them with a single fixed edge (`START → generate_sql → context_policy → END`), no branching yet.

**Verified end to end on real infrastructure** (real Claude API call, real schema retrieval, real context policy evaluation) — `final_state` came back with `sql` and `policy_verdict` fully and correctly populated, without either node function being called directly anywhere in the test code. Confirms LangGraph's automatic state-merging genuinely works, not just that the underlying functions do.

**Still to build**: `execute_node`, the real `retry_decision_agent` node (LLM call, used only when `retry_routing.py` says `handled: False`), and conditional edges for `BLOCK`/`FLAG`/`ALLOW` routing.

---

## Part 15 — Defense-in-depth hardening: fail-safe design at every layer

Triggered by a real bug (Part 14/15 boundary): empty SQL cascading into a false "maximum provenance novelty" flag. The immediate fix (`no_sql_node`, catching empty SQL at the orchestration layer) was correctly judged insufficient on its own — a genuinely fool-proof system shouldn't assume its inputs are always well-formed at any single layer; every layer should independently defend itself.

**Fix 1 — genuine RBAC-first short-circuiting.** Found that `plausibility` was being computed unconditionally, before the RBAC block check even ran — meaning RBAC failures weren't stopping "everything else," just going unused. Restructured so RBAC runs alone; nothing else is even computed until it's confirmed not to block. Also added fail-safe handling: an unknown/invalid role or malformed input now defaults to `block`, not a crash — "we don't recognize this" is treated as a reason to deny, not a reason to guess.

**Fix 2 — defensive `None`/malformed-input guards at all 4 remaining detectors.**
- `schema_integrity.py`, `plausibility.py`: added explicit guards for malformed/missing `parsed` input, defaulting to a safe non-flagged result — absence of data is not evidence of suspicious behavior.
- `provenance_novelty.py`: **the actual root-cause fix.** An empty `query_vector` was falling through to `cosine_similarity()`'s own guard clause (`if not vec_a...: return 0.0`), which was written for a different case (genuinely comparing two vectors and finding no overlap) but silently also caught "nothing to compare at all." Added an explicit, separate check for empty `query_vector`, checked first — verified by reproducing the exact original bug scenario and confirming it now returns `0.0` (not `1.0`), while genuine novelty detection (real tables, real mismatch) is unaffected and still correctly returns `1.0`.
- `session_anomaly.py`: found **two** additional real issues while applying the same review — a genuine **crash risk** (`tables=None` would raise `TypeError` iterating `None`) and a **second instance of the same false-flag bug class** (`operation=None` was being silently treated as "definitely never done before," maximum novelty, rather than "we don't know"). Both fixed with the same principle: missing data explicitly handled as its own case, never silently reinterpreted as evidence.

**Result: defense-in-depth genuinely achieved**, not just patched once — the same failure mode (empty/malformed input reaching a detector) is now caught independently at the orchestration layer (`no_sql_node`) *and* at each individual detector, so a gap in one layer doesn't silently propagate through the others.

---

## Part 16 — Full retry loop wired end to end; the column-relevance saga

**The retry loop is now complete**: `retry_decision_node` (deterministic fast-path first, real Claude call only for genuinely ambiguous cases), `escalated_node`, `abandoned_node`, and `execute_node` all built and wired into `graph.py` with real conditional edges, including the actual `retry → generate_sql` cycle. Confirmed working end to end on real infrastructure — a flagged query genuinely loops back with corrective guidance, and `retry_count`/`retry_history` accumulate correctly across real multi-attempt runs.

**A real design correction, arrived at through direct pushback, worth recording precisely**: `retry_routing.py`'s Rule B originally auto-retried a `schema_integrity`-alone flag with "broaden the query" guidance. Real testing surfaced the actual problem: a narrow query is often *exactly correct* — a specific question deserves a specific answer — and blindly padding it with extra columns to dodge a heuristic made the response *worse*, sacrificing accuracy to look less suspicious. The first fix removed Rule B entirely, forcing these cases to the real agent. **The corrected, final position**: Rule B stays, but the guidance was rewritten to explicitly require relevance to the *original question* ("add columns genuinely relevant to what was actually asked... never remove what was asked for, never add anything unrelated") — the deterministic mechanism wasn't the problem, the *wording* was.

**A second, related fix, at the generation layer itself**: the SQL Generation Agent's prompt now explicitly distinguishes two cases — a *specific* question always gets exactly the columns named, never more; a genuinely *vague* question ("give me details on this customer") gets a content-relevant, comprehensive answer, but explicitly excluding purely structural columns (auto-increment surrogate keys, redundant FK columns that just duplicate an identifier already shown via a join) — a real distinction between "comprehensive" and "every column in the table."

**A deliberately reverted idea**: table-level `Sensitivity tier` was briefly added to the schema context shown to the generator, to let it proactively reason about the schema-integrity concern at generation time. Reverted at the user's request — correctly identified as solving a different axis of the problem (severity/access) than the one actually at issue (content relevance), and the two were getting conflated. `schema_catalog.py` is back to its original form; this remains a live, undecided idea for later.

---

## Part 17 — Migrated `query_parser.py` to sqlglot: real AST parsing, 3 more real bugs found and fixed

**The decision**: after 3 individually-patched regex bugs (Part 13's arithmetic-decimal fragment, and two more found during this migration), the pattern was clear — regex-based SQL parsing had hit its structural ceiling. Migrated to `sqlglot`, a real AST parser, eliminating this entire *class* of bug by construction rather than chasing each new expression shape as it's found.

**Two more real bugs found and fixed during the migration itself** (both via genuinely aggressive testing, 35 total test cases across 2 rounds):
- `COALESCE(c.annual_inc, 0)` — the default-value argument `0` was concatenating into a fake column name `"annual_inc0"`, plausible-looking enough that the earlier identifier-validity filter didn't catch it.
- `COUNT(*)` mixed with real named columns — the whole-clause wildcard detection (`"*" in select_clause`) was naive substring matching, wrongly treating `SELECT c.customer_id, COUNT(*)...` as a bare `SELECT *` and discarding the real column entirely.

**A genuine capability gain, not just a bug fix**: the new parser correctly extracts *multiple* column references from a single expression (`ROUND((a.x + a.y) / 2.0, 1)` now correctly finds both `x` and `y`), something the old regex approach structurally could not do.

**Proven advantage, not just claimed**: a semicolon inside a string literal (`WHERE loan_status = 'A;B'`) now correctly does *not* trigger multi-statement detection — the old regex-based semicolon count explicitly could not distinguish this case, a real, previously-documented limitation now closed.

**Second-round testing** (`HAVING` clauses, implicit comma joins, `INSERT` without explicit columns) — all passed cleanly, no further bugs found. **Honest, stated limitation**: this is more robust than the regex version, not a full SQL parser — nested multi-level function calls or subqueries in the SELECT list weren't exhaustively tested.

---

## Part 18 — Closing real, found-not-guessed gaps in `policy_catalog.py`; role-aware generation

**Role-aware SQL generation, a real architectural bug found and fixed**: the SQL Generation Agent's system prompt hardcoded "SELECT statements only" for *every* role — completely bypassing `policy_catalog.py`'s actual per-role `allowed_operations`, silently overriding real RBAC with an incorrect, more restrictive rule for `loan_officer`/`support_agent`/`admin` (all genuinely permitted `UPDATE`/`INSERT`). Fixed: the prompt is now built dynamically per-role from the real policy. Verified for all 5 roles.

**A related information-disclosure fix**: the refusal message for a disallowed operation used to volunteer *how* to bypass it ("...an administrator would need to run an UPDATE directly with appropriate credentials"), unprompted. Fixed at the prompt level — state the limitation, never suggest alternative roles/credentials/tools.

**`sensitivity_policy` — a real, confirmed dead-code gap, then removed entirely.** Investigation confirmed its `"block"` entries were fully redundant with the already-working `denied_tags` mechanism (verified: every `HIGH`+`block` role/table pair was already blocked via tags independently), and its `"flag"` entries, if wired in, would have flagged *every routine query* for `teller`/`support_agent` against `MEDIUM`-sensitivity tables — not a useful signal, just noise. Removed from `policy_catalog.py` and `context_policy_engine.py` entirely; `get_table_sensitivity()`/`TABLE_TAGS` (used independently by `schema_integrity.py`) were confirmed unaffected and untouched.

**`multi_statement_allowed` — confirmed completely unused, then actually enforced.** Was defined in every role's policy but referenced nowhere else in the codebase — meaning statement-stacking injection (`"SELECT 1; DROP TABLE x;"`) had zero defense at this layer. Added real detection (`has_multiple_statements` in `parse_query()`'s output) and enforcement in `_check_role_policy()`. Verified: real injection pattern correctly blocked (even for `admin`, since no role has this enabled), normal trailing-semicolon queries correctly unaffected.

**`no_sql` retry consolidated into the main retry mechanism.** Originally built as a separate node (`no_sql_retry_node`) with its own independently-hardcoded retry limit — a real inconsistency, caught directly: two different bounds for conceptually the same kind of decision. Consolidated: `route_retry_decision()` now handles `policy_verdict=None` (no SQL generated) as **Rule E**, sharing the exact same `MAX_RETRIES` as every other case. The separate node was deleted.

---

## Part 19 — EXPLAIN-based cost gate + configurable statement timeout

**The problem**: with fixed-screen applications, a DBA can hand-tune every known query. An LLM generating SQL from open-ended questions produces an effectively unbounded query space — no fixed set to pre-index against. Researched real industry approaches (workload-based index advisors, OLTP/OLAP workload separation, statement timeouts) and confirmed this is an active area of research for LLM-generated SQL specifically, not a solved problem to feel behind on.

**Design, arrived at through real back-and-forth, not assumed upfront**: originally planned as a 2-tier design (moderate → deterministic retry with corrective guidance; catastrophic → hard reject). **Real calibration data changed this.** `cost_estimator.py` (`EXPLAIN FORMAT=JSON` parsing, `query_cost` extraction) was calibrated against 20 real queries spanning per-table baselines, join-depth complexity (1-4 tables), `GROUP BY` cardinality, filesort, and `LIMIT` sensitivity — not guessed numbers.

**Two real, evidence-based findings from calibration, both important**:
1. `full_scan_on_large_table` turned out to be a **bad** independent trigger — multiple completely legitimate queries (a low-cardinality `grade` filter on a multi-million-row table) showed `True`, because MySQL correctly prefers a full scan over an index there. Deliberately excluded from the decision, kept only for observability (documented explicitly in the code, not left implicit).
2. **The threshold itself needed correcting once, from real evidence.** An initial 15-of-20-query calibration run suggested `CATASTROPHIC_COST_THRESHOLD=10,000,000` — but running the *complete* 20-query set revealed legitimate 3-4 table joins costing `14.5M`–`17.2M`, which that threshold would have wrongly rejected. Corrected to `100,000,000` — ~6x margin above the highest legitimate cost measured, ~20,000x below the actual catastrophic case (`2.1 trillion`, an unconditioned cross-join). **Given this gap, the "moderate" tier was dropped entirely** — no useful middle zone exists for this schema between "ordinary" and "genuinely catastrophic"; everything under the threshold executes directly, protected by a timeout instead of a cost-based retry loop.

**Configurable statement timeout** (`executor.py`, `MAX_EXECUTION_TIME`, `DB_QUERY_TIMEOUT_SECONDS` from `.env`, default 60s) — applied to *every* execution, a general safety net rather than a targeted one. **Two real bugs found via actual testing**, not assumed: `MAX_EXECUTION_TIME=0` means "disabled" in MySQL, not "instant" (test redesigned to use a genuinely small positive value); the timeout parsing used `int()`, which crashes on a fractional-second value (changed to `float()`, both for correctness and to genuinely support sub-second configuration). **A real explainability fix, requested directly**: a timeout originally surfaced as a raw `"MySQL error 1317: ..."` string; now detected specifically (by error code) and given a distinct `error_source="timeout"` plus a genuinely descriptive, actionable message — structured signal for a future explainability layer to branch on, not text to parse.

**Verified thoroughly, including a deliberately-isolated test** (`scripts/test_cost_gate_direct.py`) that bypasses SQL generation entirely — found necessary because a well-aligned LLM correctly writes real join conditions for sensible-sounding questions, making it genuinely hard to coax a natural-language test into producing a truly catastrophic query. The isolated test proved the `cost_check_node → cost_rejected_node` wiring deterministically, independent of the model's cooperation.

---

## Part 20 — Explainability fixes; clarifying RBAC-block vs. Rule-E

**`abandoned_node`'s final message was uninformative**, reporting only the retry-cap mechanism ("reached max attempts") with no way to derive *why* — found via direct, correct pushback. Root cause: `state["explanation"]` (Claude's own stated reason for each attempt) was available in State the whole time but never surfaced anywhere. Fixed at two levels: `abandoned_node` now includes the final attempt's explanation in its message; `retry_decision_node` now also captures `explanation` in every `retry_history` entry, not just visible at the final step — full visibility across the whole attempt sequence, not just the ending.

**A real, resolved point of confusion, worth recording precisely because the underlying design was already correct**: a test case appeared to show an "RBAC block" going through 3 retry attempts before abandoning — seemingly contradicting the explicit design that RBAC block never retries. Traced precisely: `policy_verdict: None` on every attempt was the tell — the guardrail never actually ran. The SQL Generation Agent's own role-aware refusal (Part 18) had correctly self-rejected the `UPDATE` *before* RBAC got a chance to evaluate anything, triggering **Rule E** (no SQL generated, bounded retry) — a different, unrelated path. **Confirmed with real evidence, not just re-assertion**: a new test case (`teller` asking for a FICO score — an operation the generator *can* write, but RBAC then blocks via tag denial) showed `retry_count: 0` and no `retry_history` at all — direct proof that a genuine RBAC block still correctly bypasses retry entirely, exactly as designed from the start.

---

## Part 21 — What Agentic AI actually means here, and the roadmap forward

A direct, sustained challenge — "I don't see any real agentic decision-making, and `add_conditional_edges` is just `if/else`" — was worked through fully rather than deflected, and the honest conclusion holds up: **across this entire pipeline, there is exactly one place genuine judgment happens** (`retry_decision_node`). Everything else — RBAC, plausibility, schema integrity, provenance novelty, session anomaly, and their fusion into `ALLOW`/`FLAG`/`BLOCK` — is deterministic or statistical, by deliberate design choice made repeatedly throughout this project.

**Honest technical assessment of LangGraph itself, arrived at under direct pressure, not defended reflexively**: at current scale, a hand-rolled dict-and-functions orchestrator could do everything our graph does. The **one genuine, currently-unused justification** is checkpointing/interrupts — real pause-and-resume across process boundaries — which `escalated_node` doesn't actually use (it just prints a message and stops, not a real pause).

**A concrete framework for "how agentic is this, really"** was established: Level 0 (no LLM) → Level 1 (LLM as a prompted function, no decision authority) → **Level 2 (LLM makes a real decision that branches control flow within an otherwise fixed pipeline — our actual position)** → Level 3 (LLM autonomously plans/sequences multiple steps) → Level 4 (multi-agent). Real industry use cases (coding agents, SRE incident response, customer support resolution) mapped onto this same spectrum for calibration.

**Three concrete extension ideas were evaluated, one accepted, one rejected on its own merits, one substantially redesigned**:
- **Tool-calling refactor** (accepted): replace the single `action`-enum tool with 3 real distinct tools, matching the idiomatic pattern used by production agentic systems.
- **LLM-authored notification content, written to a fixed queue** (rejected, correctly): identified as generation-with-a-database-write-stapled-on, not agentic — the *action* never varies, only cosmetic text does. A useful negative example, not just a discarded idea.
- **Autonomous severe-threat action** (substantially redesigned through real back-and-forth, grounded in a real IoT flooding-attack experience): from "permanently block outright" → "delay then block" (identified as flawed: a flood keeps flooding during the delay) → the final, agreed design: **immediate temporary block** (real-time protection, no delay), **24-hour window** for a human to reverse, **auto-finalizes to permanent** if untouched, **durable audit trail**, triggered only by **multiple independent signals converging** (not one score alone).

**A full 6-task tracker** (`docs/TASK_TRACKER.md`) consolidates everything agreed to, in dependency order — not discussion order, since e.g. the severe-action task genuinely can't start before the rejection-rate detector and the ML classifier both exist. Summary: (1) real interrupt + tool-calling, (2) notification channel, (3) rejection-rate anomaly detector, (4) ML classifier + explainability (ported from the thesis notebook, already available), (5) risk-tier fusion + retry-routing rework, (6) severe-threat autonomous action.

---

## Part 22 — Task 1: the real interrupt/pause mechanism + tool-calling refactor

**Tool-calling refactor**: `retry_decision_node` moved from one tool with an `action`-enum field to 3 distinct tools (`retry_query`, `escalate_to_human`, `abandon_request`), using `tool_choice={"type": "any"}` so the model's decision genuinely *is* which tool it selects — the same structural pattern real agentic systems use, not a data value inside a shared schema. Verified in a real run: `tool_called` correctly showed the selected tool name, mapped cleanly back to the existing `action` strings `graph.py`'s routing already expected — zero changes needed there.

**The real interrupt mechanism** — proven in stages, same discipline as the reducer proof earlier in this project. First, an isolated toy graph with `MemorySaver`, confirming `interrupt()`/`Command(resume=...)` genuinely pauses and resumes. This surfaced an important, previously-unknown mechanic: **checkpointing is per-node, not per-graph** — a completed node's result is never re-executed on resume; only the specific interrupted node restarts from the top of its own function body (Python can't literally resume mid-call). Confirmed with real evidence: `node_a`'s print statement did not appear a second time on resume, only `node_b`'s (the interrupted one) did.

**Persistent, Redis-backed checkpointing** — swapped `MemorySaver` for `RedisSaver`, chosen specifically to reuse existing infrastructure rather than introduce SQLite/Postgres for one purpose. Required switching `docker-compose.yml`'s Redis image from `redis:7-alpine` to `redis/redis-stack-server` (plain Redis lacks the RediSearch/RedisJSON modules `RedisSaver`'s index needs — confirmed directly via a real `FT.INFO` error). One real API surprise found and fixed: `RedisSaver.from_conn_string()` is implemented as a `@contextmanager` generator, not a normal constructor — confirmed by a real `AttributeError` — requiring a manual `.__enter__()` without ever calling `.__exit__()` for `graph.py`'s long-lived, importable module use. Proven not just within one process but across a **genuine process boundary** — two completely separate script invocations, the second finding and resuming a paused execution using only a `thread_id`, with zero shared memory.

**Architectural separation, insisted on directly and correctly**: "a human decides" must never be simulated inside `graph.py`'s own test block — that blurs a line that shouldn't be blurred (`graph.py` defines structure; resolution is a genuinely separate, asynchronous concern). `resolve_escalation.py` built as the real, decoupled entry point instead — the same function a future email-approval webhook or admin-portal action would call.

**`escalation_tracker.py`** — a deliberately simple, human-readable Redis-hash tracking layer, built specifically because raw LangGraph checkpoint keys (confirmed by hand against real `redis-cli` output) require base64-decoding blobs and internal channel/task vocabulary just to answer "who is this pending for, and why."

**Two real, unrelated bugs found via genuinely adversarial-shaped testing, not toy cases:**
1. **Missing behavioral-recording wiring** — `record_query_event`/`record_query_for_provenance` were defined and documented ("call this after approval") but had no real call site anywhere in the graph; the only actual callers were the seeding script and a test script. Found while investigating why repeated escalation tests on the same user stopped triggering — first mis-diagnosed as "provenance_novelty's frequency gate is structurally hard to trigger for narrow-tag roles" (a real, separate finding, kept as a lesson), but the deeper root cause traced to this missing wiring: nothing from live execution had ever fed back into behavioral history at all. Fixed by wiring the recording calls into `execute_node.py`, gated strictly on real execution success — a deliberate security boundary, since a rejected or blocked query must never train the system to think it's normal.
2. **CTE-name-as-hallucinated-table bug** — a `WITH`-clause's own locally-defined name was being extracted as a "table" by `query_parser.py` and checked against the real schema, wrongly BLOCKING a query that had correctly followed our *own* retry guidance ("use a CTE..."). Confirmed via real evidence: the exact blocked query, reproduced as a hard-coded regression test. Fixed by excluding `WITH`-clause-defined names from the extracted tables list.

**Also fixed in the same pass**: the SQL Generation Agent made aware of `restricted_columns_by_tag` (previously only knew `allowed_operations`), closing a real gap where a genuinely vague, comprehensive-answer question could get hard-BLOCKED for including a role-restricted column the generator had no way to know to avoid; and a duplicate-reasons bug in `context_policy_engine.py` (the same restricted-column violation reported once per table sharing a tag, now checked once against the deduplicated set of tags across all tables).

**Verified extensively across multiple real runs** — including deliberately switching the escalation-test user when `loan_officer_demo_1` (heavily exercised across this whole project) stopped reliably escalating via the stateful provenance/session mechanism, settling on the stateless `schema_integrity` + thrashing-judgment mechanism as the reliable trigger instead.

---

## Part 23 — Task 2: email notification channel

**Design decision, made deliberately for a real security reason, not just caution**: chose a pure-notification email (full details, no clickable links) over clickable approve/reject links, after recognizing that a magic link only proves "someone with mailbox access clicked" — not a real authenticated identity. That would have directly undermined the durable-audit-trail requirement already established for the future severe-action task, and broken the project's standing decision (held since `create_initial_state()` was first written) to never build authentication ourselves — `role`/`user_id` have always been pre-authenticated inputs from an outer application. The real action (approve/reject) happens through that same outer application's login-gated "Pending Escalations" page, calling the exact `resolve_escalation()` function already built and proven.

**`notifier.py`** — SMTP via a real Gmail account and app password, deliberately best-effort and non-blocking: wrapped so a failed email can never break the actual security mechanism (the pause and the tracking record are already complete and correct without it).

**`bank_employees` schema extended**: `email` (derived from the employee's own generated name — `firstname.lastname@...` — rather than Faker's default, which produces addresses unrelated to the person's name in the same row; collision-safe with numeric suffixing) and `account_status` (`ENUM('active','disabled')`, deliberately minimal — the temporary-vs-permanent distinction and 24-hour timer for the future severe-action task belong in a separate audit mechanism, not this column, so that task won't need a second schema migration). Required a careful 3-step migration: adding `email` as `NOT NULL UNIQUE` directly against an already-populated table would have failed immediately (every existing row would get the same default value, instantly violating the constraint being added in that same statement) — sequenced instead as add-nullable → regenerate real data → tighten the constraint.

---

## Part 24 — Task 3: rejection-pattern detector

**A real, correct architectural redirection from the user, adopted over the original proposal**: initially designed as a 6th parallel detector inside `context_policy_engine.py` — but this would have let an otherwise-clean query get flagged purely because of *unrelated past* rejections, conflating "is this query dangerous" with "has this user been rejected a lot recently." Redesigned to only ever evaluate *in response to* an actual rejection, called from all 5 real terminal rejection points (`rejected_node`, `abandoned_node`, `cost_rejected_node`, `resolve_escalation.py`'s reject branch) — never as a blanket pre-filter on unrelated future queries.

**Deliberately kept fully deterministic**, consistent with every other detector in this system — `rejection_rate_score` (active-hours-baseline rate spike, reusing `session_anomaly.py`'s exact approach to avoid the same idle-time-dilution mistake already found and fixed once) and `diversity_score` (fraction of distinct, normalized rejection categories in the recent window). The "confused user vs. malicious attacker" **judgment** is explicitly *not* this module's job — clarified through direct back-and-forth that a score crossing a threshold should only ever earn a future decision node a *look* at the real rejection sequence, never itself trigger a block. Same "deterministic gate decides whether to ask, an agent decides what to do" pattern already proven in `retry_routing.py`'s fast-path design — deferred to a future `severe_action_decision_node`, structurally a sibling to `retry_decision_node`, not built yet.

**`session_store.py` extended additively** — a new `session:rejections:{user_id}` sorted set, deliberately kept separate from `session:events` (mixing all-queries with rejections-only would muddy both rate and diversity analysis). A real documentation-preservation mistake was caught and corrected here: an earlier reconstruction of this file trimmed several original docstrings (the `ZRANGEBYSCORE` truncation-bug story, the cold-start note, the reproducibility rationale) while adding the new functions. Caught directly, rebuilt purely additively from the real uploaded file, and verified via a literal `diff` against the original to prove every existing line was preserved untouched before handing it back.

**Verified at three levels**: pure-logic synthetic tests (a genuinely confusion-shaped low-diversity pattern vs. a probing-shaped high-diversity one, plus guards against a false spike on a user's first-ever rejection and against stale rejections outside the time window counting as "recent"), a real Redis round-trip in isolation, then confirmed end-to-end through a real `graph.py` run — with the evolving `diversity_score` (unchanged on a repeated category, correctly increasing the moment a genuinely new category appeared) providing direct, concrete evidence the mechanism works exactly as designed, not just that it runs without error.
