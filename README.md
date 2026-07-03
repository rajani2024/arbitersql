# ArbiterSQL

**An autonomous, self-correcting guardrail agent for LLM-generated SQL.**

ArbiterSQL lets a user ask a database a question in plain English. A SQL-generation
agent drafts the query; a guardrail agent (context policy + trained ML classifier)
renders a verdict — ALLOW, FLAG, or BLOCK — before anything touches the database.
Denied queries are sent back to the generation agent with the reason, which
autonomously retries with a corrected query. Every decision is explainable.

Built on and extending the author's MSc thesis, *SecureDBAgent: Shielding
Databases from Agentic AI* (Liverpool John Moores University, 2025).

## Status

🚧 Week 1, Day 1 — project scaffolding + business database schema.
See `docs/ARCHITECTURE.md` (coming soon) for the full design.

## Architecture (target, being built incrementally)

```
User (NL question)
   -> SQL Generation Agent
   -> Guardrail Agent (Context Policy + Statistical/CNN/MLP classifier) -> verdict
        - ALLOW -> Execution Agent -> MySQL -> Response Agent -> NL answer
        - FLAG/BLOCK -> reason routed back to SQL Generation Agent -> retry
```

## Tech stack

- **Orchestration:** LangGraph
- **LLM:** Claude (Anthropic API)
- **Database:** MySQL 8 (Dockerized), Lending Club loan dataset + synthetic scale-up
- **Guardrail ML:** ported from SecureDBAgent thesis (statistical features + CNN
  token encoder + MLP classifier), retrained on an expanded dataset
- **Explainability:** SHAP + token saliency
- **Observability:** Langfuse
- **Deployment:** Docker Compose

## Day 1 setup — getting MySQL running

1. Copy the environment file and fill in real values:
   ```bash
   cp .env.example .env
   ```
2. Start MySQL:
   ```bash
   docker compose up -d
   ```
3. Confirm it's healthy:
   ```bash
   docker compose ps
   ```
   You should see `arbitersql-mysql` with status `healthy` (may take ~20-30s on
   first boot while `sql/01_schema.sql` auto-runs).
4. Connect and verify the schema loaded:
   ```bash
   docker exec -it arbitersql-mysql mysql -u root -p arbitersql
   ```
   ```sql
   SHOW TABLES;
   DESCRIBE loans;
   ```
   Expected tables: `customers`, `credit_profile`, `loans`, `loan_payments`,
   `bank_employees`.

If any of this doesn't work as expected on your machine, that's exactly the
kind of thing to flag before we move to data loading — better to catch it now.

## Data

Download the Kaggle "Lending Club Loan Data" dataset and place the CSV in
`data/raw/`. Loading + normalization script is Day 2's task.

## License

MIT (portfolio project)
