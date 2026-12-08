# Codex prompt: align voc-reco with the existing VoC system

How to use it:

1. Put the three code bases side by side in one workspace folder:
   ```text
   workspace/
     Frontend/     existing VoC frontend
     backend/      existing VoC backend (current RAG recommendation + search)
     voc-reco/     this repo
   ```
2. Start Codex in `workspace/` (not inside `voc-reco/`), so it can read all three.
3. Paste everything between the two lines below as your first message.
4. Codex stops after Phase 1 with a findings report. Read it, answer its questions, then reply
   "continue with Phase 2".

---

You are working in a workspace with three code bases: `Frontend/` and `backend/` (the existing
VoC system, including the current RAG-based recommendation and VoC search) and `voc-reco/` (a new
recommendation service written outside this environment, against assumed formats). Your job is
to make `voc-reco` match the real system exactly: the real VoC data, cause and resolution format,
MySQL schema, vector database, embedding/LLM/reranker servers, existing recommendation and search
endpoints, and the way the backend and frontend will call and display it.

Before anything else, read `voc-reco/AGENTS.md` and `voc-reco/README.md` completely. The rules in
AGENTS.md ("Rules every change must keep") apply to everything you do.

## Ground rules

- **Read-only on existing systems.** Do not modify `Frontend/` or `backend/`. Do not write to any
  existing database table, Qdrant collection or service. Queries against real systems must be
  read-only (`SELECT`, `GET`, search calls) and small (`LIMIT 200` at most).
- **Evidence for every finding.** Cite the file and line (`backend/app/voc/models.py:42`), the
  table/column, or the command output it comes from. If something can't be found, write
  "NOT FOUND" and add it to the open questions. Never guess silently.
- **No secrets in files.** Credentials go in environment variables referenced as `${NAME}` in
  `voc-reco/config.yaml` (git-ignored). Never copy real customer text into tracked files, tests or
  docs; use made-up examples with the same shape.
- **No brand or company names** in tracked voc-reco files (put them in `config.yaml` only).
- Work on a new git branch in voc-reco: `align-existing-system`. One topic per commit.

## Phase 1: discovery (read-only), then STOP

Inspect `backend/`, `Frontend/`, and any config, migration, Docker, CI or env-example files in
them. Where allowed, run read-only checks against the real servers. Fill in every item below.

### A. VoC data in MySQL
1. Database(s) and table(s) holding VoC, and how they join (VoC to answer/resolution tables,
   device tables, user tables). Paste the `CREATE TABLE` (or ORM model) for each, with column
   types, lengths, nullability, charset/collation and indexes.
2. The exact column (or join) for each field voc-reco needs: unique VoC id, created date (and
   timezone), product/device, market/country/region, VoC text (title + body?), cause text,
   resolution text, language, channel, status. Also: device type, model, app version, OS and
   version, firmware version, and any existing category or classification columns.
3. Which rows to exclude: test/internal accounts, deleted or soft-deleted rows (flag column),
   drafts, unresolved/open VoCs, duplicates, merged tickets. Write the exact WHERE clause.
4. Row counts per year (2025, 2026) and per product, from a read-only `COUNT(*) ... GROUP BY`.
5. Text format of VoC, cause and resolution: plain text or HTML? Fixed templates (greetings,
   sign-offs, signatures, legal footers)? Languages and their share? Typical lengths? Is the
   resolution text written to the customer (a reply) or an internal note? Show 3 made-up examples
   that copy the real structure (no real customer data).
6. PII and identifier formats present in the text: order/ticket numbers, serial numbers, account
   ids, device ids, phone and email formats per market. Each needs a masking rule or a "keep" rule
   (model numbers, app versions and error codes must be kept).
7. Distinct values of product and market (top 100 by count), to build `product_alias` and
   `market_alias`.
8. Existing cause or resolution categories (lookup tables, enums, dropdowns) that the taxonomy
   should reuse or map to.

### B. Existing recommendation and search (current RAG)
1. Recommendation endpoint: URL/route, method, auth, request schema, response schema, timeouts,
   rate limits, error format. Which field holds the recommendation text? Does it accept filters
   (date, product, market)? Paste one made-up request/response pair with the real shape.
2. VoC search endpoint: the same, plus the hit fields. Does each hit include the VoC id from the
   MySQL table (same format as `source_id`)? What is the score (cosine 0-1, distance, other)?
3. How the current RAG builds its answer (prompt, model, top-k, which text is indexed), so the
   comparison report describes it correctly.

### C. Vector database
1. Qdrant version (server), URL, auth, TLS.
2. Existing collections: names, vector names, dimensions, distance, sparse vectors, payload
   fields and indexes, what text is embedded, which embedding model produced them, point count.
3. Confirm `voc-reco`'s collection name (`qdrant.collection`, default `reco_voc_cases`) does not
   collide with anything. voc-reco needs Qdrant >= 1.10 (Query API with prefetch + RRF fusion).
   If the server is older, report it; don't work around it yet.

### D. Model servers
1. LLM: vLLM or Ollama? URL, exact model name, max context (vLLM `--max-model-len`, Ollama
   `num_ctx`), whether JSON schema / guided decoding is supported (vLLM version), whether Qwen
   thinking is on by default, concurrency limits, GPU layout.
2. Embedding model: server, URL, model name, output dimension, whether it needs query/document
   prefixes, max input length.
3. Reranker: server, URL, model name, endpoint (`/v1/rerank`, `/rerank` or `/score`) and its
   response format.
4. Anything the existing backend already wraps (shared client, gateway, API keys) that voc-reco
   should go through instead of calling servers directly.

### E. Backend integration
1. Backend language, framework and structure; where the current recommendation is triggered
   (on VoC creation? on agent open? batch job?).
2. How the backend calls other services (HTTP client, timeouts, retries, auth between services,
   service discovery), feature flags, config/env conventions, logging and tracing format.
3. Where `POST /recommend` would be called, and whether async (queue/job) is possible; where the
   result would be stored.
4. What the backend and frontend need back: field names and types. Compare with voc-reco's
   response (`customer_reply`, `causes`, `recommendations`, `evidence`, `confidence`,
   `new_issue`, `escalate`) and list every mismatch.
5. Where agent/reviewer actions can be captured for `POST /feedback` (accept/modify/reject,
   final cause and resolution, reply sent as-is/edited/not sent, final reply text, outcome).

### F. Frontend
1. Where recommendations are shown today, which fields, and in what languages.
2. Whether there is (or should be) a review step for the customer reply draft (`needs_review`).
3. Where feedback controls would live.

### G. Deployment and operations
1. How services are deployed (Docker, Kubernetes, VM, systemd), base images, Python version,
   ports, health checks, secrets management, outbound network and proxy rules (can it reach
   Hugging Face? pip mirrors?).
2. Scheduling for the weekly job (cron, Airflow, Jenkins, K8s CronJob).
3. Database migration tool in use (Flyway, Liquibase, Alembic, Django, none), so `reco_*` tables
   are created the same way.
4. Logging, PII and data-retention policies that affect `reco_predictions` (it stores request
   and response JSON) and `reco_feedback`.

### Phase 1 output

Write `voc-reco/docs/integration_findings.md` with:
- one table per section A-G: item | finding | evidence;
- a **mapping table**: voc-reco config key or field -> real system value;
- a **mismatch list**: what in voc-reco must change, with severity (blocker / important / minor);
- **open questions** for me, numbered.

Then STOP and wait for my answers. Do not change any code before I reply.

## Phase 2: align voc-reco (after my go-ahead)

Change only `voc-reco/`. For each change, add or update tests with fakes, keep `pytest -q`
green, and follow AGENTS.md.

1. **config.yaml** (git-ignored, create from config.example.yaml): MySQL URL with `${...}` env
   vars; `source.query` with the real joins and exclusion WHERE clause; `source.columns` and
   `context_columns`; `product_alias` and `market_alias` built from the distinct values; `llm`,
   `embedding`, `reranker`, `qdrant` hosts and exact model names; `domain` description listing
   the real products; `reply` sign-off, allowed URLs, forbidden words for each market's language;
   `split` dates; `compare.old_rag` and `compare.old_search` body templates and JSON paths.
   If anything in config.example.yaml must change for everyone (not just this site), change it
   there too, without real values.
2. **Text cleaning** (`core/text.py`): masking rules for every PII format found in A6; greeting,
   sign-off, signature and footer removal for the real templates (A5), for each language; HTML
   handling if needed. Add tests with made-up strings of the same shape.
3. **Source handling** (`voc_reco/offline/extract.py`): if one VoC spans several rows (multiple answers,
   thread messages), aggregate in SQL or in extract so there is one row per VoC; decide which
   answer is the "resolution" (first agent answer? final answer?) and document it.
4. **Endpoints**: adapt `clients/llm.py`, `clients/embed.py`, `clients/rerank.py` only where the real servers differ
   (paths, auth headers, response shapes, json_mode support). If the backend has a gateway that
   must be used, route through it.
5. **Qdrant**: confirm collection settings in `clients/store.py` (dimension from the real embedding
   model, distance, payload indexes) and that it never touches existing collections.
6. **MySQL**: align `sql/schema.sql` with the team's conventions (naming, charset, migration tool
   format); add a migration file in their tool's format if they use one.
7. **API contract** (`app/service.py`): if the backend needs different field names or extra fields
   (ticket id, tenant, language), add them without breaking the rule that `customer_reply`
   holds the only customer-facing text. Keep `/feedback` fields covering A-F needs.
8. **Compare report**: make sure `compare` calls the real old RAG and search endpoints correctly,
   matches search hits to MySQL ids, and that the leak protection still works with the real
   index (if the old endpoints accept a date filter, use `{created_at}` in the template).
9. Update `README.md` and `AGENTS.md` where behaviour or setup changed.

## Phase 3: verify (read-only against real systems)

Run and report the output of each:
1. `pytest -q` (all tests pass).
2. `python -m voc_reco doctor`: every check OK, including both compare endpoints.
3. A dry run on a small sample: temporarily set `source.query` to include `LIMIT 200`, run
   `extract`, open `work/data_profile.xlsx`, and confirm columns, languages, masking (show 5
   cleaned made-up-equivalent examples, not real text) and duplicates look right. Restore the
   query afterwards.
4. `python -m voc_reco compare --split test -n 20 --no-judge` only if the full pipeline
   (taxonomy, labels, summaries, index) already exists; otherwise just call each old endpoint once
   through `doctor`.

## Phase 4: integration proposal for backend and frontend (do not apply)

Write `voc-reco/docs/backend_integration.md`: where and how the backend should call
`/recommend` (async, timeout, retries, feature flag off/shadow/on, where to store the result),
how to send `/feedback`, the exact request/response mapping to backend models, and the frontend
changes for showing the reply draft, review and feedback. Include code snippets in the backend's
and frontend's own language and style. Do not modify `backend/` or `Frontend/`.

## Final summary

End with: what changed in voc-reco (by commit), what was verified and how, what is still open,
and anything that needs a decision from me.

---
