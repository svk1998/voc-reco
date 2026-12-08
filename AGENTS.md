# AGENTS.md: working on voc-reco

Read this before changing anything. It explains how the service is built, the rules every
change must keep, and how to verify your work.

## What this service does

For each new VoC (customer feedback: product, market, text, optional device context) it returns:

- the 3 most likely **cause codes**,
- up to 3 **resolution codes** with steps, ranked by a **playbook** of what fixed each cause before,
- supporting past cases, a confidence level, a new-issue flag,
- a **customer reply** draft (`customer_reply`), the only part a customer may ever see.

It runs beside an existing VoC system (frontend + backend) that calls `POST /recommend` and
`POST /feedback`. It also evaluates itself against the existing RAG recommendation endpoint.

Stack: Qwen (vLLM or Ollama) for language work, an embedding model on Ollama, a cross-encoder
reranker on vLLM, Qdrant for search, MySQL for source data and results. Python >= 3.10.

## Layout

```text
voc_reco/
  cli.py              every command: python -m voc_reco <command>  (-h lists them)
  config.py           loads and validates config.yaml; ${ENV_VAR} expansion; CFG["section"]["key"]
  contracts.py        pydantic result contract (RecommendationResult, as_result) + require_columns
  workspace.py        file names inside work_dir (parquet / xlsx intermediates)
  net.py              HTTP POST with retries (LLM, embeddings, reranker)
  llm.py              Qwen client: vLLM /v1/chat/completions or Ollama /api/chat; JSON schemas
  embed.py            embeddings: Ollama /api/embed or OpenAI-compatible /v1/embeddings
  rerank.py           vLLM /v1/rerank
  sparse.py           BM25 sparse vectors computed locally (Qdrant applies IDF)
  store.py            Qdrant collection: dense + sparse vectors, payload, hybrid query (RRF)
  db.py               MySQL via SQLAlchemy; read source, write reco_* tables only
  text.py             clean_text (NFKC, HTML, PII masking, greetings), product/market aliases
  prompts.py          every prompt; domain wording comes from config `domain`
  taxonomy.py         load/format taxonomies, catch-all codes, versions
  summary.py          normalized English summary per VoC (same prompt offline and online)
  reply.py            customer reply from approved customer_steps + safety checks
  customer_steps.py   optional product-specific customer steps
  trained.py          optional trained cause classifier (logistic regression)
  evaluate.py         code-matching metrics, baselines, weight grid, review-replies sheet
  judge.py            Qwen judge: reply vs the resolution text support actually sent
  compare.py          Old RAG vs Old RAG + Playbook vs Revised RAG + Playbook report
  doctor.py           connectivity and format checks for every dependency
  service.py          FastAPI: /recommend /feedback /reload /health
  offline/            extract, cluster, name, apply_taxonomy, label, check, split, master,
                      summarize, playbook, index, publish, train_classifier
  online/             retriever (Qdrant + rerank), classifier, recommender
sql/schema.sql        reco_* tables (the only tables this service writes)
config.example.yaml   template; real config.yaml is git-ignored
tests/                pytest suite; fakes for every server; Qdrant in memory
```

## Data flow

```text
source query (MySQL, read-only) -> extract -> work/voc_clean.parquet
  -> cluster + name -> <field>_taxonomy_draft.xlsx -> apply-taxonomy -> <field>_taxonomy.xlsx (versioned)
  -> label (cache per distinct text) -> check-taxonomy -> apply-taxonomy ...
  -> summarize (cache per VoC) -> voc_master.parquet (clean + codes + summary + split)
  -> playbook -> index (Qdrant) -> [train-classifier] -> evaluate / judge / compare
  -> publish (MySQL reco_taxonomy, reco_playbook, reco_voc, reco_customer_steps) -> serve
```

`offline/master.py:build_master()` rebuilds voc_master from voc_clean + caches; every step calls it.
Split (train/valid/test) is assigned per `dup_group`, from created_at (or year), deterministically.

## Rules every change must keep

1. **Never write to existing systems.** Read the source VoC table(s) only. Write only `reco_*`
   tables and the Qdrant collection named in `qdrant.collection`. Never touch existing Qdrant
   collections or the existing RAG's data.
2. **PII masking first.** All text goes through `text.clean_text()` before any LLM call,
   embedding, Qdrant payload or log. Masking must keep app/firmware versions, model numbers and
   error codes (tests cover this). Add patterns to `text.PII`; don't bypass it.
3. **Structured LLM output only.** Use `llm.chat_json(prompt, schema=...)`. Any field holding a
   taxonomy code must be an `enum` of allowed codes. Validate codes in code after parsing too.
4. **Customer reply safety.** Replies are built only from approved `customer_steps`
   (taxonomy or `customer_steps.xlsx`). `reply.check_reply()` must run on every reply.
   `needs_review` is true unless `reply.auto_send` is on AND every condition in `reply.py` holds.
   Internal codes, case ids, evidence and causes never go into `customer_reply.text`.
5. **No evaluation leakage.** Evaluation builds the playbook from `split == "train"` rows,
   searches Qdrant with `Retriever(splits=("train",))`, uses only `cause_clf_train.joblib`, and
   keeps old-search hits only if they are training rows.
6. **Same representation at index and query time.** Stored and incoming VoCs both go through
   `clean_text()` and the same `prompts.SUMMARY`. Change both together or neither.
7. **Taxonomy changes go through `apply-taxonomy`.** It bumps the version and remaps cached
   labels. Don't edit codes in caches or MySQL by hand.
8. **No brand or company names in tracked files.** Product and company wording belongs in
   `config.yaml` (`domain`, `reply.signoff`), which is git-ignored. No secrets, hosts or real
   data in the repo; use `${ENV_VAR}` in config.
9. **Tests run without servers.** New behaviour gets a test with fakes (see `tests/conftest.py`,
   `tests/test_clients.py`). `pytest -q` must pass before every commit.
10. **Optional features stay optional.** The trained classifier, product-specific steps,
    reranker and compare endpoints must keep working when disabled or not configured.
11. **Typed boundaries.** `Recommender.recommend` returns a `contracts.RecommendationResult`;
    code that reads results calls `as_result()`; steps reading the master table call
    `require_columns()`. Change a field in `contracts.py` first, then its producers and readers.
    Evaluation code builds its recommender with `Recommender.for_evaluation()`, never by hand.
12. **Config is validated at load.** A new setting that code depends on gets a check in
    `config.validate()` and a value in `config.example.yaml`.

## Commands

```bash
pip install -r requirements.txt
cp config.example.yaml config.yaml        # then edit (Windows: copy)
python -m voc_reco doctor                 # checks LLM, embeddings, reranker, Qdrant, MySQL, compare endpoints
pytest -q                                 # full suite, no servers needed
python -m voc_reco -h                     # all commands
```

Main commands: `extract`, `cluster <field>`, `name <field>`, `apply-taxonomy <field>`,
`label <field>`, `check-taxonomy <field>`, `summarize`, `playbook`, `index`,
`train-classifier [--all]`, `customer-steps-template`, `evaluate`, `judge`, `judge-agreement`,
`review-replies`, `compare`, `publish`, `weekly`, `serve`. `<field>` is `cause` or `resolution`.

## Where to change things

| Need | Change |
|---|---|
| Different source table, joins or filters | `source.query` in config.yaml (one SELECT returning one row per VoC) |
| Different column names | `source.columns`, `source.context_columns` |
| Product / market spelling variants | `source.product_alias`, `source.market_alias` (lowercase keys and values) |
| New PII format (order no., serial, account id) | `text.PII` + a test in `tests/test_text_and_parsing.py` |
| Greeting / sign-off templates in VoC or resolution text | `text.GREETING`, `text.SIGNOFF` + tests |
| Prompt wording | `prompts.py` only; keep JSON shapes in sync with `llm.py` schemas |
| LLM server specifics | `llm.chat()`; config `llm.*` (`json_mode`, `disable_thinking`, `context_length`) |
| Existing RAG / search endpoint formats | `compare.old_rag`, `compare.old_search` in config (body template + JSON paths) |
| API contract with the backend | `contracts.py` (result fields) and `service.py` (request models); keep `customer_reply` separate from internal fields |
| Request limits | `service.max_concurrent`, `service.request_timeout_s`; `MAX_TEXT_CHARS` in `service.py` |
| A new required setting | `config.validate()` + `config.example.yaml` + a case in `tests/test_contracts_config.py` |
| New reco table or column | `sql/schema.sql` + `offline/publish.py` (+ the team's migration tool, if any) |

## Conventions

- Match the surrounding code: small functions, module docstring saying what the module does,
  `logging` (not print, except `doctor`), config through `CFG`, files through `workspace`.
- Pure logic stays testable without servers: pass `llm_fn`, `embed_fn`, retrievers as arguments.
- Avoid pandas APIs that differ between 1.5 and 2.x. The suite has been run on pandas 1.5 only;
  run it on the version you install (`requirements.txt` asks for >= 2.0).
- Network calls go through `net.request_json` (per-thread session, retries on network errors,
  429 and 5xx only). Writes of cache or model files go through `workspace.write` /
  `workspace.atomic_target` (temporary file + rename).
- Catch the specific exceptions you expect. A broad `except Exception` is only acceptable at a
  boundary that must keep going (API handler, per-row evaluation loop, doctor), and it must log
  the exception type.
- Commit messages: what changed and why, one topic per commit.
