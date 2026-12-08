# voc-reco

A self-hosted service that recommends **causes**, **resolutions** and a **customer reply** for new
Voice-of-Customer (VoC) feedback. It learns from historical VoC that already has a recorded cause
and resolution, and runs next to an existing VoC system, which calls it over HTTP.

For each new VoC it returns:

- the 3 most likely cause codes,
- up to 3 resolution codes with steps, ranked by a playbook of what fixed each cause before,
- supporting past cases, a confidence level and a new-issue flag,
- a customer reply draft built only from approved wording, with safety checks.

## Components

| Part | Used for |
|---|---|
| LLM on vLLM or Ollama (prompts and settings tuned for Qwen models) | summaries, taxonomy naming, labeling, cause classification, final answer, customer reply, evaluation judge |
| Embedding model (Ollama or any OpenAI-compatible server) | dense vectors |
| Cross-encoder reranker on vLLM (`/v1/rerank`) | reranking retrieved VoCs (optional) |
| Qdrant >= 1.10 | its own collection (dense + BM25 sparse vectors); other collections are never touched |
| MySQL | reads the source VoC table(s); writes only `reco_*` tables |

The existing system calls `POST /recommend` and `POST /feedback`; nothing else in it has to change.

## How it works

1. **Taxonomy.** Free-text causes and resolutions from history are clustered and named by the LLM
   into versioned code lists (`CAUSE_...`, `RES_...`), then checked automatically.
2. **Labels.** Every historical VoC gets a cause code and one or two resolution codes.
3. **Playbook.** For each cause (by product and market), which resolutions were used and how often.
4. **Retrieval.** Normalized summaries of labeled VoCs are indexed in Qdrant for hybrid search.
5. **Classification.** The LLM reads the taxonomy and similar past VoCs; their codes also vote
   (an optional trained classifier can add a third signal).
6. **Answer.** Resolutions come from the playbook, never from free generation; the customer reply
   uses only approved steps and is a draft for review by default.

`docs/implementation_plan.md` explains the approach phase by phase, with diagrams, evaluation
design, rollout and common pitfalls.

## Requirements

- Python 3.10 or newer
- Reachable LLM, embedding and (optional) reranker servers
- Qdrant 1.10 or newer
- MySQL with read access to the VoC data and a schema for the `reco_*` tables

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip  # editable installs need a recent pip
pip install -e ".[dev]"              # the package, its dependencies and test tools; ".[dev,umap]" adds UMAP
cp config.example.yaml config.yaml   # Windows: copy config.example.yaml config.yaml
export MYSQL_PASSWORD=...            # Windows: set MYSQL_PASSWORD=...
mysql -u USER -p DB_NAME < sql/schema.sql
```

Edit `config.yaml` (it is git-ignored; `${NAME}` values are read from environment variables):

1. `source.query`, `source.columns`, `source.context_columns`: your VoC table(s) and column names
   (id, created date, product, market, VoC text, cause, resolution; optional device type,
   app version, OS, model).
2. `llm`, `embedding`, `reranker`, `qdrant`: hosts and exact model names.
3. `domain`: what your VoC covers; it goes into every prompt.
4. `reply`: sign-off, allowed links and forbidden words for customer replies.

Check that everything is reachable:

```bash
python -m voc_reco doctor
```

`doctor` reports whether the LLM host is vLLM or Ollama and lists its model names.
With Ollama, the client sends `num_ctx` (`llm.context_length`) on every call, because Ollama's
default context is small and long prompts would be cut silently. With vLLM, start the server with
`--max-model-len` of at least 16k.

## First build

```bash
python -m voc_reco extract                  # clean, mask PII, group near-duplicates; work/data_profile.xlsx
python -m voc_reco cluster cause            # cluster distinct cause texts
python -m voc_reco name cause               # LLM names clusters -> work/cause_taxonomy_draft.xlsx
python -m voc_reco apply-taxonomy cause     # draft -> work/cause_taxonomy.xlsx (v1.0)
python -m voc_reco cluster resolution
python -m voc_reco name resolution
python -m voc_reco apply-taxonomy resolution
python -m voc_reco label cause              # label every distinct cause text
python -m voc_reco label resolution
python -m voc_reco check-taxonomy cause     # automated checks; writes a new draft with suggested merges
python -m voc_reco apply-taxonomy cause     # accept suggestions -> v1.1 (cached labels remapped)
python -m voc_reco check-taxonomy resolution
python -m voc_reco apply-taxonomy resolution
python -m voc_reco summarize                # normalized summary per VoC (cached, resumable)
python -m voc_reco playbook
python -m voc_reco index                    # load the Qdrant collection
python -m voc_reco evaluate --split valid   # tune weights and thresholds (work/eval/.../analysis.xlsx)
python -m voc_reco evaluate --split test
python -m voc_reco publish                  # taxonomy, playbook, labels -> MySQL
python -m voc_reco serve                    # REST API (port 8090 by default)
```

Every draft Excel can be edited before `apply-taxonomy`: set `action` to keep / merge / rename /
drop and fill `merge_into` or `new_code`. For resolution codes, fill `standard_steps` (internal
steps separated by `>`) and `customer_steps` (approved wording for customers). A reply that uses a
resolution without `customer_steps` always needs review.

Repeat `check-taxonomy` and `apply-taxonomy` until the check summary shows label agreement of at
least 0.85 and no suggested merges you disagree with.

## Taxonomy quality without domain experts

`check-taxonomy` replaces expert review with checks on the data itself:

- causes whose rows were fixed the same way (Jensen-Shannon distance of their resolution mix
  < 0.15, confirmed by the LLM) are suggested for merging;
- causes whose most common fix covers < 30% of rows are flagged BROAD;
- codes with < 10 rows are suggested for merging into the closest definition;
- a sample is labeled twice with the taxonomy shuffled; codes with < 80% agreement are flagged
  AMBIGUOUS;
- an LLM critic pass lists overlapping and vague definitions.

The main success metric, resolution hit@k, uses the recorded historical resolution as ground truth.

## Multiple products and devices

The `product` column carries which product or device a VoC is about, and the pipeline uses it:

- `name` puts the device in a cause code when the cause is device-specific
  (`CAUSE_..._WASHER_...`) and keeps it general otherwise;
- retrieval and the playbook prefer VoCs of the same product, then fall back to all products;
- when the cause list is too long for one prompt, the LLM sees the causes already seen for that
  product first (plus the neighbours' causes and the catch-alls);
- customer steps can differ per product:

```bash
python -m voc_reco customer-steps-template --min-rows 20   # work/customer_steps.xlsx
```

Fill `customer_steps` per row (empty product = any product). Replies use the product-specific
steps first, then the any-product row, then `customer_steps` in the resolution taxonomy.
`publish` copies the sheet to MySQL `reco_customer_steps`. Re-running the command never overwrites
your sheet; it writes `customer_steps_template.xlsx` instead.

## Evaluation

All evaluation runs on held-out VoCs (the newest ones by default). The playbook is rebuilt from
training rows and search is restricted to training rows, so nothing leaks from the rows being
scored.

**Code matching** (`evaluate`): retrieval recall@15, cause top-1/top-3 and macro-F1, resolution
hit@1/2/3, new-issue rate, a weight grid and a confidence calibration table. Baselines: the top
resolutions for the product and market alone, and the neighbour vote alone.

**LLM judge** (`judge`): compares the system's customer reply with the resolution text support
actually sent, action by action and across languages. It reports same fix, same or partial,
same or valid alternative, unsafe content and a 1-5 score, split by confidence. Because the judge
and the generator can be the same model, a person checks a random sample:

```bash
python -m voc_reco judge --split test -n 200    # work/eval/judge_test_*/judge.xlsx, metrics.json
# fill human_verdict for the spot_check rows, then
python -m voc_reco judge-agreement work/eval/judge_test_<time>/judge.xlsx
```

Use the judge's rates only when agreement with the human sample is at least 0.8.

**Comparison with an existing recommendation system** (`compare`): runs three variants on the same
VoCs and writes `report.md`:

| Variant | Retrieval | Decision |
|---|---|---|
| A. Old RAG | the existing recommendation endpoint, called per VoC | its answer as-is |
| B. Old RAG + Playbook | the existing VoC search endpoint | classifier, playbook and customer reply |
| C. Revised RAG + Playbook | Qdrant hybrid search + reranker | same as B |

Configure `compare.old_rag` and `compare.old_search` (URL, headers, request body template with
`{voc_text}` `{product}` `{market}` `{top_k}` ..., JSON paths to the answer and the hits), check
them with `doctor`, then run `python -m voc_reco compare --split test -n 300`. The report gives
every rate with a 95% bootstrap interval and paired McNemar tests (B vs A, C vs B, C vs A).
Existing-search hits are kept only if they are labeled training VoCs; existing-RAG answers almost
identical to the reference are flagged as possible self-retrieval and reported separately.
Leave a URL empty to skip that variant.

**Reply review** (`review-replies`): writes draft replies for held-out VoCs next to the recorded
resolution, with a send / edit / reject column for reviewers.

## Optional: trained cause classifier

A logistic regression on summary embeddings plus one-hot product, market, device type and OS. It
adds a third signal next to the LLM and the neighbour vote and is off by default
(`trained_classifier.enabled: false`).

```bash
python -m voc_reco train-classifier          # train split -> work/models/cause_clf_train.joblib (used by evaluate)
python -m voc_reco evaluate --split valid    # adds B4 (classifier alone) and a 3-way weight grid
python -m voc_reco train-classifier --all    # all rows -> cause_clf_all.joblib (used by the service)
```

Keep it only if the weight grid shows a gain with `w_clf` > 0. `classify.use_llm: false` takes
causes from the classifier and the vote only, saving one LLM call per VoC. Retrain after every
`apply-taxonomy`.

## API

```http
POST /recommend
{"voc_id": "123", "product": "Home App", "market": "KR",
 "voc_text": "My Zigbee motion sensor shows offline since the hub update",
 "context": {"device_type": "Smart Hub", "app_version": "1.8.24.21", "os": "Android"},
 "mode": "shadow"}
```

Response:

- `customer_reply`: **the only part meant for the customer**: `text`, `language`,
  `used_resolutions`, `needs_review`, `review_reasons`. Send `text` only when `needs_review` is
  false, or after a person approved or edited it.
- Internal fields (never sent to customers): `voc_summary`, `causes`, `recommendations`
  (resolution code, title, internal steps, why, supporting past cases, share of past cases),
  `evidence`, `retrieved`, `confidence` (high / medium / low), `new_issue`, `escalate`,
  `taxonomy_version`, `latency_ms`.

Every call is logged to `reco_predictions`.

```http
POST /feedback
{"voc_id": "123", "agent_action": "accept", "final_cause_code": "CAUSE_...",
 "final_resolution_code": "RES_...", "outcome": "resolved",
 "reply_action": "edited", "final_reply": "<text actually sent>"}
```

`POST /reload` reloads the taxonomy and playbook; `GET /health` reports their versions.

A request makes several LLM calls and can take a few seconds. Request it when a VoC is created and
store the result, rather than calling it while someone waits.

| Status | Meaning |
|---|---|
| 200 | Result (validated against `contracts.RecommendResponse`) |
| 422 | Invalid request, e.g. empty or over-long `voc_text` (limit 10,000 characters) |
| 502 | An LLM, embedding or reranker call failed |
| 503 | Service still loading, or `service.max_concurrent` requests already running |
| 504 | The request took longer than `service.request_timeout_s` |
| 500 | Unexpected error (details only in the service log) |

Text written to `reco_predictions` and `reco_feedback` is PII-masked first.

### Customer reply safety

The reply is written only from approved `customer_steps`, then checked in code: no internal codes,
case ids or masked values (`<EMAIL>` ...), no links outside `reply.allowed_urls`, none of
`reply.forbidden_words` (refund, compensation ...), and a length limit. `needs_review` is true when
`reply.auto_send` is false (the default), confidence is not high, the issue looks new, a used
resolution has no approved steps, or a check failed. New or uncertain issues get no fix: the reply
acknowledges the issue, says it was passed on, and asks for missing details.

Turn on `auto_send` only after reviewers have sent most drafts unchanged for weeks
(`reply_action = sent_as_is` in `reco_feedback`).

## Refresh

```bash
python -m voc_reco weekly    # extract -> label -> summarize -> playbook -> [train-classifier --all] -> index -> publish
curl -X POST http://localhost:8090/reload
```

Labels and summaries are cached, so only new VoCs go to the LLM. Schedule it with cron or your job
scheduler.

## Adapting to your environment

`AGENTS.md` describes the code, the rules every change must keep and where to change what; coding
agents such as Codex read it automatically. `docs/codex_alignment_prompt.md` is a ready prompt for
aligning this service with an existing VoC system: place the existing frontend, backend and this
repository in one workspace, start the agent there and paste the prompt. It inspects the real
schema, text formats, vector database, model servers and existing endpoints, stops with a findings
report, then adapts the service after your go-ahead.

## Tests

```bash
pytest -q                     # or: pytest --cov=voc_reco
ruff check voc_reco tests     # lint; rules in pyproject.toml
```

The tests fake the LLM, embeddings, reranker and existing endpoints, run Qdrant in memory and use
SQLite in place of MySQL, so they need no servers. They mirror the package (`tests/core`,
`tests/online`, ...) and cover the pipeline steps, the service API (errors, time limit,
concurrency cap, masking), the database code, the CLI, `doctor`, the config checks, every prompt
template, and the layering rules (`tests/test_layers.py`).

All commands work as `voc-reco <command>` once the package is installed, or as
`python -m voc_reco <command>`.

## Layout

```text
voc_reco/
  config.py            config.yaml loader and validation (used by every layer)
  app/                 cli (voc-reco command), service (FastAPI), doctor (dependency checks)
  clients/             net (HTTP + retries), llm (vLLM / Ollama), embed, rerank,
                       store (Qdrant), db (MySQL), sparse (BM25 vectors)
  core/                contracts (result contract), taxonomy, text (cleaning, PII masking),
                       prompts, summary, playbook, reply (customer reply + checks),
                       customer_steps, workspace (atomic file writes)
  offline/             extract, cluster, name, apply_taxonomy, label, check, split, master,
                       summarize, playbook, index, publish, train_classifier
  online/              retriever, classifier, recommender, trained_model
  evaluation/          evaluate (code matching), judge (LLM judge), compare (old vs new)
pyproject.toml         package, dependencies, voc-reco command, pytest and ruff settings
sql/schema.sql         reco_* tables
docs/                  implementation plan, coding-agent prompt
tests/                 mirrors voc_reco/; tests/test_layers.py enforces the layering
```

Layers import only downwards: `app -> online | offline | evaluation -> core -> clients -> config`.
The live service (`online/`) never imports the batch pipeline (`offline/`).
