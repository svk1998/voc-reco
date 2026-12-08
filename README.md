# voc-reco: VoC cause, resolution and customer reply recommendation service

A separate service that recommends causes and resolutions for new VoCs, using 2025-2026
VoC history. It runs on in-house infrastructure only:

| Part | Used for |
|---|---|
| Qwen3.6 35B on vLLM or Ollama | summaries, taxonomy naming, labeling, cause classification, final answer |
| Embedding model on Ollama | dense vectors |
| Reranker on vLLM (`/v1/rerank`) | reranking retrieved VoCs |
| Qdrant | new collection `reco_voc_cases` (dense + BM25 sparse); existing collections untouched |
| MySQL | reads the existing VoC table; writes only `reco_*` tables |

The existing VoC system calls `POST /recommend` and `POST /feedback`. Nothing else in it changes.

## Implementation plan

`docs/implementation_plan.md` explains the whole approach phase by phase: architecture, data,
taxonomy without experts, labeling checks, playbook, retrieval, classification, customer replies,
evaluation (including the old RAG comparison and the Qwen judge), rollout, timeline and pitfalls.

## Aligning with the existing system (Codex)

`AGENTS.md` describes the code and the rules every change must keep; Codex reads it
automatically. `docs/codex_alignment_prompt.md` is a ready prompt: put `Frontend/`, `backend/`
and `voc-reco/` in one workspace, start Codex there, paste the prompt. Codex inspects the real
VoC schema, cause/resolution format, vector DB, model servers and existing recommendation and
search endpoints, stops with a findings report, then adapts voc-reco after your go-ahead.

## Setup (office PC)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy config.example.yaml config.yaml
set MYSQL_PASSWORD=...
mysql -u USER -p DB_NAME < sql\schema.sql
```

Edit `config.yaml`:

1. `source.query` and `source.columns`: your VoC table and column names
   (product, market/country, VoC text, cause, resolution, created_at). Map optional fields
   (device type, app version, OS, model) under `context_columns`.
2. `llm`, `embedding`, `reranker`, `qdrant`: hosts and exact model names.
3. `domain.description`: what your VoC covers (it goes into every prompt).

Then check everything is reachable:

```bat
python -m voc_reco doctor
```

`doctor` tells you whether the LLM host is vLLM or Ollama and lists its model names.

**Ollama only:** if you use Ollama for Qwen, the service sends `num_ctx` (from `llm.context_length`)
on every call, because Ollama's default context is small and long prompts would be cut silently.
**vLLM only:** make sure the server's `--max-model-len` is at least 16k.

## First build (about 12 weeks, see the plan doc)

```bat
python -m voc_reco extract                      :: clean + PII mask + near-duplicate groups; writes work\data_profile.xlsx
python -m voc_reco cluster cause                :: cluster distinct cause texts
python -m voc_reco name cause                   :: Qwen names clusters -> work\cause_taxonomy_draft.xlsx
python -m voc_reco apply-taxonomy cause         :: draft -> cause_taxonomy.xlsx v1.0
python -m voc_reco cluster resolution
python -m voc_reco name resolution
python -m voc_reco apply-taxonomy resolution
python -m voc_reco label cause                  :: label every distinct cause text
python -m voc_reco label resolution
python -m voc_reco check-taxonomy cause         :: no-expert checks; writes a new draft with suggested merges
python -m voc_reco apply-taxonomy cause         :: accept suggestions -> v1.1 (labels remapped, no relabel)
python -m voc_reco check-taxonomy resolution
python -m voc_reco apply-taxonomy resolution
python -m voc_reco summarize                    :: Qwen summary per VoC (cached, resumable)
python -m voc_reco playbook
python -m voc_reco index                        :: load Qdrant collection
python -m voc_reco evaluate --split valid       :: tune weights/thresholds from work\eval\...\analysis.xlsx
python -m voc_reco evaluate --split test --old-rag-file old_rag_answers.xlsx
python -m voc_reco publish                      :: taxonomy, playbook, labels -> MySQL
python -m voc_reco serve                        :: REST API on port 8090
```

You can edit any draft Excel before `apply-taxonomy`: set `action` to keep / merge / rename / drop,
fill `merge_into` or `new_code`. For resolution codes, fill `standard_steps` (internal steps separated by `>`)
and `customer_steps` (approved wording for customers). Without `customer_steps`, a reply that uses
that resolution always needs review.

Repeat `check-taxonomy` + `apply-taxonomy` until the check summary shows label agreement >= 0.85
and no suggested merges you disagree with.

## VoC about many kinds of devices

VoC submitted through the app can be about the app itself or about any device: hubs and sensors,
appliances, TVs, phones, wearables, third-party devices. The pipeline handles this through the
`product` column:

- `domain.description` in `config.yaml` tells every prompt which devices the VoC covers; edit it.
- `name` puts the device in a cause code when the cause is device-specific (`CAUSE_WASHER_...`),
  and keeps it general when it applies to any device.
- Retrieval and the playbook prefer VoCs of the same product, then fall back to all products.
- When the cause list is too long for one prompt, Qwen is shown the causes already seen for that
  product (plus the neighbours' causes and the catch-alls).
- Customer steps can differ per product: the same "reset the device" fix needs different steps
  for a sensor, a washer or a TV.

```bat
python -m voc_reco customer-steps-template --min-rows 20   :: work\customer_steps.xlsx
```

Fill `customer_steps` per row (empty product = any product). Replies use the product-specific
steps first, then the any-product row, then `customer_steps` in the resolution taxonomy.
`publish` copies the sheet to MySQL `reco_customer_steps` for the service. Re-running the command
never overwrites your sheet; it writes `customer_steps_template.xlsx` instead.

## Comparison report: Old RAG vs Old RAG + Playbook vs Revised RAG + Playbook

`compare` runs three variants on the same held-out VoCs and writes one report:

| Variant | Retrieval | Decision |
|---|---|---|
| A Old RAG | your current recommendation endpoint, called per VoC | its answer as-is |
| B Old RAG + Playbook | your current VoC search endpoint | classifier + playbook + customer reply |
| C Revised RAG + Playbook | Qdrant hybrid search + vLLM reranker | same classifier, playbook and reply |

Fill `compare.old_rag` and `compare.old_search` in `config.yaml` (URL, headers, body template with
`{voc_text}` `{product}` `{market}` `{top_k}` ..., and the JSON paths to the answer / hits), then:

```bat
python -m voc_reco doctor                         :: checks both endpoints and the JSON paths
python -m voc_reco compare --split test -n 300    :: work\eval\compare_test_*\report.md, rows.xlsx, metrics.json
```

The report has resolution hit@1/2/3, cause accuracy and retrieval recall, judge rates (same fix,
same or partial, valid alternative, unsafe, score), latency and errors, each with 95% bootstrap
intervals, and paired McNemar tests for B vs A, C vs B and C vs A. Leak protection: old-search hits
are kept only if they are labeled training VoCs; old-RAG answers almost identical to the reference
(`compare.leak_similarity`) are flagged, and the report shows the old RAG with and without them,
because its own index contains the test VoCs. Leave a URL empty to skip that variant.

## Qwen judge (reply vs what support actually sent)

`evaluate` matches codes. `judge` reads the texts: it compares the system's customer reply with the
resolution text that support sent for the same held-out VoC, so it also credits a different but valid fix.

```bat
python -m voc_reco judge --split test -n 200      :: work\eval\judge_test_*\judge.xlsx + metrics.json
:: fill human_verdict for the 50 spot_check rows, then
python -m voc_reco judge-agreement work\eval\judge_test_<time>\judge.xlsx
```

Per VoC the judge returns `fix_match` (same / partial / different / no_fix_in_reference),
`valid_alternative`, `unsafe` (promises, internal codes, invented facts...), `missing` steps,
`score` 1-5 and a reason. `metrics.json` reports, over references that contain a fix: same_fix,
same_or_partial, same_or_valid_alternative, unsafe_rate, mean_score, split by confidence, plus
`would_auto_send` (replies that would skip review). Qwen judging Qwen can be lenient, so trust these
rates only when `judge-agreement` shows >= 0.8 agreement with the human spot check.

## Optional: trained cause classifier

A logistic regression on summary embeddings + one-hot product, market, device type and OS,
trained on your labeled rows. It is a third signal next to Qwen and the neighbour vote and is
off by default (`trained_classifier.enabled: false`); with it off, nothing changes.

```bat
:: set trained_classifier.enabled: true in config.yaml, then
python -m voc_reco train-classifier             :: split=train -> work\models\cause_clf_train.joblib, prints valid accuracy
python -m voc_reco evaluate --split valid       :: adds B4 (classifier alone) and a 3-way weight grid
python -m voc_reco train-classifier --all       :: all rows -> cause_clf_all.joblib, used by the service
```

Keep it only if the weight grid in `analysis.xlsx` gives `w_clf` > 0 a better top-1/top-3 than
`w_clf` = 0; then copy the best `w_llm`, `w_knn`, `w_clf` into `classify`. To cut Qwen calls,
set `classify.use_llm: false`: causes then come from the classifier + neighbour vote only
(summary and final answer still use Qwen). `weekly` retrains the all-rows model when enabled.
Retrain after every `apply-taxonomy`; codes the taxonomy no longer has are ignored at prediction time.

## Without domain experts

`check-taxonomy` replaces expert review:

- causes whose rows were fixed the same way (Jensen-Shannon distance of resolution mix < 0.15, confirmed by Qwen) -> merge
- causes whose most common fix covers < 30% of rows -> flagged BROAD
- codes with < 10 rows -> merge into the closest definition
- a sample is labeled twice with the taxonomy shuffled; codes with < 80% agreement -> flagged AMBIGUOUS
- a Qwen critic pass lists overlapping and vague definitions

The main success metric (resolution hit@3) uses the historical resolution as ground truth,
so no expert is needed to show the new service beats the current RAG.

## Weekly refresh

```bat
python -m voc_reco weekly          :: extract -> label -> summarize -> playbook -> [train-classifier --all] -> index -> publish
curl -X POST http://localhost:8090/reload
```

Labels and summaries are cached, so only new VoCs go to the LLM.

## API

```http
POST /recommend
{"voc_id": "123", "product": "Home App", "market": "KR",
 "voc_text": "My Zigbee motion sensor shows offline since the hub update",
 "context": {"device_type": "Smart Hub", "app_version": "1.8.24.21", "os": "Android"},
 "mode": "shadow"}
```

Response:

- `customer_reply`: **the only part meant for the customer**: `text`, `language`, `used_resolutions`,
  `needs_review`, `review_reasons`. Send `text` only when `needs_review` is false, or after a person
  approved or edited it.
- Internal (for your team, never sent): `voc_summary`, `causes` (top 3 with score), `recommendations`
  (resolution code, title, internal steps, why, supporting past cases, share of past cases), `evidence`,
  `confidence` (high / medium / low), `new_issue`, `escalate`, `latency_ms`.

Every call is logged to `reco_predictions`.

### Customer replies

Qwen writes the reply only from the `customer_steps` column of the resolution taxonomy: customer-safe
wording your team writes and approves (separate from internal `standard_steps`). Then code checks the
draft: no internal codes, case ids or masked values (`<EMAIL>`...), no links outside
`reply.allowed_urls`, no `reply.forbidden_words` (refund, compensation...), length limit.

`needs_review` is true when any of these hold: `reply.auto_send` is false (the default), confidence is
not high, the issue looks new, a used resolution has no approved `customer_steps`, or a check failed.
New or uncertain issues get no fix: the reply acknowledges, says the issue went to engineering and asks
for missing details (app version, phone and OS, hub or device model, when it started).

Before going live, and before ever turning on `auto_send`:

```bat
python -m voc_reco review-replies --split test -n 50    :: work\eval\reply_review_*.xlsx
```

Reviewers mark each draft send / edit / reject. Consider `auto_send: true` only after drafts are sent
unchanged for weeks; even then only clean, high-confidence replies skip review. The existing system
sends `reply_action` (sent_as_is / edited / not_sent) and `final_reply` with `/feedback`.

```http
POST /feedback
{"voc_id": "123", "agent_action": "accept", "final_cause_code": "CAUSE_...",
 "final_resolution_code": "RES_...", "outcome": "resolved",
 "reply_action": "edited", "final_reply": "<text actually sent>"}
```

A call takes several seconds (three Qwen calls). Have the existing system request it when the VoC
is created and store the result, rather than calling it while an agent waits.

## Tests

```bat
pytest -q
```

The tests fake the LLM, embeddings and reranker, and run Qdrant in memory, so they need no servers.

## Layout

```text
voc_reco/
  cli.py            commands
  config.py         config.yaml loader
  llm.py            Qwen client (vLLM / Ollama), JSON schemas
  embed.py rerank.py store.py sparse.py   embeddings, reranker, Qdrant, BM25 vectors
  text.py           cleaning + PII masking
  prompts.py        every prompt
  taxonomy.py summary.py workspace.py db.py
  offline/          extract, cluster, name, apply_taxonomy, label, check, split, master,
                    summarize, playbook, index, publish
  online/           retriever, classifier, recommender
  trained.py        optional trained cause classifier (offline/train_classifier.py trains it)
  evaluate.py       metrics, baselines, weight tuning, calibration
  service.py        FastAPI app
sql/schema.sql      reco_* tables
```
