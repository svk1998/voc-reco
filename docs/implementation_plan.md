# VoC Recommendation System – Implementation Plan

Last updated 2026-12-08. The code in this repository is the source of truth; this plan explains it.

## 1. Overview

For each new VoC (product, market, text, device context), a separate recommendation service returns the 3 most likely causes, up to 3 resolutions with steps, supporting past cases, a confidence flag, and a draft reply to the customer. Your team runs the system; only the reply reaches the customer. Everything runs in-house: a Qwen LLM on vLLM or Ollama, an embedding model on Ollama, a reranker on vLLM, Qdrant and MySQL. The code is this repository (`voc-reco`); this plan explains what each part does and in which order to run it.

```text
The playbook picks the fix; Qwen and Qdrant supply language and evidence

OFFLINE BUILD  (voc-reco commands, refreshed weekly)

+------------------+     +-----------------+     +--------------------+       +---------------------+
| MySQL VoC table  |---->| Clean, mask PII |---->| Taxonomy + labels  |--+--->| Playbook            |..
| 2025 + 2026 rows |     | dedupe, aliases |     | Qwen, auto-checked |  |    | MySQL reco_playbook | :
+------------------+     +-----------------+     +--------------------+  |    +---------------------+ :
                                                                         |                            :
                                                                         |    +---------------------+ :
                                                                         +--->| Qdrant              | :
                                                                              | reco_voc_cases      | :
                                                                              +---------------------+ :
                                                                                         :            :
                                                                labeled examples         :            :
                                                            :.............................            :
ONLINE  (recommendation service, per VoC)                   v                                         :
+------------------+     +-----------------+     +--------------------+     +-----------------+       :
| Existing system  |---->| Summarize       |---->| Retrieve examples  |---->| Classify cause  |       :
| POST /recommend  |     | Qwen summary    |     | Qdrant + rerank    |     | Qwen + kNN vote |       :
+------------------+     +-----------------+     +--------------------+     +-----------------+       :
                                                                                     |                :
                                                                          top causes |  fixes by cause:
                                                                                     |                :
+============================+                                                       v                :
| Recommendation             |     +---------------------+     +-------------------------+            :
| causes, fixes, past cases  |<----| Compose answer      |<----| Playbook lookup         |.............
| customer reply (draft)     |     | Qwen, allowed fixes |     | top-3 fixes per cause   |
| logged; feedback to MySQL  |     +---------------------+     +-------------------------+
+============================+

---->  processing order      ....  reads data built offline (playbook from MySQL, examples from Qdrant)
```

Solid arrows show processing order. Dashed arrows show where the service reads the playbook (MySQL) and the labeled VoCs (Qdrant) built offline.

| Component | Role | Code (`voc_reco/`) |
| --- | --- | --- |
| Cause taxonomy | 30–150 cause codes with definitions | `offline/cluster.py`, `offline/name.py`, `offline/apply_taxonomy.py` |
| Resolution catalog | 20–100 resolution codes with standard steps | same files, run for `resolution` |
| Labeled history | Every 2025/2026 row tagged with cause and resolution codes | `offline/label.py` |
| Automated taxonomy checks | Replace expert review | `offline/check.py` |
| Playbook | cause × product × market → ranked fixes | `offline/playbook.py` → MySQL `reco_playbook` |
| Qdrant collection `reco_voc_cases` | Labeled VoC summaries, dense + BM25 vectors | `offline/index.py`, `online/retriever.py` |
| Cause classifier | Qwen + neighbour vote (+ optional trained model) → top-3 causes | `online/classifier.py` |
| Recommendation service | REST API called by the existing VoC system; writes and checks the customer reply | `online/recommender.py`, `app/service.py` |

**Key decisions**

- **Separate service, integrated early.** The existing system calls `POST /recommend` behind a flag (off / shadow / on). The service has its own release cycle and Python stack, can fail without breaking the main system, and runs side by side with the current RAG for a fair comparison.
- **No domain experts.** Historical resolutions are the ground truth. Taxonomy quality is checked automatically (section 6), and success is measured by resolution hit@3 against the recorded fix (section 11).
- **Qwen does language work only.** The fix always comes from the playbook, and enforced JSON schemas (vLLM guided decoding or Ollama `format`) make codes outside the taxonomy impossible.
- **The current RAG underperforms** because similar wording isn't the same cause, free-text resolutions hide repeated patterns, and retrieval ignores product, market and how often a fix was used.

**Suggested success targets** (fix the final numbers after the Phase 8 baseline):

- Revised RAG + Playbook beats the Old RAG on resolution hit@2 and on the judge's same-or-partial rate, with p < 0.05 in the comparison report (section 11); hit@3 ≥ 75%
- Cause top-3 accuracy ≥ 80%
- Double-labeling agreement ≥ 85%
- Agent accept rate ≥ 60% during the shadow and assist stages

## 2. Input data: VoC in MySQL

The service reads the existing VoC table with one SELECT from `config.yaml` and never writes to it. Column names are mapped in config, so no code changes are needed for your schema. For local testing, `source.file` can point to a CSV or Excel export instead.

**Required columns** (`source.columns`)

| Standard name | Example column | Notes |
| --- | --- | --- |
| source\_id | id | Becomes `voc_id`; the existing system sends the same id to `/recommend` |
| created\_at | created\_at | Drives the train/valid/test split and recency; use `year` if there's no date |
| product | product | The device the VoC is about: the app itself, a hub or sensor, an appliance, a TV, a phone or wearable, or a third-party device; variants mapped by `product_alias` |
| market | country | Mapped to one code per market by `market_alias` |
| voc\_text | voc\_text | Customer message, any language |
| cause\_text | cause | Free-text root cause written by the support team |
| resolution\_text | resolution | Free-text fix |

**Optional device context** (`source.context_columns`). These are cleaned and passed to every Qwen prompt as setup metadata, and stored in Qdrant for filtering:

| Field | Why it helps |
| --- | --- |
| device\_type | Separates hub, Zigbee/Z-Wave/Matter device, TV and appliance issues |
| app\_version | Links issues to a specific app release |
| os | Android vs iOS app behaviour |
| model | Device model number (for example XR-2400B, TV-55Q80), kept unmasked |

**Working files** (in `work/`, all rebuilt by commands)

| File | Built by | Holds |
| --- | --- | --- |
| `data_profile.xlsx` | `extract` | Rows per year, product and market; empty values; text lengths; top 100 causes and resolutions |
| `voc_clean.parquet` | `extract` | Cleaned, PII-masked rows with `voc_id` and `dup_group` |
| `label_cache_cause.parquet`, `label_cache_resolution.parquet` | `label` | Code per distinct text, so only new texts go to Qwen |
| `summary_cache.parquet` | `summarize` | Summary per VoC, re-done only if the text changes |
| `voc_master.parquet` | every step | Clean rows + codes + summary + split |

**Before Phase 1, check in `data_profile.xlsx`:** the share of empty causes and resolutions, how many distinct cause texts exist (this sets the taxonomy size), product and market spelling variants (fill the alias maps), and whether `created_at` is filled for most rows.

## 3. Stack, setup and codebase

The service uses only servers you already run. One `config.yaml` holds every host, model name, column name and threshold, and `python -m voc_reco doctor` checks all of them before you start.

**Stack**

| Part | Server | Endpoint used | Notes |
| --- | --- | --- | --- |
| LLM: Qwen | vLLM or Ollama | vLLM `/v1/chat/completions`; Ollama `/api/chat` | `doctor` detects which one; set `llm.server` |
| Embeddings | Ollama | `/api/embed` | Same model for indexing and queries; vectors normalized in code |
| Reranker | vLLM | `/v1/rerank` | Can be switched off with `reranker.enabled: false` |
| Vector search | Qdrant ≥ 1.10 | Query API, prefetch + RRF fusion | New collection `reco_voc_cases`; existing collections untouched |
| Data | MySQL | Read: your VoC table. Write: `reco_*` tables | `sql/schema.sql` creates them |

**Qwen-specific settings** (already handled in `voc_reco/clients/llm.py`)

- **Thinking off.** vLLM gets `chat_template_kwargs: {enable_thinking: false}`; Ollama gets `think: false`. Any `<think>` block that still appears is stripped before parsing.
- **Enforced JSON.** `json_mode: schema` sends a JSON schema (vLLM `response_format`, Ollama `format`). Code fields are enums of the current taxonomy, so Qwen cannot return an unknown code.
- **Context window.** Ollama's default context is small and truncates silently; the client sends `num_ctx` = `llm.context_length` (32k) on every call. On vLLM, start the server with `--max-model-len` of at least 16k. Keep prefix caching on (vLLM default), since every labeling prompt starts with the same taxonomy.
- **Batches.** Labeling sends 10 texts per call and summaries 10 VoCs per call; `llm.concurrency` (default 4) runs calls in parallel.

**Setup**

```text
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"                      (package + test tools; add ,umap for UMAP clustering)
copy config.example.yaml config.yaml        (then edit hosts, models, columns)
set MYSQL_PASSWORD=...
mysql -u USER -p DB_NAME < sql\schema.sql
voc-reco doctor                              (same as python -m voc_reco doctor)
pytest -q                                    (no servers needed)
```

Python 3.10 or newer works. `doctor` prints OK/FAIL for the LLM server type and model names, a JSON reply from Qwen, the embedding dimension, a rerank call, Qdrant collections and the row count of your source query.

**config.yaml: the parts you must edit**

```yaml
mysql:
  url: mysql+pymysql://USER:${MYSQL_PASSWORD}@DB_HOST:3306/DB_NAME?charset=utf8mb4
source:
  query: SELECT id, created_at, product, country, voc_text, cause, resolution,
         device_type, app_version, os_type, model_name FROM voc_table WHERE created_at >= '2025-01-01'
  columns: {source_id: id, created_at: created_at, product: product, market: country,
            voc_text: voc_text, cause_text: cause, resolution_text: resolution}
  context_columns: {device_type: device_type, app_version: app_version, os: os_type, model: model_name}
llm:       {server: vllm, base_url: http://LLM_HOST:8000, model: LLM_MODEL_NAME}
embedding: {server: ollama, base_url: http://EMB_HOST:11434, model: bge-m3}
reranker:  {base_url: http://RERANK_HOST:8001, model: BAAI/bge-reranker-v2-m3}
qdrant:    {url: http://QDRANT_HOST:6333, collection: reco_voc_cases}
```

The `domain` block tells every prompt what the VoC covers. VoC submitted through the app can be about the app itself or about any device (hubs and sensors, appliances, TVs, phones, wearables, third-party devices), so the default description lists all of these without brand names. It also suggests code areas such as CONNECTIVITY, DEVICE\_FUNCTION, HARDWARE and ACCOUNT, and resolution actions such as RESET, UPDATE, SERVICE\_VISIT and THIRD\_PARTY\_SUPPORT. Edit it in `config.yaml` to match what your VoC covers.

**Codebase layout**

```text
voc-reco/
  pyproject.toml        package, dependencies, `voc-reco` command, pytest + ruff settings
  config.example.yaml   README.md   AGENTS.md   sql/schema.sql   docs/
  voc_reco/
    config.py           config.yaml loader and validation (used by every layer)
    app/                cli, service (FastAPI), doctor
    clients/            net, llm, embed, rerank, store (Qdrant), db (MySQL), sparse (BM25)
    core/               contracts, taxonomy, text, prompts, summary, playbook, reply,
                        customer_steps, workspace
    offline/            extract, cluster, name, apply_taxonomy, label, check, split, master,
                        summarize, playbook, index, publish, train_classifier
    online/             retriever, classifier, recommender, trained_model
    evaluation/         evaluate, judge, compare
  tests/                mirrors voc_reco/; fakes for every server, Qdrant in memory, SQLite for MySQL
```

The layers import only downwards: app → online, offline, evaluation → core → clients → config. The live service (`online/`) never imports the batch pipeline (`offline/`), and `tests/test_layers.py` enforces the rule.

## 4. Phase 1 – Extract and clean

`python -m voc_reco extract` reads the source query, writes `data_profile.xlsx`, cleans every text column, masks PII and groups near-duplicates. Expect 1–2 days, mostly filling the product and market alias maps from the profile. Code: `voc_reco/offline/extract.py`, `voc_reco/core/text.py`.

**What it does**

1. Runs `source.query` (or reads `source.file`) and renames columns to the standard names. CSV and Excel are read with literal strings kept, so a cause of "NA" stays "NA" instead of becoming empty.
2. Normalizes product and market: lowercase, trimmed, then mapped through `product_alias` and `market_alias`. The service applies the same maps to incoming requests.
3. Cleans text: Unicode NFKC, HTML stripped, greetings and sign-offs removed (English and Korean), whitespace collapsed.
4. Masks PII with rules that keep device details (table below).
5. Moves rows with an empty cause or resolution to `unlabeled.parquet`, drops exact duplicates, and sets `voc_id` = the source id.
6. Embeds every VoC and joins rows with cosine similarity ≥ 0.97 into one `dup_group` (set `extract.near_dup_threshold: null` to skip). Groups keep copies on one side of the train/test split.

**PII masking** (tested in `tests/core/test_text.py`)

| Pattern | Replaced by | Kept on purpose |
| --- | --- | --- |
| Device / location UUIDs | `<ID>` |  |
| MAC addresses | `<MAC>` |  |
| IPv4 with first octet 10–255 | `<IP>` | App versions such as 1.8.24.21 |
| Email addresses | `<EMAIL>` |  |
| Phone numbers (10–15 digits, optional +country code) | `<PHONE>` | Dates such as 2026-01-12 |
| (not masked) |  | Model numbers (XR-2400B), error codes (0x80070057), firmware versions |

Spot-check 50 cleaned rows against the originals before Phase 2. If your VoC holds other identifiers (account numbers, serials), add a pattern to `PII` in `core/text.py`.

## 5. Phase 2 – Building the taxonomy without experts

Three commands turn thousands of free-text causes (then resolutions) into a versioned code list: `cluster` groups similar texts, `name` has Qwen write a code and definition per group, and `apply-taxonomy` makes the draft active as v1.0. No expert is required; you may still glance over the draft Excel and change any row. Expect about 1 week, including the checks in Phase 3.

```text
python -m voc_reco cluster cause            (then: cluster resolution)
python -m voc_reco name cause               -> work/cause_taxonomy_draft.xlsx
python -m voc_reco apply-taxonomy cause     -> work/cause_taxonomy.xlsx  (v1.0)
```

**cluster** (`offline/cluster.py`)

- Embeds each distinct cause text once (lowercased), with its row count.
- Under 300 distinct texts: hierarchical clustering on cosine distance (threshold 0.35).
- Otherwise UMAP to 10 dimensions (PCA if `umap-learn` is missing), then HDBSCAN with `min_cluster_size` 5, 8, 12, 20 and 30. It keeps the size that gives 40–200 clusters (`taxonomy.target_clusters`) with the least noise; `--min-size N` overrides.
- Noise texts join the nearest cluster when cosine ≥ 0.75. The rest are labeled against the final codes in Phase 3 anyway.

**name** (`offline/name.py`)

1. For each cluster, Qwen sees the 20 most frequent texts plus 5 random ones and returns code, name, definition, include, exclude, whether the group is coherent, and how to split it if not. The schema is enforced.
2. Codes are cleaned to `CAUSE_<AREA>_<SPECIFIC>` or `RES_<ACTION>_<OBJECT>` (uppercase, max 40 characters, duplicates numbered).
3. Qwen groups all codes into 8–15 categories.
4. Duplicate check: code pairs whose definitions are similar (cosine ≥ 0.88) go to Qwen as "same meaning?". Confirmed pairs get `action = merge` into the larger code.
5. Catch-alls are added: `CAUSE_UNKNOWN`, `CAUSE_OTHER`, `RES_NO_ACTION`, `RES_OTHER`.

**Draft Excel columns you can edit before applying**

| Column | Values |
| --- | --- |
| action | keep, merge, rename, drop (drop sends rows to the OTHER code) |
| merge\_into | Target code when action = merge |
| new\_code | New code when action = rename |
| definition, include, exclude | Wording Qwen uses when labeling |
| standard\_steps | Resolution codes only: internal steps separated by `>`; shown in recommendations |
| owner\_team | Optional team that owns the fix |

Resolution codes also get **`customer_steps`**: the wording a customer may receive, written and approved by your team (no internal terms, no promises). Customer replies are built only from this column, so fill it for the most used resolutions before going live (section 10).

**apply-taxonomy** (`offline/apply_taxonomy.py`) resolves merge and rename chains, adds missing catch-alls, bumps the version (v1.0, v1.1 …), saves `<field>_code_map_<version>.json` and remaps every cached label. Merging or renaming codes therefore never requires relabeling.

**Code areas and devices.** Qwen is offered the areas in `domain.cause_areas`: ONBOARDING, CONNECTIVITY, APP, ACCOUNT, AUTOMATION, NOTIFICATION, INTEGRATION, FIRMWARE, SERVER, HUB, PROTOCOL, DEVICE\_FUNCTION, HARDWARE, PERFORMANCE, COMPATIBILITY, ENERGY, LOCATION, USER. Because the VoC covers many kinds of devices, a cause specific to one device type carries it in the code (`CAUSE_DEVICE_FUNCTION_WASHER_DOOR_LOCK`), while a cause that applies to any device stays general (`CAUSE_PROTOCOL_ZIGBEE_PAIRING_LOST`, `CAUSE_ACCOUNT_LOGIN_TOKEN_EXPIRED`). With many device types, expect a larger cause taxonomy; the product-aware classifier (section 9) keeps prompts small.

## 6. Phase 3 – Labeling and automated quality checks

Qwen labels every distinct cause and resolution text with a code, then `check-taxonomy` tests the taxonomy the way an expert would, using the data itself. You repeat check → apply until label agreement is at least 85% (gate 2). Expect 3–4 days.

```text
python -m voc_reco label cause
python -m voc_reco label resolution
python -m voc_reco check-taxonomy cause       -> work/taxonomy_check_cause.xlsx + new draft
python -m voc_reco apply-taxonomy cause       -> v1.1, labels remapped
(repeat for resolution; repeat the pair until the summary sheet shows gate_2_pass = TRUE)
```

**label** (`offline/label.py`)

- Labels distinct texts, not rows (usually 5–20× fewer calls), 10 per call, with the whole taxonomy in the prompt and the code enum enforced.
- Resolutions may get a second code (`code_2`) when one text describes two actions.
- Vague texts ("NA", "checked", "resolved") go to `CAUSE_UNKNOWN` or `RES_NO_ACTION`; these rows count in the playbook but are left out of classifier examples and cause metrics.
- Failed batches are retried in batches of 3; what still fails becomes `NEEDS_REVIEW` and is excluded everywhere.
- Results go to the label cache, so a rerun (or the weekly job) only labels new texts. `--force` relabels everything.
- `qa_<field>_labels.xlsx` lists 3 rows per code for an optional self-review.

**check-taxonomy: the checks that replace an expert** (`offline/check.py`)

| Check | How | Suggested action |
| --- | --- | --- |
| Same fixes, same cause | Jensen–Shannon distance between two causes' resolution mixes < 0.15 (causes with ≥ 20 rows), confirmed by Qwen; distance < 0.05 merges without confirmation | merge the smaller into the larger |
| Too broad | Cause with ≥ 50 rows whose top resolution covers < 30% | flag BROAD; re-cluster its texts and split |
| Too small | Code with < 10 rows | merge into the code with the closest definition |
| Ambiguous | 300 texts (frequency-weighted) relabeled with the taxonomy order shuffled; code agreement < 80% | flag AMBIGUOUS; sharpen `definition` / `exclude` |
| Overlap and vagueness | Qwen critic reads the whole taxonomy | listed in `critic_overlaps` and `critic_vague` sheets |

The check writes a new draft with `action`, `merge_into` and the reason in `comment`. Running `apply-taxonomy` accepts it; edit the draft first to reject any suggestion. Overall double-labeling agreement is the gate-2 number.

**Optional light review.** If someone from support can spare about 2 hours, have them read the 30 largest cause codes (usually about 80% of volume) in `taxonomy_check_cause.xlsx`. This is a sanity check, not an expert review.

## 7. Phase 4 – Playbook

The playbook answers "for this cause, in this product and market, which fixes were used and how often". `python -m voc_reco playbook` builds it from all labeled rows into `work/playbook.parquet`, and `publish` copies it to MySQL `reco_playbook`, where the service reads it. Code: `voc_reco/core/playbook.py` (logic) and `voc_reco/offline/playbook.py` (the step).

**Table** (`reco_playbook`)

| Column | Meaning |
| --- | --- |
| level | `cause_code+product+market`, `cause_code+product`, `cause_code+market` or `cause_code` |
| cause\_code, product, market | Key (product and market empty at levels that don't use them) |
| resolution | Resolution code |
| weighted\_n | Sum of row weights: 2026 = 1.0, 2025 = 0.5; a secondary resolution counts half |
| n | Number of distinct VoCs |
| support | Total weighted\_n for the key; decides whether a level is trusted |
| share | weighted\_n ÷ support; the ranking |
| last\_seen\_year, example\_ids | Recency and up to 3 newest VoC ids |

**Lookup rules** (`lookup()`)

- Use the most specific level whose support is ≥ 10 (`playbook.min_support`); fall back to cause only. The level used is returned and shown in the answer.
- Resolutions with share < 5% (`playbook.min_share`) are hidden; they are usually labeling noise.
- `NEEDS_REVIEW` rows are excluded; `CAUSE_UNKNOWN` rows stay, because what agents do for unknown causes is still useful.
- Resolution names and `standard_steps` come from the resolution taxonomy at answer time, so steps can change without rebuilding the playbook.

**Sanity check without experts:** `playbook_review.xlsx` lists the top 3 fixes per cause. Read the 20 largest causes; a top fix that makes no sense usually points to a cause code that mixes two problems (also flagged BROAD in Phase 3).

Once agents send feedback with an outcome (resolved / reopened), add a success rate per key and rank by share × success rate (section 12).

## 8. Phase 5 – Summaries and the Qdrant collection

Qwen rewrites every VoC as a short English summary in a fixed format. The summaries go into a new Qdrant collection with a dense vector (Ollama embeddings) and a BM25 sparse vector, plus the codes as payload. Retrieval supplies examples and evidence; it never picks the fix. Expect 2–3 days, mostly summary run time.

```text
python -m voc_reco summarize        (cached and resumable; checkpoints every 2,000 rows)
python -m voc_reco index            (recreates reco_voc_cases; --keep upserts instead)
```

**Summary prompt** (`prompts.SUMMARY`, the same offline and online)

```text
Rewrite each customer message as a neutral English summary for search.
Format: "Issue: <what is wrong>. Device/feature: <device type, protocol, app area or integration>.
Trigger: <when it happens, e.g. after an update, during pairing>. Impact: <effect on the customer>."
Rules: at most 45 words; leave out a part that is not mentioned; do not guess the cause;
no names, IDs or emotions; keep model names, error codes and app or firmware versions exactly;
translate to English if needed. Text in [brackets] is metadata about the customer's setup.
```

Each message is sent as `1. [device_type=Smart Hub, os=Android, app_version=1.8.24.21] <cleaned VoC>`, 10 per call.

**Collection design** (`clients/store.py`, `offline/index.py`)

| Choice | Setting | Why |
| --- | --- | --- |
| Unit | One point per labeled VoC; id = UUID from `voc_id` | Re-indexing overwrites, never duplicates |
| Dense vector `dense` | Ollama embedding of the summary, cosine | Meaning |
| Sparse vector `bm25` | BM25 weights computed in code; Qdrant applies IDF (`Modifier.IDF`) | Exact terms: error codes, model names. No model download needed |
| Payload | voc\_id, product, market, year, split, cause\_code, resolution\_code(s), summary, cleaned text (1,000 chars), device\_type, app\_version, os, model, taxonomy\_version | Filters, voting and evidence |
| Payload indexes | voc\_id, product, market, cause\_code, resolution\_code, split, device\_type | Fast filtered search |
| Splits | All labeled rows are indexed with `split` in payload | Evaluation searches `split = train`; production searches all |

**Search** (`online/retriever.py`)

1. Embed the summary; build the BM25 query from summary + cleaned text.
2. One Qdrant Query API call: dense top 200 and BM25 top 200 (`prefetch`), fused with reciprocal rank fusion, top 30.
3. Filter on product + market; if fewer than 15 results, product only; then no filter.
4. Rerank the 30 with the vLLM reranker and keep 15.
5. A separate dense-only query gives the best cosine similarity to any stored VoC, used to flag possible new issues.

**Check before Phase 6:** `evaluate --split valid` reports retrieval recall@15 (the true cause among the 15 neighbours). Aim for ≥ 85%; if it's lower, read 20 summaries first, then check the reranker.

## 9. Phase 6 – Cause classification

The top 3 causes come from two signals, plus an optional third (a trained classifier, below): Qwen reading the taxonomy, the 15 labeled neighbours and the new VoC, and a rank-weighted vote of the neighbours' cause codes. If Qwen fails or times out, the vote alone is used. Code: `voc_reco/online/classifier.py`.

| Signal | How | Strength | Weakness |
| --- | --- | --- | --- |
| Qwen | Taxonomy (code: definition \| NOT: exclude) + 15 examples + product, market, device context, summary and text → up to 3 codes with confidence; enum enforced | Follows definitions; reads device context | Slower; can over-trust one example |
| Neighbour vote | Weights 1, 1/2, 1/3 … by rank, normalized | Free; reflects how your customers describe each cause | Fails on new phrasing |

**Combining and flags** (`classify` in `config.yaml`)

- `score = w_llm × qwen_confidence + w_knn × vote_share`, starting at 0.6 / 0.4. Phase 8 prints the best weights on the validation set from stored scores, with no extra Qwen calls.
- **Possible new issue** when the top score < `unknown_conf` (0.45), the closest stored VoC has cosine < `unknown_sim` (0.55), or Qwen picks `CAUSE_UNKNOWN`. Set both thresholds from the calibration sheet in Phase 8.
- Neighbours labeled `CAUSE_UNKNOWN` or `NEEDS_REVIEW` are not shown as examples, so Qwen doesn't learn to give up.
- Taxonomies over 150 codes (`max_codes_in_prompt`): the causes already seen for the VoC's product (from the playbook) plus the neighbours' causes are sent; if that gives fewer than 5, the neighbours' categories; catch-alls are always included. With no usable neighbours, the most frequent codes are sent.

**Prompt** (`prompts.CLASSIFY`, abridged)

```text
You identify the root cause of {domain_name} customer complaints.
Cause taxonomy (CODE: definition | NOT: exclusions): ...
Similar past complaints with their confirmed causes (most similar first): - [CODE] summary ...
New complaint  Product / Market / Setup / Summary / Original text
Pick up to 3 cause codes from the taxonomy, most likely first. Confidences must sum to at most 1.0.
The examples are evidence, not rules: when they disagree with a definition, follow the definition.
If no code fits, put CAUSE_UNKNOWN first.
```

**Optional: trained cause classifier** (`voc_reco/online/trained_model.py`, `offline/train_classifier.py`; off by default)

A logistic regression on the summary embedding plus one-hot product, market, device type and OS, trained on the labeled rows. It adds a third score next to Qwen and the vote. With `trained_classifier.enabled: false`, nothing changes.

| Setting or file | Purpose |
| --- | --- |
| `trained_classifier.enabled` | Turns the third signal on |
| `classify.w_clf` (0.3) | Its weight; the weights of the signals present are rescaled to sum to 1 |
| `classify.use_llm` | `false` = classifier + vote only, no Qwen call to classify (faster; summary and answer still use Qwen) |
| `work/models/cause_clf_train.joblib` | Trained on split = train; the only model `evaluate` uses, so there is no leakage |
| `work/models/cause_clf_all.joblib` | Trained on all labeled rows; used by the service and retrained by `weekly` |

1. Set `enabled: true` and run `python -m voc_reco train-classifier`. It prints the classifier's own top-1 and top-3 accuracy on the validation split.
2. Run `evaluate --split valid`. The report adds B4 (classifier alone) and a 66-row weight grid over `w_llm`, `w_knn` and `w_clf`.
3. Keep it only if the best grid row has `w_clf` > 0 and beats every row with `w_clf` = 0; copy those weights into `classify`. Otherwise set `enabled: false` again.
4. Run `train-classifier --all`, then `POST /reload`.

Codes with fewer than 10 training rows and `CAUSE_UNKNOWN` are left out of the model. Codes the taxonomy no longer has are ignored at prediction time, but retrain after every `apply-taxonomy`. It pays off mainly at high volume, where `use_llm: false` saves one Qwen call per VoC.

## 10. Phase 7 – Recommendation service and integration

`python -m voc_reco serve` starts a FastAPI service (port 8090) that the existing VoC system calls. Each request makes 3 Qwen calls (summarize, classify, compose), so call it when a VoC is created and store the answer, rather than while an agent waits. Code: `voc_reco/online/recommender.py`, `voc_reco/app/service.py`.

**Pipeline for one VoC**

1. Normalize product and market with the Phase 1 alias maps; clean and mask the text.
2. Summarize with the Phase 5 prompt, including device context.
3. Retrieve 15 neighbours from Qdrant (all splits in production).
4. Classify: top 3 causes, new-issue flag.
5. Playbook lookup for the top 2 causes: up to 3 resolutions each, with share and level used.
6. Evidence: up to 3 neighbours with the top cause.
7. Compose with Qwen: the resolution code is an enum of the playbook options, so no invented fix can appear. If Qwen fails, the playbook order and `standard_steps` are returned.
8. Confidence in code: **high** if top score ≥ 0.7 and the playbook level isn't global; **medium** if 0.45–0.7; **low** otherwise or for a new issue (which also sets `escalate`).

**API**

| Endpoint | Called by | Purpose |
| --- | --- | --- |
| `POST /recommend` | Existing system, on VoC creation | Recommendation; logged to `reco_predictions` with mode and latency |
| `POST /feedback` | Existing system, when the agent closes the VoC | accept / modify / reject, final codes, outcome → `reco_feedback` |
| `POST /reload` | Weekly job | Reload taxonomy and playbook from MySQL |
| `GET /health` | Monitoring | Taxonomy version, playbook size |

```json
POST /recommend
{"voc_id": "123", "product": "Home App", "market": "KR",
 "voc_text": "My Zigbee motion sensor shows offline since the hub update",
 "context": {"device_type": "Smart Hub", "app_version": "1.8.24.21", "os": "Android"},
 "mode": "shadow"}

-> {"voc_id": "123",
    "customer_reply": {                                   <- the ONLY part for the customer
        "text": "Hello, thank you for contacting us. Please remove the sensor in the app, ...",
        "language": "Korean", "used_resolutions": ["RES_REPAIR_DEVICE_READD"],
        "needs_review": true, "review_reasons": ["auto-send is off"]},
    "voc_summary": "Issue: Zigbee motion sensor offline. Device/feature: Smart Hub, Zigbee. ...",
    "causes": [{"code": "CAUSE_PROTOCOL_ZIGBEE_PAIRING_LOST", "score": 0.81, "reason": "..."}],
    "recommendations": [{"resolution_code": "RES_REPAIR_DEVICE_READD", "title": "Re-pair the sensor",
        "steps": ["..."], "why": "...", "supporting_cases": ["98211", "97734"],
        "share_of_past_cases": 0.68, "playbook_level": "cause_code+product+market"}],
    "evidence": [...], "confidence": "high", "new_issue": false, "escalate": false,
    "taxonomy_version": "v1.2", "latency_ms": 11800}
```

**Customer reply** (`voc_reco/core/reply.py`; settings under `reply` in `config.yaml`)

The reply is the only output a customer sees, so it is built under tighter rules than the internal recommendation.

1. **Approved wording only.** Qwen may use only the `customer_steps` of the top 1–2 recommended resolutions (the JSON schema allows only those codes) and adapts them to the customer's device, app version and language. It may not invent steps, causes, dates, refunds or promises, or mention codes, case numbers or other customers.
2. **New or uncertain issues get no fix.** If the issue looks new or is escalated, the reply thanks the customer, says the issue was passed to engineering, and asks only for missing details: app version, phone model and OS, hub or device model, and when it started.
3. **Language.** `reply.language: auto` answers in the customer's language; `market_language` can fix it per market (for example `kr: Korean`).
4. **Checks in code** before anything can be sent: no internal codes (`CAUSE_…`, `RES_…`) or masked values (`<EMAIL>` …), no past case ids, no links outside `allowed_urls`, none of `forbidden_words` (refund, compensation, guarantee, 환불, 보상 …), and a length limit.
5. **Draft by default.** `needs_review` is true unless `reply.auto_send` is on **and** confidence is high, the issue isn't new, every used resolution has approved `customer_steps`, and every check passed. `review_reasons` says why.

**Product-specific customer steps.** The same resolution needs different steps per device: "reset the device" means something else for a sensor, a washer and a TV. `python -m voc_reco customer-steps-template --min-rows 20` writes `work/customer_steps.xlsx`: one row per resolution code for any product, plus one row per resolution × product with at least 20 VoCs. Fill `customer_steps`; an empty product means any product. Replies use the product row first, then the any-product row, then `customer_steps` in the resolution taxonomy. `publish` copies the sheet to MySQL `reco_customer_steps`.

Before go-live, `python -m voc_reco review-replies --split test -n 50` writes 50 draft replies for held-out VoCs next to the recorded resolution, with a send / edit / reject column for reviewers.

**Changes in the existing system** (the only ones)

- A flag per product or market: `off`, `shadow` (call and store, don't show) or `on` (show to agents).
- On VoC creation: call `/recommend` asynchronously (queue or background job), store the response with the VoC.
- In the agent screen (when `on`): show the draft customer reply next to causes, fixes, evidence and confidence; the reviewer sends, edits or rejects the draft, and only the reply text ever goes to the customer; low confidence shows "possible new issue – escalate".
- On VoC close: call `/feedback` with the agent's action and the final cause and resolution codes (a dropdown from `reco_taxonomy`).

## 11. Phase 8 – Evaluation

The evaluation tests the newest VoCs the system has never seen and measures each stage separately. Its main metric, resolution hit@3, compares recommendations with the resolution actually recorded, so it needs no expert. Code: `voc_reco/evaluation/evaluate.py`.

```text
python -m voc_reco evaluate --split valid -n 300          (tune here, as often as needed)
python -m voc_reco evaluate --split test -n 500 --old-rag-file old_rag_answers.xlsx   (final numbers)
```

**No leakage by design**

| Split (set in `split` config) | With created\_at | Year only |
| --- | --- | --- |
| train | Before 2026-07-01 | 2025 + 60% of 2026 |
| valid | 2026-07-01 to 2026-08-31 | 15% of 2026 |
| test | From 2026-09-01 | 25% of 2026 |

Splits are assigned per `dup_group`, and the same group always lands on the same side, even after new rows arrive. During evaluation the playbook is rebuilt from train rows in memory, and Qdrant is searched with `split = train`.

**Metrics** (`work/eval/<split>_<time>/metrics.json`)

| Metric | Tells you |
| --- | --- |
| retrieval\_recall@15 | Whether the true cause is among the neighbours |
| cause\_top1, cause\_top3, cause\_macro\_f1 | Classifier quality, including rare causes |
| res\_hit@1, res\_hit@3 (B3) | End-to-end usefulness, against the recorded fix |
| new\_issue\_rate, top1 when flagged vs not | Whether the flag catches the uncertain cases |

**Baselines on the same rows**

| Id | System | Purpose |
| --- | --- | --- |
| B0 | Current RAG: a file with `voc_id, answer`; answers are mapped to at most 2 resolution codes by Qwen, so compare its hit@2 with B3's hit@2, not hit@3 | The number to beat (gate 3) |
| B1 | Top 3 resolutions for the product + market, ignoring the text | How much the VoC text adds |
| B2 | Neighbour vote only, no Qwen | Value of the Qwen classifier |
| B3 | Full pipeline | Target system |

With the optional trained classifier enabled, the report adds **B4**: the classifier alone (top-1, top-3 and resolution hit@3), and the weight grid covers all three signals.

**Comparison report: Old RAG vs Old RAG + Playbook vs Revised RAG + Playbook** (`voc_reco/evaluation/compare.py`)

This is the report that answers the project's question. All three variants run on the same held-out VoCs. B and C share the classifier, playbook and customer reply and differ only in retrieval, so A vs B isolates what the playbook adds and B vs C isolates what the new retrieval adds.

| Variant | Retrieval | Decision | How it is called |
| --- | --- | --- | --- |
| A. Old RAG | Your current RAG | Its own answer | Your recommendation endpoint, once per VoC |
| B. Old RAG + Playbook | Your current VoC search endpoint | Classifier + playbook + customer reply | Search endpoint used as the retriever |
| C. Revised RAG + Playbook | Qdrant hybrid search + vLLM reranker | Same as B | New pipeline |
| B1. Product + market majority | None | Most used fixes for the product and market | Floor: ignores the VoC text |

```text
(fill compare.old_rag and compare.old_search in config.yaml: URL, headers, body template, JSON paths)
python -m voc_reco doctor                          (checks both endpoints and the JSON paths)
python -m voc_reco compare --split test -n 300     -> work/eval/compare_test_<time>/report.md, rows.xlsx, metrics.json
```

**What the report contains**

- Resolution hit@1, hit@2 and hit@3. The old RAG's answer maps to at most 2 codes, so it is compared on hit@1 and hit@2.
- Cause top-1 and top-3 accuracy and retrieval recall@15 for B and C.
- Judge rates for all three: same fix, same or partial, same or valid alternative, unsafe rate, mean score.
- Median and p95 latency, and error counts.
- 95% bootstrap intervals on every rate, and paired McNemar tests (B vs A, C vs B, C vs A) on hit@2 and on judge same-or-partial. p < 0.05 means the difference is unlikely to be chance.

**Keeping the comparison fair**

- **Old search (B):** hits are joined to the labeled history by VoC id (or cleaned text). Only training rows are kept, so the test VoC itself and other held-out rows are never neighbours. The report states how many hits matched; a low share means B ran with few neighbours.
- **Old RAG (A):** its index contains the test VoCs, which can't be filtered from outside. Answers almost identical to the reference (`compare.leak_similarity` 0.95) are flagged, and the report shows A both with and without them. If your endpoint accepts a date filter, add `{created_at}` to its body template to search only older VoCs.
- **Same inputs:** every variant gets the same VoC text, product and market. Any failure counts as a miss and is listed under errors.

For 300 VoCs with the judge on, expect about 300 old-RAG calls, 300 old-search calls and roughly 2,500 Qwen calls. `--no-judge` skips the judge.

**`analysis.xlsx`** has the weight grid (top-1/top-3 for w\_llm 0.0–1.0, computed from stored scores), the calibration table (top-1 accuracy by score bucket: set `unknown_conf` where accuracy falls below about 50%), the 30 most confused cause pairs, and results by product.

**How code matching works.** The resolution text support sent was labeled with one or two resolution codes in Phase 3; that set is the reference. A hit@k means one of the system's top k codes is in the set. Different wording for the same action matches, because both map to the same code. Two limits: the reference labels come from Qwen (their noise is the double-labeling disagreement), and a different but valid fix counts as a miss.

**Qwen judge: the reply against what support actually sent** (`voc_reco/evaluation/judge.py`)

The resolution text in your data reads like the reply support sent, so it is used as a reference reply. The judge compares the system's customer reply with it, action by action, in any language.

```text
python -m voc_reco judge --split test -n 200       -> work/eval/judge_test_<time>/judge.xlsx, metrics.json
(a person fills human_verdict for the 50 spot_check rows)
python -m voc_reco judge-agreement work/eval/judge_test_<time>/judge.xlsx
```

| Judge output per VoC | Meaning |
| --- | --- |
| fix\_match | same / partial / different / no\_fix\_in\_reference (the reference only acknowledged or asked for details) |
| valid\_alternative | For partial or different: could the system's fix still solve the complaint? |
| unsafe | Promised refunds or dates, invented facts, internal codes, blaming the customer, wrong product |
| missing | Key steps from the reference the reply lacks |
| score | 1–5 usefulness to this customer |

| Metric (`metrics.json`) | Use |
| --- | --- |
| same\_fix, same\_or\_partial | Main text-level quality numbers, over references that contain a fix |
| same\_or\_valid\_alternative | Credits valid fixes that code matching counts as misses |
| unsafe\_rate | Must be close to 0 before go-live; each case shows what to add to `forbidden_words` or `customer_steps` |
| by\_confidence | Whether "high" confidence really is better; sets how far auto-send can go |
| would\_auto\_send | Quality of the replies that would skip review (when `auto_send` is on) |

**Trusting the judge.** Qwen judging Qwen's own reply can be lenient. A person marks 50 random rows; `judge-agreement` reports raw agreement, Cohen's kappa and the confusion table. Use the judge's rates only when agreement is at least 0.8; otherwise tighten the `JUDGE` prompt in `core/prompts.py` and check again. Each judge run costs about 5 Qwen calls per VoC (4 for the reply, 1 for the judge): about 1,000 calls for 200 VoCs.

**Diagnosis guide**

| What you see | Likely reason | Fix |
| --- | --- | --- |
| Recall@15 < 85% | Summaries lose key details | Read summaries; adjust the prompt; check the reranker |
| Recall fine, top-3 low | Overlapping cause definitions | Confused pairs → sharpen `exclude` or merge; re-run check-taxonomy |
| Top-3 good, top-1 poor | Close causes ranked wrongly | Use the best weights from the grid |
| Cause right, resolution wrong | Playbook too general or noisy resolution labels | Check `playbook_level`; review that cause's resolution labels |
| One product much worse | Few rows or alias mismatch | Check `product_alias`; that product's taxonomy coverage |

## 12. Phase 9 – Rollout, feedback and maintenance

The service goes live in shadow mode first, and agent feedback becomes the long-term substitute for expert review. One weekly command keeps everything current; only new VoCs go to Qwen because labels and summaries are cached.

**Rollout stages**

1. **Shadow (2–4 weeks).** The existing system calls `/recommend` and stores results without showing them. Compare stored recommendations with what agents recorded.
2. **Assist, one product or market.** Switch the flag to `on`; agents see recommendations and send `/feedback`.
3. **Expand** product by product once accept rate ≥ 60% and hit@3 holds.

A fourth stage, **auto-send**, is optional: set `reply.auto_send: true` only after reviewers have sent most drafts unchanged for several weeks (`reply_action = sent_as_is` in `reco_feedback`). Even then, every reply with low or medium confidence, a new issue, missing `customer_steps` or a failed check still goes to review. `/feedback` records `reply_action` and `final_reply`, so edits show where `customer_steps` or the prompt need work.

**Feedback** (`reco_feedback`): `voc_id`, `agent_action` (accept / modify / reject), `final_cause_code`, `final_resolution_code`, `outcome` (resolved / reopened / escalated), `agent_comment`. Final codes chosen by agents are clean labels for the next weekly run. Once outcomes are recorded, add a success rate per playbook key and rank by share × success rate.

**Maintenance schedule**

| Cadence | Task | Command |
| --- | --- | --- |
| Weekly | New VoCs: extract, label, summarize, rebuild playbook, retrain the optional classifier (if enabled), upsert Qdrant, publish; then reload the service | `python -m voc_reco weekly` then `POST /reload` |
| Weekly | Review accept rate, new-issue rate and low-confidence share from `reco_predictions` and `reco_feedback` | SQL / dashboard |
| Monthly | Cluster VoCs flagged as new issues, name new codes, run checks, bump taxonomy version | `cluster`, `name`, `check-taxonomy`, `apply-taxonomy`, `label` |
| Quarterly | Re-evaluate on the latest quarter; re-tune weights and thresholds | `evaluate --split test` |

**Monitoring alerts**

- New-issue rate up more than 50% week on week: possible incident, app release or firmware rollout.
- A cause code above 3× its usual weekly volume: send it to the product team as an early incident signal.
- Accept rate below 60% for a product: check its alias mapping and taxonomy coverage.
- `/recommend` p95 latency or error rate rising: check Qwen server load and `llm.concurrency`.

**Governance**

- One person owns the taxonomy and approves every `apply-taxonomy` run.
- PII masking runs on every row before it reaches Qwen, embeddings or Qdrant.
- Taxonomy versions, prompts (`core/prompts.py`), `config.yaml` and evaluation reports are versioned together, so each recommendation can be traced to the setup that produced it (`taxonomy_version` is in every response).

## 13. Timeline, checklist and common pitfalls

With one analyst full time and no domain expert, the plan takes about 12 weeks: 8 to build and evaluate, then 4 in shadow mode. Three gates decide whether to move on, and all three are measured automatically.

```text
Twelve weeks: eight to build and evaluate, four in shadow mode
(week number from project start; one analyst full time, no domain expert)

Week                             1   2   3   4   5   6   7   8   9  10  11  12 
Phase 1     Clean data         [==]
Phase 2     Taxonomy               [======]<> Gate 1: taxonomy v1.0 applied
Phase 3     Label + checks                 [==]<> Gate 2: agreement >= 85%
Phases 4-5  Playbook, index                    [==]
Phases 6-7  Classify, service                      [======]
Phase 8     Evaluate, tune                                 [==]<> Gate 3: beats old RAG
Phase 9     Shadow run                                         [==============]

[===] phase duration    <> gate: review results before the next phase starts
```

If a gate fails, fix that phase before moving on. A taxonomy problem found late costs a re-run of labeling, playbook, index and evaluation.

**Checklist**

- [ ] Repository cloned and installed; `pytest -q` passes
- [ ] `config.yaml` filled; `sql/schema.sql` run; `doctor` all OK
- [ ] `extract` run; `data_profile.xlsx` read; alias maps filled; 50-row spot check of masking
- [ ] `cluster` + `name` + `apply-taxonomy` for cause and resolution (v1.0)
- [ ] `label cause` and `label resolution`; NEEDS\_REVIEW under 2% of rows
- [ ] `check-taxonomy` + `apply-taxonomy` repeated until agreement ≥ 85% (gates 1 and 2)
- [ ] `standard_steps` and approved customer\_steps filled for the 20 most used resolution codes; review-replies sheet (50 drafts) reviewed
- [ ] `summarize` + `playbook` + `index`; `playbook_review.xlsx` read
- [ ] `evaluate --split valid`; optional trained classifier kept or dropped (section 9); weights and thresholds updated in `config.yaml`; recall@15 ≥ 85%
- [ ] Current RAG answers exported for the test VoCs (`voc_id, answer`)
- [ ] `evaluate --split test --old-rag-file ...`; compare report run on 300 test VoCs; Revised RAG + Playbook beats Old RAG with p < 0.05 (gate 3); judge run on 200 test VoCs, 50 spot-checked, agreement at least 0.8, unsafe\_rate near 0
- [ ] `publish`; `serve` running; `/health` OK
- [ ] Existing system calls `/recommend` in shadow mode and stores results
- [ ] Weekly job scheduled (`weekly` + `/reload`)
- [ ] Feedback screen and `/feedback` call live for the first product

**Common pitfalls**

| Pitfall | Consequence | How the codebase or plan avoids it |
| --- | --- | --- |
| Ollama's small default context | Taxonomy prompts cut silently; random labels | `num_ctx` sent on every call (`llm.context_length`) |
| Qwen thinking mode on | Slow replies, broken JSON | Thinking disabled; `<think>` stripped; schema enforced |
| Building playbook or index from test rows | Scores look better than reality | Evaluation rebuilds the playbook from train and filters Qdrant on `split = train` |
| Different text at index and query time | Retrieval drops in production | Same `clean_text()` and summary prompt for both |
| Qwen invents a code or fix | Untested advice | Enum of allowed codes in every schema; unknown codes dropped in code |
| Product or market spelled differently in requests | Playbook falls back to the global level | Service applies the same alias maps |
| Changing codes without a version | Playbook mixes old and new meanings | `apply-taxonomy` bumps the version and remaps cached labels |
| Masking app versions or model numbers | Lost signal for device-specific causes | PII rules keep versions, model numbers and error codes (tested) |
| Calling `/recommend` while the agent waits | 5–15 s wait per VoC | Call on VoC creation, store the result |
| Writing to the existing Qdrant collection or VoC tables | Breaks the current system | Service uses only `reco_voc_cases` and `reco_*` tables |
