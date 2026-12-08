"""Phase 5b: load labeled VoCs into the Qdrant collection.

All labeled rows are indexed with `split` in the payload. Evaluation searches
split=train only; production searches everything.
"""
import logging

import pandas as pd
from tqdm import tqdm

from voc_reco.clients import store
from voc_reco.clients.embed import embed
from voc_reco.clients.sparse import avg_doc_len, doc_vector
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.text import context_fields

log = logging.getLogger(__name__)
BATCH = 256


def _clean(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return int(v) if isinstance(v, float) and v.is_integer() else v


def payload(r: dict) -> dict:
    keys = ["voc_id", "product", "market", "year", "split", "cause_code", "resolution_code",
            "resolution_code_2", "voc_summary", "dup_group", "taxonomy_version"] + context_fields()
    p = {k: _clean(r.get(k)) for k in keys if k in r}
    p["voc_text"] = str(r.get("voc_clean", ""))[:1000]
    return p


def run(recreate=True):
    m = ws.read(ws.MASTER)
    m = m[m["voc_summary"].notna() & m["cause_code"].notna() & (m["cause_code"] != tx.NEEDS_REVIEW)].reset_index(drop=True)
    if m.empty:
        raise RuntimeError("no rows with summary and cause_code; run label and summarize first")
    bm25_text = (m["voc_summary"] + " " + m["voc_clean"]).tolist()
    avgdl = avg_doc_len(bm25_text)
    vecs = embed(m["voc_summary"].tolist())
    store.ensure_collection(vecs.shape[1], recreate=recreate)

    records = m.to_dict("records")
    for start in tqdm(range(0, len(m), BATCH), desc="qdrant upsert"):
        store.upsert([(r["voc_id"], vecs[start + i], doc_vector(bm25_text[start + i], avgdl), payload(r))
                      for i, r in enumerate(records[start:start + BATCH])])
    log.info("indexed %d VoCs into %s", len(m), store.collection())
