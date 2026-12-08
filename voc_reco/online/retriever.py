"""Hybrid search in Qdrant (dense + BM25, RRF fusion) + vLLM reranker."""
import pandas as pd

from voc_reco.clients import store
from voc_reco.clients.embed import embed
from voc_reco.clients.rerank import rerank
from voc_reco.clients.sparse import query_vector
from voc_reco.config import CFG


class Retriever:
    def __init__(self, splits=None):
        """splits=("train",) during evaluation; None in production (search all labeled VoCs)."""
        self.splits = splits

    def search(self, summary, voc_clean, product, market, k_final=None):
        """Returns (neighbours DataFrame best first, best cosine similarity to any stored VoC)."""
        R = CFG["retrieval"]
        k_final = k_final or R["k_final"]
        dense = embed([summary], kind="query", progress=False)[0]
        sparse = query_vector(f"{summary} {voc_clean}")

        cands = []
        for conds in ({"product": product, "market": market}, {"product": product}, {}):
            conds = {k: v for k, v in conds.items() if v}
            cands = store.hybrid_search(dense, sparse, store.make_filter(conds, self.splits),
                                        R["k_dense"], R["k_sparse"], R["k_rerank"])
            if len(cands) >= k_final:
                break
        best_sim = store.best_dense_score(dense, store.make_filter({}, self.splits))
        if not cands:
            return pd.DataFrame(columns=["voc_id", "cause_code", "resolution_code", "voc_summary", "score"]), best_sim
        ranked = rerank(summary, [c.get("voc_summary") or "" for c in cands], k_final)
        return pd.DataFrame([dict(cands[i], score=s) for i, s in ranked]), best_sim
