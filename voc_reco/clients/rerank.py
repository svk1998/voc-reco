"""Cross-encoder reranker served by vLLM (/v1/rerank)."""
from voc_reco.config import CFG
from voc_reco.clients.net import post_json


def rerank(query, docs, top_n):
    """Return [(doc_index, score)] best first. Without a reranker, keeps the input order."""
    c = CFG["reranker"]
    if not docs:
        return []
    if not c.get("enabled", True):
        return [(i, 1.0 / (i + 1)) for i in range(min(top_n, len(docs)))]
    body = {"model": c["model"], "query": query, "documents": list(docs), "top_n": top_n}
    reply = post_json(c["base_url"].rstrip("/") + "/v1/rerank", body, c.get("api_key", ""), timeout=60)
    results = sorted(reply["results"], key=lambda r: -r["relevance_score"])
    return [(r["index"], float(r["relevance_score"])) for r in results[:top_n]]
