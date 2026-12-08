"""Embeddings from Ollama (/api/embed) or an OpenAI-compatible server (/v1/embeddings)."""
import numpy as np
from tqdm import tqdm

from voc_reco.config import CFG
from voc_reco.clients.net import post_json


def _call(batch):
    c = CFG["embedding"]
    base = c["base_url"].rstrip("/")
    if c["server"] == "ollama":
        return post_json(f"{base}/api/embed", {"model": c["model"], "input": batch})["embeddings"]
    reply = post_json(f"{base}/v1/embeddings", {"model": c["model"], "input": batch}, c.get("api_key", ""))
    return [d["embedding"] for d in sorted(reply["data"], key=lambda d: d["index"])]


def embed(texts, kind="doc", progress=None):
    """Unit-length float32 vectors, so dot product = cosine similarity."""
    c = CFG["embedding"]
    prefix = c.get("query_prefix" if kind == "query" else "doc_prefix", "") or ""
    texts = [prefix + (t or " ") for t in texts]
    size = c.get("batch_size", 64)
    batches = range(0, len(texts), size)
    if progress is None:
        progress = len(texts) > size
    vecs = []
    for start in tqdm(batches, desc="embed", disable=not progress):
        vecs.extend(_call(texts[start:start + size]))
    arr = np.asarray(vecs, dtype="float32")
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)
