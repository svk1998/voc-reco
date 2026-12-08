"""Request shapes sent to vLLM / Ollama / reranker, and the Qdrant store against in-memory Qdrant."""
import numpy as np
import pytest

from voc_reco.clients import embed as embed_mod
from voc_reco.clients import llm
from voc_reco.clients import rerank as rerank_mod


@pytest.fixture
def captured(monkeypatch):
    calls = []

    def fake_post(url, body, api_key="", timeout=300, attempts=4):
        calls.append((url, body))
        if url.endswith("/v1/chat/completions"):
            return {"choices": [{"message": {"content": '<think></think>{"ok": true}'}}]}
        if url.endswith("/api/chat"):
            return {"message": {"content": '{"ok": true}'}}
        if url.endswith("/api/embed"):
            return {"embeddings": [[3.0, 4.0] for _ in body["input"]]}
        if url.endswith("/v1/rerank"):
            return {"results": [{"index": 1, "relevance_score": 0.2}, {"index": 0, "relevance_score": 0.9}]}
        raise AssertionError(url)

    monkeypatch.setattr(llm, "post_json", fake_post)
    monkeypatch.setattr(embed_mod, "post_json", fake_post)
    monkeypatch.setattr(rerank_mod, "post_json", fake_post)
    return calls


def test_vllm_request(captured, cfg):
    cfg["llm"].update(server="vllm", base_url="http://llm:8000/", model="Qwen3.6-35B")
    assert llm.chat_json("hi", schema={"type": "object"}) == {"ok": True}
    url, body = captured[0]
    assert url == "http://llm:8000/v1/chat/completions"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_ollama_request(captured, cfg):
    cfg["llm"].update(server="ollama", base_url="http://llm:11434", model="qwen3.6:35b", context_length=16384)
    assert llm.chat_json("hi", schema={"type": "object"}) == {"ok": True}
    url, body = captured[0]
    assert url == "http://llm:11434/api/chat"
    assert body["think"] is False and body["format"] == {"type": "object"}
    assert body["options"]["num_ctx"] == 16384 and body["stream"] is False


def test_embed_normalizes_and_batches(captured, cfg):
    cfg["embedding"].update(server="ollama", base_url="http://emb:11434", batch_size=2, query_prefix="query: ")
    v = embed_mod.embed(["a", "b", "c"], kind="query", progress=False)
    assert v.shape == (3, 2) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert len(captured) == 2 and captured[0][1]["input"] == ["query: a", "query: b"]


def test_rerank_sorts_and_can_be_disabled(captured, cfg):
    assert rerank_mod.rerank("q", ["a", "b"], 2) == [(0, 0.9), (1, 0.2)]
    cfg["reranker"]["enabled"] = False
    assert [i for i, _ in rerank_mod.rerank("q", ["a", "b", "c"], 2)] == [0, 1]


def test_qdrant_store_and_retriever(monkeypatch, cfg):
    qdrant_client = pytest.importorskip("qdrant_client")
    from voc_reco.clients import store
    from voc_reco.clients.sparse import avg_doc_len, doc_vector
    from voc_reco.online import retriever as retr_mod

    mem = qdrant_client.QdrantClient(":memory:")
    monkeypatch.setattr(store, "client", lambda: mem)
    cfg["retrieval"].update(k_dense=10, k_sparse=10, k_rerank=5, k_final=2)
    cfg["reranker"]["enabled"] = False

    docs = [("V1", [1.0, 0.0], "zigbee sensor offline after hub update", "hub", "kr", "train", "C_ZIGBEE"),
            ("V2", [0.9, 0.1], "zigbee motion sensor offline", "hub", "kr", "train", "C_ZIGBEE"),
            ("V3", [0.0, 1.0], "cannot login to home app", "app", "kr", "train", "C_LOGIN"),
            ("V4", [1.0, 0.0], "zigbee sensor offline test row", "hub", "kr", "test", "C_ZIGBEE")]
    avgdl = avg_doc_len([d[2] for d in docs])
    store.ensure_collection(2, recreate=True)
    store.upsert([(vid, np.array(vec) / np.linalg.norm(vec), doc_vector(text, avgdl),
                   {"voc_id": vid, "voc_summary": text, "product": p, "market": m, "split": s, "cause_code": c})
                  for vid, vec, text, p, m, s, c in docs])

    monkeypatch.setattr(retr_mod, "embed", lambda texts, kind="doc", progress=None: np.array([[1.0, 0.0]], dtype="float32"))
    neigh, best = retr_mod.Retriever(splits=("train",)).search("zigbee sensor offline", "", "hub", "kr")
    assert neigh["voc_id"].tolist() == ["V1", "V2"]          # V4 is a test row, V3 another product
    assert set(neigh["cause_code"]) == {"C_ZIGBEE"} and best == pytest.approx(1.0, abs=1e-4)

    neigh, _ = retr_mod.Retriever(splits=("train",)).search("zigbee sensor offline", "", "tv", "us")
    assert len(neigh) == 2                                     # no tv rows -> falls back to all products
