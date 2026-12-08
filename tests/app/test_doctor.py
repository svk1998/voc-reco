"""CLI dispatch, doctor checks, and every prompt template formatting cleanly."""
import types

import numpy as np
import pytest

from voc_reco.app import doctor


@pytest.fixture
def healthy(cfg, monkeypatch):
    from voc_reco.clients import embed, llm, rerank, store
    cfg["source"]["file"] = "voc.csv"                          # skip the MySQL check
    cfg["llm"].update(server="vllm", model="LLM_MODEL_NAME")

    def fake_get(url, api_key="", timeout=10):
        if url.endswith("/api/tags"):
            raise OSError("not ollama")
        return {"data": [{"id": "LLM_MODEL_NAME"}]}
    monkeypatch.setattr(doctor, "get_json", fake_get)
    monkeypatch.setattr(llm, "chat_json", lambda prompt, schema=None: {"ok": True})
    monkeypatch.setattr(embed, "embed", lambda texts, kind="doc", progress=None: np.ones((1, 4), dtype="float32"))
    monkeypatch.setattr(rerank, "rerank", lambda q, docs, n: [(0, 0.9), (1, 0.1)])
    collections = types.SimpleNamespace(collections=[types.SimpleNamespace(name="reco_voc_cases")])
    monkeypatch.setattr(store, "client", lambda: types.SimpleNamespace(get_collections=lambda: collections))
    return embed


def test_doctor_all_ok(healthy, capsys):
    assert doctor.run() is True
    out = capsys.readouterr().out
    assert "[ OK ] LLM server: vllm" in out and "dimension 4" in out and "all checks passed" in out
    assert "[FAIL]" not in out


def test_doctor_reports_failures_and_wrong_settings(healthy, cfg, monkeypatch, capsys):
    cfg["llm"].update(server="ollama", model="other")
    monkeypatch.setattr(healthy, "embed", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("embedding down")))
    assert doctor.run() is False
    out = capsys.readouterr().out
    assert "set llm.server: vllm" in out and "llm.model not in" in out
    assert "[FAIL] Embeddings: embedding down" in out and "fix the failed checks" in out


def test_doctor_detects_ollama(cfg, monkeypatch):
    monkeypatch.setattr(doctor, "get_json", lambda url, api_key="", timeout=10: {"models": [{"name": "qwen:latest"}]})
    assert doctor.detect_llm_server("http://llm") == [("ollama", ["qwen:latest"])]
