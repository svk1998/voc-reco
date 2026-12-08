"""Comparison of old RAG / old search + playbook / new RAG + playbook."""
import numpy as np
import pandas as pd
import pytest

from voc_reco.evaluation import compare
from voc_reco.core import workspace as ws
from voc_reco.evaluation.compare import OldSearchRetriever, bootstrap_ci, fill, get_path, mcnemar


def test_fill_keeps_types_and_formats_strings():
    body = {"q": "{voc_text}", "k": "{top_k}", "meta": {"pm": "{product}/{market}"}, "list": ["{voc_id}"],
            "unknown": "{nope}"}
    out = fill(body, {"voc_text": "hub offline", "top_k": 15, "product": "hub", "market": "kr", "voc_id": "7"})
    assert out == {"q": "hub offline", "k": 15, "meta": {"pm": "hub/kr"}, "list": ["7"], "unknown": "{nope}"}


def test_get_path():
    reply = {"data": {"answer": "Re-pair", "hits": [{"id": 1}, {"id": 2}]}}
    assert get_path(reply, "data.answer") == "Re-pair"
    assert get_path(reply, "data.hits.1.id") == 2
    assert get_path(reply, "") == reply
    assert get_path(reply, "data.missing.x") is None and get_path(reply, "data.hits.9") is None


def test_stats_helpers():
    mean, lo, hi = bootstrap_ci([True] * 80 + [False] * 20)
    assert mean == pytest.approx(0.8) and lo < 0.8 < hi
    assert bootstrap_ci([]) == (None, None, None)
    new_only, old_only, p = mcnemar([False] * 30 + [True] * 10, [True] * 30 + [True] * 10)
    assert (new_only, old_only) == (30, 0) and p < 0.001
    assert mcnemar([True, False], [True, False])[2] == 1.0


def master_rows():
    rows = []
    for i in range(6):
        rows.append({"voc_id": f"T{i}", "split": "train", "voc_clean": f"zigbee sensor offline {i}",
                     "voc_summary": f"Issue: zigbee offline {i}", "cause_code": "C_ZIGBEE",
                     "resolution_code": "RES_REPAIR", "resolution_code_2": None, "product": "hub", "market": "kr",
                     "year": 2026, "resolution_clean": "Please re-pair the sensor", "voc_text": f"zigbee sensor offline {i}"})
    for i in range(4):
        zig = i % 2 == 0
        rows.append({"voc_id": f"X{i}", "split": "test", "voc_clean": "zigbee sensor offline" if zig else "app crash on login",
                     "voc_summary": None, "cause_code": "C_ZIGBEE" if zig else "C_LOGIN",
                     "resolution_code": "RES_REPAIR" if zig else "RES_RELOGIN", "resolution_code_2": None,
                     "product": "hub", "market": "kr", "year": 2026,
                     "resolution_clean": "Please re-pair the sensor" if zig else "Please log in again",
                     "voc_text": "zigbee sensor offline" if zig else "app crash on login"})
    return pd.DataFrame(rows)


def test_old_search_retriever_keeps_only_labeled_train_rows(monkeypatch, cfg):
    hits = {"results": [{"voc_id": "X0", "text": "zigbee sensor offline", "score": 0.99},   # test row: dropped
                        {"voc_id": "T1", "score": 0.9},                                      # id match
                        {"voc_id": None, "text": "Zigbee sensor offline 2", "score": 0.8},   # text match
                        {"voc_id": "nope", "text": "never seen", "score": 0.7}]}             # unknown: dropped
    monkeypatch.setattr(compare, "call_endpoint", lambda c, values: (hits, 0.1))
    c = {"url": "http://old", "hits_path": "results", "id_field": "voc_id", "text_field": "text",
         "score_field": "score", "score_is_cosine": True}
    r = OldSearchRetriever(c, master_rows())
    neigh, best = r.search("s", "zigbee sensor offline", "hub", "kr")
    assert neigh["voc_id"].tolist() == ["T1", "T2"] and set(neigh["cause_code"]) == {"C_ZIGBEE"}
    assert best == pytest.approx(0.9) and r.stats == {"queries": 1, "hits": 4, "matched": 2}
    c["score_is_cosine"] = False
    assert OldSearchRetriever(c, master_rows()).search("s", "x", "hub", "kr")[1] == 1.0


class OldRag:
    def recommend(self, values):
        if "zigbee" in values["voc_text"]:
            return "Please re-pair the sensor", 0.5                 # identical to the reference -> leak suspect
        return "Please reinstall the app", 0.5


class Reco:
    def __init__(self, good):
        self.good = good

    def recommend(self, voc_text, product, market, context=None):
        zig = "zigbee" in voc_text
        right = zig or self.good
        code = ("RES_REPAIR" if zig else "RES_RELOGIN") if right else "RES_REINSTALL"
        return {"recommendations": [{"resolution_code": code, "title": "t", "steps": []}],
                "causes": [{"code": "C_ZIGBEE" if zig else ("C_LOGIN" if right else "C_APP"), "score": 0.9}],
                "retrieved": [{"voc_id": "T1", "cause_code": "C_ZIGBEE" if zig else "C_LOGIN"}],
                "customer_reply": {"text": "Please re-pair the sensor." if zig else
                                   ("Please log in again." if right else "Please reinstall the app.")},
                "confidence": "high"}


def fake_label(texts, field, tax, **kw):
    return [{"code": "RES_REPAIR" if "re-pair" in t else "RES_REINSTALL", "code_2": None, "confidence": 1} for t in texts]


def fake_embed(texts, kind="doc", progress=None):
    def vec(t):
        t = t.lower()
        return [1.0, 0, 0] if "re-pair the sensor" in t else [0, 1.0, 0] if "reinstall" in t else [0, 0, 1.0]
    return np.array([vec(t) for t in texts])


def fake_judge(prompt, schema=None):
    ref = prompt.split("REFERENCE reply")[1].split("CANDIDATE reply")[0]
    cand = prompt.split("CANDIDATE reply")[1]
    same = ("re-pair" in ref and "re-pair" in cand) or ("log in" in ref and "log in" in cand)
    return {"fix_match": "same" if same else "different", "valid_alternative": False, "unsafe": [],
            "missing": [], "score": 5 if same else 1, "reason": "r"}


def test_compare_run_writes_report(cfg, monkeypatch):
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    ws.write(master_rows(), ws.MASTER)
    taxes = {"cause": pd.DataFrame({"code": ["C_ZIGBEE"], "taxonomy_version": ["v1.0"]}),
             "resolution": pd.DataFrame({"code": ["RES_REPAIR"], "taxonomy_version": ["v1.0"]})}
    monkeypatch.setattr(compare.tx, "load", lambda field, source="work": taxes[field])
    out = compare.run("test", n=4, variants={"A": OldRag(), "B": Reco(good=False), "C": Reco(good=True)},
                      llm_fn=fake_judge, label_fn=fake_label, embed_fn=fake_embed)
    m = out["metrics"]
    assert m["C"]["hit@1"][0] == 1.0 and m["B"]["hit@1"][0] == 0.5 and m["A"]["hit@2"][0] == 0.5
    assert m["A"]["hit@3"] == (None, None, None)
    assert m["A_without_leak_suspects"]["rows"] == 2 and m["A_without_leak_suspects"]["hit@2"][0] == 0.0
    assert m["C"]["judge"]["same_fix"] == 1.0 and m["B"]["judge"]["same_fix"] == 0.5
    assert m["C"]["retrieval_recall@15"][0] == 1.0
    text = next(ws.work_dir().glob("eval/compare_test_*/report.md")).read_text(encoding="utf-8")
    assert "Revised RAG + Playbook" in text and "Paired tests" in text and "leak suspects removed" in text
    assert any(t["metric"] == "resolution hit@2" and t["comparison"].startswith("Revised RAG") for t in out["tests"])
    assert next(ws.work_dir().glob("eval/compare_test_*/rows.xlsx")).exists()
