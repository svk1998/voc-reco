"""Offline steps end to end with fakes: index, summarize, cluster, name, check-taxonomy, labeling, evaluate."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

from voc_reco.clients import store  # noqa: E402
from voc_reco.core import taxonomy as tx  # noqa: E402
from voc_reco.core import workspace as ws  # noqa: E402
from voc_reco.core.contracts import Cause, CustomerReply, Recommendation, RecommendationResult  # noqa: E402
from voc_reco.offline import check, cluster, index, label, name, summarize  # noqa: E402

TOPICS = {"zigbee": 0, "wifi": 1, "login": 2, "routine": 3}


def topic_embed(texts, kind="doc", progress=None):
    """Unit vectors by topic word, so same-topic texts are near-identical."""
    out = []
    for t in texts:
        v = np.full(len(TOPICS), 0.01)
        for word, axis in TOPICS.items():
            if word in str(t).lower():
                v[axis] += 1
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype="float32")


def master_rows():
    rows = []
    specs = [("CAUSE_ZIGBEE", "zigbee pairing lost", [("RES_REPAIR", 20), ("RES_RESET", 10)]),
             ("CAUSE_ZIGBEE_HUB", "zigbee hub dropped device", [("RES_REPAIR", 19), ("RES_RESET", 11)]),
             ("CAUSE_WIFI", "wifi password changed", [("RES_RECONNECT", 40)]),
             ("CAUSE_LOGIN", "login token expired", [("RES_RELOGIN", 3)])]
    i = 0
    for cause, text, fixes in specs:
        for res, n in fixes:
            for _ in range(n):
                year = 2025 if i % 3 == 0 else 2026
                rows.append({"voc_id": f"V{i}", "year": year, "created_at": pd.Timestamp(f"{year}-0{1 + i % 9}-15"),
                             "product": "hub", "market": "kr", "voc_text": f"{text} #{i}", "voc_clean": f"{text} #{i}",
                             "cause_text": text, "cause_clean": text, "resolution_text": res.lower(),
                             "resolution_clean": res.lower(), "dup_group": f"V{i}", "cause_code": cause,
                             "resolution_code": res, "resolution_code_2": None, "voc_summary": f"Issue: {text}",
                             "taxonomy_version": "v1.0", "device_type": "Smart Hub"})
                i += 1
    df = pd.DataFrame(rows)
    df["split"] = np.where(df.index % 5 == 0, "valid", "train")
    return df


def write_cause_taxonomy():
    codes = ["CAUSE_ZIGBEE", "CAUSE_ZIGBEE_HUB", "CAUSE_WIFI", "CAUSE_LOGIN", "CAUSE_UNKNOWN", "CAUSE_OTHER"]
    ws.write(pd.DataFrame({"code": codes, "category": ["P", "P", "C", "A", "G", "G"], "name": codes,
                           "definition": ["zigbee pairing lost", "zigbee hub dropped", "wifi password", "login token",
                                          "unknown", "other"],
                           "include": "", "exclude": "", "n_rows": 1, "taxonomy_version": "v1.0"}),
             ws.taxonomy_file("cause"))


# ---------- index ----------

def test_index_loads_labeled_rows_into_qdrant(cfg, monkeypatch):
    qdrant_client = pytest.importorskip("qdrant_client")
    mem = qdrant_client.QdrantClient(":memory:")
    monkeypatch.setattr(store, "client", lambda: mem)
    monkeypatch.setattr(index, "embed", topic_embed)
    m = master_rows()
    m.loc[0, "cause_code"] = tx.NEEDS_REVIEW
    m.loc[1, "voc_summary"] = None
    ws.write(m, ws.MASTER)
    index.run(recreate=True)
    assert mem.count(store.collection()).count == len(m) - 2
    point = mem.retrieve(store.collection(), [store.point_id("V5")], with_payload=True)[0]
    assert point.payload["cause_code"] == "CAUSE_ZIGBEE" and point.payload["device_type"] == "Smart Hub"


def test_index_needs_summaries(cfg):
    ws.write(master_rows().assign(voc_summary=None), ws.MASTER)
    with pytest.raises(RuntimeError, match="summarize"):
        index.run()


# ---------- summarize ----------

def test_summarize_is_cached_and_resumes(cfg, monkeypatch):
    calls = []

    def fake(items, batch_size=10):
        calls.append(len(items))
        return [f"S: {text}" for text, _ in items]
    monkeypatch.setattr(summarize, "summarize_items", fake)
    clean = master_rows().drop(columns=["voc_summary", "cause_code", "resolution_code", "split"])
    ws.write(clean, ws.CLEAN)
    summarize.run()
    assert calls == [len(clean)]
    assert ws.read(ws.MASTER)["voc_summary"].str.startswith("S: ").all()
    summarize.run()
    assert calls == [len(clean)]                                # nothing new to summarize
    clean.loc[0, "voc_clean"] = "zigbee pairing lost again"
    ws.write(clean, ws.CLEAN)
    summarize.run()
    assert calls == [len(clean), 1]                             # only the changed row


# ---------- cluster ----------

def test_cluster_small_data_groups_by_meaning(cfg, monkeypatch):
    monkeypatch.setattr(cluster, "embed", topic_embed)
    ws.write(master_rows(), ws.CLEAN)
    out = cluster.run("cause")
    by_text = dict(zip(out["text"], out["cluster"]))
    assert by_text["zigbee pairing lost"] == by_text["zigbee hub dropped device"]
    assert by_text["wifi password changed"] != by_text["zigbee pairing lost"]
    assert ws.exists(ws.clusters_file("cause"))


# ---------- name ----------

def test_name_builds_a_draft_with_merges_and_catch_alls(cfg, monkeypatch):
    ws.write(pd.DataFrame({"text": ["zigbee pairing lost", "zigbee hub dropped device", "wifi password changed"],
                           "n": [30, 20, 40], "cluster": [0, 1, 2]}), ws.clusters_file("cause"))

    def fake_map(prompts, schema=None, desc=None, **kw):
        if schema is name.NAME_SCHEMA:
            out = []
            for p in prompts:
                text = p.split("(frequency in brackets):")[1].split("Propose ONE")[0]
                code = "zigbee pairing lost" if "pairing" in text else "zigbee hub drop" if "hub" in text else "wifi pwd"
                out.append({"code": code, "name": code, "definition": code, "include": "", "exclude": "",
                            "is_coherent": True, "note": ""})
            return out
        return [{"same": True, "reason": "both zigbee"} for _ in prompts]
    monkeypatch.setattr(name, "map_json", fake_map)
    monkeypatch.setattr(name, "chat_json", lambda prompt, schema=None, **kw: {"categories": [
        {"category": "protocol", "codes": ["CAUSE_ZIGBEE_PAIRING_LOST", "CAUSE_ZIGBEE_HUB_DROP"]},
        {"category": "connectivity", "codes": ["CAUSE_WIFI_PWD"]}]})
    monkeypatch.setattr(name, "embed", topic_embed)
    draft = name.run("cause").set_index("code")
    assert {"CAUSE_ZIGBEE_PAIRING_LOST", "CAUSE_ZIGBEE_HUB_DROP", "CAUSE_WIFI_PWD",
            "CAUSE_UNKNOWN", "CAUSE_OTHER"} <= set(draft.index)
    assert draft.at["CAUSE_ZIGBEE_HUB_DROP", "action"] == "merge"
    assert draft.at["CAUSE_ZIGBEE_HUB_DROP", "merge_into"] == "CAUSE_ZIGBEE_PAIRING_LOST"
    assert draft.at["CAUSE_WIFI_PWD", "category"] == "CONNECTIVITY"
    assert ws.exists(ws.draft_file("cause"))


# ---------- check-taxonomy ----------

def test_check_taxonomy_suggests_merges_without_experts(cfg, monkeypatch):
    master = master_rows()
    ws.write(master, ws.MASTER)
    write_cause_taxonomy()
    code_of = dict(zip(master["cause_clean"].str.lower(), master["cause_code"]))

    def fake_label(texts, field, tax, batch_size=None, shuffle_seed=None):
        return [{"code": "CAUSE_OTHER" if "login" in t else code_of[t], "code_2": None, "confidence": 0.9}
                for t in texts]
    monkeypatch.setattr(check, "label_texts", fake_label)
    monkeypatch.setattr(check, "map_json", lambda prompts, schema=None, desc=None: [{"same": True, "reason": "r"}
                                                                                    for _ in prompts])
    monkeypatch.setattr(check, "chat_json", lambda prompt, schema=None, **kw: {
        "overlaps": [{"a": "CAUSE_ZIGBEE", "b": "CAUSE_ZIGBEE_HUB", "why": "same symptom"}], "vague": []})
    monkeypatch.setattr(check, "embed", topic_embed)

    agreement = check.run("cause")
    assert 0 < agreement < 1                                   # the login text was labeled differently
    draft = ws.read(ws.draft_file("cause")).set_index("code")
    assert draft.at["CAUSE_ZIGBEE_HUB", "action"] == "merge" and draft.at["CAUSE_ZIGBEE_HUB", "merge_into"] == "CAUSE_ZIGBEE"
    assert draft.at["CAUSE_LOGIN", "action"] == "merge"         # only 3 rows -> nearest definition
    report = pd.read_excel(ws.wpath("taxonomy_check_cause.xlsx"), sheet_name=None)
    assert {"summary", "codes", "merge_candidates", "critic_overlaps", "double_label_sample"} <= set(report)


# ---------- labeling ----------

def test_label_texts_retries_and_marks_failures(cfg, monkeypatch):
    tax = pd.DataFrame({"code": ["CAUSE_A", "CAUSE_B", "CAUSE_UNKNOWN", "CAUSE_OTHER"], "definition": "d",
                        "exclude": "", "taxonomy_version": "v1.0"})
    calls = []

    def fake_map(prompts, schema=None, desc=None, **kw):
        calls.append(len(prompts))
        out = []
        for p in prompts:
            texts = [line.split(". ", 1)[1] for line in p.split("Texts:\n")[1].split("\n\nReturn")[0].splitlines()]
            if len(calls) == 1:                                  # first pass: one invalid, one missing
                items = [{"i": 1, "code": "CAUSE_MADE_UP", "confidence": 0.9}]
                items += [{"i": i, "code": "CAUSE_A", "confidence": 0.8} for i in range(3, len(texts) + 1)]
            else:                                                # retry: "bad" stays invalid
                items = [{"i": i, "code": "CAUSE_NOPE" if t == "bad" else "CAUSE_B", "confidence": 0.7}
                         for i, t in enumerate(texts, 1)]
            out.append({"items": items})
        return out
    monkeypatch.setattr(label, "map_json", fake_map)
    out = label.label_texts(["bad", "missing", "a", "a2"], "cause", tax, batch_size=10)
    assert [o["code"] for o in out] == [tx.NEEDS_REVIEW, "CAUSE_B", "CAUSE_A", "CAUSE_A"]
    assert calls == [1, 1]


# ---------- evaluate / review-replies ----------

class FakeRetriever:
    def search(self, summary, voc_clean, product, market, k_final=None):
        code = "CAUSE_WIFI" if "wifi" in summary else "CAUSE_ZIGBEE"
        return pd.DataFrame({"voc_id": ["T1", "T2"], "cause_code": [code, code],
                             "resolution_code": ["R", "R"], "voc_summary": ["s", "s"], "score": [0.9, 0.8]}), 0.9


def test_evaluate_run_writes_metrics(cfg):
    cfg["classify"]["use_llm"] = False                          # neighbour vote only, no LLM
    ws.write(master_rows(), ws.MASTER)
    write_cause_taxonomy()
    metrics = evaluate_run(cfg)
    assert metrics["rows"] > 0 and metrics["retrieval_recall@15"] > 0.5
    assert metrics["res_hit@3 (B3)"] >= metrics["res_hit@3 product+market (B1)"]
    folder = next(ws.work_dir().glob("eval/valid_*"))
    assert json.loads((folder / "metrics.json").read_text())["split"] == "valid"
    sheets = pd.read_excel(folder / "analysis.xlsx", sheet_name=None)
    assert {"weight_grid", "calibration", "confused_pairs", "by_product"} <= set(sheets)


def evaluate_run(cfg):
    from voc_reco.evaluation import evaluate
    return evaluate.run("valid", n=50, retriever=FakeRetriever())


def test_review_replies_sheet(cfg):
    from voc_reco.evaluation import evaluate

    class Reco:
        def recommend(self, voc_text, product, market, context=None):
            return RecommendationResult(causes=[Cause(code="CAUSE_WIFI", score=0.8)],
                                        recommendations=[Recommendation(resolution_code="RES_RECONNECT")],
                                        confidence="medium",
                                        customer_reply=CustomerReply(text="Please reconnect.",
                                                                     review_reasons=["confidence medium"]))
    ws.write(master_rows(), ws.MASTER)
    sheet = pd.read_excel(evaluate.review_replies("valid", n=5, recommender=Reco()))
    assert len(sheet) == 5 and (sheet["reply"] == "Please reconnect.").all()
    assert (sheet["review_reasons"] == "confidence medium").all()
