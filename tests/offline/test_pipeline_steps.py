"""Offline steps end to end with fakes: index, summarize, cluster, name, check-taxonomy, labeling, evaluate."""

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

from tests.helpers import master_rows, topic_embed, write_cause_taxonomy
from voc_reco.clients import store  # noqa: E402
from voc_reco.core import taxonomy as tx  # noqa: E402
from voc_reco.core import workspace as ws  # noqa: E402
from voc_reco.offline import check, cluster, index, label, name, summarize  # noqa: E402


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


def test_cluster_small_data_groups_by_meaning(cfg, monkeypatch):
    monkeypatch.setattr(cluster, "embed", topic_embed)
    ws.write(master_rows(), ws.CLEAN)
    out = cluster.run("cause")
    by_text = dict(zip(out["text"], out["cluster"]))
    assert by_text["zigbee pairing lost"] == by_text["zigbee hub dropped device"]
    assert by_text["wifi password changed"] != by_text["zigbee pairing lost"]
    assert ws.exists(ws.clusters_file("cause"))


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
