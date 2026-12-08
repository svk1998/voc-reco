"""Optional trained cause classifier: training, persistence, third signal, weight grid."""
import json

import numpy as np
import pandas as pd
import pytest

from voc_reco.online import trained_model as trained_mod
from voc_reco.evaluation.evaluate import tune_weights
from voc_reco.online.classifier import CauseClassifier, combine, signal_weights
from voc_reco.offline.train_classifier import topk_accuracy, train
from voc_reco.online.trained_model import TrainedCauseModel, load_for, model_path

TAX = pd.DataFrame({"code": ["C_ZIGBEE", "C_LOGIN", "C_ROUTINE", "CAUSE_UNKNOWN", "CAUSE_OTHER"],
                    "category": ["PROTOCOL", "ACCOUNT", "AUTOMATION", "GENERAL", "GENERAL"],
                    "definition": ["zigbee", "login", "routine", "unknown", "other"], "exclude": [""] * 5,
                    "taxonomy_version": ["v1.0"] * 5})
WORDS = {"zigbee": 0, "login": 1, "routine": 2}


def fake_embed(texts, kind="doc", progress=None):
    """Deterministic 4-d vectors: one axis per topic word plus noise."""
    rng = np.random.default_rng(0)
    out = []
    for t in texts:
        v = rng.normal(0, 0.05, 4)
        for word, axis in WORDS.items():
            if word in t:
                v[axis] += 1
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype="float32")


def training_rows(n=15, split="train"):
    rows = []
    for code, word in (("C_ZIGBEE", "zigbee"), ("C_LOGIN", "login"), ("C_ROUTINE", "routine")):
        for i in range(n):
            rows.append({"voc_id": f"{code}{i}{split}", "cause_code": code, "voc_summary": f"Issue: {word} problem {i}",
                         "product": "hub" if code == "C_ZIGBEE" else "app", "market": "kr", "device_type": "",
                         "os": "android", "split": split, "taxonomy_version": "v1.0"})
    rows += [{"voc_id": "rare", "cause_code": "C_RARE", "voc_summary": "Issue: rare", "product": "app",
              "market": "kr", "split": split}]
    rows += [{"voc_id": f"u{i}", "cause_code": "CAUSE_UNKNOWN", "voc_summary": "Issue: ?", "product": "app",
              "market": "kr", "split": split} for i in range(20)]
    return pd.DataFrame(rows)


def test_train_predict_save_load(tmp_path):
    model = train(training_rows(), embed_fn=fake_embed)
    assert set(model.classes) == {"C_ZIGBEE", "C_LOGIN", "C_ROUTINE"}       # rare + UNKNOWN left out
    assert model.meta["dropped_codes"] == ["C_RARE"] and model.meta["taxonomy_version"] == "v1.0"

    preds = model.predict_many(fake_embed(["zigbee sensor offline"]),
                               pd.DataFrame([{"product": "hub", "market": "kr", "device_type": "Smart Hub"}]))
    assert list(preds[0])[0] == "C_ZIGBEE" and abs(sum(preds[0].values()) - 1) < 1e-6

    path = tmp_path / "m.joblib"
    model.save(path)
    again = TrainedCauseModel.load(path)
    assert again.classes == model.classes and again.meta == model.meta

    top1, top3, n = topk_accuracy(model, training_rows(5, "valid"), embed_fn=fake_embed)
    assert n == 15 and top1 > 0.9 and top3 == 1.0


def test_train_needs_two_codes():
    with pytest.raises(ValueError):
        train(training_rows()[lambda d: d.cause_code == "C_LOGIN"], embed_fn=fake_embed)


def test_signal_weights_rescale_available_signals():
    cfg = {"w_llm": 0.6, "w_knn": 0.4, "w_clf": 0.3}
    assert signal_weights(cfg, True, True, False) == pytest.approx({"llm": 0.6, "knn": 0.4, "clf": 0.0})
    w = signal_weights(cfg, True, True, True)
    assert sum(w.values()) == pytest.approx(1) and w["clf"] == pytest.approx(0.3 / 1.3)
    assert signal_weights(cfg, False, False, True) == pytest.approx({"llm": 0, "knn": 0, "clf": 1})


def test_combine_with_three_signals():
    ranked = combine({"A": 0.5}, {"B": 1.0}, 0.3, 0.3, clf={"C": 0.9, "A": 0.1}, w_clf=0.4)
    assert [c for c, _ in ranked] == ["C", "B", "A"]


class FixedModel:
    meta = {"scope": "train"}

    def __init__(self, probs):
        self.probs = probs

    def predict(self, summary, product, market, context=None, top=5):
        return self.probs


def neighbours(codes):
    return pd.DataFrame({"voc_id": [f"V{i}" for i in range(len(codes))], "cause_code": codes,
                         "voc_summary": ["s"] * len(codes)})


def test_classifier_uses_trained_model_and_drops_unknown_codes(cfg):
    cfg["classify"].update(w_llm=0.6, w_knn=0.4, w_clf=0.3)
    model = FixedModel({"C_ROUTINE": 0.8, "C_RETIRED": 0.15, "CAUSE_UNKNOWN": 0.05})
    out = CauseClassifier(TAX, llm_fn=None, trained=model).classify(
        "v", "s", "app", "kr", {}, neighbours(["C_LOGIN"]), best_sim=0.9, use_llm=False)
    assert out["clf_scores"] == {"C_ROUTINE": 0.8}
    assert out["weights"] == pytest.approx({"llm": 0.0, "knn": 0.4 / 0.7, "clf": 0.3 / 0.7})
    assert [c["code"] for c in out["causes"]] == ["C_LOGIN", "C_ROUTINE"]
    assert out["causes"][1]["reason"] == "trained classifier"


def test_use_llm_false_skips_qwen(cfg):
    def must_not_call(prompt, schema=None):
        raise AssertionError("Qwen called")
    cfg["classify"]["use_llm"] = False
    out = CauseClassifier(TAX, llm_fn=must_not_call, trained=FixedModel({"C_ZIGBEE": 0.9})).classify(
        "v", "s", "hub", "kr", {}, neighbours(["C_ZIGBEE", "C_LOGIN"]), best_sim=0.9)
    assert out["causes"][0]["code"] == "C_ZIGBEE" and out["llm_scores"] == {}


def test_disabled_model_changes_nothing(cfg):
    def fake_llm(prompt, schema=None):
        return {"causes": [{"code": "C_LOGIN", "confidence": 0.7, "reason": "r"}]}
    out = CauseClassifier(TAX, llm_fn=fake_llm).classify("v", "s", "app", "kr", {}, neighbours(["C_LOGIN"]), 0.9)
    assert out["clf_scores"] == {} and out["causes"][0]["score"] == pytest.approx(0.6 * 0.7 + 0.4 * 1.0)


def test_weight_grid_three_way():
    ev = pd.DataFrame({"gold_cause": ["A", "B"],
                       "llm_scores": [json.dumps({"B": 0.9}), json.dumps({"B": 0.9})],
                       "knn_scores": [json.dumps({"B": 1.0}), json.dumps({"B": 1.0})],
                       "clf_scores": [json.dumps({"A": 1.0}), json.dumps({"A": 0.1})]})
    grid = tune_weights(ev)
    assert len(grid) == 66 and set(grid.columns) >= {"w_llm", "w_knn", "w_clf", "top1", "top3"}
    best = grid.sort_values("top1", ascending=False).iloc[0]
    assert best.top1 == 1.0
    two_way = tune_weights(ev.assign(clf_scores=["{}", "{}"]))
    assert len(two_way) == 11 and (two_way["w_clf"] == 0).all()


def test_load_for_respects_enabled_and_scope(cfg, monkeypatch):
    pytest.importorskip("pyarrow")
    assert load_for("service") is None                       # disabled by default
    cfg["trained_classifier"]["enabled"] = True
    assert load_for("evaluate") is None                      # enabled but not trained

    model = train(training_rows(), embed_fn=fake_embed)
    model.meta["scope"] = "all"
    model.save(model_path("all"))
    assert load_for("service") is not None
    assert load_for("evaluate") is None                      # never evaluate with the all-rows model


def test_train_classifier_command(cfg, monkeypatch):
    pytest.importorskip("pyarrow")
    from voc_reco.core import workspace as ws
    from voc_reco.offline import train_classifier

    ws.write(pd.concat([training_rows(), training_rows(5, "valid")], ignore_index=True), ws.MASTER)
    monkeypatch.setattr(train_classifier, "embed", fake_embed)
    model = train_classifier.run("train")
    assert model.meta["scope"] == "train" and model.meta["valid_rows"] == 15 and model.meta["valid_top1"] > 0.9
    assert model_path("train").exists()
