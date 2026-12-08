import pandas as pd
import pytest

from voc_reco.llm import LLMError
from voc_reco.offline.playbook import build
from voc_reco.online.classifier import CauseClassifier, combine, is_new_issue, knn_vote, restrict_taxonomy
from voc_reco.online.recommender import Recommender, confidence

CAUSE_TAX = pd.DataFrame({
    "code": ["CAUSE_ZIGBEE_PAIRING_LOST", "CAUSE_APP_LOGIN_TOKEN", "CAUSE_UNKNOWN", "CAUSE_OTHER"],
    "category": ["PROTOCOL", "ACCOUNT", "GENERAL", "GENERAL"],
    "name": ["Zigbee pairing lost", "Login token expired", "Unknown", "Other"],
    "definition": ["Device lost Zigbee pairing", "Session token expired", "No cause", "Other"],
    "exclude": ["", "", "", ""], "taxonomy_version": ["v1.0"] * 4})
RES_TAX = pd.DataFrame({
    "code": ["RES_REPAIR_DEVICE", "RES_GUIDE_RELOGIN", "RES_OTHER"],
    "name": ["Re-pair the device", "Guide user to log in again", "Other"],
    "standard_steps": ["Remove device > Reset device > Add device again", "Sign out > Sign in", ""],
    "taxonomy_version": ["v1.0"] * 3})


def neighbours(codes):
    return pd.DataFrame({"voc_id": [f"V{i}" for i in range(len(codes))], "cause_code": codes,
                         "resolution_code": ["RES_REPAIR_DEVICE"] * len(codes),
                         "voc_summary": [f"Issue: sensor offline {i}" for i in range(len(codes))],
                         "score": [1.0 - 0.1 * i for i in range(len(codes))]})


def test_knn_vote_weights_by_rank_and_skips_unknown():
    v = knn_vote(["A", "B", "A", "CAUSE_UNKNOWN"])
    assert abs(sum(v.values()) - 1) < 1e-9 and v["A"] > v["B"] and "CAUSE_UNKNOWN" not in v


def test_combine_and_new_issue():
    ranked = combine({"A": 0.8, "B": 0.1}, {"B": 1.0}, 0.6, 0.4)
    assert ranked[0][0] == "A"
    cfg = {"unknown_conf": 0.45, "unknown_sim": 0.55}
    assert is_new_issue("A", 0.3, 0.9, cfg) and is_new_issue("A", 0.9, 0.4, cfg)
    assert is_new_issue("CAUSE_UNKNOWN", 0.9, 0.9, cfg) and not is_new_issue("A", 0.9, 0.9, cfg)


def test_restrict_taxonomy_keeps_neighbour_categories():
    small = restrict_taxonomy(CAUSE_TAX, {"CAUSE_APP_LOGIN_TOKEN"}, max_codes=2)
    assert set(small["code"]) == {"CAUSE_APP_LOGIN_TOKEN", "CAUSE_UNKNOWN", "CAUSE_OTHER"}
    fallback = restrict_taxonomy(CAUSE_TAX.assign(n_rows=[5, 50, 0, 0]), set(), max_codes=1)
    assert set(fallback["code"]) == {"CAUSE_APP_LOGIN_TOKEN", "CAUSE_UNKNOWN", "CAUSE_OTHER"}
    assert len(restrict_taxonomy(CAUSE_TAX, set(), max_codes=10)) == 4


def test_classifier_drops_codes_outside_taxonomy():
    def fake_llm(prompt, schema=None):
        assert "Zigbee pairing" not in prompt or "CAUSE_ZIGBEE_PAIRING_LOST" in prompt
        return {"causes": [{"code": "CAUSE_MADE_UP", "confidence": 0.9, "reason": "x"},
                           {"code": "CAUSE_ZIGBEE_PAIRING_LOST", "confidence": 0.8, "reason": "pairing"}]}
    out = CauseClassifier(CAUSE_TAX, fake_llm).classify(
        "sensor offline", "Issue: sensor offline", "hub", "kr", {"device_type": "Hub"},
        neighbours(["CAUSE_ZIGBEE_PAIRING_LOST"] * 3), best_sim=0.9)
    assert out["causes"][0]["code"] == "CAUSE_ZIGBEE_PAIRING_LOST"
    assert "CAUSE_MADE_UP" not in [c["code"] for c in out["causes"]]
    assert not out["new_issue"]


def test_classifier_falls_back_to_vote_when_llm_fails():
    def broken(prompt, schema=None):
        raise LLMError("server down")
    out = CauseClassifier(CAUSE_TAX, broken).classify(
        "x", "x", "hub", "kr", {}, neighbours(["CAUSE_APP_LOGIN_TOKEN"] * 2), best_sim=0.9)
    assert out["causes"][0]["code"] == "CAUSE_APP_LOGIN_TOKEN" and out["causes"][0]["score"] == 1.0


class FakeRetriever:
    def __init__(self, codes, best_sim=0.9):
        self.codes, self.best_sim = codes, best_sim

    def search(self, summary, voc_clean, product, market):
        return neighbours(self.codes), self.best_sim


def make_playbook():
    data = [{"voc_id": f"V{i}", "cause_code": "CAUSE_ZIGBEE_PAIRING_LOST", "product": "hub", "market": "kr",
             "resolution_code": "RES_REPAIR_DEVICE", "resolution_code_2": None, "year": 2026} for i in range(12)]
    return build(pd.DataFrame(data))


def test_recommender_end_to_end_with_fakes():
    def fake_llm(prompt, schema=None):
        if "causes" in schema["properties"]:
            return {"causes": [{"code": "CAUSE_ZIGBEE_PAIRING_LOST", "confidence": 0.9, "reason": "pairing lost"}]}
        return {"recommendations": [
            {"resolution_code": "RES_INVENTED", "title": "x", "steps": [], "why": "", "supporting_cases": []},
            {"resolution_code": "RES_REPAIR_DEVICE", "title": "Re-pair", "steps": ["Remove", "Add"],
             "why": "worked before", "supporting_cases": ["V0"]}], "escalate": False}

    reco = Recommender(CAUSE_TAX, RES_TAX, make_playbook(), FakeRetriever(["CAUSE_ZIGBEE_PAIRING_LOST"] * 4),
                       llm_fn=fake_llm, summarize_fn=lambda voc, ctx: "Issue: Zigbee sensor offline.")
    out = reco.recommend("Hello, my Zigbee sensor shows offline since the hub update. Thanks", "HUB", "KR",
                         {"device_type": "Smart Hub"})
    assert out["causes"][0]["code"] == "CAUSE_ZIGBEE_PAIRING_LOST"
    assert [r["resolution_code"] for r in out["recommendations"]] == ["RES_REPAIR_DEVICE"]
    assert out["recommendations"][0]["playbook_level"] == "cause_code+product+market"
    assert out["confidence"] == "high" and not out["escalate"] and len(out["evidence"]) == 3


def test_recommender_uses_playbook_when_compose_fails():
    def fake_llm(prompt, schema=None):
        if "causes" in schema["properties"]:
            return {"causes": [{"code": "CAUSE_ZIGBEE_PAIRING_LOST", "confidence": 0.9, "reason": ""}]}
        raise LLMError("timeout")

    reco = Recommender(CAUSE_TAX, RES_TAX, make_playbook(), FakeRetriever(["CAUSE_ZIGBEE_PAIRING_LOST"] * 4),
                       llm_fn=fake_llm, summarize_fn=lambda voc, ctx: "s")
    out = reco.recommend("sensor offline", "hub", "kr")
    assert out["recommendations"][0]["resolution_code"] == "RES_REPAIR_DEVICE"
    assert out["recommendations"][0]["steps"] == ["Remove device", "Reset device", "Add device again"]


def test_new_issue_escalates():
    def fake_llm(prompt, schema=None):
        return {"causes": [{"code": "CAUSE_UNKNOWN", "confidence": 0.9, "reason": ""}]}

    reco = Recommender(CAUSE_TAX, RES_TAX, make_playbook(), FakeRetriever(["CAUSE_UNKNOWN"], best_sim=0.3),
                       llm_fn=fake_llm, summarize_fn=lambda voc, ctx: "s")
    out = reco.recommend("strange new thing", "hub", "kr")
    assert out["new_issue"] and out["escalate"] and out["confidence"] == "low"


@pytest.mark.parametrize("score,level,new,expected", [
    (0.8, "cause_code+product", False, "high"), (0.8, "cause_code", False, "medium"),
    (0.5, "cause_code+product", False, "medium"), (0.9, "cause_code+product", True, "low"), (0.3, None, False, "low")])
def test_confidence(score, level, new, expected):
    assert confidence(score, level, new) == expected
