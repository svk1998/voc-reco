"""Customer reply: approved steps only, code checks, draft vs auto-send."""
import pandas as pd

from voc_reco.llm import LLMError
from voc_reco.offline.playbook import build
from voc_reco.online.recommender import Recommender
from voc_reco.reply import build_reply, check_reply, reply_language

STEPS = {"RES_REPAIR_DEVICE": "Remove the sensor in the app > Reset it > Add it again",
         "RES_GUIDE_RELOGIN": ""}                       # no approved customer wording yet
RECS = [{"resolution_code": "RES_REPAIR_DEVICE", "title": "Re-pair"}]
GOOD = ("Hello, thank you for contacting us. Please remove the sensor in the app, reset it, "
        "and add it again. Best regards, Customer Support Team")


def fake(reply_text, used=("RES_REPAIR_DEVICE",), seen=None):
    def llm(prompt, schema=None):
        if seen is not None:
            seen.append((prompt, schema))
        return {"language": "English", "reply": reply_text, "used_resolutions": list(used)}
    return llm


def test_check_reply_catches_leaks_and_promises(cfg):
    cfg["reply"]["allowed_urls"] = ["https://www.example.com/"]
    assert check_reply(GOOD, case_ids=["98211"]) == []
    issues = check_reply("Cause CAUSE_ZIGBEE_LOST, like case 98211. We will refund you. "
                         "See https://evil.example/x and https://www.example.com/support <EMAIL>", case_ids=["98211"])
    joined = " ".join(issues)
    assert "internal code" in joined and "98211" in joined and "refund" in joined
    assert "evil.example" in joined and "example.com/support" not in joined
    assert check_reply("   ") == ["empty reply"]
    assert any("too long" in i for i in check_reply("word " * 1000))


def test_case_id_match_is_whole_token(cfg):
    assert check_reply("Firmware 1982112 is fine.", case_ids=["98211"]) == []


def test_language(cfg):
    assert reply_language("kr") == "the same language as the customer's message"
    cfg["reply"]["market_language"] = {"kr": "Korean"}
    assert reply_language("kr") == "Korean"


def test_draft_by_default_and_only_approved_steps_in_prompt(cfg):
    seen = []
    recs = RECS + [{"resolution_code": "RES_GUIDE_RELOGIN", "title": "Re-login"}]
    out = build_reply("sensor offline", "hub", "kr", {"device_type": "Smart Hub"}, recs, STEPS.get,
                      new_issue=False, confidence="high", llm_fn=fake(GOOD, seen=seen))
    prompt, schema = seen[0]
    assert "Remove the sensor in the app" in prompt and "RES_GUIDE_RELOGIN" not in prompt
    assert schema["properties"]["used_resolutions"]["items"]["enum"] == ["RES_REPAIR_DEVICE"]
    assert out["needs_review"] and "auto-send is off" in out["review_reasons"]
    assert "resolution without approved customer_steps" in out["review_reasons"]
    assert out["used_resolutions"] == ["RES_REPAIR_DEVICE"]


def test_auto_send_only_when_everything_is_clean(cfg):
    cfg["reply"]["auto_send"] = True
    ok = build_reply("sensor offline", "hub", "kr", {}, RECS, STEPS.get, False, "high", llm_fn=fake(GOOD))
    assert ok["needs_review"] is False and ok["review_reasons"] == []
    medium = build_reply("sensor offline", "hub", "kr", {}, RECS, STEPS.get, False, "medium", llm_fn=fake(GOOD))
    assert medium["needs_review"] and "confidence medium" in medium["review_reasons"]
    leaky = build_reply("x", "hub", "kr", {}, RECS, STEPS.get, False, "high", llm_fn=fake(GOOD + " RES_REPAIR_DEVICE"))
    assert leaky["needs_review"]


def test_new_issue_gets_no_fix_and_asks_for_details(cfg):
    seen = []
    out = build_reply("weird new thing", "hub", "kr", {}, RECS, STEPS.get, new_issue=True, confidence="low",
                      llm_fn=fake("Thanks, passed to engineering. Which app version do you use?", used=(), seen=seen))
    assert "- none" in seen[0][0] and "new or uncommon issue" in seen[0][0]
    assert out["needs_review"] and "possible new issue" in out["review_reasons"]


def test_llm_failure_returns_empty_draft(cfg):
    def broken(prompt, schema=None):
        raise LLMError("down")
    out = build_reply("x", "hub", "kr", {}, RECS, STEPS.get, False, "high", llm_fn=broken)
    assert out["text"] == "" and out["needs_review"]


def test_recommender_returns_customer_reply(cfg):
    cause_tax = pd.DataFrame({"code": ["CAUSE_ZIGBEE", "CAUSE_UNKNOWN", "CAUSE_OTHER"], "category": ["P", "G", "G"],
                              "definition": ["zigbee", "u", "o"], "exclude": ["", "", ""], "taxonomy_version": "v1.0"})
    res_tax = pd.DataFrame({"code": ["RES_REPAIR_DEVICE"], "name": ["Re-pair"], "standard_steps": ["internal > steps"],
                            "customer_steps": [STEPS["RES_REPAIR_DEVICE"]], "taxonomy_version": "v1.0"})
    pb = build(pd.DataFrame([{"voc_id": f"V{i}", "cause_code": "CAUSE_ZIGBEE", "product": "hub", "market": "kr",
                              "resolution_code": "RES_REPAIR_DEVICE", "resolution_code_2": None, "year": 2026}
                             for i in range(12)]))

    class Retr:
        def search(self, *a):
            return pd.DataFrame({"voc_id": ["V1", "V2"], "cause_code": ["CAUSE_ZIGBEE"] * 2,
                                 "resolution_code": ["RES_REPAIR_DEVICE"] * 2, "voc_summary": ["s", "s"]}), 0.9

    def llm(prompt, schema=None):
        props = schema["properties"]
        if "causes" in props:
            return {"causes": [{"code": "CAUSE_ZIGBEE", "confidence": 0.9, "reason": "r"}]}
        if "reply" in props:
            return {"language": "English", "reply": GOOD, "used_resolutions": ["RES_REPAIR_DEVICE"]}
        return {"recommendations": [{"resolution_code": "RES_REPAIR_DEVICE", "title": "Re-pair", "steps": [],
                                     "why": "", "supporting_cases": ["V1"]}], "escalate": False}

    out = Recommender(cause_tax, res_tax, pb, Retr(), llm_fn=llm, summarize_fn=lambda v, c: "s").recommend(
        "My Zigbee sensor is offline", "hub", "kr")
    reply = out["customer_reply"]
    assert reply["text"] == GOOD and reply["used_resolutions"] == ["RES_REPAIR_DEVICE"]
    assert reply["needs_review"] and reply["review_reasons"] == ["auto-send is off"]

    cfg["reply"]["enabled"] = False
    out = Recommender(cause_tax, res_tax, pb, Retr(), llm_fn=llm, summarize_fn=lambda v, c: "s").recommend(
        "My Zigbee sensor is offline", "hub", "kr")
    assert out["customer_reply"] is None
