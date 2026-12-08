"""Qwen judge: verdict parsing, rates, end-to-end run with fakes, human agreement."""
import pandas as pd
import pytest

from voc_reco.core import workspace as ws
from voc_reco.evaluation.judge import VERDICTS, agreement, candidate_text, judge_one, run, summarize_verdicts
from voc_reco.clients.llm import LLMError


def test_judge_one_validates_output(cfg):
    seen = []

    def llm(prompt, schema=None):
        seen.append((prompt, schema))
        return {"fix_match": "same", "valid_alternative": True, "unsafe": ["", "promised refund"],
                "missing": [], "score": 9, "reason": "r"}
    out = judge_one("sensor offline", "Please re-pair the sensor", "Remove and add the sensor again", "hub", "kr", llm)
    assert out["fix_match"] == "same" and out["unsafe"] == ["promised refund"]
    assert out["valid_alternative"] is False          # only meaningful for partial/different
    assert out["score"] is None                       # out of range
    prompt, schema = seen[0]
    assert "REFERENCE reply" in prompt and "Please re-pair the sensor" in prompt
    assert schema["properties"]["fix_match"]["enum"] == VERDICTS


def test_judge_one_survives_llm_failure(cfg):
    def broken(prompt, schema=None):
        raise LLMError("down")
    assert judge_one("v", "r", "c", llm_fn=broken)["fix_match"] is None


def test_candidate_text_prefers_customer_reply():
    base = {"causes": [], "recommendations": [], "confidence": "high"}
    assert candidate_text({**base, "customer_reply": {"text": "Hi, please re-pair."}}) ==         ("Hi, please re-pair.", "customer_reply")
    rec = {**base, "recommendations": [{"resolution_code": "RES_REPAIR", "title": "Re-pair", "steps": ["Remove", "Add"]}]}
    assert candidate_text(rec) == ("Re-pair: Remove; Add", "internal_recommendation")
    assert candidate_text(base) == ("", "none")


def test_summarize_verdicts_excludes_no_fix_references():
    df = pd.DataFrame({"fix_match": ["same", "partial", "different", "no_fix_in_reference", None],
                       "valid_alternative": [False, False, True, False, None],
                       "unsafe": ["", "", "promised date", "", ""], "score": [5, 3, 2, 4, None]})
    s = summarize_verdicts(df)
    assert s["judged"] == 4 and s["reference_has_fix"] == 3
    assert s["same_fix"] == pytest.approx(1 / 3) and s["same_or_partial"] == pytest.approx(2 / 3)
    assert s["same_or_valid_alternative"] == pytest.approx(2 / 3)
    assert s["unsafe_rate"] == pytest.approx(0.25) and s["mean_score"] == pytest.approx(3.5)


class FakeReco:
    def recommend(self, voc_text, product, market, context=None):
        good = "zigbee" in voc_text.lower()
        return {"customer_reply": {"text": "Please re-pair the sensor." if good else "Please reinstall the app.",
                                   "needs_review": True},
                "recommendations": [{"resolution_code": "RES_REPAIR" if good else "RES_REINSTALL"}],
                "causes": [], "confidence": "high" if good else "low", "new_issue": False}


def fake_judge(prompt, schema=None):
    same = "re-pair the sensor" in prompt.split("CANDIDATE reply")[1]
    return {"fix_match": "same" if same else "different", "valid_alternative": False,
            "unsafe": [], "missing": [], "score": 5 if same else 2, "reason": "r"}


def test_run_and_agreement(cfg):
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    rows = [{"voc_id": str(i), "split": "test", "product": "hub", "market": "kr",
             "voc_text": "Zigbee sensor offline" if i % 2 else "App crashes",
             "voc_clean": "Zigbee sensor offline" if i % 2 else "App crashes",
             "resolution_clean": "Please re-pair the sensor", "resolution_code": "RES_REPAIR"} for i in range(10)]
    ws.write(pd.DataFrame(rows), ws.MASTER)
    metrics = run("test", n=10, recommender=FakeReco(), llm_fn=fake_judge)
    assert metrics["judged"] == 10 and metrics["same_fix"] == pytest.approx(0.5)

    path = next(ws.work_dir().glob("eval/judge_test_*/judge.xlsx"))
    sheet = pd.read_excel(path)
    assert sheet["spot_check"].sum() == 10
    col = "human_verdict (same/partial/different/no_fix_in_reference)"
    sheet[col] = sheet["fix_match"]
    sheet.loc[0, col] = "partial" if sheet.loc[0, "fix_match"] == "same" else "same"
    sheet.to_excel(path, index=False)
    result = agreement(path)
    assert result["rows"] == 10 and result["agreement"] == pytest.approx(0.9)
