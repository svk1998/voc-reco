"""Offline steps end to end with fakes: index, summarize, cluster, name, check-taxonomy, labeling, evaluate."""
import json

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

from tests.helpers import master_rows, write_cause_taxonomy
from voc_reco.core import workspace as ws  # noqa: E402
from voc_reco.core.contracts import Cause, CustomerReply, Recommendation, RecommendationResult  # noqa: E402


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
