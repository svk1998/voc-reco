"""Result contract, master-table column checks, config validation."""

import pandas as pd
import pytest
from pydantic import ValidationError

from voc_reco.core.contracts import RecommendResponse, as_result, require_columns


def test_as_result_accepts_dict_and_model():
    r = as_result({"causes": [{"code": "C", "score": 0.5}], "recommendations": [{"resolution_code": "R"}],
                   "confidence": "high"})
    assert r.causes[0].code == "C" and r.recommendations[0].steps == [] and r.customer_reply is None
    assert as_result(r) is r


@pytest.mark.parametrize("bad", [
    {"causes": [], "recommendations": [], "confidence": "sure"},                     # unknown confidence
    {"causes": [{"code": "C"}], "recommendations": [], "confidence": "low"},         # cause without score
    {"causes": [], "recommendations": [{"resolution_code": "R", "steps": "one string"}], "confidence": "low"},
    {"causes": [], "confidence": "low"},                                             # no recommendations
])
def test_contract_rejects_bad_shapes(bad):
    with pytest.raises(ValidationError):
        as_result(bad)


def test_response_carries_voc_id():
    r = RecommendResponse(voc_id="7", causes=[], recommendations=[], confidence="low")
    assert r.model_dump()["voc_id"] == "7" and r.model_dump()["customer_reply"] is None


def test_require_columns_names_the_command_to_run():
    df = pd.DataFrame({"voc_id": [1]})
    assert require_columns(df, ["voc_id"], "x") is df
    with pytest.raises(ValueError, match=r"index: missing columns \['voc_summary'\]; run summarize first"):
        require_columns(df, ["voc_id", "voc_summary"], "index")
