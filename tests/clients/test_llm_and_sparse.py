import pytest

from voc_reco.clients.llm import LLMError, label_schema, parse_json
from voc_reco.clients.sparse import doc_vector, query_vector, term_id


def test_parse_json_ignores_think_and_fences():
    assert parse_json('<think>hmm</think>\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"items": [{"i": 1}]} done') == {"items": [{"i": 1}]}


def test_parse_json_errors():
    with pytest.raises(LLMError):
        parse_json("<think>never closed")
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_label_schema_enum_and_second_code():
    s = label_schema({"B", "A"}, with_second=True)
    item = s["properties"]["items"]["items"]["properties"]
    assert item["code"]["enum"] == ["A", "B"]
    assert "NONE" in item["code_2"]["enum"]


def test_sparse_vectors():
    ids, vals = doc_vector("hub offline hub offline zigbee", avgdl=5)
    assert len(ids) == len(set(ids)) == 3 and all(v > 0 for v in vals)
    assert ids == sorted(ids)
    q_ids, q_vals = query_vector("Zigbee hub")
    assert set(q_ids) <= set(ids) and q_vals == [1.0, 1.0]
    assert term_id("hub") == term_id("hub")
