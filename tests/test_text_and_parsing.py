import pytest

from voc_reco.clients.llm import LLMError, label_schema, parse_json
from voc_reco.clients.sparse import doc_vector, query_vector, term_id
from voc_reco.core.text import clean_text, context_str, norm_key


def test_pii_is_masked():
    s = clean_text("Hi John, my email is a.b@example.com, call +82 10-1234-5678, "
                   "device 3f2a9c1e-5b7d-4e8a-9c21-7d4e5f6a8b90 mac AA:BB:CC:DD:EE:FF ip 192.168.0.10")
    assert "<EMAIL>" in s and "<PHONE>" in s and "<ID>" in s and "<MAC>" in s and "<IP>" in s
    assert "example.com" not in s and "1234" not in s


def test_useful_details_survive_cleaning():
    s = clean_text("Since 2026-01-12 the app 1.8.24.21 on XR-2400B crashes. Error 0x80070057. Thanks a lot")
    assert "2026-01-12" in s and "1.8.24.21" in s and "XR-2400B" in s and "0x80070057" in s
    assert "Thanks" not in s
    assert clean_text("router at 192.168.0.10. Hub at 10.0.0.5") == "router at <IP>. Hub at <IP>"


def test_clean_handles_empty_and_html():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("<p>Hub   <b>offline</b></p>") == "Hub offline"


def test_norm_key_alias():
    assert norm_key("  Home  App ", {"home app": "mobile app"}) == "mobile app"
    assert norm_key("KR") == "kr"


def test_context_str_skips_empty():
    assert context_str({"device_type": "Hub", "os": "", "app_version": None}) == "device_type=Hub"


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
