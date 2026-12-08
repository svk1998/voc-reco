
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
