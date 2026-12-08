"""File-based steps (extract from a CSV, master, apply-taxonomy) with the LLM and embeddings faked."""
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

from voc_reco.core import taxonomy as tx  # noqa: E402
from voc_reco.core import workspace as ws  # noqa: E402
from voc_reco.offline import apply_taxonomy, extract, label, master  # noqa: E402


@pytest.fixture
def source_csv(tmp_path, cfg):
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "created_at": ["2025-03-01", "2026-02-01", "2026-08-01", "2026-10-01", "2026-10-02"],
        "product": ["Home App", "home app ", "Hub", "Hub", "Hub"],
        "country": ["KR", "kr", "US", "US", "US"],
        "voc_text": ["Login fails, email me at a@b.com", "Cannot log in after update",
                     "Zigbee sensor offline", "Zigbee sensor offline again", ""],
        "cause": ["Token expired", "token expired", "Zigbee pairing lost", "NA", "x"],
        "resolution": ["Re-login guided", "re-login", "Re-paired device", "Re-paired device", "x"],
        "device_type": ["", "", "Smart Hub", "Smart Hub", ""],
        "app_version": ["1.8.24", "1.8.25", "", "", ""], "os_type": ["Android", "iOS", "", "", ""],
        "model_name": ["", "", "", "", ""]})
    path = tmp_path / "voc.csv"
    df.to_csv(path, index=False)
    cfg["source"]["file"] = str(path)
    return path


def test_extract_master_label_apply(source_csv, cfg, monkeypatch):
    df = extract.run()
    assert len(df) == 4                                   # empty VoC dropped
    assert set(df["product"]) == {"home app", "hub"}
    assert "<EMAIL>" in df.loc[df.voc_id == "1", "voc_clean"].iloc[0]
    assert df.loc[df.voc_id == "3", "device_type"].iloc[0] == "Smart Hub"

    for field, codes in (("cause", ["CAUSE_LOGIN_TOKEN", "CAUSE_ZIGBEE_PAIRING", "CAUSE_LOGIN_SESSION"]),
                         ("resolution", ["RES_GUIDE_RELOGIN", "RES_REPAIR_DEVICE"])):
        draft = pd.DataFrame({"action": "keep", "code": codes, "merge_into": "", "new_code": "",
                              "category": "X", "name": codes, "definition": codes, "include": "", "exclude": "",
                              "n_rows": 1, "standard_steps": "", "owner_team": ""})
        ws.write(draft, ws.draft_file(field))
        apply_taxonomy.run(field)
        assert tx.version(tx.load(field)) == "v1.0"

    def fake_label(texts, field, tax, batch_size=None, shuffle_seed=None):
        lookup = {"token expired": "CAUSE_LOGIN_TOKEN", "zigbee pairing lost": "CAUSE_ZIGBEE_PAIRING",
                  "re-login guided": "RES_GUIDE_RELOGIN", "re-login": "RES_GUIDE_RELOGIN",
                  "re-paired device": "RES_REPAIR_DEVICE", "na": tx.UNKNOWN[field]}
        return [{"code": lookup.get(t, tx.OTHER[field]), "code_2": None, "confidence": 0.9} for t in texts]

    monkeypatch.setattr(label, "label_texts", fake_label)
    label.run("cause")
    m = label.run("resolution")
    assert m.set_index("voc_id").loc["4", "cause_code"] == "CAUSE_UNKNOWN"
    assert m.set_index("voc_id").loc["3", "split"] == "valid"
    assert m.set_index("voc_id").loc["4", "split"] == "test"

    # merge CAUSE_LOGIN_SESSION into CAUSE_LOGIN_TOKEN, rename the token code: labels follow without relabeling
    draft = tx.load("cause").assign(action="keep", merge_into="", new_code="")
    draft.loc[draft.code == "CAUSE_LOGIN_TOKEN", ["action", "new_code"]] = ["rename", "CAUSE_ACCOUNT_TOKEN_EXPIRED"]
    draft.loc[draft.code == "CAUSE_LOGIN_SESSION", ["action", "merge_into"]] = ["merge", "CAUSE_LOGIN_TOKEN"]
    ws.write(draft, ws.draft_file("cause"))
    apply_taxonomy.run("cause")
    tax = tx.load("cause")
    assert tx.version(tax) == "v1.1"
    assert "CAUSE_LOGIN_SESSION" not in set(tax.code) and "CAUSE_ACCOUNT_TOKEN_EXPIRED" in set(tax.code)
    m = master.build_master()
    assert m.set_index("voc_id").loc["1", "cause_code"] == "CAUSE_ACCOUNT_TOKEN_EXPIRED"
