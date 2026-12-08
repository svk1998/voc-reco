"""VoC about many kinds of devices: product-aware cause list and product-specific customer steps."""
import pandas as pd
import pytest

from voc_reco.core import customer_steps as cs
from voc_reco.core import workspace as ws
from voc_reco.core.playbook import build
from voc_reco.online.classifier import CauseClassifier, codes_by_product, restrict_taxonomy
from voc_reco.online.recommender import Recommender


def big_taxonomy():
    codes = [f"CAUSE_TV_{i}" for i in range(10)] + [f"CAUSE_WASHER_{i}" for i in range(10)] \
        + ["CAUSE_APP_LOGIN", "CAUSE_UNKNOWN", "CAUSE_OTHER"]
    cats = ["TV"] * 10 + ["APPLIANCE"] * 10 + ["ACCOUNT", "GENERAL", "GENERAL"]
    return pd.DataFrame({"code": codes, "category": cats, "definition": codes, "exclude": "",
                         "taxonomy_version": "v1.0", "n_rows": 10})


def history():
    rows = []
    for product, codes in (("tv", [f"CAUSE_TV_{i}" for i in range(6)]), ("washer", [f"CAUSE_WASHER_{i}" for i in range(6)])):
        for code in codes:
            rows += [{"voc_id": f"{code}-{j}", "cause_code": code, "product": product, "market": "kr",
                      "resolution_code": "RES_RESET_DEVICE", "resolution_code_2": None, "year": 2026} for j in range(3)]
    return pd.DataFrame(rows)


def test_codes_by_product():
    m = codes_by_product(build(history()))
    assert m["washer"] == {f"CAUSE_WASHER_{i}" for i in range(6)} and "CAUSE_TV_0" not in m["washer"]
    assert codes_by_product(pd.DataFrame()) == {}


def test_restrict_prefers_codes_seen_for_the_product():
    tax = big_taxonomy()
    washer = {f"CAUSE_WASHER_{i}" for i in range(6)}
    out = set(restrict_taxonomy(tax, {"CAUSE_APP_LOGIN"}, max_codes=10, product_codes=washer)["code"])
    assert out == washer | {"CAUSE_APP_LOGIN", "CAUSE_UNKNOWN", "CAUSE_OTHER"}
    # too few product codes -> falls back to the neighbours' categories
    out = set(restrict_taxonomy(tax, {"CAUSE_TV_1"}, max_codes=10, product_codes={"CAUSE_WASHER_0"})["code"])
    assert {f"CAUSE_TV_{i}" for i in range(10)} <= out and "CAUSE_WASHER_5" not in out


def test_classifier_prompt_only_lists_product_codes(cfg):
    cfg["classify"]["max_codes_in_prompt"] = 10
    seen = []

    def llm(prompt, schema=None):
        seen.append(schema["properties"]["causes"]["items"]["properties"]["code"]["enum"])
        return {"causes": [{"code": "CAUSE_WASHER_2", "confidence": 0.9, "reason": "r"}]}
    clf = CauseClassifier(big_taxonomy(), llm, product_codes=codes_by_product(build(history())))
    neigh = pd.DataFrame({"voc_id": ["V1"], "cause_code": ["CAUSE_WASHER_2"], "voc_summary": ["s"]})
    out = clf.classify("washer won't spin", "s", "washer", "kr", {}, neigh, best_sim=0.9)
    assert out["causes"][0]["code"] == "CAUSE_WASHER_2"
    assert not any(c.startswith("CAUSE_TV") for c in seen[0])


def test_customer_steps_lookup_order(cfg):
    overrides = cs.from_frame(pd.DataFrame({
        "resolution_code": ["RES_RESET_DEVICE", "RES_RESET_DEVICE", "RES_X"],
        "product": [" Washer ", "", "tv"],
        "customer_steps": ["Turn the washer off at the wall for 1 minute", "Restart the device", ""]}))
    assert overrides == {("RES_RESET_DEVICE", "washer"): "Turn the washer off at the wall for 1 minute",
                         ("RES_RESET_DEVICE", ""): "Restart the device"}
    assert cs.lookup(overrides, "RES_RESET_DEVICE", "washer") == "Turn the washer off at the wall for 1 minute"
    assert cs.lookup(overrides, "RES_RESET_DEVICE", "tv") == "Restart the device"
    assert cs.lookup(overrides, "RES_OTHER", "tv", fallback="taxonomy steps") == "taxonomy steps"


def test_reply_uses_product_specific_steps(cfg):
    res_tax = pd.DataFrame({"code": ["RES_RESET_DEVICE"], "name": ["Reset"], "standard_steps": [""],
                            "customer_steps": ["Generic restart steps"], "taxonomy_version": "v1.0"})
    cause_tax = big_taxonomy()
    seen = []

    class Retr:
        def search(self, *a):
            return pd.DataFrame({"voc_id": ["V1", "V2"], "cause_code": ["CAUSE_WASHER_2"] * 2,
                                 "resolution_code": ["RES_RESET_DEVICE"] * 2, "voc_summary": ["s", "s"]}), 0.9

    def llm(prompt, schema=None):
        props = schema["properties"]
        if "causes" in props:
            return {"causes": [{"code": "CAUSE_WASHER_2", "confidence": 0.9, "reason": "r"}]}
        if "reply" in props:
            seen.append(prompt)
            return {"language": "English", "reply": "ok", "used_resolutions": ["RES_RESET_DEVICE"]}
        return {"recommendations": [{"resolution_code": "RES_RESET_DEVICE", "title": "Reset", "steps": [],
                                     "why": "", "supporting_cases": []}], "escalate": False}

    reco = Recommender(cause_tax, res_tax, build(history()), Retr(), llm_fn=llm, summarize_fn=lambda v, c: "s",
                       customer_steps={("RES_RESET_DEVICE", "washer"): "Turn the washer off at the wall for 1 minute"})
    reco.recommend("Washer won't spin", "Washer", "KR")
    reco.recommend("TV frozen", "TV", "KR")
    assert "Turn the washer off at the wall" in seen[0] and "Generic restart steps" not in seen[0]
    assert "Generic restart steps" in seen[1]


def test_template_lists_codes_and_busy_products(cfg):
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    ws.write(history().assign(split="train"), ws.MASTER)
    ws.write(pd.DataFrame({"code": ["RES_RESET_DEVICE", "RES_OTHER"], "customer_steps": ["Restart", ""],
                           "taxonomy_version": "v1.0"}), ws.taxonomy_file("resolution"))
    path = cs.write_template(min_rows=10)
    sheet = pd.read_excel(path).fillna("")
    generic = sheet[(sheet.resolution_code == "RES_RESET_DEVICE") & (sheet["product"] == "")]
    assert generic["customer_steps"].iloc[0] == "Restart"
    assert set(sheet.loc[sheet["product"] != "", "product"]) == {"tv", "washer"}
    assert path.name == "customer_steps.xlsx" and cs.load("work")[("RES_RESET_DEVICE", "")] == "Restart"
    assert cs.write_template(min_rows=10).name == "customer_steps_template.xlsx"   # never overwrites
