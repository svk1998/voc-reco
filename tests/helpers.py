"""Shared test data and fakes."""

import numpy as np
import pandas as pd

from voc_reco.core import workspace as ws  # noqa: E402

TOPICS = {"zigbee": 0, "wifi": 1, "login": 2, "routine": 3}


def topic_embed(texts, kind="doc", progress=None):
    """Unit vectors by topic word, so same-topic texts are near-identical."""
    out = []
    for t in texts:
        v = np.full(len(TOPICS), 0.01)
        for word, axis in TOPICS.items():
            if word in str(t).lower():
                v[axis] += 1
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype="float32")


def master_rows():
    rows = []
    specs = [("CAUSE_ZIGBEE", "zigbee pairing lost", [("RES_REPAIR", 20), ("RES_RESET", 10)]),
             ("CAUSE_ZIGBEE_HUB", "zigbee hub dropped device", [("RES_REPAIR", 19), ("RES_RESET", 11)]),
             ("CAUSE_WIFI", "wifi password changed", [("RES_RECONNECT", 40)]),
             ("CAUSE_LOGIN", "login token expired", [("RES_RELOGIN", 3)])]
    i = 0
    for cause, text, fixes in specs:
        for res, n in fixes:
            for _ in range(n):
                year = 2025 if i % 3 == 0 else 2026
                rows.append({"voc_id": f"V{i}", "year": year, "created_at": pd.Timestamp(f"{year}-0{1 + i % 9}-15"),
                             "product": "hub", "market": "kr", "voc_text": f"{text} #{i}", "voc_clean": f"{text} #{i}",
                             "cause_text": text, "cause_clean": text, "resolution_text": res.lower(),
                             "resolution_clean": res.lower(), "dup_group": f"V{i}", "cause_code": cause,
                             "resolution_code": res, "resolution_code_2": None, "voc_summary": f"Issue: {text}",
                             "taxonomy_version": "v1.0", "device_type": "Smart Hub"})
                i += 1
    df = pd.DataFrame(rows)
    df["split"] = np.where(df.index % 5 == 0, "valid", "train")
    return df


def write_cause_taxonomy():
    codes = ["CAUSE_ZIGBEE", "CAUSE_ZIGBEE_HUB", "CAUSE_WIFI", "CAUSE_LOGIN", "CAUSE_UNKNOWN", "CAUSE_OTHER"]
    ws.write(pd.DataFrame({"code": codes, "category": ["P", "P", "C", "A", "G", "G"], "name": codes,
                           "definition": ["zigbee pairing lost", "zigbee hub dropped", "wifi password", "login token",
                                          "unknown", "other"],
                           "include": "", "exclude": "", "n_rows": 1, "taxonomy_version": "v1.0"}),
             ws.taxonomy_file("cause"))
