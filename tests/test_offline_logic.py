import numpy as np
import pandas as pd

from voc_reco.offline.apply_taxonomy import code_map_from_draft
from voc_reco.offline.check import js_pairs, resolution_profile
from voc_reco.offline.cluster import pick_size, reattach_noise
from voc_reco.offline.extract import near_dup_groups
from voc_reco.offline.name import dedupe_codes, resolve_merges, sanitize_code
from voc_reco.offline.split import assign_split


def test_near_dup_groups():
    v = np.array([[1, 0], [0.999, 0.0447], [0, 1], [0.0447, 0.999]], dtype="float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert near_dup_groups(v, ["d", "a", "c", "b"], 0.99) == ["a", "a", "b", "b"]


def test_split_by_date_keeps_groups_together():
    df = pd.DataFrame({"dup_group": ["g1", "g1", "g2", "g3"],
                       "created_at": pd.to_datetime(["2026-01-05", "2026-10-01", "2026-07-15", "2026-09-20"]),
                       "year": [2026] * 4})
    split = assign_split(df, {"valid_from": "2026-07-01", "test_from": "2026-09-01"})
    assert split.tolist() == ["train", "train", "valid", "test"]


def test_split_by_year_is_stable():
    df = pd.DataFrame({"dup_group": [f"g{i}" for i in range(400)], "year": [2025] * 100 + [2026] * 300})
    cfg = {"valid_frac": 0.15, "test_frac": 0.25}
    s1, s2 = assign_split(df, cfg), assign_split(df.sample(frac=1, random_state=1), cfg)
    assert (s1[df.year == 2025] == "train").all()
    assert s1.equals(s2.sort_index())
    share = s1[df.year == 2026].value_counts(normalize=True)
    assert 0.15 < share["test"] < 0.35 and 0.07 < share["valid"] < 0.25


def test_codes_are_sanitized_and_unique():
    assert sanitize_code("zigbee pairing lost!", "cause") == "CAUSE_ZIGBEE_PAIRING_LOST"
    assert sanitize_code("RES_GUIDE_REPAIR", "resolution") == "RES_GUIDE_REPAIR"
    assert len(sanitize_code("x" * 80, "cause")) <= 40
    assert dedupe_codes(["A", "B", "A"]) == ["A", "B", "A_2"]


def test_resolve_merges_follows_chains():
    m = resolve_merges([("A", "B"), ("B", "C")], {"A": 5, "B": 10, "C": 50})
    assert m == {"A": "C", "B": "C"}


def test_code_map_from_draft():
    draft = pd.DataFrame({
        "code": ["A", "B", "C", "D", "E"],
        "action": ["keep", "merge", "rename", "drop", "merge"],
        "merge_into": ["", "C", "", "", "B"],
        "new_code": ["", "", "C2", "", ""]})
    assert code_map_from_draft(draft, "cause") == {"B": "C2", "C": "C2", "D": "CAUSE_OTHER", "E": "C2"}


def test_pick_size_prefers_range_then_low_noise():
    assert pick_size([(5, 300, 0.1), (8, 150, 0.3), (12, 90, 0.2)], 40, 200) == 12
    assert pick_size([(5, 400, 0.1), (8, 250, 0.3)], 40, 200) == 8


def test_reattach_noise():
    v = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.9, 0.43], [-1, 0]], dtype="float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    labels = reattach_noise(v, np.array([0, 0, 1, -1, -1]))
    assert labels.tolist() == [0, 0, 1, 0, -1]


def test_resolution_profile_and_js_pairs():
    rows = ([("C1", "R1")] * 30 + [("C1", "R2")] * 10 + [("C2", "R1")] * 28 + [("C2", "R2")] * 12
            + [("C3", "R3")] * 40 + [("CAUSE_UNKNOWN", "R1")] * 5)
    m = pd.DataFrame(rows, columns=["cause_code", "resolution_code"])
    prof, probs = resolution_profile(m)
    assert "CAUSE_UNKNOWN" not in prof.index
    assert prof.loc["C3", "top_share"] == 1.0
    pairs = js_pairs(probs, prof["n"], max_dist=0.15)
    assert [(a, b) for a, b, _ in pairs] == [("C1", "C2")]
