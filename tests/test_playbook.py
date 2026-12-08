import pandas as pd

from voc_reco.offline.playbook import build, lookup, product_market_baseline, resolutions_for, row_weights


def rows(cause, product, market, res, n, year=2026, res2=None):
    return [{"voc_id": f"{cause}-{product}-{market}-{res}-{i}-{year}", "cause_code": cause, "product": product,
             "market": market, "resolution_code": res, "resolution_code_2": res2, "year": year} for i in range(n)]


def make_df():
    data = (rows("C1", "app", "kr", "R_REPAIR", 12) + rows("C1", "app", "kr", "R_RESET", 3)
            + rows("C1", "hub", "us", "R_UPDATE", 4) + rows("C1", "hub", "us", "R_REPAIR", 1)
            + rows("C2", "app", "kr", "R_GUIDE", 8, year=2025) + rows("NEEDS_REVIEW", "app", "kr", "R_X", 5))
    return pd.DataFrame(data)


def test_weights_by_year():
    w = row_weights(pd.DataFrame({"year": [2025, 2026, 2024, None]}),
                    {"year_weight": {2025: 0.5, 2026: 1.0}, "default_weight": 0.8})
    assert w.tolist() == [0.5, 1.0, 0.8, 0.8]


def test_build_excludes_needs_review_and_shares_sum_to_one():
    pb = build(make_df())
    assert "NEEDS_REVIEW" not in set(pb["cause_code"])
    for _, g in pb.groupby(["level", "cause_code", "product", "market"], dropna=False):
        assert abs(g["share"].sum() - 1) < 1e-9


def test_lookup_uses_most_specific_level_with_support():
    pb = build(make_df())
    level, top = lookup(pb, "C1", "app", "kr")
    assert level == "cause_code+product+market"
    assert top["resolution"].tolist()[0] == "R_REPAIR"
    # hub/us has only 5 rows (< min_support 10) -> falls back to cause level
    level, top = lookup(pb, "C1", "hub", "us")
    assert level == "cause_code"
    assert top["resolution"].iloc[0] == "R_REPAIR"


def test_lookup_unknown_cause():
    level, top = lookup(build(make_df()), "C_NOPE", "app", "kr")
    assert level is None and top.empty


def test_secondary_resolution_counts_half():
    pb = build(pd.DataFrame(rows("C9", "app", "kr", "R_A", 10, res2="R_B")))
    g = pb[pb["level"] == "cause_code"].set_index("resolution")
    assert g.loc["R_A", "weighted_n"] == 10 and g.loc["R_B", "weighted_n"] == 5


def test_resolutions_for_fills_from_second_cause():
    pb = build(make_df())
    out = resolutions_for(["C2", "C1"], pb, "app", "kr")
    assert out[0] == "R_GUIDE" and "R_REPAIR" in out and len(out) == 3


def test_product_market_baseline():
    base = product_market_baseline(make_df()[lambda d: d.cause_code != "NEEDS_REVIEW"])
    assert base("app", "kr")[0] == "R_REPAIR"
    assert len(base("tv", "de")) == 3
