"""Phase 4: playbook = which resolutions were used for each cause, by product and market."""
import logging

import pandas as pd

from .. import taxonomy as tx
from .. import workspace as ws
from ..config import CFG

log = logging.getLogger(__name__)

LEVELS = [("cause_code", "product", "market"), ("cause_code", "product"), ("cause_code", "market"), ("cause_code",)]


def row_weights(df, cfg=None) -> pd.Series:
    cfg = cfg or CFG["playbook"]
    yw = {int(k): float(v) for k, v in (cfg.get("year_weight") or {}).items()}
    default = float(cfg.get("default_weight", 1.0))
    return df["year"].map(lambda y: yw.get(int(y), default) if pd.notna(y) else default).astype(float)


def build(df: pd.DataFrame, cfg=None) -> pd.DataFrame:
    df = df[df["cause_code"].notna() & (df["cause_code"] != tx.NEEDS_REVIEW)
            & df["resolution_code"].notna() & (df["resolution_code"] != tx.NEEDS_REVIEW)]
    df = df.sort_values("year", ascending=False)
    w = row_weights(df, cfg)
    second = df["resolution_code_2"].notna() if "resolution_code_2" in df else pd.Series(False, index=df.index)
    long = pd.concat([
        df.assign(resolution=df["resolution_code"], w=w),
        df[second].assign(resolution=df.loc[second, "resolution_code_2"], w=w[second] * 0.5),
    ])
    tables = []
    for keys in LEVELS:
        keys = list(keys)
        g = (long.groupby(keys + ["resolution"])
             .agg(weighted_n=("w", "sum"), n=("voc_id", "nunique"), last_seen_year=("year", "max"),
                  example_ids=("voc_id", lambda s: ",".join(map(str, s.head(3)))))
             .reset_index())
        g["support"] = g.groupby(keys)["weighted_n"].transform("sum")
        g["share"] = g["weighted_n"] / g["support"]
        g["level"] = "+".join(keys)
        tables.append(g)
    pb = pd.concat(tables, ignore_index=True)
    for col in ("product", "market"):
        pb[col] = pb[col].where(pb[col].notna(), None)
    return pb[["level", "cause_code", "product", "market", "resolution", "weighted_n", "n",
               "support", "share", "last_seen_year", "example_ids"]]


def lookup(pb, cause, product, market, k=3, cfg=None):
    """(level_used, top-k rows). Falls back from cause+product+market to cause only."""
    cfg = cfg or CFG["playbook"]
    rows = pb[(pb["cause_code"] == cause) & (pb["share"] >= cfg.get("min_share", 0.05))]
    masks = {
        "cause_code+product+market": (rows["product"] == product) & (rows["market"] == market),
        "cause_code+product": rows["product"] == product,
        "cause_code+market": rows["market"] == market,
        "cause_code": pd.Series(True, index=rows.index),
    }
    for level, mask in masks.items():
        cand = rows[(rows["level"] == level) & mask]
        if len(cand) and (cand["support"].iloc[0] >= cfg.get("min_support", 10) or level == "cause_code"):
            return level, cand.nlargest(k, "share")
    return None, rows.iloc[0:0]


def resolutions_for(causes, pb, product, market, k=3):
    """Ranked resolution codes: top cause first, then filled from the next causes."""
    out = []
    for cause in causes:
        _, rows = lookup(pb, cause, product, market, k=k)
        out += [r for r in rows["resolution"] if r not in out]
        if len(out) >= k:
            break
    return out[:k]


def product_market_baseline(df, k=3):
    """Baseline B1: most used resolutions for the product + market, ignoring the VoC text."""
    w = row_weights(df)
    d = df.assign(w=w)
    pm = d.groupby(["product", "market", "resolution_code"])["w"].sum().reset_index()
    glob = d.groupby("resolution_code")["w"].sum().nlargest(k).index.tolist()
    table = {key: g.nlargest(k, "w")["resolution_code"].tolist() for key, g in pm.groupby(["product", "market"])}
    return lambda product, market: table.get((product, market), glob)


def run():
    master = ws.read(ws.MASTER)
    pb = build(master)
    pb["taxonomy_version"] = tx.version(tx.load("cause"))
    ws.write(pb, ws.PLAYBOOK)
    review = (pb[pb["level"] == "cause_code"].sort_values(["cause_code", "share"], ascending=[True, False])
              .groupby("cause_code").head(3))
    ws.write(review, "playbook_review.xlsx")
    log.info("playbook rows: %d (review: playbook_review.xlsx)", len(pb))
    return pb
