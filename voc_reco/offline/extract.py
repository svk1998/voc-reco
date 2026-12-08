"""Phase 1: read VoC from MySQL (or a file), clean it, group near-duplicates."""
import logging

import numpy as np
import pandas as pd

from voc_reco.config import CFG
from voc_reco.core import workspace as ws
from voc_reco.core.text import clean_text, context_fields, norm_market, norm_product

log = logging.getLogger(__name__)

REQUIRED = ["product", "market", "voc_text", "cause_text", "resolution_text"]


def load_source() -> pd.DataFrame:
    s = CFG["source"]
    if s.get("file"):
        f = str(s["file"])
        # keep literal strings such as "NA" (a real cause value), only blank cells are missing
        opts = {"keep_default_na": False, "na_values": [""]}
        df = pd.read_excel(f, **opts) if f.lower().endswith((".xlsx", ".xls")) else pd.read_csv(f, **opts)
    else:
        from voc_reco.clients import db
        df = db.read_sql(s["query"])

    mapping = {**s["columns"], **(s.get("context_columns") or {})}
    df = df.rename(columns={src: std for std, src in mapping.items() if src and src != std})
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"source is missing {missing}; check source.columns in config.yaml. "
                         f"Columns found: {list(df.columns)}")
    if "created_at" in df:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        if "year" not in df:
            df["year"] = df["created_at"].dt.year
    if "year" not in df:
        raise ValueError("need a created_at or year column (source.columns)")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    if "source_id" not in df:
        df["source_id"] = np.arange(len(df))
    for col in context_fields():
        df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v)) if col in df else ""
    return df


def profile(df: pd.DataFrame):
    """data_profile.xlsx: volumes, empty values, text lengths, most common causes/resolutions."""
    path = ws.wpath("data_profile.xlsx")
    with pd.ExcelWriter(path) as xw:
        df.groupby(["year"]).size().rename("rows").to_frame().to_excel(xw, sheet_name="by_year")
        df.groupby(["product", "market"]).size().rename("rows").to_frame().to_excel(xw, sheet_name="by_product_market")
        empty = {c: float((df[c].isna() | (df[c].astype(str).str.strip() == "")).mean()) for c in df.columns}
        pd.Series(empty, name="empty_share").to_frame().to_excel(xw, sheet_name="empty_values")
        lengths = {c: df[c].fillna("").astype(str).str.len().describe() for c in REQUIRED[2:]}
        pd.DataFrame(lengths).to_excel(xw, sheet_name="text_lengths")
        for col in ("cause_text", "resolution_text"):
            vc = df[col].fillna("").astype(str).str.strip().str.lower().value_counts()
            vc.head(100).rename("rows").to_frame().to_excel(xw, sheet_name=f"top_{col}")
            pd.DataFrame({"unique_values": [len(vc)]}).to_excel(xw, sheet_name=f"top_{col}", startcol=4, index=False)
        for col in ("product", "market"):
            df[col].astype(str).value_counts().rename("rows").to_frame().to_excel(xw, sheet_name=f"values_{col}")
    log.info("wrote %s", path)


def near_dup_groups(vecs, keys, threshold, chunk=256):
    """Group rows whose vectors have cosine >= threshold. Group id = smallest key in the group."""
    n = len(keys)
    parent = np.arange(n)

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for start in range(0, n, chunk):
        sims = vecs[start:start + chunk] @ vecs.T
        rows, cols = np.nonzero(sims >= threshold)
        for r, c in zip(rows + start, cols):
            if r != c:
                a, b = find(r), find(c)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = [find(i) for i in range(n)]
    return pd.Series(list(keys)).groupby(roots).transform("min").tolist()


def run():
    df = load_source()
    log.info("source rows: %d", len(df))
    profile(df)

    df["product"] = df["product"].map(norm_product)
    df["market"] = df["market"].map(norm_market)
    for col in ("voc", "cause", "resolution"):
        df[f"{col}_clean"] = df[f"{col}_text"].map(clean_text)

    df = df[df["voc_clean"].str.len() > 0]
    has_labels = (df["cause_clean"].str.len() > 0) & (df["resolution_clean"].str.len() > 0)
    ws.write(df[~has_labels], ws.UNLABELED)
    df = df[has_labels].drop_duplicates(
        ["product", "market", "voc_clean", "cause_clean", "resolution_clean"]).copy()
    df["voc_id"] = df["source_id"].astype(str)
    df = df.drop_duplicates("voc_id").reset_index(drop=True)

    threshold = (CFG.get("extract") or {}).get("near_dup_threshold")
    if threshold:
        from voc_reco.clients.embed import embed
        vecs = embed(df["voc_clean"].tolist())
        df["dup_group"] = near_dup_groups(vecs, df["voc_id"].tolist(), threshold)
    else:
        df["dup_group"] = df["voc_id"]

    ws.write(df, ws.CLEAN)
    log.info("clean rows: %d | without cause/resolution: %d | duplicate groups: %d",
             len(df), int((~has_labels).sum()), df["dup_group"].nunique())
    return df
