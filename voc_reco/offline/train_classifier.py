"""Optional: train the cause classifier (third signal next to Qwen and the neighbour vote)."""
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.clients.embed import embed
from voc_reco.config import CFG
from voc_reco.online.trained_model import TrainedCauseModel, _cat_frame, model_path

log = logging.getLogger(__name__)


def train(df: pd.DataFrame, categorical=None, min_rows=None, C=None, embed_fn=None):
    c = CFG["trained_classifier"]
    categorical = categorical or c.get("categorical", ["product", "market"])
    min_rows = min_rows or c.get("min_rows_per_code", 10)
    C = C or c.get("C", 1.0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    df = df[df["cause_code"].notna() & ~df["cause_code"].isin(tx.SKIP_CAUSES) & df["voc_summary"].notna()]
    counts = df["cause_code"].value_counts()
    dropped = counts[counts < min_rows].index.tolist()
    df = df[~df["cause_code"].isin(dropped)].reset_index(drop=True)
    if df["cause_code"].nunique() < 2:
        raise ValueError("need at least 2 cause codes with enough rows to train a classifier")

    vecs = (embed_fn or embed)(df["voc_summary"].tolist())
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X = np.hstack([np.asarray(vecs, dtype="float32"), encoder.fit_transform(_cat_frame(df, categorical))])
    model = LogisticRegression(max_iter=1000, C=C, class_weight="balanced")
    model.fit(X, df["cause_code"])
    meta = {"trained_at": datetime.now().isoformat(timespec="seconds"), "rows": len(df),
            "codes": int(df["cause_code"].nunique()), "dropped_codes": dropped,
            "taxonomy_version": str(df["taxonomy_version"].dropna().iloc[0]) if "taxonomy_version" in df and df["taxonomy_version"].notna().any() else None}
    return TrainedCauseModel(model, encoder, categorical, meta)


def topk_accuracy(model: TrainedCauseModel, df: pd.DataFrame, embed_fn=None):
    """Top-1 / top-3 accuracy on rows whose cause the model knows."""
    df = df[df["cause_code"].isin(model.classes) & df["voc_summary"].notna()].reset_index(drop=True)
    if df.empty:
        return None, None, 0
    preds = model.predict_many((embed_fn or embed)(df["voc_summary"].tolist()), df, top=3)
    top1 = np.mean([list(p)[0] == g for p, g in zip(preds, df["cause_code"])])
    top3 = np.mean([g in p for p, g in zip(preds, df["cause_code"])])
    return float(top1), float(top3), len(df)


def run(scope="train"):
    """scope="train": rows with split=train, scored on split=valid (for `evaluate`).
    scope="all": every labeled row (for the service)."""
    m = ws.read(ws.MASTER)
    rows = m if scope == "all" else m[m["split"] == "train"]
    model = train(rows)
    model.meta["scope"] = scope
    model.meta["taxonomy_version"] = model.meta.get("taxonomy_version") or tx.version(tx.load("cause"))
    if model.meta["dropped_codes"]:
        log.info("left out %d codes with too few rows: %s", len(model.meta["dropped_codes"]),
                 ", ".join(model.meta["dropped_codes"][:20]))

    if scope == "train":
        top1, top3, n = topk_accuracy(model, m[m["split"] == "valid"])
        model.meta.update(valid_top1=top1, valid_top3=top3, valid_rows=n)
        if n:
            log.info("trained classifier alone on valid: top-1 %.3f, top-3 %.3f (%d rows)", top1, top3, n)

    path = model_path(scope)
    model.save(path)
    log.info("saved %s (%d rows, %d codes)", path, model.meta["rows"], model.meta["codes"])
    return model
