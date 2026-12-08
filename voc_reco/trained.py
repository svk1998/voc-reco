"""Optional trained cause classifier: logistic regression on summary embeddings + one-hot product/market/device.

Two model files live in work_dir/<trained_classifier.dir>:
  cause_clf_train.joblib  trained on split=train only; used by `evaluate`
  cause_clf_all.joblib    trained on all labeled rows; used by the service
"""
import logging
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import taxonomy as tx
from . import workspace as ws
from .config import CFG
from .embed import embed

log = logging.getLogger(__name__)


def model_path(scope):
    return ws.wpath(f"{CFG['trained_classifier'].get('dir', 'models')}/cause_clf_{scope}.joblib")


def _cat_frame(rows: pd.DataFrame, categorical):
    out = pd.DataFrame(index=rows.index)
    for col in categorical:
        vals = rows[col] if col in rows else pd.Series("", index=rows.index)
        out[col] = vals.map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).lower())
    return out


class TrainedCauseModel:
    def __init__(self, model, encoder, categorical, meta):
        self.model, self.encoder, self.categorical, self.meta = model, encoder, list(categorical), meta

    @property
    def classes(self):
        return list(self.model.classes_)

    def _x(self, vecs, rows):
        return np.hstack([np.asarray(vecs, dtype="float32"), self.encoder.transform(_cat_frame(rows, self.categorical))])

    def predict_many(self, vecs, rows: pd.DataFrame, top=5):
        """One {code: probability} dict (top codes only) per row."""
        probs = self.model.predict_proba(self._x(vecs, rows.reset_index(drop=True)))
        out = []
        for p in probs:
            idx = np.argsort(-p)[:top]
            out.append({self.model.classes_[i]: float(p[i]) for i in idx})
        return out

    def predict(self, summary, product, market, context=None, top=5):
        row = pd.DataFrame([{"product": product, "market": market, **(context or {})}])
        return self.predict_many(embed([summary], progress=False), row, top)[0]

    def save(self, path):
        """Atomic: the service never loads a half-written model."""
        path = Path(path)
        tmp = ws.atomic_target(path)
        joblib.dump({"model": self.model, "encoder": self.encoder, "categorical": self.categorical,
                     "meta": self.meta}, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        return cls(d["model"], d["encoder"], d["categorical"], d["meta"])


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


def load_for(purpose="service"):
    """The model to use, or None when disabled / not trained yet.

    purpose="service" prefers the model trained on all rows; "evaluate" only accepts the train-split model,
    so evaluation never sees the rows it scores.
    """
    c = CFG.get("trained_classifier") or {}
    if not c.get("enabled"):
        return None
    scopes = ["all", "train"] if purpose == "service" else ["train"]
    for scope in scopes:
        path = model_path(scope)
        if path.exists():
            model = TrainedCauseModel.load(path)
            log.info("trained classifier %s: %d codes, trained %s", path.name, len(model.classes), model.meta.get("trained_at"))
            return model
    log.warning("trained_classifier.enabled is true but no model file for %s; run `train-classifier`%s",
                purpose, "" if purpose == "service" else " (without --all)")
    return None
