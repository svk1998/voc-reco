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

from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.config import CFG
from voc_reco.clients.embed import embed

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
