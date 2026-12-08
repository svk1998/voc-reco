"""Train / valid / test split by duplicate group, newest VoCs held out."""
import hashlib

import numpy as np
import pandas as pd

from voc_reco.config import CFG


def _unit(key) -> float:
    """Stable pseudo-random number in [0, 1) for a group key (same answer on every run)."""
    return int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16) / 16 ** 8


def assign_split(df: pd.DataFrame, cfg=None) -> pd.Series:
    cfg = cfg or CFG["split"]
    if "created_at" in df and df["created_at"].notna().any() and cfg.get("test_from"):
        first = df.groupby("dup_group")["created_at"].min()
        test_from, valid_from = pd.Timestamp(cfg["test_from"]), pd.Timestamp(cfg["valid_from"])
        labels = np.where(first >= test_from, "test", np.where(first >= valid_from, "valid", "train"))
    else:
        first = df.groupby("dup_group")["year"].min()
        latest = df["year"].max()
        r = np.array([_unit(k) for k in first.index])
        t, v = cfg["test_frac"], cfg["valid_frac"]
        labels = np.where(first < latest, "train", np.where(r < t, "test", np.where(r < t + v, "valid", "train")))
    return df["dup_group"].map(pd.Series(labels, index=first.index))
