"""File locations inside work_dir."""
import os
from pathlib import Path

import pandas as pd

from voc_reco.config import CFG

CLEAN = "voc_clean.parquet"
MASTER = "voc_master.parquet"
UNLABELED = "unlabeled.parquet"
SUMMARY_CACHE = "summary_cache.parquet"
PLAYBOOK = "playbook.parquet"


def label_cache(field):
    return f"label_cache_{field}.parquet"


def taxonomy_file(field):
    return f"{field}_taxonomy.xlsx"


def draft_file(field):
    return f"{field}_taxonomy_draft.xlsx"


def clusters_file(field):
    return f"{field}_clusters.parquet"


def work_dir() -> Path:
    p = Path(CFG["work_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def wpath(name) -> Path:
    p = work_dir() / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def exists(name) -> bool:
    return (work_dir() / name).exists()


def read(name) -> pd.DataFrame:
    p = wpath(name)
    if p.suffix == ".xlsx":
        return pd.read_excel(p)
    return pd.read_parquet(p)


def atomic_target(path: Path) -> Path:
    """Temporary file next to `path` (same suffix, so writers pick the right format)."""
    return path.with_name(f".{path.stem}.tmp{path.suffix}")


def write(df, name):
    """Write via a temporary file + rename, so a crash never leaves a half-written cache behind."""
    p = wpath(name)
    tmp = atomic_target(p)
    try:
        if p.suffix == ".xlsx":
            df.to_excel(tmp, index=False)
        else:
            df.to_parquet(tmp, index=False)
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()
    return p
