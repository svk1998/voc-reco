"""MySQL access. Source tables are only read; writes go to reco_* tables."""
import json
from functools import lru_cache

import pandas as pd

from voc_reco.config import CFG


@lru_cache
def engine():
    from sqlalchemy import create_engine
    return create_engine(CFG["mysql"]["url"], pool_pre_ping=True, pool_recycle=3600)


def read_sql(query, params=None) -> pd.DataFrame:
    from sqlalchemy import text
    with engine().connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


def replace_rows(table, df, where="", params=None):
    """Delete rows (all, or matching `where`) and insert df, in one transaction."""
    from sqlalchemy import text
    with engine().begin() as conn:
        conn.execute(text(f"DELETE FROM {table} {where}"), params or {})
        if len(df):
            df.to_sql(table, conn, if_exists="append", index=False, chunksize=1000, method="multi")


def insert_row(table, row: dict):
    from sqlalchemy import text
    row = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
    cols = ", ".join(row)
    vals = ", ".join(f":{k}" for k in row)
    with engine().begin() as conn:
        conn.execute(text(f"INSERT INTO {table} ({cols}) VALUES ({vals})"), row)
