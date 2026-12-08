"""Optional product-specific customer steps.

A resolution such as "reset the device" needs different steps for a sensor, a washer or a TV.
work/customer_steps.xlsx (published to MySQL reco_customer_steps) has the columns
resolution_code, product, customer_steps. An empty product applies to every product.
Lookup order: (code, product) -> (code, any product) -> customer_steps in the resolution taxonomy.
"""
import logging

import pandas as pd

from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.text import norm_product

log = logging.getLogger(__name__)

FILE = "customer_steps.xlsx"


def from_frame(df: pd.DataFrame) -> dict:
    out = {}
    for r in df.fillna("").itertuples():
        steps = str(r.customer_steps).strip()
        if str(r.resolution_code).strip() and steps:
            out[(str(r.resolution_code).strip(), norm_product(r.product) if str(r.product).strip() else "")] = steps
    return out


def _optional_source_errors():
    """Errors meaning "no usable steps table": missing file/table, unreadable sheet, wrong columns."""
    errors = (OSError, ValueError, KeyError, AttributeError)
    try:
        from sqlalchemy.exc import SQLAlchemyError
        return errors + (SQLAlchemyError,)
    except ImportError:
        return errors


def load(source="work") -> dict:
    """(resolution_code, product or "") -> approved steps. Empty when nothing was provided."""
    try:
        if source == "mysql":
            from voc_reco.clients import db
            return from_frame(db.read_sql("SELECT resolution_code, product, customer_steps FROM reco_customer_steps"))
        return from_frame(ws.read(FILE)) if ws.exists(FILE) else {}
    except _optional_source_errors() as e:       # optional table: never block the service
        log.warning("no product-specific customer steps loaded: %s: %s", type(e).__name__, e)
        return {}


def lookup(overrides: dict, code, product, fallback=""):
    return overrides.get((code, product)) or overrides.get((code, "")) or fallback


def write_template(min_rows=20):
    """Rows to fill: every resolution code (any product) + each code x product with >= min_rows VoCs.

    Writes customer_steps.xlsx, or customer_steps_template.xlsx when that file already exists.
    """
    master = ws.read(ws.MASTER)
    res_tax = tx.load("resolution")
    generic = dict(zip(res_tax["code"], res_tax["customer_steps"].fillna("")))
    current = load("work")
    m = master[master["resolution_code"].notna() & (master["resolution_code"] != tx.NEEDS_REVIEW)]
    volume = m.groupby(["resolution_code", "product"]).size().rename("vocs").reset_index()
    total = m.groupby("resolution_code").size()

    rows = [{"resolution_code": code, "product": "", "vocs": int(total.get(code, 0)),
             "customer_steps": current.get((code, "")) or generic.get(code, "")} for code in res_tax["code"]]
    for r in volume[volume["vocs"] >= min_rows].itertuples():
        rows.append({"resolution_code": r.resolution_code, "product": r.product, "vocs": int(r.vocs),
                     "customer_steps": current.get((r.resolution_code, r.product), "")})
    out = pd.DataFrame(rows).sort_values(["vocs", "resolution_code", "product"], ascending=[False, True, True])
    name = "customer_steps_template.xlsx" if ws.exists(FILE) else FILE
    path = ws.write(out, name)
    log.info("%s: %d rows (fill customer_steps; empty product = any product)", path, len(out))
    return path
