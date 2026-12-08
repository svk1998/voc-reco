"""Write taxonomy, playbook and labeled VoCs to MySQL reco_* tables (read by the service)."""
import logging

import pandas as pd

from voc_reco.clients import db
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.text import context_fields

log = logging.getLogger(__name__)

VOC_COLS = ["voc_id", "created_at", "year", "product", "market", "voc_summary", "cause_code", "cause_label_conf",
            "resolution_code", "resolution_code_2", "resolution_label_conf", "dup_group", "split", "taxonomy_version"]
SCHEMA_CONTEXT = ["device_type", "app_version", "os", "model"]       # context columns that exist in reco_voc


def run():
    for field in ("cause", "resolution"):
        t = tx.load(field)
        out = pd.DataFrame({"kind": field, "code": t["code"], "category": t["category"], "name": t["name"],
                            "definition": t["definition"], "include_text": t["include"], "exclude_text": t["exclude"],
                            "standard_steps": t["standard_steps"], "customer_steps": t["customer_steps"],
                            "owner_team": t["owner_team"],
                            "n_rows": pd.to_numeric(t["n_rows"], errors="coerce"),
                            "taxonomy_version": tx.version(t)})
        db.replace_rows("reco_taxonomy", out, "WHERE kind = :kind AND taxonomy_version = :v",
                        {"kind": field, "v": tx.version(t)})
        log.info("reco_taxonomy: %d %s codes (%s)", len(out), field, tx.version(t))

    from voc_reco.core.customer_steps import FILE as STEPS_FILE
    from voc_reco.core.customer_steps import from_frame
    if ws.exists(STEPS_FILE):
        steps = from_frame(ws.read(STEPS_FILE))
        db.replace_rows("reco_customer_steps", pd.DataFrame(
            [{"resolution_code": c, "product": p, "customer_steps": s} for (c, p), s in steps.items()]))
        log.info("reco_customer_steps: %d rows", len(steps))

    pb = ws.read(ws.PLAYBOOK)
    db.replace_rows("reco_playbook", pb)
    log.info("reco_playbook: %d rows", len(pb))

    m = ws.read(ws.MASTER)
    cols = [c for c in VOC_COLS + [c for c in context_fields() if c in SCHEMA_CONTEXT] if c in m]
    db.replace_rows("reco_voc", m[cols])
    log.info("reco_voc: %d rows", len(m))
