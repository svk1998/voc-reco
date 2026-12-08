"""Phase 4: build the playbook from all labeled rows and write it to work_dir."""
import logging

from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.playbook import build

log = logging.getLogger(__name__)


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
