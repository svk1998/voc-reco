"""Optional: train the cause classifier (third signal next to Qwen and the neighbour vote)."""
import logging

from .. import taxonomy as tx
from .. import workspace as ws
from ..trained import model_path, topk_accuracy, train

log = logging.getLogger(__name__)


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
