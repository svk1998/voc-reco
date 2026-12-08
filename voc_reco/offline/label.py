"""Phase 3: label every distinct cause / resolution text with a taxonomy code."""
import logging

import pandas as pd

from voc_reco.clients.llm import label_schema, map_json
from voc_reco.config import CFG
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.prompts import LABEL, domain
from voc_reco.offline.master import build_master

log = logging.getLogger(__name__)
MAX_CHARS = 500


def _prompt(field, tax_text, chunk):
    multi = (" You may add a second code in code_2 only if the text clearly describes two separate "
             "actions; otherwise code_2 is NONE.") if field == "resolution" else ""
    texts = "\n".join(f"{i}. {t[:MAX_CHARS]}" for i, t in enumerate(chunk, 1))
    return LABEL.format(domain=domain(), title=field.capitalize(), tax=tax_text, field=field, multi=multi,
                        unknown=tx.UNKNOWN[field], other=tx.OTHER[field], texts=texts,
                        second='"code_2": "NONE", ' if field == "resolution" else "")


def label_texts(texts, field, tax, batch_size=None, shuffle_seed=None):
    """Returns [{"code", "code_2", "confidence"}] per text. Invalid answers -> NEEDS_REVIEW."""
    batch_size = batch_size or CFG["taxonomy"].get("label_batch_size", 10)
    codes = set(tax["code"])
    shown = tax.sample(frac=1, random_state=shuffle_seed) if shuffle_seed is not None else tax
    tax_text = tx.prompt_text(shown)
    schema = label_schema(codes, with_second=(field == "resolution"))

    out = [None] * len(texts)
    todo = list(range(len(texts)))
    for size in (batch_size, max(1, batch_size // 3)):          # second pass retries failures in small batches
        chunks = [todo[s:s + size] for s in range(0, len(todo), size)]
        results = map_json([_prompt(field, tax_text, [texts[i] for i in c]) for c in chunks],
                           schema=schema, desc=f"label {field}")
        for chunk, res in zip(chunks, results):
            items = {o.get("i"): o for o in (res or {}).get("items", []) if isinstance(o, dict)}
            for pos, idx in enumerate(chunk, 1):
                o = items.get(pos)
                if o and o.get("code") in codes:
                    second = o.get("code_2")
                    out[idx] = {"code": o["code"],
                                "code_2": second if second in codes and second != o["code"] else None,
                                "confidence": float(o.get("confidence") or 0)}
        todo = [i for i in todo if out[i] is None]
        if not todo:
            break
    for i in todo:
        out[i] = {"code": tx.NEEDS_REVIEW, "code_2": None, "confidence": 0.0}
    return out


def run(field, force=False):
    tax = tx.load(field)
    version = tx.version(tax)
    codes = set(tax["code"])
    df = ws.read(ws.CLEAN)
    counts = df[f"{field}_clean"].str.lower().value_counts()

    cache = ws.read(ws.label_cache(field)) if ws.exists(ws.label_cache(field)) else \
        pd.DataFrame(columns=["text", "code", "code_2", "confidence", "taxonomy_version"])
    if force:
        cache = cache.iloc[0:0]
    valid = cache[cache["code"].isin(codes)]
    labeled = set(valid["text"])
    todo = [t for t in counts.index if t not in labeled]
    log.info("%s texts: %d distinct | cached: %d | to label: %d", field, len(counts), len(counts) - len(todo), len(todo))

    if todo:
        labels = label_texts(todo, field, tax)
        new = pd.DataFrame(labels)
        new.insert(0, "text", todo)
        new["taxonomy_version"] = version
        cache = pd.concat([valid, new], ignore_index=True)
        ws.write(cache, ws.label_cache(field))

    master = build_master()
    code_col = f"{field}_code"
    log.info("top codes:\n%s", master[code_col].value_counts().head(25).to_string())
    log.info("NEEDS_REVIEW rows: %d", int((master[code_col] == tx.NEEDS_REVIEW).sum()))

    # optional self-review sheet: up to 3 rows per code
    qa = master.sort_values("voc_id").groupby(code_col).head(3)
    qa = qa[["voc_id", f"{field}_clean", code_col, f"{field}_label_conf"]].assign(is_correct="")
    ws.write(qa, f"qa_{field}_labels.xlsx")
    return master
