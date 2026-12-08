"""Phase 5a: LLM summary for every VoC (cached; resumable)."""
import logging

import pandas as pd

from voc_reco.core import workspace as ws
from voc_reco.core.summary import summarize_items, text_hash
from voc_reco.offline.master import build_master, contexts

log = logging.getLogger(__name__)

WAVE = 2000          # rows per checkpoint


def run(batch_size=10):
    df = ws.read(ws.CLEAN)
    ctx = contexts(df)
    df["text_hash"] = [text_hash(t, c) for t, c in zip(df["voc_clean"], ctx)]
    df["ctx"] = ctx

    cache = ws.read(ws.SUMMARY_CACHE) if ws.exists(ws.SUMMARY_CACHE) else \
        pd.DataFrame(columns=["voc_id", "text_hash", "summary"])
    done = set(zip(cache["voc_id"], cache["text_hash"]))
    todo = df[[(v, h) not in done for v, h in zip(df["voc_id"], df["text_hash"])]]
    log.info("summaries cached: %d | to do: %d", len(df) - len(todo), len(todo))

    for start in range(0, len(todo), WAVE):
        wave = todo.iloc[start:start + WAVE]
        summaries = summarize_items(list(zip(wave["voc_clean"], wave["ctx"])), batch_size=batch_size)
        new = pd.DataFrame({"voc_id": wave["voc_id"].values, "text_hash": wave["text_hash"].values,
                            "summary": summaries})
        cache = pd.concat([cache, new], ignore_index=True)
        ws.write(cache, ws.SUMMARY_CACHE)                 # checkpoint
        log.info("summarized %d / %d", min(start + WAVE, len(todo)), len(todo))

    build_master()
