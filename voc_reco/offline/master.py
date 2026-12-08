"""voc_master.parquet = cleaned rows + cached labels + cached summaries + split.

Labels are cached per distinct text and summaries per VoC, so re-running any step
only sends new or changed rows to the LLM.
"""
import pandas as pd

from voc_reco.core import workspace as ws
from voc_reco.core.summary import text_hash
from voc_reco.core.text import context_fields
from voc_reco.offline.split import assign_split


def contexts(df):
    fields = [f for f in context_fields() if f in df]
    return [{f: r[f] for f in fields} for r in df[fields].to_dict("records")] if fields else [{} for _ in range(len(df))]


def build_master(save=True) -> pd.DataFrame:
    df = ws.read(ws.CLEAN)
    for field in ("cause", "resolution"):
        cols = [f"{field}_code", f"{field}_label_conf"] + (["resolution_code_2"] if field == "resolution" else [])
        if not ws.exists(ws.label_cache(field)):
            for c in cols:
                df[c] = None
            continue
        cache = ws.read(ws.label_cache(field)).drop_duplicates("text", keep="last").set_index("text")
        key = df[f"{field}_clean"].str.lower()
        df[f"{field}_code"] = key.map(cache["code"])
        df[f"{field}_label_conf"] = key.map(cache["confidence"])
        if field == "resolution":
            df["resolution_code_2"] = key.map(cache["code_2"])
        if field == "cause":
            df["taxonomy_version"] = key.map(cache["taxonomy_version"])

    df["voc_summary"] = None
    if ws.exists(ws.SUMMARY_CACHE):
        sc = ws.read(ws.SUMMARY_CACHE).drop_duplicates("voc_id", keep="last").set_index("voc_id")
        hashes = [text_hash(t, c) for t, c in zip(df["voc_clean"], contexts(df))]
        same = df["voc_id"].map(sc["text_hash"]).values == pd.Series(hashes).values
        df["voc_summary"] = df["voc_id"].map(sc["summary"]).where(same, None)

    df["split"] = assign_split(df)
    if save:
        ws.write(df, ws.MASTER)
    return df
