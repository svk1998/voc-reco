"""Turn a reviewed draft into the active taxonomy, bump its version, remap cached labels.

Draft `action` values: keep | merge (uses merge_into) | rename (uses new_code) | drop (-> OTHER code).
"""
import json
import logging

import pandas as pd

from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.offline.master import build_master

log = logging.getLogger(__name__)


def code_map_from_draft(draft: pd.DataFrame, field) -> dict:
    """old code -> final code, with chains (A->B, B->C) resolved."""
    mapping = {}
    for r in draft.itertuples():
        action = str(r.action or "keep").strip().lower()
        if action == "merge" and str(r.merge_into).strip():
            mapping[r.code] = str(r.merge_into).strip()
        elif action == "rename" and str(r.new_code).strip():
            mapping[r.code] = str(r.new_code).strip()
        elif action == "drop":
            mapping[r.code] = tx.OTHER[field]

    def final(code):
        seen = set()
        while code in mapping and code not in seen:
            seen.add(code)
            code = mapping[code]
        return code

    return {c: final(c) for c in mapping}


def apply_map_to_cache(field, mapping, version):
    if not ws.exists(ws.label_cache(field)):
        return
    cache = ws.read(ws.label_cache(field))
    cache["code"] = cache["code"].replace(mapping)
    if "code_2" in cache:
        cache["code_2"] = cache["code_2"].replace(mapping)
        cache.loc[cache["code_2"] == cache["code"], "code_2"] = None
    cache["taxonomy_version"] = version
    ws.write(cache, ws.label_cache(field))


def run(field, src=None):
    draft = ws.read(src or ws.draft_file(field)).fillna("")
    mapping = code_map_from_draft(draft, field)
    kept = draft[draft["action"].str.strip().str.lower().isin(["keep", "rename", "split", ""])].copy()
    kept["code"] = kept["code"].replace(mapping)
    kept = kept.drop_duplicates("code")

    missing_targets = set(mapping.values()) - set(kept["code"]) - {tx.OTHER[field]}
    if missing_targets:
        raise ValueError(f"merge/rename targets not in the kept codes: {sorted(missing_targets)}")
    for code, category, name, definition in tx.CATCH_ALL[field]:
        if code not in set(kept["code"]):
            kept.loc[len(kept) + 10_000] = {"code": code, "category": category, "name": name, "definition": definition}

    current = tx.version(tx.load(field)) if ws.exists(ws.taxonomy_file(field)) else "draft"
    version = tx.next_version(current)
    kept["taxonomy_version"] = version
    cols = [c for c in tx.COLUMNS + ["is_coherent", "note", "sample_texts", "comment"] if c in kept]
    ws.write(kept[cols], ws.taxonomy_file(field))
    ws.wpath(f"{field}_code_map_{version}.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    apply_map_to_cache(field, mapping, version)
    if ws.exists(ws.CLEAN):
        build_master()
    log.info("%s taxonomy %s: %d codes (%d remapped)", field, version, len(kept), len(mapping))
    return kept
