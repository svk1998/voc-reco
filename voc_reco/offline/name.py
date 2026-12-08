"""Phase 2b: LLM names each cluster, groups codes into categories, flags duplicates.

Output: work/<field>_taxonomy_draft.xlsx with an `action` column you can edit
(keep / merge / rename / drop), then run `apply-taxonomy`.
"""
import logging
import re

import numpy as np
import pandas as pd

from voc_reco.clients.embed import embed
from voc_reco.clients.llm import chat_json, map_json
from voc_reco.config import CFG
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.prompts import CATEGORIES, MEANING, NAME, PATTERN, SAME_PAIR, areas, domain

log = logging.getLogger(__name__)

PAIR_SIM = 0.88          # definition similarity that triggers an LLM "same meaning?" check

NAME_SCHEMA = {"type": "object",
               "required": ["code", "name", "definition", "include", "exclude", "is_coherent", "note"],
               "properties": {"code": {"type": "string"}, "name": {"type": "string"},
                              "definition": {"type": "string"}, "include": {"type": "string"},
                              "exclude": {"type": "string"}, "is_coherent": {"type": "boolean"},
                              "note": {"type": "string"}}}
CATEGORY_SCHEMA = {"type": "object", "required": ["categories"],
                   "properties": {"categories": {"type": "array", "items": {
                       "type": "object", "required": ["category", "codes"],
                       "properties": {"category": {"type": "string"},
                                      "codes": {"type": "array", "items": {"type": "string"}}}}}}}
SAME_SCHEMA = {"type": "object", "required": ["same", "reason"],
               "properties": {"same": {"type": "boolean"}, "reason": {"type": "string"}}}


def sanitize_code(code, field):
    prefix = "CAUSE_" if field == "cause" else "RES_"
    code = re.sub(r"[^A-Z0-9_]+", "_", str(code or "").upper()).strip("_")
    code = re.sub(r"_+", "_", code)
    if not code.startswith(prefix):
        code = prefix + code
    return code[:40].rstrip("_")


def dedupe_codes(codes):
    seen, out = {}, []
    for c in codes:
        seen[c] = seen.get(c, 0) + 1
        out.append(c if seen[c] == 1 else f"{c[:37]}_{seen[c]}")
    return out


def categorize(field, tax):
    entries = "\n".join(f"{r.code}: {r.name}" for r in tax.itertuples())
    res = chat_json(CATEGORIES.format(field=field, domain_name=CFG["domain"]["name"], entries=entries),
                    schema=CATEGORY_SCHEMA, max_tokens=8192)
    mapping = {}
    for cat in res.get("categories", []):
        for code in cat.get("codes", []):
            mapping.setdefault(code, re.sub(r"[^A-Z0-9_]+", "_", str(cat.get("category", "")).upper()))
    return tax["code"].map(mapping).fillna("UNCATEGORIZED")


def resolve_merges(pairs, sizes):
    """pairs: [(a, b)] judged the same. Smaller code merges into the larger; chains are followed."""
    target = {}

    def root(c):
        while c in target:
            c = target[c]
        return c

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        small, big = (ra, rb) if sizes.get(ra, 0) < sizes.get(rb, 0) else (rb, ra)
        target[small] = big
    return {c: root(c) for c in target}


def duplicate_pairs(field, tax):
    vecs = embed([f"{r.name}: {r.definition}" for r in tax.itertuples()], progress=False)
    sims = vecs @ vecs.T
    idx = [(i, j) for i in range(len(tax)) for j in range(i + 1, len(tax)) if sims[i, j] >= PAIR_SIM]
    if not idx:
        return {}
    codes = tax["code"].tolist()
    text = {r.code: f"{r.code}: {r.definition}" for r in tax.itertuples()}
    prompts = [SAME_PAIR.format(field=field, domain_name=CFG["domain"]["name"], a=text[codes[i]],
                                b=text[codes[j]], thing="root cause" if field == "cause" else "action")
               for i, j in idx]
    answers = map_json(prompts, schema=SAME_SCHEMA, desc="duplicate check")
    same = [(codes[i], codes[j]) for (i, j), a in zip(idx, answers) if a and a.get("same")]
    return resolve_merges(same, dict(zip(tax["code"], tax["n_rows"])))


def run(field):
    clusters = ws.read(ws.clusters_file(field))
    groups = [(c, g.sort_values("n", ascending=False)) for c, g in clusters[clusters["cluster"] >= 0].groupby("cluster")]
    prompts = []
    for _, g in groups:
        rest = g.iloc[20:]
        sample = pd.concat([g.head(20), rest.sample(min(5, len(rest)), random_state=0)])
        texts = "\n".join(f"- {t[:300]} ({n})" for t, n in zip(sample["text"], sample["n"]))
        prompts.append(NAME.format(field=field, domain=domain(), texts=texts, meaning=MEANING[field],
                                   area_word="areas" if field == "cause" else "actions",
                                   areas=areas(field), pattern=PATTERN[field]))
    results = map_json(prompts, schema=NAME_SCHEMA, desc=f"name {field} clusters")

    rows = []
    for (cluster, g), res in zip(groups, results):
        if not res:
            log.warning("cluster %s could not be named; its texts will be labeled against the other codes", cluster)
            continue
        rows.append({"code": sanitize_code(res.get("code"), field), "name": res.get("name", ""),
                     "definition": res.get("definition", ""), "include": res.get("include", ""),
                     "exclude": res.get("exclude", ""), "is_coherent": res.get("is_coherent", True),
                     "note": res.get("note", ""), "cluster": cluster, "n_unique_texts": len(g),
                     "n_rows": int(g["n"].sum()), "sample_texts": " | ".join(g["text"].head(10).str[:120])})
    tax = pd.DataFrame(rows)
    tax["code"] = dedupe_codes(tax["code"])
    tax["category"] = categorize(field, tax)
    merges = duplicate_pairs(field, tax)
    log.info("named %d codes; %d suggested merges", len(tax), len(merges))

    for code, category, name, definition in tx.CATCH_ALL[field]:
        if code not in set(tax["code"]):
            tax.loc[len(tax)] = {"code": code, "category": category, "name": name, "definition": definition,
                                 "n_rows": 0, "is_coherent": True}
    tax["merge_into"] = tax["code"].map(merges).fillna("")
    tax["action"] = np.where(tax["merge_into"] != "", "merge", "keep")
    tax["new_code"] = ""
    tax["comment"] = ""
    tax["standard_steps"] = ""
    tax["customer_steps"] = ""
    tax["owner_team"] = ""
    cols = ["action", "code", "merge_into", "new_code", "category", "name", "definition", "include", "exclude",
            "n_rows", "n_unique_texts", "is_coherent", "note", "sample_texts", "standard_steps", "customer_steps", "owner_team",
            "comment", "cluster"]
    tax = tax[cols].sort_values(["category", "n_rows"], ascending=[True, False])
    path = ws.write(tax, ws.draft_file(field))
    log.info("draft taxonomy: %s  -> review it (optional), then run apply-taxonomy", path)
    return tax
