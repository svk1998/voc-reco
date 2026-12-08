"""Taxonomy quality checks that need no domain expert.

1. Resolutions validate causes: causes with the same resolution mix are merge candidates;
   causes whose top resolution is rare are too broad.
2. Small codes (< min_rows_per_code) are merge candidates.
3. Double labeling: a sample is labeled again with the taxonomy shuffled; low agreement
   means a definition is ambiguous.
4. LLM critic: overlapping and vague definitions.

Writes work/taxonomy_check_<field>.xlsx and a new draft with suggested actions.
"""
import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy

from voc_reco.clients.embed import embed
from voc_reco.clients.llm import chat_json, free_schema, map_json
from voc_reco.config import CFG
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.prompts import CRITIC, SAME_PAIR
from voc_reco.offline.label import label_texts
from voc_reco.offline.name import SAME_SCHEMA, resolve_merges

log = logging.getLogger(__name__)


def resolution_profile(master: pd.DataFrame) -> tuple:
    """Per cause: rows, top resolution and its share, entropy; plus the cause x resolution share matrix."""
    m = master[~master["cause_code"].isin(tx.SKIP_CAUSES) & master["resolution_code"].notna()]
    ct = pd.crosstab(m["cause_code"], m["resolution_code"])
    probs = ct.div(ct.sum(axis=1), axis=0)
    prof = pd.DataFrame({"n": ct.sum(axis=1), "top_resolution": probs.idxmax(axis=1),
                         "top_share": probs.max(axis=1),
                         "entropy_bits": [entropy(row, base=2) for row in probs.values]})
    return prof, probs


def js_pairs(probs: pd.DataFrame, sizes: pd.Series, max_dist, min_n=20):
    """Cause pairs whose resolution distributions are closer than max_dist (Jensen-Shannon, base 2)."""
    codes = [c for c in probs.index if sizes.get(c, 0) >= min_n]
    out = []
    for i, a in enumerate(codes):
        for b in codes[i + 1:]:
            d = float(jensenshannon(probs.loc[a].values, probs.loc[b].values, base=2))
            if d < max_dist:
                out.append((a, b, d))
    return sorted(out, key=lambda x: x[2])


def nearest_by_definition(tax, codes):
    """For each code in `codes`, the most similar other code by definition embedding."""
    if not codes:
        return {}
    vecs = embed([f"{r.name}: {r.definition}" for r in tax.itertuples()], progress=False)
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -1)
    names = tax["code"].tolist()
    return {c: names[int(sims[names.index(c)].argmax())] for c in codes if c in names}


def agreement(field, tax, master, sample_size):
    col = f"{field}_clean"
    texts = master[col].str.lower()
    codes = master[f"{field}_code"]
    pool = pd.DataFrame({"text": texts, "code": codes}).drop_duplicates("text")
    pool = pool[pool["code"] != tx.NEEDS_REVIEW]
    weights = texts.value_counts().reindex(pool["text"]).values
    sample = pool.sample(min(sample_size, len(pool)), weights=weights, random_state=7)
    again = label_texts(sample["text"].tolist(), field, tax, shuffle_seed=7)
    sample = sample.assign(code_again=[a["code"] for a in again])
    sample["agree"] = sample["code"] == sample["code_again"]
    per_code = sample.groupby("code")["agree"].agg(["mean", "size"]).rename(columns={"mean": "agreement", "size": "n_sample"})
    return float(sample["agree"].mean()), per_code, sample


def run(field):
    c = CFG["taxonomy"]
    tax = tx.load(field)
    master = ws.read(ws.MASTER)
    code_col = f"{field}_code"
    codes = tax.set_index("code")
    report = codes[["category", "name", "definition"]].copy()
    report["n_rows"] = master[code_col].value_counts().reindex(report.index).fillna(0).astype(int)
    suggest = {}                                            # code -> (action, target, reason)

    merge_rows = []
    if field == "cause":
        prof, probs = resolution_profile(master)
        report = report.join(prof[["top_resolution", "top_share", "entropy_bits"]])
        candidates = js_pairs(probs, prof["n"], c["js_merge"])
        if candidates:
            text = {r.code: f"{r.code}: {r.definition}" for r in tax.itertuples()}
            answers = map_json([SAME_PAIR.format(field=field, domain_name=CFG["domain"]["name"],
                                                 a=text.get(a, a), b=text.get(b, b), thing="root cause")
                                for a, b, _ in candidates], schema=SAME_SCHEMA, desc="merge check")
            same = []
            for (a, b, d), ans in zip(candidates, answers):
                is_same = bool(ans and ans.get("same"))
                merge_rows.append({"a": a, "b": b, "js_distance": round(d, 3), "llm_same": is_same,
                                   "reason": (ans or {}).get("reason", "")})
                if is_same or d < c["js_merge"] / 3:        # near-identical fixes: merge even if wording differs
                    same.append((a, b))
            for small, big in resolve_merges(same, report["n_rows"].to_dict()).items():
                suggest[small] = ("merge", big, "same resolution mix")
        broad = prof[(prof["n"] >= 50) & (prof["top_share"] < c["broad_top_share"])].index
        for code in broad:
            suggest.setdefault(code, ("keep", "", "BROAD: fixes vary a lot; consider splitting (re-cluster its texts)"))

    catch_all = {code for code, *_ in tx.CATCH_ALL[field]}
    small = [k for k, n in report["n_rows"].items() if n < c["min_rows_per_code"] and k not in catch_all and k not in suggest]
    for code, target in nearest_by_definition(tax, small).items():
        suggest[code] = ("merge", target, f"only {report.at[code, 'n_rows']} rows")

    overall, per_code, sample = agreement(field, tax, master, c["check_sample"])
    report = report.join(per_code)
    for code in per_code[(per_code["n_sample"] >= 5) & (per_code["agreement"] < 0.8)].index:
        suggest.setdefault(code, ("keep", "", "AMBIGUOUS: labels disagree; sharpen definition/exclude"))

    critic = chat_json(CRITIC.format(field=field, domain_name=CFG["domain"]["name"], tax=tx.prompt_text(tax)),
                       schema=free_schema(), max_tokens=4096)

    report["suggested_action"] = [suggest.get(k, ("keep", "", ""))[0] for k in report.index]
    report["suggested_target"] = [suggest.get(k, ("keep", "", ""))[1] for k in report.index]
    report["reason"] = [suggest.get(k, ("keep", "", ""))[2] for k in report.index]

    path = ws.wpath(f"taxonomy_check_{field}.xlsx")
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame([{"field": field, "codes": len(tax), "label_agreement": round(overall, 3),
                       "gate_2_pass (>= 0.85)": overall >= 0.85,
                       "suggested_merges": sum(1 for v in suggest.values() if v[0] == "merge"),
                       "flagged": sum(1 for v in suggest.values() if v[0] == "keep")}]).to_excel(xw, sheet_name="summary", index=False)
        report.reset_index().to_excel(xw, sheet_name="codes", index=False)
        pd.DataFrame(merge_rows).to_excel(xw, sheet_name="merge_candidates", index=False)
        pd.DataFrame(critic.get("overlaps", [])).to_excel(xw, sheet_name="critic_overlaps", index=False)
        pd.DataFrame(critic.get("vague", [])).to_excel(xw, sheet_name="critic_vague", index=False)
        sample.to_excel(xw, sheet_name="double_label_sample", index=False)

    draft = tax.copy()
    draft["action"] = draft["code"].map(lambda k: suggest.get(k, ("keep",))[0])
    draft["merge_into"] = draft["code"].map(lambda k: suggest.get(k, ("", ""))[1])
    draft["new_code"] = ""
    draft["comment"] = draft["code"].map(lambda k: suggest.get(k, ("", "", ""))[2])
    ws.write(draft, ws.draft_file(field))
    log.info("label agreement %.1f%% | report %s | new draft %s -> run apply-taxonomy to accept",
             100 * overall, path, ws.wpath(ws.draft_file(field)))
    return overall
