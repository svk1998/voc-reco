"""Phase 8: score each stage on held-out VoCs and compare with baselines.

B0 current RAG (optional file) | B1 product+market majority | B2 neighbour vote only | B3 full pipeline |
B4 trained classifier alone (only when trained_classifier.enabled).
The playbook is rebuilt from train rows in memory, and Qdrant is searched with split=train,
so nothing from the evaluated rows leaks in.
"""
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from tqdm import tqdm

from voc_reco.config import CFG
from voc_reco.core import playbook as pbk
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.contracts import as_result, require_columns
from voc_reco.core.text import row_context
from voc_reco.offline.label import label_texts
from voc_reco.online.classifier import CauseClassifier, combine
from voc_reco.online.retriever import Retriever
from voc_reco.online.trained_model import load_for

EVAL_COLUMNS = ["voc_id", "split", "product", "market", "voc_clean", "voc_summary", "cause_code", "resolution_code"]

log = logging.getLogger(__name__)


def hit(pred, gold):
    return bool(set(pred) & gold)


def evaluate_row(r, retriever, clf, pb, baseline):
    neigh, best_sim = retriever.search(r["voc_summary"], r["voc_clean"], r["product"], r["market"])
    out = clf.classify(r["voc_clean"], r["voc_summary"], r["product"], r["market"], row_context(r), neigh, best_sim)
    causes = [c["code"] for c in out["causes"]]
    knn_causes = [c for c, _ in sorted(out["knn_scores"].items(), key=lambda kv: -kv[1])]
    clf_causes = [c for c, _ in sorted(out["clf_scores"].items(), key=lambda kv: -kv[1])]
    gold_res = tx.gold_resolutions(r)
    res_b3 = pbk.resolutions_for(causes, pb, r["product"], r["market"])
    res_b2 = pbk.resolutions_for(knn_causes, pb, r["product"], r["market"])
    res_b1 = baseline(r["product"], r["market"])
    return {
        "voc_id": r["voc_id"], "product": r["product"], "market": r["market"],
        "gold_cause": r["cause_code"], "pred_cause": causes[0] if causes else "",
        "top3_causes": ", ".join(causes), "knn_top_cause": knn_causes[0] if knn_causes else "",
        "clf_top3_causes": ", ".join(clf_causes[:3]),
        "b4_hit3": hit(pbk.resolutions_for(clf_causes, pb, r["product"], r["market"]), gold_res) if clf_causes else None,
        "recall15": r["cause_code"] in set(neigh["cause_code"]) if len(neigh) else False,
        "gold_res": ", ".join(sorted(gold_res)), "pred_res": ", ".join(res_b3),
        "b3_hit1": hit(res_b3[:1], gold_res), "b3_hit2": hit(res_b3[:2], gold_res), "b3_hit3": hit(res_b3, gold_res),
        "b2_hit3": hit(res_b2, gold_res), "b1_hit3": hit(res_b1, gold_res),
        "top_score": out["causes"][0]["score"] if out["causes"] else 0.0,
        "new_issue": out["new_issue"], "best_sim": out["best_sim"],
        "llm_scores": json.dumps(out["llm_scores"]), "knn_scores": json.dumps(out["knn_scores"]),
        "clf_scores": json.dumps(out["clf_scores"]),
    }


def tune_weights(ev):
    """Top-1/top-3 cause accuracy over a 0.1-step weight grid, from stored scores (no new LLM calls).

    Without trained-classifier scores the grid is w_llm + w_knn = 1; with them, all
    (w_llm, w_knn, w_clf) summing to 1.
    """
    llm = [json.loads(s) for s in ev["llm_scores"]]
    knn = [json.loads(s) for s in ev["knn_scores"]]
    clf = [json.loads(s) for s in ev["clf_scores"]] if "clf_scores" in ev else [{} for _ in llm]
    steps = range(11)
    if any(clf):
        grid = [(a / 10, b / 10, (10 - a - b) / 10) for a in steps for b in steps if a + b <= 10]
    else:
        grid = [(a / 10, (10 - a) / 10, 0.0) for a in steps]
    rows = []
    for w_llm, w_knn, w_clf in grid:
        ranked = [[c for c, _ in combine(l, k, w_llm, w_knn, clf=f, w_clf=w_clf)] for l, k, f in zip(llm, knn, clf)]
        rows.append({"w_llm": w_llm, "w_knn": w_knn, "w_clf": w_clf,
                     "top1": np.mean([bool(r) and r[0] == g for r, g in zip(ranked, ev["gold_cause"])]),
                     "top3": np.mean([g in r for r, g in zip(ranked, ev["gold_cause"])])})
    return pd.DataFrame(rows)


def calibration(ev):
    """Top-1 accuracy by top score bucket: pick unknown_conf where accuracy drops below ~50%."""
    buckets = pd.cut(ev["top_score"], [0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    return ev.groupby(buckets)["top1_cause"].agg(["mean", "size"]).rename(columns={"mean": "top1_accuracy", "size": "rows"})


def old_rag_score(path, master, res_tax):
    """B0: map the current system's free-text answers (columns voc_id, answer) to resolution codes."""
    old = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_csv(path)
    old["voc_id"] = old["voc_id"].astype(str)
    old = old.merge(master[["voc_id", "resolution_code", "resolution_code_2"]], on="voc_id")
    labels = label_texts(old["answer"].fillna("").astype(str).tolist(), "resolution", res_tax)
    hits = [hit([lab["code"], lab["code_2"]], tx.gold_resolutions(r))
            for lab, r in zip(labels, old.to_dict("records"))]
    return float(np.mean(hits)) if hits else None, len(hits)


def review_replies(split="test", n=50, recommender=None):
    """Full pipeline (train-only playbook and index) on n VoCs -> Excel for reviewing customer replies."""
    from voc_reco.online.recommender import Recommender
    m = ws.read(ws.MASTER)
    require_columns(m, ["voc_id", "split", "product", "market", "voc_text", "voc_clean", "resolution_text"],
                    "review-replies")
    reco = recommender or Recommender.for_evaluation(m)
    rows = m[(m["split"] == split) & m["voc_clean"].notna()]
    rows = rows.sample(min(n, len(rows)), random_state=1)
    out = []
    for r in tqdm(rows.to_dict("records"), desc="replies"):
        res = as_result(reco.recommend(r["voc_text"], r["product"], r["market"], row_context(r)))
        reply = res.customer_reply
        out.append({"voc_id": r["voc_id"], "product": r["product"], "market": r["market"], "voc_text": r["voc_text"],
                    "recorded_resolution": r["resolution_text"],
                    "pred_cause": res.causes[0].code if res.causes else "",
                    "pred_resolutions": ", ".join(x.resolution_code for x in res.recommendations),
                    "confidence": res.confidence, "new_issue": res.new_issue,
                    "reply": reply.text if reply else "", "needs_review": reply.needs_review if reply else None,
                    "review_reasons": "; ".join(reply.review_reasons) if reply else "",
                    "verdict (send / edit / reject)": "", "reviewer_comment": ""})
    path = ws.wpath(f"eval/reply_review_{split}_{datetime.now():%Y%m%d_%H%M}.xlsx")
    pd.DataFrame(out).to_excel(path, index=False)
    log.info("reply review sheet: %s", path)
    return path


def run(split="valid", n=300, old_rag_file=None, retriever=None):
    m = require_columns(ws.read(ws.MASTER), EVAL_COLUMNS, "evaluate")
    train = m[m["split"] == "train"]
    pb = pbk.build(train)
    baseline = pbk.product_market_baseline(train)
    trained = load_for("evaluate")                 # train-split model only; None when disabled
    clf = CauseClassifier(tx.load("cause"), trained=trained)
    retriever = retriever or Retriever(splits=("train",))

    rows = m[(m["split"] == split) & m["voc_summary"].notna() & m["cause_code"].notna()]
    rows = rows.sample(min(n, len(rows)), random_state=0)
    records = rows.to_dict("records")
    with ThreadPoolExecutor(max_workers=CFG["llm"].get("concurrency", 4)) as pool:
        results = list(tqdm(pool.map(lambda r: evaluate_row(r, retriever, clf, pb, baseline), records),
                            total=len(records), desc=f"evaluate {split}"))
    ev = pd.DataFrame(results)
    ev["top1_cause"] = ev["gold_cause"] == ev["pred_cause"]
    ev["top3_cause"] = [g in p.split(", ") for g, p in zip(ev["gold_cause"], ev["top3_causes"])]
    ev["knn_top1"] = ev["gold_cause"] == ev["knn_top_cause"]
    ev["clf_top1"] = [p.split(", ")[0] == g for g, p in zip(ev["gold_cause"], ev["clf_top3_causes"])]
    ev["clf_top3"] = [g in p.split(", ") for g, p in zip(ev["gold_cause"], ev["clf_top3_causes"])]
    c = ev[~ev["gold_cause"].isin(tx.SKIP_CAUSES)]

    metrics = {
        "split": split, "rows": len(ev),
        "retrieval_recall@15": c["recall15"].mean(),
        "cause_top1": c["top1_cause"].mean(), "cause_top3": c["top3_cause"].mean(),
        "cause_macro_f1": f1_score(c["gold_cause"], c["pred_cause"], average="macro") if len(c) else None,
        "knn_only_top1 (B2)": c["knn_top1"].mean(),
        "res_hit@1 (B3)": ev["b3_hit1"].mean(),
        "res_hit@2 (B3; compare with B0)": ev["b3_hit2"].mean(),
        "res_hit@3 (B3)": ev["b3_hit3"].mean(),
        "res_hit@3 knn only (B2)": ev["b2_hit3"].mean(),
        "res_hit@3 product+market (B1)": ev["b1_hit3"].mean(),
        "new_issue_rate": ev["new_issue"].mean(),
        "top1_when_flagged": c.loc[c["new_issue"], "top1_cause"].mean(),
        "top1_when_not_flagged": c.loc[~c["new_issue"], "top1_cause"].mean(),
    }
    if trained is not None:
        metrics.update({"trained_clf_top1 (B4)": c["clf_top1"].mean(), "trained_clf_top3 (B4)": c["clf_top3"].mean(),
                        "res_hit@3 trained clf only (B4)": ev["b4_hit3"].astype(float).mean()})
    if old_rag_file:
        score, count = old_rag_score(old_rag_file, m, tx.load("resolution"))
        metrics["res_hit@2 current RAG (B0)"] = score
        metrics["current RAG rows"] = count

    out = ws.wpath(f"eval/{split}_{datetime.now():%Y%m%d_%H%M}")
    out.mkdir(parents=True, exist_ok=True)
    clean = {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else
                 (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)) for k, v in metrics.items()}
    (out / "metrics.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    ev.to_excel(out / "rows.xlsx", index=False)
    weights = tune_weights(c) if len(c) else pd.DataFrame()
    calib = calibration(c) if len(c) else pd.DataFrame()
    wrong = c[~c["top1_cause"]]
    confused = pd.DataFrame(Counter(zip(wrong["gold_cause"], wrong["pred_cause"])).most_common(30),
                            columns=["gold_pred", "count"])
    by_product = ev.groupby("product")[["top3_cause", "b3_hit3", "b1_hit3"]].mean().assign(rows=ev.groupby("product").size())
    with pd.ExcelWriter(out / "analysis.xlsx") as xw:
        weights.to_excel(xw, sheet_name="weight_grid", index=False)
        calib.to_excel(xw, sheet_name="calibration")
        confused.to_excel(xw, sheet_name="confused_pairs", index=False)
        by_product.to_excel(xw, sheet_name="by_product")

    for k, v in clean.items():
        log.info("%-32s %s", k, v)
    if len(weights):
        best = weights.sort_values(["top3", "top1"], ascending=False).iloc[0]
        log.info("best weights on %s: w_llm=%.1f w_knn=%.1f w_clf=%.1f (top1 %.3f, top3 %.3f)",
                 split, best.w_llm, best.w_knn, best.w_clf, best.top1, best.top3)
    log.info("details: %s", out)
    return clean
