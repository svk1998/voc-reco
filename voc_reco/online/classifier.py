"""Top-3 causes from up to three signals: Qwen reading the taxonomy + neighbours, a neighbour vote,
and (optional) the trained classifier."""
import numpy as np
import pandas as pd

from voc_reco.core import taxonomy as tx
from voc_reco.config import CFG
from voc_reco.clients.llm import LLMError, chat_json, classify_schema
from voc_reco.clients.net import ServiceError
from voc_reco.core.prompts import CLASSIFY
from voc_reco.core.text import context_str


def knn_vote(codes) -> dict:
    """Rank-weighted vote (1, 1/2, 1/3, ...) normalized to sum 1."""
    codes = [c for c in codes if c not in tx.SKIP_CAUSES]
    if not codes:
        return {}
    w = 1 / np.arange(1, len(codes) + 1)
    w = w / w.sum()
    out = {}
    for code, weight in zip(codes, w):
        out[code] = out.get(code, 0.0) + float(weight)
    return out


def combine(llm: dict, knn: dict, w_llm, w_knn, k=3, clf=None, w_clf=0.0):
    clf = clf or {}
    scores = {c: w_llm * llm.get(c, 0.0) + w_knn * knn.get(c, 0.0) + w_clf * clf.get(c, 0.0)
              for c in set(llm) | set(knn) | set(clf)}
    return sorted(scores.items(), key=lambda kv: -kv[1])[:k]


def signal_weights(cfg, has_llm, has_knn, has_clf):
    """Configured weights of the signals that produced scores, rescaled to sum to 1."""
    w = {"llm": cfg["w_llm"] if has_llm else 0.0, "knn": cfg["w_knn"] if has_knn else 0.0,
         "clf": cfg.get("w_clf", 0.0) if has_clf else 0.0}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()} if total > 0 else w


def is_new_issue(top_code, top_score, best_sim, cfg=None):
    cfg = cfg or CFG["classify"]
    return bool(top_score < cfg["unknown_conf"] or best_sim < cfg["unknown_sim"] or top_code == "CAUSE_UNKNOWN")


def codes_by_product(playbook: pd.DataFrame) -> dict:
    """product -> cause codes seen for it, from the playbook's cause+product level."""
    if playbook is None or playbook.empty:
        return {}
    rows = playbook[playbook["level"] == "cause_code+product"]
    return {p: set(g["cause_code"]) for p, g in rows.groupby("product")}


def restrict_taxonomy(tax: pd.DataFrame, neighbour_codes, max_codes, product_codes=None):
    """Large taxonomies: codes seen for this product + the neighbours' codes; else the neighbours'
    categories; else the most frequent codes. Catch-alls are always kept."""
    if len(tax) <= max_codes:
        return tax
    catch_all = tax["code"].isin({c for c, *_ in tx.CATCH_ALL["cause"]})
    if product_codes:
        keep = tax["code"].isin(set(product_codes) | set(neighbour_codes)) | catch_all
        if (keep & ~catch_all).sum() >= 5:
            return tax[keep]
    cats = set(tax.loc[tax["code"].isin(neighbour_codes), "category"])
    keep = tax["category"].isin(cats) | catch_all
    if (keep & ~catch_all).any():
        return tax[keep]
    # neighbours gave nothing usable: the most frequent codes
    n_rows = pd.to_numeric(tax["n_rows"], errors="coerce").fillna(0) if "n_rows" in tax else pd.Series(0, index=tax.index)
    top = n_rows[~catch_all].sort_values(ascending=False).index[:max_codes]
    return tax[tax.index.isin(top) | catch_all]


class CauseClassifier:
    def __init__(self, tax: pd.DataFrame, llm_fn=chat_json, cfg=None, trained=None, product_codes=None):
        """trained: optional TrainedCauseModel (voc_reco.online.trained_model); None = Qwen + vote only.
        product_codes: product -> cause codes seen for it (codes_by_product), used to trim large taxonomies."""
        self.tax = tax
        self.llm_fn = llm_fn
        self.cfg = cfg or CFG["classify"]
        self.trained = trained
        self.product_codes = product_codes or {}

    def classify(self, voc, summary, product, market, context, neighbours: pd.DataFrame, best_sim, use_llm=None):
        if use_llm is None:
            use_llm = self.cfg.get("use_llm", True)
        neigh = neighbours[~neighbours["cause_code"].isin(tx.SKIP_CAUSES)] if len(neighbours) else neighbours
        knn = knn_vote(neigh["cause_code"].tolist()) if len(neigh) else {}

        clf = {}
        if self.trained is not None:
            codes = set(self.tax["code"])                # a model older than the taxonomy may know retired codes
            clf = {c: p for c, p in self.trained.predict(summary, product, market, context).items()
                   if c in codes and c not in tx.SKIP_CAUSES}

        llm, reasons = {}, {}
        if use_llm:
            hints = set(knn) | set(list(clf)[:3])
            tax = restrict_taxonomy(self.tax, hints, self.cfg.get("max_codes_in_prompt", 150),
                                    self.product_codes.get(product))
            codes = set(tax["code"])
            examples = "\n".join(f"- [{r.cause_code}] {r.voc_summary}" for r in neigh.itertuples()) or "- none"
            prompt = CLASSIFY.format(domain_name=CFG["domain"]["name"], tax=tx.prompt_text(tax), examples=examples,
                                     product=product, market=market, context=context_str(context) or "unknown",
                                     summary=summary, voc=voc[:1500])
            try:
                out = self.llm_fn(prompt, schema=classify_schema(codes))
                for c in out.get("causes", []):
                    if c.get("code") in codes and c["code"] not in llm:
                        llm[c["code"]] = max(0.0, min(1.0, float(c.get("confidence") or 0)))
                        reasons[c["code"]] = c.get("reason", "")
            except (LLMError, ServiceError):
                pass                                   # fall back to the other signals

        w = signal_weights(self.cfg, bool(llm), bool(knn), bool(clf))
        ranked = combine(llm, knn, w["llm"], w["knn"], clf=clf, w_clf=w["clf"])
        top_code, top_score = ranked[0] if ranked else ("CAUSE_UNKNOWN", 0.0)

        def reason(code):
            if code in reasons:
                return reasons[code]
            return "similar past cases" if knn.get(code, 0) >= clf.get(code, 0) else "trained classifier"

        return {
            "causes": [{"code": c, "score": round(s, 3), "llm": round(llm.get(c, 0.0), 3),
                        "knn": round(knn.get(c, 0.0), 3), "clf": round(clf.get(c, 0.0), 3), "reason": reason(c)}
                       for c, s in ranked],
            "llm_scores": llm, "knn_scores": knn, "clf_scores": clf, "weights": w,
            "new_issue": is_new_issue(top_code, top_score, best_sim, self.cfg),
            "best_sim": round(float(best_sim), 3),
        }
