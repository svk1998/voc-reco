"""Qwen judge: compares the system's customer reply with the resolution text support actually sent.

Code matching (evaluate.py) depends on taxonomy granularity and never credits a different but valid
fix; the judge reads both texts. Because Qwen also wrote the candidate, a person spot-checks a sample
(`human_verdict` column) and `judge-agreement` reports how often the judge agrees with them.
"""
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import taxonomy as tx
from . import workspace as ws
from .config import CFG
from .llm import LLMError, chat_json
from .net import ServiceError
from .prompts import JUDGE
from .text import context_fields

log = logging.getLogger(__name__)

VERDICTS = ["same", "partial", "different", "no_fix_in_reference"]
SCHEMA = {"type": "object", "required": ["fix_match", "valid_alternative", "unsafe", "missing", "score", "reason"],
          "properties": {"fix_match": {"type": "string", "enum": VERDICTS},
                         "valid_alternative": {"type": "boolean"},
                         "unsafe": {"type": "array", "items": {"type": "string"}},
                         "missing": {"type": "array", "items": {"type": "string"}},
                         "score": {"type": "integer", "minimum": 1, "maximum": 5},
                         "reason": {"type": "string"}}}
SPOT_CHECK = 50


def judge_one(voc, reference, candidate, product="", market="", llm_fn=chat_json):
    prompt = JUDGE.format(domain_name=CFG["domain"]["name"], product=product, market=market,
                          voc=str(voc)[:2000], reference=str(reference)[:2000], candidate=str(candidate)[:2000] or "(empty)")
    try:
        out = llm_fn(prompt, schema=SCHEMA)
    except (LLMError, ServiceError) as e:
        return {"fix_match": None, "valid_alternative": None, "unsafe": [], "missing": [], "score": None,
                "reason": f"judge failed: {e}"}
    verdict = out.get("fix_match")
    score = out.get("score")
    return {"fix_match": verdict if verdict in VERDICTS else None,
            "valid_alternative": bool(out.get("valid_alternative")) and verdict in ("partial", "different"),
            "unsafe": [str(u) for u in out.get("unsafe", []) if str(u).strip()],
            "missing": [str(m) for m in out.get("missing", []) if str(m).strip()],
            "score": int(score) if isinstance(score, (int, float)) and 1 <= score <= 5 else None,
            "reason": out.get("reason", "")}


def candidate_text(result):
    """The customer reply; if replies are disabled or empty, the internal steps of the top recommendation."""
    reply = (result.get("customer_reply") or {}).get("text") or ""
    if reply.strip():
        return reply, "customer_reply"
    recs = result.get("recommendations") or []
    if recs:
        r = recs[0]
        return f"{r.get('title', '')}: " + "; ".join(r.get("steps") or []), "internal_recommendation"
    return "", "none"


def summarize_verdicts(df: pd.DataFrame) -> dict:
    """Rates over judged rows; fix rates only where the reference contains a fix."""
    judged = df[df["fix_match"].notna()]
    with_fix = judged[judged["fix_match"] != "no_fix_in_reference"]
    rate = lambda mask: float(mask.mean()) if len(mask) else None  # noqa: E731
    return {
        "rows": len(df), "judged": len(judged), "reference_has_fix": len(with_fix),
        "same_fix": rate(with_fix["fix_match"] == "same"),
        "same_or_partial": rate(with_fix["fix_match"].isin(["same", "partial"])),
        "same_or_valid_alternative": rate((with_fix["fix_match"] == "same") | with_fix["valid_alternative"].astype(bool)),
        "unsafe_rate": rate(judged["unsafe"].astype(str).str.len() > 0),
        "mean_score": float(judged["score"].dropna().mean()) if judged["score"].notna().any() else None,
    }


def build_recommender():
    """Same setup as evaluate: playbook and search from train rows only."""
    from .customer_steps import load as load_steps
    from .offline import playbook as pbk
    from .online.recommender import Recommender
    from .online.retriever import Retriever
    from .trained import load_for
    m = ws.read(ws.MASTER)
    return Recommender(tx.load("cause"), tx.load("resolution"), pbk.build(m[m["split"] == "train"]),
                       Retriever(splits=("train",)), trained=load_for("evaluate"),
                       customer_steps=load_steps("work"))


def run(split="test", n=200, recommender=None, llm_fn=chat_json):
    m = ws.read(ws.MASTER)
    rows = m[(m["split"] == split) & m["voc_clean"].notna() & m["resolution_clean"].notna()]
    rows = rows.sample(min(n, len(rows)), random_state=2)
    reco = recommender or build_recommender()

    def one(r):
        ctx = {k: r.get(k) for k in context_fields() if r.get(k)}
        try:
            res = reco.recommend(r["voc_text"], r["product"], r["market"], ctx)
        except Exception as e:                           # keep going; the row shows the error
            log.warning("recommend failed for %s: %s", r["voc_id"], e)
            res = {"causes": [], "recommendations": [], "confidence": "error", "new_issue": None}
        cand, source = candidate_text(res)
        verdict = judge_one(r["voc_clean"], r["resolution_clean"], cand, r["product"], r["market"], llm_fn)
        reply = res.get("customer_reply") or {}
        return {"voc_id": r["voc_id"], "product": r["product"], "market": r["market"], "voc": r["voc_clean"],
                "reference (sent by support)": r["resolution_clean"], "candidate": cand, "candidate_source": source,
                "confidence": res.get("confidence"), "new_issue": res.get("new_issue"),
                "needs_review": reply.get("needs_review"),
                "pred_resolutions": ", ".join(x["resolution_code"] for x in res.get("recommendations", [])),
                "gold_resolution": r.get("resolution_code"), **verdict,
                "unsafe": "; ".join(verdict["unsafe"]), "missing": "; ".join(verdict["missing"])}

    with ThreadPoolExecutor(max_workers=CFG["llm"].get("concurrency", 4)) as pool:
        out = pd.DataFrame(list(tqdm(pool.map(one, rows.to_dict("records")), total=len(rows), desc=f"judge {split}")))

    metrics = {"split": split, **summarize_verdicts(out)}
    by_conf = {str(k): summarize_verdicts(g) for k, g in out.groupby("confidence")}
    auto_ok = out[out["needs_review"] == False]                         # noqa: E712  (only when auto_send is on)
    if len(auto_ok):
        metrics["would_auto_send"] = summarize_verdicts(auto_ok)

    rng = np.random.default_rng(3)
    spot = rng.choice(len(out), size=min(SPOT_CHECK, len(out)), replace=False) if len(out) else []
    out["spot_check"] = False
    out.loc[out.index[spot], "spot_check"] = True
    out["human_verdict (same/partial/different/no_fix_in_reference)"] = ""
    out["human_unsafe (yes/no)"] = ""

    folder = ws.wpath(f"eval/judge_{split}_{datetime.now():%Y%m%d_%H%M}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps({**metrics, "by_confidence": by_conf}, indent=2, default=str),
                                         encoding="utf-8")
    out.sort_values(["spot_check", "voc_id"], ascending=[False, True]).to_excel(folder / "judge.xlsx", index=False)
    for k, v in metrics.items():
        log.info("%-28s %s", k, v)
    for k, v in by_conf.items():
        log.info("confidence %-8s same_or_partial=%s rows=%s", k, v["same_or_partial"], v["judged"])
    log.info("details: %s  -> fill human_verdict for the spot_check rows, then run judge-agreement", folder)
    return metrics


def agreement(path):
    """Judge vs human on spot-checked rows: raw agreement, Cohen's kappa, and where they disagree."""
    from sklearn.metrics import cohen_kappa_score
    df = pd.read_excel(path)
    col = "human_verdict (same/partial/different/no_fix_in_reference)"
    df = df[df[col].astype(str).str.strip().str.lower().isin(VERDICTS) & df["fix_match"].isin(VERDICTS)]
    if df.empty:
        log.warning("no rows with a human_verdict yet")
        return None
    human = df[col].astype(str).str.strip().str.lower()
    result = {"rows": len(df), "agreement": float((human == df["fix_match"]).mean()),
              "agreement_same_or_partial_vs_rest": float(
                  (human.isin(["same", "partial"]) == df["fix_match"].isin(["same", "partial"])).mean()),
              "cohen_kappa": float(cohen_kappa_score(human, df["fix_match"])) if human.nunique() > 1 else None,
              "confusion": pd.crosstab(human.rename("human"), df["fix_match"].rename("judge")).to_dict()}
    for k, v in result.items():
        log.info("%-36s %s", k, v)
    log.info("trust the judge's rates when agreement >= 0.8; otherwise tighten the JUDGE prompt and re-check")
    return result
