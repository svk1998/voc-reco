"""End-to-end recommendation for one VoC: summarize -> retrieve -> classify -> playbook -> compose."""
import logging
import re
import time

import pandas as pd

from voc_reco.clients.llm import LLMError, chat_json, compose_schema
from voc_reco.clients.net import ServiceError
from voc_reco.config import CFG
from voc_reco.core import taxonomy as tx
from voc_reco.core import workspace as ws
from voc_reco.core.contracts import (
    Cause,
    CustomerReply,
    Evidence,
    Recommendation,
    RecommendationResult,
    Retrieved,
    require_columns,
)
from voc_reco.core.customer_steps import lookup as lookup_steps
from voc_reco.core.playbook import lookup
from voc_reco.core.prompts import COMPOSE
from voc_reco.core.reply import build_reply
from voc_reco.core.summary import summarize_items
from voc_reco.core.text import clean_text, context_str, norm_market, norm_product
from voc_reco.online.classifier import CauseClassifier, codes_by_product
from voc_reco.online.retriever import Retriever

log = logging.getLogger(__name__)


def confidence(top_score, level, new_issue):
    if new_issue or top_score < 0.45:
        return "low"
    return "high" if top_score >= 0.7 and level not in (None, "cause_code") else "medium"


def _str_or_none(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value)


class Recommender:
    def __init__(self, cause_tax, res_tax, playbook, retriever, llm_fn=chat_json, summarize_fn=None, trained=None,
                 customer_steps=None):
        """customer_steps: optional {(resolution_code, product or ""): steps} (voc_reco.core.customer_steps)."""
        self.classifier = CauseClassifier(cause_tax, llm_fn, trained=trained, product_codes=codes_by_product(playbook))
        self.res = res_tax.set_index("code")
        self.playbook = playbook
        self.retriever = retriever
        self.llm_fn = llm_fn
        self.customer_steps = customer_steps or {}
        self.summarize_fn = summarize_fn or (lambda voc, ctx: summarize_items([(voc, ctx)], progress=False)[0])

    @classmethod
    def from_config(cls, source=None):
        source = source or CFG["service"].get("taxonomy_source", "mysql")
        if source == "mysql":
            from voc_reco.clients import db
            playbook = db.read_sql("SELECT * FROM reco_playbook")
        else:
            playbook = ws.read(ws.PLAYBOOK)
        from voc_reco.core import customer_steps
        from voc_reco.online.trained_model import load_for
        return cls(tx.load("cause", source), tx.load("resolution", source), playbook, Retriever(),
                   trained=load_for("service"), customer_steps=customer_steps.load(source))

    @classmethod
    def for_evaluation(cls, master, retriever=None, playbook=None, cause_tax=None, res_tax=None, llm_fn=chat_json):
        """Recommender for held-out evaluation: playbook and search from training rows only, the
        train-split classifier, product-specific customer steps from work_dir. Used by evaluate,
        judge and compare, so all three score the same setup."""
        from voc_reco.core import customer_steps
        from voc_reco.core.playbook import build
        from voc_reco.online.trained_model import load_for
        if playbook is None:
            require_columns(master, ["split"], "evaluation")
            playbook = build(master[master["split"] == "train"])
        return cls(tx.load("cause") if cause_tax is None else cause_tax,
                   tx.load("resolution") if res_tax is None else res_tax,
                   playbook, retriever or Retriever(splits=("train",)), llm_fn=llm_fn,
                   trained=load_for("evaluate"), customer_steps=customer_steps.load("work"))

    def _res(self, code, col):
        if col in self.res.columns and code in self.res.index and pd.notna(self.res.at[code, col]):
            return str(self.res.at[code, col])
        return ""

    def steps_for(self, code, product):
        """Approved customer steps: product-specific first, then any product, then the taxonomy."""
        return lookup_steps(self.customer_steps, code, product, self._res(code, "customer_steps"))

    def recommend(self, voc_text, product, market, context=None) -> RecommendationResult:
        t0 = time.time()
        context = {k: v for k, v in (context or {}).items() if v not in (None, "")}
        product, market = norm_product(product), norm_market(market)
        voc = clean_text(voc_text)
        summary = self.summarize_fn(voc, context)
        neigh, best_sim = self.retriever.search(summary, voc, product, market)
        cls = self.classifier.classify(voc, summary, product, market, context, neigh, best_sim)

        options, first_level = [], None
        for c in cls["causes"][:2]:
            level, rows = lookup(self.playbook, c["code"], product, market)
            first_level = first_level or level
            for r in rows.itertuples():
                if r.resolution not in {o["code"] for o in options}:
                    options.append({"cause": c["code"], "code": r.resolution, "name": self._res(r.resolution, "name"),
                                    "share": round(float(r.share), 2), "n": int(r.n), "level": level,
                                    "steps": self._res(r.resolution, "standard_steps")})

        top = cls["causes"][0] if cls["causes"] else {"code": "CAUSE_UNKNOWN", "score": 0.0}
        evidence = neigh[neigh["cause_code"] == top["code"]].head(3) if len(neigh) else neigh
        if len(evidence) < 2:
            evidence = neigh.head(3)

        recs, escalate = [], cls["new_issue"]
        if options:
            allowed = {o["code"]: o for o in options}
            prompt = COMPOSE.format(
                domain_name=CFG["domain"]["name"], product=product, market=market,
                context=context_str(context) or "unknown", voc=voc[:2000], new_issue=cls["new_issue"],
                causes="\n".join(f"- {c['code']} ({c['score']}): {c['reason']}" for c in cls["causes"]),
                options="\n".join(f"- {o['cause']} | {o['code']} | {o['name']} | {o['share']} | {o['steps']}"
                                  for o in options),
                evidence="\n".join(f"- {r.voc_id} | {r.cause_code} | {r.resolution_code} | {r.voc_summary}"
                                   for r in evidence.itertuples()) or "- none")
            try:
                answer = self.llm_fn(prompt, schema=compose_schema(set(allowed)))
                recs = [dict(r, share_of_past_cases=allowed[r["resolution_code"]]["share"],
                             playbook_level=allowed[r["resolution_code"]]["level"])
                        for r in answer.get("recommendations", []) if r.get("resolution_code") in allowed]
                escalate = escalate or bool(answer.get("escalate"))
            except (LLMError, ServiceError) as e:
                log.warning("compose failed, returning playbook order: %s", e)
            if not recs:                                   # LLM failed or returned nothing valid
                recs = [{"resolution_code": o["code"], "title": o["name"] or o["code"],
                         "steps": [s.strip() for s in re.split(r"[>\n]", o["steps"]) if s.strip()],
                         "why": f"used in {o['share']:.0%} of past cases with this cause",
                         "supporting_cases": [], "share_of_past_cases": o["share"],
                         "playbook_level": o["level"]} for o in options[:3]]
        else:
            escalate = True

        conf = confidence(top["score"], first_level, cls["new_issue"])
        customer_reply = None
        if (CFG.get("reply") or {}).get("enabled", True):
            case_ids = [str(v) for v in neigh["voc_id"]] if len(neigh) and "voc_id" in neigh else []
            customer_reply = build_reply(voc, product, market, context, recs,
                                         lambda code: self.steps_for(code, product),
                                         new_issue=cls["new_issue"] or escalate, confidence=conf,
                                         case_ids=case_ids, llm_fn=self.llm_fn)

        return RecommendationResult(
            customer_reply=CustomerReply.model_validate(customer_reply) if customer_reply else None,
            voc_summary=summary or "",
            causes=[Cause(code=c["code"], score=c["score"], reason=c.get("reason") or "") for c in cls["causes"]],
            recommendations=[Recommendation.model_validate(r) for r in recs],
            evidence=[Evidence(voc_id=str(r.voc_id), cause_code=_str_or_none(r.cause_code),
                               resolution_code=_str_or_none(r.resolution_code), summary=_str_or_none(r.voc_summary))
                      for r in evidence.itertuples()],
            retrieved=[Retrieved(voc_id=str(r.get("voc_id")), cause_code=_str_or_none(r.get("cause_code")),
                                 score=None if r.get("score") is None else round(float(r["score"]), 4))
                       for r in neigh.to_dict("records")],
            confidence=conf,
            new_issue=bool(cls["new_issue"]),
            escalate=bool(escalate),
            taxonomy_version=str(tx.version(self.classifier.tax)),
            latency_ms=int(1000 * (time.time() - t0)),
        )
