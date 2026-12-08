"""REST API called by the existing VoC system.

POST /recommend  one VoC in; out: customer_reply (the only part for the customer; a draft while
                 needs_review is true) + internal causes, resolutions, evidence (logged to reco_predictions)
POST /feedback   what the reviewer did with it, incl. reply sent as-is / edited / not sent (reco_feedback)
POST /reload     reload taxonomy and playbook after the weekly refresh
GET  /health
"""
import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import db
from .config import CFG
from .online.recommender import Recommender

log = logging.getLogger(__name__)
state = {}


class RecommendRequest(BaseModel):
    voc_id: Optional[str] = None
    product: str
    market: str
    voc_text: str
    context: dict = Field(default_factory=dict, description="device_type, app_version, os, model ...")
    mode: Literal["shadow", "on"] = "shadow"


class FeedbackRequest(BaseModel):
    voc_id: str
    agent_action: Literal["accept", "modify", "reject"]
    final_cause_code: Optional[str] = None
    final_resolution_code: Optional[str] = None
    outcome: Optional[Literal["resolved", "reopened", "escalated"]] = None
    agent_comment: Optional[str] = None
    reply_action: Optional[Literal["sent_as_is", "edited", "not_sent"]] = None
    final_reply: Optional[str] = None


def load():
    state["reco"] = Recommender.from_config()
    log.info("recommender loaded (taxonomy %s)", state["reco"].classifier.tax["taxonomy_version"].iloc[0])


@asynccontextmanager
async def lifespan(_app):
    load()
    yield


app = FastAPI(title="VoC Recommendation Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    reco = state.get("reco")
    trained = reco.classifier.trained if reco else None
    return {"status": "ok" if reco else "loading",
            "taxonomy_version": reco.classifier.tax["taxonomy_version"].iloc[0] if reco else None,
            "playbook_rows": len(reco.playbook) if reco else 0,
            "trained_classifier": {k: trained.meta.get(k) for k in ("scope", "trained_at", "codes", "taxonomy_version")}
            if trained else None}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    # plain `def`: FastAPI runs it in a worker thread, so slow LLM calls don't block other requests
    try:
        result = state["reco"].recommend(req.voc_text, req.product, req.market, req.context)
    except Exception as e:
        log.exception("recommend failed")
        raise HTTPException(status_code=502, detail=f"recommendation failed: {e}")
    if CFG["service"].get("log_predictions", True):
        try:
            db.insert_row("reco_predictions", {"voc_id": req.voc_id, "mode": req.mode,
                                               "request_json": req.model_dump(), "response_json": result,
                                               "latency_ms": result["latency_ms"]})
        except Exception:
            log.exception("could not log prediction")
    return {"voc_id": req.voc_id, **result}


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    db.insert_row("reco_feedback", req.model_dump())
    return {"status": "saved"}


@app.post("/reload")
def reload():
    load()
    return health()
