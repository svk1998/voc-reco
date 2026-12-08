"""REST API called by the existing VoC system.

POST /recommend  one VoC in; out: customer_reply (the only part for the customer; a draft while
                 needs_review is true) + internal causes, resolutions, evidence (logged to reco_predictions)
POST /feedback   what the reviewer did with it, incl. reply sent as-is / edited / not sent (reco_feedback)
POST /reload     reload taxonomy and playbook after the weekly refresh
GET  /health

At most `service.max_concurrent` recommendations run at once (more -> 503), each limited to
`service.request_timeout_s` (-> 504). Model-server failures -> 502; anything else -> 500.
Text is PII-masked before it is written to MySQL.
"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from voc_reco.clients import db
from voc_reco.clients.llm import LLMError
from voc_reco.clients.net import ServiceError
from voc_reco.config import CFG
from voc_reco.core.contracts import RecommendResponse
from voc_reco.core.text import clean_text
from voc_reco.online.recommender import Recommender

log = logging.getLogger(__name__)
state = {}

MAX_TEXT_CHARS = 10_000


class RecommendRequest(BaseModel):
    voc_id: Optional[str] = None
    product: str = Field(min_length=1, max_length=200)
    market: str = Field(min_length=1, max_length=100)
    voc_text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    context: dict = Field(default_factory=dict, description="device_type, app_version, os, model ...")
    mode: Literal["shadow", "on"] = "shadow"


class FeedbackRequest(BaseModel):
    voc_id: str
    agent_action: Literal["accept", "modify", "reject"]
    final_cause_code: Optional[str] = None
    final_resolution_code: Optional[str] = None
    outcome: Optional[Literal["resolved", "reopened", "escalated"]] = None
    agent_comment: Optional[str] = Field(default=None, max_length=MAX_TEXT_CHARS)
    reply_action: Optional[Literal["sent_as_is", "edited", "not_sent"]] = None
    final_reply: Optional[str] = Field(default=None, max_length=MAX_TEXT_CHARS)


class Limiter:
    """At most `size` calls run at once; each caller waits at most `timeout_s` for its result.

    A call that times out keeps its slot until it really finishes, so a slow model server can't
    pile up unlimited work behind the API.
    """

    def __init__(self, size, timeout_s):
        self.size, self.timeout_s = size, timeout_s
        self.pool = ThreadPoolExecutor(max_workers=size, thread_name_prefix="recommend")
        self.slots = threading.BoundedSemaphore(size)

    def run(self, fn, *args):
        if not self.slots.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="busy: too many recommendations in progress, retry later")
        try:
            future = self.pool.submit(fn, *args)
        except RuntimeError:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        try:
            return future.result(timeout=self.timeout_s)
        except FuturesTimeout as e:
            raise HTTPException(status_code=504, detail=f"recommendation took longer than {self.timeout_s}s") from e


def load():
    s = CFG["service"]
    state["reco"] = Recommender.from_config()
    if "limiter" not in state:
        state["limiter"] = Limiter(int(s.get("max_concurrent", 8)), float(s.get("request_timeout_s", 90)))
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
    limiter = state.get("limiter")
    return {"status": "ok" if reco else "loading",
            "taxonomy_version": reco.classifier.tax["taxonomy_version"].iloc[0] if reco else None,
            "playbook_rows": len(reco.playbook) if reco else 0,
            "max_concurrent": limiter.size if limiter else None,
            "trained_classifier": {k: trained.meta.get(k) for k in ("scope", "trained_at", "codes", "taxonomy_version")}
            if trained else None}


def _log_prediction(req: RecommendRequest, response: RecommendResponse):
    if not CFG["service"].get("log_predictions", True):
        return
    request = {**req.model_dump(), "voc_text": clean_text(req.voc_text)}
    try:
        db.insert_row("reco_predictions", {"voc_id": req.voc_id, "mode": req.mode, "request_json": request,
                                           "response_json": response.model_dump(),
                                           "latency_ms": response.latency_ms})
    except Exception:                            # logging must never fail the request
        log.exception("could not log prediction")


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    reco = state.get("reco")
    if reco is None:
        raise HTTPException(status_code=503, detail="service is loading")
    try:
        result = state["limiter"].run(reco.recommend, req.voc_text, req.product, req.market, req.context)
    except HTTPException:
        raise
    except (LLMError, ServiceError) as e:
        log.warning("recommend: model server failure: %s", e)
        raise HTTPException(status_code=502, detail=f"a model server failed: {e}") from e
    except Exception as e:
        log.exception("recommend failed")
        raise HTTPException(status_code=500, detail="internal error; see the service log") from e
    response = RecommendResponse(voc_id=req.voc_id, **result.model_dump())
    _log_prediction(req, response)
    return response


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    row = req.model_dump()
    for key in ("agent_comment", "final_reply"):
        if row[key]:
            row[key] = clean_text(row[key])
    db.insert_row("reco_feedback", row)
    return {"status": "saved"}


@app.post("/reload")
def reload():
    load()
    return health()
