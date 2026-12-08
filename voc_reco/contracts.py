"""Data contracts shared between modules.

- Pydantic models define the recommendation result: what `Recommender.recommend` returns, what the
  API sends, and what evaluate / judge / compare read. `as_result()` validates at those boundaries,
  so a renamed or mistyped field fails loudly instead of silently producing wrong numbers.
- `require_columns()` checks the columns a step needs from the VoC master table and says which
  command produces the missing ones.
"""
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field


class Cause(BaseModel):
    code: str
    score: float
    reason: str = ""


class Recommendation(BaseModel):
    resolution_code: str
    title: str = ""
    steps: List[str] = Field(default_factory=list)
    why: str = ""
    supporting_cases: List[str] = Field(default_factory=list)
    share_of_past_cases: Optional[float] = None
    playbook_level: Optional[str] = None


class Evidence(BaseModel):
    voc_id: str
    cause_code: Optional[str] = None
    resolution_code: Optional[str] = None
    summary: Optional[str] = None


class Retrieved(BaseModel):
    voc_id: str
    cause_code: Optional[str] = None
    score: Optional[float] = None


class CustomerReply(BaseModel):
    """The only part of a result that may be sent to a customer."""
    text: str = ""
    language: Optional[str] = None
    used_resolutions: List[str] = Field(default_factory=list)
    needs_review: bool = True
    review_reasons: List[str] = Field(default_factory=list)


class RecommendationResult(BaseModel):
    customer_reply: Optional[CustomerReply] = None
    voc_summary: str = ""
    causes: List[Cause]
    recommendations: List[Recommendation]
    evidence: List[Evidence] = Field(default_factory=list)
    retrieved: List[Retrieved] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low", "error"]
    new_issue: bool = False
    escalate: bool = False
    taxonomy_version: str = ""
    latency_ms: int = 0


class RecommendResponse(RecommendationResult):
    voc_id: Optional[str] = None


def as_result(value: Union[RecommendationResult, dict]) -> RecommendationResult:
    """Validate a result (model or plain dict) against the contract."""
    return value if isinstance(value, RecommendationResult) else RecommendationResult.model_validate(value)


# ---------- VoC master table ----------

PRODUCED_BY = {
    "voc_id": "extract", "year": "extract", "product": "extract", "market": "extract",
    "voc_text": "extract", "voc_clean": "extract", "cause_clean": "extract", "resolution_clean": "extract",
    "resolution_text": "extract", "dup_group": "extract",
    "cause_code": "label cause", "resolution_code": "label resolution", "resolution_code_2": "label resolution",
    "voc_summary": "summarize", "split": "any step after extract (build_master)",
}


def require_columns(df, columns, step):
    """Raise a clear error when `df` lacks columns that `step` needs."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        hints = sorted({PRODUCED_BY.get(c, "?") for c in missing})
        raise ValueError(f"{step}: missing columns {missing}; run {', '.join(hints)} first")
    return df
