"""Customer-facing reply: Qwen adapts team-approved `customer_steps`, then code checks the draft.

Every reply is a draft (needs_review = true) unless reply.auto_send is on AND confidence is high,
the issue is not new, every used resolution has approved customer steps, and all checks pass.
"""
import re

from voc_reco.clients.llm import LLMError, chat_json, reply_schema
from voc_reco.clients.net import ServiceError
from voc_reco.config import CFG
from voc_reco.core.prompts import REPLY
from voc_reco.core.text import context_str

INTERNAL = re.compile(r"\b(?:CAUSE|RES)_[A-Z0-9_]+\b|NEEDS_REVIEW|<(?:EMAIL|PHONE|ID|MAC|IP)>")
URL = re.compile(r"https?://[^\s)\]>\"']+")


def reply_language(market, cfg=None):
    cfg = cfg or CFG["reply"]
    lang = (cfg.get("market_language") or {}).get(market) or cfg.get("language", "auto")
    return "the same language as the customer's message" if lang == "auto" else lang


def check_reply(text, case_ids=(), cfg=None):
    """Problems that must stop a reply from being sent unreviewed (empty list = clean)."""
    cfg = cfg or CFG["reply"]
    issues = []
    if not text or not text.strip():
        return ["empty reply"]
    if INTERNAL.search(text):
        issues.append("internal code or masked value in reply")
    for cid in case_ids:
        if cid and re.search(rf"(?<![\w-]){re.escape(str(cid))}(?![\w-])", text):
            issues.append(f"past case id {cid} in reply")
    allowed = cfg.get("allowed_urls") or []
    for url in URL.findall(text):
        if not any(url.startswith(a) for a in allowed):
            issues.append(f"unapproved link {url}")
    lower = text.lower()
    for word in cfg.get("forbidden_words") or []:
        if word.lower() in lower:
            issues.append(f"commitment wording: {word}")
    if len(text.split()) > int(cfg.get("max_words", 180) * 1.5):
        issues.append("too long")
    return issues


def build_reply(voc, product, market, context, recs, steps_for, new_issue, confidence,
                case_ids=(), llm_fn=chat_json, cfg=None):
    """recs: internal recommendations (resolution_code, title). steps_for(code) -> approved customer steps."""
    cfg = cfg or CFG["reply"]
    options = [] if new_issue else [
        {"code": r["resolution_code"], "title": r.get("title", ""), "steps": steps_for(r["resolution_code"])}
        for r in recs[:2]]
    approved = [o for o in options if o["steps"]]
    reasons = []
    if not cfg.get("auto_send", False):
        reasons.append("auto-send is off")
    if new_issue:
        reasons.append("possible new issue")
    if confidence != "high":
        reasons.append(f"confidence {confidence}")
    if len(approved) < len(options):
        reasons.append("resolution without approved customer_steps")

    situation = ("This looks like a new or uncommon issue; no fix is confirmed yet." if new_issue or not approved
                 else "The fixes below solved this issue for similar customers.")
    prompt = REPLY.format(
        domain_name=CFG["domain"]["name"], product=product, market=market,
        context=context_str(context) or "unknown", voc=voc[:2000], situation=situation,
        options="\n".join(f"- {o['code']} | {o['title']} | {o['steps']}" for o in approved) or "- none",
        language=reply_language(market, cfg), max_words=cfg.get("max_words", 180), signoff=cfg.get("signoff", ""))
    codes = {o["code"] for o in approved}
    try:
        out = llm_fn(prompt, schema=reply_schema(codes))
    except (LLMError, ServiceError) as e:
        return {"text": "", "language": None, "used_resolutions": [], "needs_review": True,
                "review_reasons": reasons + [f"reply generation failed: {e}"]}

    text = (out.get("reply") or "").strip()
    used = [c for c in out.get("used_resolutions", []) if c in codes]
    reasons += check_reply(text, case_ids, cfg)
    return {"text": text, "language": out.get("language"), "used_resolutions": used,
            "needs_review": bool(reasons), "review_reasons": reasons}
